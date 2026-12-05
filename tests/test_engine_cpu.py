"""CPU tests for MultiPatchEngine, prefill layer forking, and hybrid layout discovery."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from sparse_overlay.engine import MultiPatchEngine, resolve_decoder_layers
from sparse_overlay.linear import SparseOverlayLinear
from sparse_overlay.patch import CSRPatch, LowRankPatch, ModelPatch, RowPatch


class MockDecoderLayer(nn.Module):
    """Decoder layer asserting exact batch-dimension parity across all auxiliary inputs."""

    def __init__(self, hidden_size: int, intermediate_size: int, head_dim: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.seen_batch_sizes: list[int] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = position_embeddings
        bsz, seq_len, _ = hidden_states.shape

        # Strictly assert exact batch-dim equality (catches un-forked masks/RoPE immediately).
        assert attention_mask.shape == (bsz, 1, seq_len, seq_len), (
            f"attention_mask batch mismatch: {tuple(attention_mask.shape)} vs bsz={bsz}"
        )
        assert cos.shape == (bsz, seq_len, self.head_dim), (
            f"cos batch mismatch: {tuple(cos.shape)} vs bsz={bsz}"
        )
        assert sin.shape == (bsz, seq_len, self.head_dim), (
            f"sin batch mismatch: {tuple(sin.shape)} vs bsz={bsz}"
        )
        if position_ids.ndim == 2:
            assert position_ids.shape == (bsz, seq_len)
        else:
            assert position_ids.shape == (3, bsz, seq_len)

        self.seen_batch_sizes.append(bsz)

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Apply deterministic RoPE-like modulation using (cos, sin)
        num_heads = self.hidden_size // self.head_dim
        q_h = q.view(bsz, seq_len, num_heads, self.head_dim)
        k_h = k.view(bsz, seq_len, num_heads, self.head_dim)
        v_h = v.view(bsz, seq_len, num_heads, self.head_dim)

        q_rot = q_h * cos.unsqueeze(2) + torch.roll(q_h, shifts=1, dims=-1) * sin.unsqueeze(2)
        k_rot = k_h * cos.unsqueeze(2) + torch.roll(k_h, shifts=1, dims=-1) * sin.unsqueeze(2)

        scores = torch.einsum("bshd,bthd->bhst", q_rot, k_rot) * (self.head_dim**-0.5)
        scores = scores + attention_mask
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("bhst,bthd->bshd", attn, v_h).reshape(bsz, seq_len, self.hidden_size)
        h = hidden_states + self.o_proj(ctx)

        mlp_out = self.mlp.down_proj(F.silu(self.mlp.up_proj(h)))
        return h + mlp_out


class MockTransformerBackbone(nn.Module):
    """6-layer Transformer computing batched RoPE and 4D causal mask ONCE before layer loop."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        intermediate_size: int = 24,
        head_dim: int = 8,
        num_layers: int = 6,
        *,
        mrope_3d: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.mrope_3d = mrope_3d
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [MockDecoderLayer(hidden_size, intermediate_size, head_dim) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def clear_recorded_batches(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, MockDecoderLayer)
            layer.seen_batch_sizes.clear()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        h = self.embed(input_ids)

        # Build position_ids and position_embeddings=(cos, sin) ONCE before layer loop.
        base_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(
            bsz, seq_len
        ).contiguous()
        if self.mrope_3d:
            position_ids = base_pos.unsqueeze(0).expand(3, bsz, seq_len).contiguous()
        else:
            position_ids = base_pos

        inv_freq = torch.linspace(0.1, 1.0, self.head_dim, device=device, dtype=h.dtype)
        angles = base_pos.to(h.dtype).unsqueeze(-1) * inv_freq.view(1, 1, self.head_dim)
        # Add tiny prompt-dependent phase from token 0 so batch items differ in cos/sin too
        prompt_phase = (input_ids[:, :1].to(h.dtype) * 0.01).unsqueeze(-1)
        cos = torch.cos(angles + prompt_phase)  # (B, S, head_dim)
        sin = torch.sin(angles + prompt_phase)  # (B, S, head_dim)
        position_embeddings = (cos, sin)

        # Build 4D causal attention_mask (B, 1, S, S) ONCE before layer loop.
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=h.dtype),
            diagonal=1,
        )
        mask_4d = causal.view(1, 1, seq_len, seq_len).expand(bsz, 1, seq_len, seq_len).clone()
        if attention_mask is not None:
            pad = (1.0 - attention_mask.to(h.dtype)) * -1e4
            mask_4d = mask_4d + pad.view(bsz, 1, 1, seq_len)

        for layer in self.layers:
            h = layer(
                h,
                attention_mask=mask_4d,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
            )
        return self.norm(h)


class MockCausalLM(nn.Module):
    """HF-style CausalLM exposing ``model.layers`` and ``logits_to_keep``."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        intermediate_size: int = 24,
        head_dim: int = 8,
        num_layers: int = 6,
        *,
        accept_logits_to_keep: bool = True,
    ) -> None:
        super().__init__()
        self.model = MockTransformerBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            head_dim=head_dim,
            num_layers=num_layers,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._accept_logits_to_keep = accept_logits_to_keep

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        _ = use_cache
        hidden = self.model(input_ids, attention_mask=attention_mask)
        if logits_to_keep > 0:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


class MockHybridVLM(nn.Module):
    """Qwen3.5-style VLM layout exposing ``model.language_model.layers`` without logits_to_keep."""

    def __init__(self, num_layers: int = 6) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = MockTransformerBackbone(
            vocab_size=24,
            hidden_size=16,
            intermediate_size=24,
            head_dim=8,
            num_layers=num_layers,
            mrope_3d=True,
        )
        self.lm_head = nn.Linear(16, 24, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        hidden = self.model.language_model(input_ids, attention_mask=attention_mask)
        return SimpleNamespace(logits=self.lm_head(hidden))


def _apply_patch_to_clone(base_model: nn.Module, model_patch: ModelPatch) -> nn.Module:
    cloned = copy.deepcopy(base_model)
    modules = dict(cloned.named_modules())
    with torch.no_grad():
        for raw_name, patch in model_patch.items():
            mod_name = raw_name.removesuffix(".weight")
            linear = modules[mod_name]
            assert isinstance(linear, nn.Linear)
            linear.weight.add_(patch.to_dense(dtype=linear.weight.dtype, device=linear.weight.device))
    return cloned


def _build_test_patches(prefix: str, seed: int = 1234) -> list[ModelPatch]:
    """Build K=4 heterogeneous patches editing ONLY layers 3 and 5:
    - Patch 0: completely unedited identity patch
    - Patch 1: touches ONLY layer 5 (omits layer 3)
    - Patch 2: touches layer 3 (RowPatch) and layer 5 (CSRPatch), using '.weight' key suffix
    - Patch 3: touches layer 3 (RowPatch) and layer 5 (CSRPatch) with different rows/nnz
    """
    gen = torch.Generator().manual_seed(seed)
    l3_name = f"{prefix}.3.mlp.up_proj"  # (24, 16)
    l5_name = f"{prefix}.5.mlp.down_proj"  # (16, 24)

    p0 = ModelPatch()

    p1 = ModelPatch(
        {
            l5_name: CSRPatch.from_coo(
                torch.tensor([0, 4, 9, 15], dtype=torch.int32),
                torch.tensor([1, 7, 12, 23], dtype=torch.int32),
                torch.randn((4,), generator=gen) * 0.2,
                (16, 24),
            )
        }
    )

    p2 = ModelPatch(
        {
            f"{l3_name}.weight": RowPatch(
                24,
                16,
                torch.tensor([2, 11], dtype=torch.int32),
                torch.randn((2, 16), generator=gen) * 0.2,
            ),
            f"{l5_name}.weight": CSRPatch.from_coo(
                torch.tensor([1, 1, 8, 12], dtype=torch.int32),
                torch.tensor([0, 19, 5, 14], dtype=torch.int32),
                torch.randn((4,), generator=gen) * 0.2,
                (16, 24),
            ),
        }
    )

    p3 = ModelPatch(
        {
            l3_name: RowPatch(
                24,
                16,
                torch.tensor([0, 7, 23], dtype=torch.int32),
                torch.randn((3, 16), generator=gen) * 0.2,
            ),
            l5_name: CSRPatch.from_coo(
                torch.tensor([3, 6, 14], dtype=torch.int32),
                torch.tensor([2, 11, 20], dtype=torch.int32),
                torch.randn((3,), generator=gen) * 0.2,
                (16, 24),
            ),
        }
    )

    return [p0, p1, p2, p3]


@pytest.mark.parametrize("num_prompts", [1, 2])
@pytest.mark.parametrize("logits_to_keep", [0, 1])
def test_engine_exact_equivalence_and_layer_forking(
    num_prompts: int,
    logits_to_keep: int,
) -> None:
    torch.manual_seed(42)
    model = MockCausalLM(num_layers=6)
    model.eval()

    # Keep references and snapshots of targeted & untargeted linear layers
    orig_l0_up = model.model.layers[0].mlp.up_proj
    orig_l3_up = model.model.layers[3].mlp.up_proj
    orig_l5_down = model.model.layers[5].mlp.down_proj
    l3_ptr = orig_l3_up.weight.data_ptr()
    l5_ptr = orig_l5_down.weight.data_ptr()
    l3_snap = orig_l3_up.weight.detach().clone()
    l5_snap = orig_l5_down.weight.detach().clone()

    patches = _build_test_patches("model.layers", seed=99)
    k = len(patches)
    seq_len = 5
    input_ids = torch.randint(0, 32, (num_prompts, seq_len), dtype=torch.long)
    attention_mask = torch.ones((num_prompts, seq_len), dtype=torch.long)
    if num_prompts == 2:
        attention_mask[1, 0] = 0

    # (a) Ground-truth: K independent mutated model clones
    clone_logits_per_patch: list[torch.Tensor] = []
    with torch.no_grad():
        for patch in patches:
            cloned = _apply_patch_to_clone(model, patch)
            out = cloned(
                input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=logits_to_keep,
            )
            clone_logits_per_patch.append(out.logits)
    expected_logits = torch.stack(clone_logits_per_patch, dim=1)  # (M, K, S_out, V)

    with MultiPatchEngine().attach(model, patches, backend="auto") as engine:
        # Only layers 3 and 5 targeted linears were wrapped; layer 0 untouched
        assert model.model.layers[0].mlp.up_proj is orig_l0_up
        assert isinstance(model.model.layers[3].mlp.up_proj, SparseOverlayLinear)
        assert isinstance(model.model.layers[5].mlp.down_proj, SparseOverlayLinear)
        assert engine.total_layers == 6
        assert engine.first_edited_layer == 3

        # (b) fork_at_first_edit=False
        model.model.clear_recorded_batches()
        logits_nofork, stats_nofork = engine.score_patches(
            input_ids,
            attention_mask=attention_mask,
            fork_at_first_edit=False,
            logits_to_keep=logits_to_keep,
        )
        assert stats_nofork.total_layers == 6
        assert stats_nofork.first_edited_layer == 3
        assert stats_nofork.skipped_layer_evals == 0
        for layer in model.model.layers:
            assert isinstance(layer, MockDecoderLayer)
            assert layer.seen_batch_sizes == [num_prompts * k]

        # (c) fork_at_first_edit=True
        model.model.clear_recorded_batches()
        logits_fork, stats_fork = engine.score_patches(
            input_ids,
            attention_mask=attention_mask,
            fork_at_first_edit=True,
            logits_to_keep=logits_to_keep,
        )
        assert stats_fork.total_layers == 6
        assert stats_fork.first_edited_layer == 3
        assert stats_fork.skipped_layer_evals == 3 * num_prompts * (k - 1)

        # Layers 0..2 MUST execute at batch size M; layers 3..5 at batch size M*K
        for idx, layer in enumerate(model.model.layers):
            assert isinstance(layer, MockDecoderLayer)
            expected_bsz = num_prompts if idx < 3 else num_prompts * k
            assert layer.seen_batch_sizes == [expected_bsz], (
                f"Layer {idx} executed with batch sizes {layer.seen_batch_sizes}, "
                f"expected [{expected_bsz}]"
            )

    # Context exit detached cleanly and restored exact original nn.Linear objects
    assert model.model.layers[3].mlp.up_proj is orig_l3_up
    assert model.model.layers[5].mlp.down_proj is orig_l5_down
    assert orig_l3_up.weight.data_ptr() == l3_ptr
    assert orig_l5_down.weight.data_ptr() == l5_ptr
    assert torch.equal(orig_l3_up.weight.detach(), l3_snap)
    assert torch.equal(orig_l5_down.weight.detach(), l5_snap)

    expected_s_out = 1 if logits_to_keep == 1 else seq_len
    assert logits_nofork.shape == (num_prompts, k, expected_s_out, 32)
    assert logits_fork.shape == (num_prompts, k, expected_s_out, 32)

    torch.testing.assert_close(logits_nofork, expected_logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits_fork, expected_logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits_fork, logits_nofork, rtol=1e-5, atol=1e-6)


def test_hybrid_vlm_layout_mrope_and_fallback_logits_slicing() -> None:
    torch.manual_seed(77)
    vlm = MockHybridVLM(num_layers=6)
    vlm.eval()

    resolved = resolve_decoder_layers(vlm)
    assert resolved is not None
    prefix, layers = resolved
    assert prefix == "model.language_model.layers"
    assert len(layers) == 6

    # Also test bare backbone layout (model.layers)
    bare_resolved = resolve_decoder_layers(vlm.model.language_model)
    assert bare_resolved is not None
    assert bare_resolved[0] == "layers"

    gen = torch.Generator().manual_seed(55)
    l4_name = "model.language_model.layers.4.mlp.down_proj"
    patches = [
        ModelPatch(),
        ModelPatch(
            {
                l4_name: LowRankPatch(
                    16,
                    24,
                    torch.randn((2, 16), generator=gen) * 0.15,
                    torch.randn((2, 24), generator=gen) * 0.15,
                )
            }
        ),
        ModelPatch(
            {
                l4_name: LowRankPatch(
                    16,
                    24,
                    torch.randn((1, 16), generator=gen) * 0.15,
                    torch.randn((1, 24), generator=gen) * 0.15,
                )
            }
        ),
    ]

    input_ids = torch.randint(0, 24, (2, 6), dtype=torch.long)

    clone_outs = []
    with torch.no_grad():
        for p in patches:
            cloned = _apply_patch_to_clone(vlm, p)
            clone_outs.append(cloned(input_ids).logits[:, -1:, :])
    expected = torch.stack(clone_outs, dim=1)

    engine = MultiPatchEngine(vlm, patches, backend="reference")
    try:
        vlm.model.language_model.clear_recorded_batches()
        logits, stats = engine.score_patches(
            input_ids,
            fork_at_first_edit=True,
            logits_to_keep=1,
        )
        assert logits.shape == (2, 3, 1, 24)
        assert stats.total_layers == 6
        assert stats.first_edited_layer == 4
        assert stats.skipped_layer_evals == 4 * 2 * (3 - 1)
        for idx, layer in enumerate(vlm.model.language_model.layers):
            assert isinstance(layer, MockDecoderLayer)
            assert layer.seen_batch_sizes == [2 if idx < 4 else 6]
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
    finally:
        engine.detach()

    assert not isinstance(vlm.model.language_model.layers[4].mlp.down_proj, SparseOverlayLinear)


def test_attach_rejects_mixed_patch_classes_on_same_layer_without_mutating_model() -> None:
    model = MockCausalLM(num_layers=6)
    orig_l3 = model.model.layers[3].mlp.up_proj
    l3_name = "model.layers.3.mlp.up_proj"

    mixed_patches = [
        ModelPatch({l3_name: RowPatch.empty(24, 16)}),
        ModelPatch({l3_name: CSRPatch.empty(24, 16)}),
    ]

    engine = MultiPatchEngine()
    with pytest.raises(ValueError, match="mixes patch classes"):
        engine.attach(model, mixed_patches)

    assert not engine.is_attached
    assert model.model.layers[3].mlp.up_proj is orig_l3
