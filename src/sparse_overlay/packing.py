"""Contiguous GPU-ready packed batch representations for heterogeneous sparse patches."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from sparse_overlay.patch import CSRPatch, LowRankPatch, Patch, RowPatch


def _validate_homogeneous_patches[PatchT: (RowPatch, CSRPatch, LowRankPatch)](
    patches: Sequence[PatchT],
    expected_type: type[PatchT],
) -> tuple[int, int, torch.dtype, torch.device]:
    """Validate that a non-empty sequence of patches shares type, shape, dtype, and device."""
    if len(patches) == 0:
        raise ValueError("Cannot pack an empty sequence of patches (K must be >= 1)")

    first = patches[0]
    if not isinstance(first, expected_type):
        raise TypeError(
            f"Expected all patches to be {expected_type.__name__}, "
            f"got {type(first).__name__} at index 0"
        )

    out_features, in_features = first.shape
    dtype = first.dtype
    if isinstance(first, LowRankPatch):
        device = first.u.device
    else:
        device = first.values.device

    for idx, patch in enumerate(patches[1:], start=1):
        if not isinstance(patch, expected_type):
            raise TypeError(
                f"Expected all patches to be {expected_type.__name__}, "
                f"got {type(patch).__name__} at index {idx}"
            )
        if patch.shape != (out_features, in_features):
            raise ValueError(
                f"Patch shape mismatch at index {idx}: expected {(out_features, in_features)}, "
                f"got {patch.shape}"
            )
        if patch.dtype != dtype:
            raise ValueError(
                f"Patch dtype mismatch at index {idx}: expected {dtype}, got {patch.dtype}"
            )
        patch_device = patch.u.device if isinstance(patch, LowRankPatch) else patch.values.device
        if patch_device != device:
            raise ValueError(
                f"Patch device mismatch at index {idx}: expected {device}, got {patch_device}"
            )

    return out_features, in_features, dtype, device


class PackedRowBatch(nn.Module):
    """Contiguous packed representation of ``K`` heterogeneous ``RowPatch`` instances.

    All tensor payloads and ``int32`` offsets are registered as non-persistent buffers
    so ``.to(device=..., dtype=...)`` moves all buffers together, casts only floating-point
    payloads while preserving ``torch.int32`` indices/offsets, and leaves ``state_dict()`` empty.
    """

    patch_row_offsets: torch.Tensor
    row_indices: torch.Tensor
    values: torch.Tensor

    def __init__(self, patches: Sequence[RowPatch]) -> None:
        super().__init__()
        out_features, in_features, dtype, device = _validate_homogeneous_patches(patches, RowPatch)

        self.num_patches: int = len(patches)
        self.out_features: int = out_features
        self.in_features: int = in_features

        counts = [p.num_rows for p in patches]
        self.max_edited_rows: int = max(counts)
        self.total_edited_rows: int = sum(counts)

        offsets = [0]
        running = 0
        for c in counts:
            running += c
            offsets.append(running)
        patch_row_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)

        if self.total_edited_rows == 0:
            row_indices = torch.empty((0,), dtype=torch.int32, device=device)
            values = torch.empty((0, in_features), dtype=dtype, device=device)
        else:
            non_empty = [p for p in patches if p.num_rows > 0]
            row_indices = torch.cat(
                [p.row_indices.detach().contiguous() for p in non_empty], dim=0
            ).contiguous()
            values = torch.cat(
                [p.values.detach().contiguous() for p in non_empty], dim=0
            ).contiguous()

        self.register_buffer("patch_row_offsets", patch_row_offsets, persistent=False)
        self.register_buffer("row_indices", row_indices, persistent=False)
        self.register_buffer("values", values, persistent=False)

    @classmethod
    def from_patches(cls, patches: Sequence[RowPatch]) -> PackedRowBatch:
        return cls(patches)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        return self.values.device


class PackedCSRBatch(nn.Module):
    """Contiguous active-row packed representation of ``K`` heterogeneous ``CSRPatch`` instances.

    Stores only non-empty rows per patch so Triton kernels iterate strictly over active rows
    with zero atomic operations:
      - ``patch_active_row_offsets``: ``int32[K + 1]``
      - ``active_rows``: ``int32[total_active_rows]``
      - ``active_row_nnz_offsets``: ``int32[total_active_rows + 1]``
      - ``col_indices``: ``int32[total_nnz]``
      - ``values``: ``float[total_nnz]``
    """

    patch_active_row_offsets: torch.Tensor
    active_rows: torch.Tensor
    active_row_nnz_offsets: torch.Tensor
    col_indices: torch.Tensor
    values: torch.Tensor

    def __init__(self, patches: Sequence[CSRPatch]) -> None:
        super().__init__()
        out_features, in_features, dtype, device = _validate_homogeneous_patches(patches, CSRPatch)

        self.num_patches: int = len(patches)
        self.out_features: int = out_features
        self.in_features: int = in_features

        patch_active_offsets_list: list[int] = [0]
        active_rows_parts: list[torch.Tensor] = []
        active_row_counts_parts: list[torch.Tensor] = []
        col_parts: list[torch.Tensor] = []
        val_parts: list[torch.Tensor] = []

        max_active_rows = 0
        total_active_rows = 0
        total_nnz = 0
        max_row_nnz = 0

        for patch in patches:
            if patch.nnz == 0:
                patch_active_offsets_list.append(total_active_rows)
                continue

            row_nnz = patch.row_ptr[1:] - patch.row_ptr[:-1]
            nz_rows = (row_nnz > 0).nonzero(as_tuple=False).squeeze(1)
            num_active = int(nz_rows.shape[0])
            active_counts = row_nnz[nz_rows].to(torch.int32)

            max_active_rows = max(max_active_rows, num_active)
            patch_max_row_nnz = int(active_counts.max().item())
            max_row_nnz = max(max_row_nnz, patch_max_row_nnz)

            total_active_rows += num_active
            total_nnz += patch.nnz
            patch_active_offsets_list.append(total_active_rows)

            active_rows_parts.append(nz_rows.to(torch.int32).contiguous())
            active_row_counts_parts.append(active_counts.contiguous())
            col_parts.append(patch.col_indices.detach().contiguous())
            val_parts.append(patch.values.detach().contiguous())

        self.max_active_rows: int = max_active_rows
        self.total_active_rows: int = total_active_rows
        self.total_nnz: int = total_nnz
        self.max_row_nnz: int = max_row_nnz

        patch_active_row_offsets = torch.tensor(
            patch_active_offsets_list, dtype=torch.int32, device=device
        )

        if total_active_rows == 0:
            active_rows = torch.empty((0,), dtype=torch.int32, device=device)
            active_row_nnz_offsets = torch.zeros((1,), dtype=torch.int32, device=device)
            col_indices = torch.empty((0,), dtype=torch.int32, device=device)
            values = torch.empty((0,), dtype=dtype, device=device)
        else:
            active_rows = torch.cat(active_rows_parts, dim=0).contiguous()
            all_active_counts = torch.cat(active_row_counts_parts, dim=0)
            active_row_nnz_offsets = torch.zeros(
                (total_active_rows + 1,), dtype=torch.int32, device=device
            )
            active_row_nnz_offsets[1:] = torch.cumsum(all_active_counts, dim=0, dtype=torch.int32)
            col_indices = torch.cat(col_parts, dim=0).contiguous()
            values = torch.cat(val_parts, dim=0).contiguous()

        self.register_buffer(
            "patch_active_row_offsets", patch_active_row_offsets, persistent=False
        )
        self.register_buffer("active_rows", active_rows, persistent=False)
        self.register_buffer("active_row_nnz_offsets", active_row_nnz_offsets, persistent=False)
        self.register_buffer("col_indices", col_indices, persistent=False)
        self.register_buffer("values", values, persistent=False)

    @classmethod
    def from_patches(cls, patches: Sequence[CSRPatch]) -> PackedCSRBatch:
        return cls(patches)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        return self.values.device


class PackedLowRankBatch(nn.Module):
    """Contiguous packed representation of ``K`` heterogeneous ``LowRankPatch`` instances.

    Registers ``patch_rank_offsets`` (``int32[K + 1]``), ``u`` (``float[total_rank, D_out]``),
    and ``v`` (``float[total_rank, D_in]``) as non-persistent buffers.
    """

    patch_rank_offsets: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor

    def __init__(self, patches: Sequence[LowRankPatch]) -> None:
        super().__init__()
        out_features, in_features, dtype, device = _validate_homogeneous_patches(
            patches, LowRankPatch
        )

        self.num_patches: int = len(patches)
        self.out_features: int = out_features
        self.in_features: int = in_features

        ranks = [p.rank for p in patches]
        self.max_rank: int = max(ranks)
        self.total_rank: int = sum(ranks)

        offsets = [0]
        running = 0
        for r in ranks:
            running += r
            offsets.append(running)
        patch_rank_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)

        if self.total_rank == 0:
            u = torch.empty((0, out_features), dtype=dtype, device=device)
            v = torch.empty((0, in_features), dtype=dtype, device=device)
        else:
            non_empty = [p for p in patches if p.rank > 0]
            u = torch.cat([p.u.detach().contiguous() for p in non_empty], dim=0).contiguous()
            v = torch.cat([p.v.detach().contiguous() for p in non_empty], dim=0).contiguous()

        self.register_buffer("patch_rank_offsets", patch_rank_offsets, persistent=False)
        self.register_buffer("u", u, persistent=False)
        self.register_buffer("v", v, persistent=False)

    @classmethod
    def from_patches(cls, patches: Sequence[LowRankPatch]) -> PackedLowRankBatch:
        return cls(patches)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.u.dtype

    @property
    def device(self) -> torch.device:
        return self.u.device


type PackedPatchBatch = PackedRowBatch | PackedCSRBatch | PackedLowRankBatch


def pack_patches(patches: Sequence[Patch]) -> PackedPatchBatch:
    """Pack a non-empty homogeneous sequence of patches into its corresponding packed batch."""
    if len(patches) == 0:
        raise ValueError("Cannot pack an empty sequence of patches (K must be >= 1)")
    first = patches[0]
    if isinstance(first, RowPatch):
        row_patches: list[RowPatch] = []
        for idx, p in enumerate(patches):
            if not isinstance(p, RowPatch):
                raise TypeError(f"Mixed patch types: expected RowPatch at index {idx}, got {type(p)}")
            row_patches.append(p)
        return PackedRowBatch(row_patches)
    if isinstance(first, CSRPatch):
        csr_patches: list[CSRPatch] = []
        for idx, p in enumerate(patches):
            if not isinstance(p, CSRPatch):
                raise TypeError(f"Mixed patch types: expected CSRPatch at index {idx}, got {type(p)}")
            csr_patches.append(p)
        return PackedCSRBatch(csr_patches)
    if isinstance(first, LowRankPatch):
        lr_patches: list[LowRankPatch] = []
        for idx, p in enumerate(patches):
            if not isinstance(p, LowRankPatch):
                raise TypeError(
                    f"Mixed patch types: expected LowRankPatch at index {idx}, got {type(p)}"
                )
            lr_patches.append(p)
        return PackedLowRankBatch(lr_patches)
    raise TypeError(f"Unsupported patch type: {type(first)}")
