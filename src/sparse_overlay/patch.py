"""Typed sparse weight-overlay patch schemas, state-dict diffing, and .spatch binary codec."""

from __future__ import annotations

import math
import os
import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

SUPPORTED_PAYLOAD_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)

MAX_LOW_RANK: int = 8

SPATCH_MAGIC: bytes = b"SPATCH01"
SPATCH_VERSION: int = 1

_PATCH_KIND_ROW: int = 1
_PATCH_KIND_CSR: int = 2
_PATCH_KIND_LOW_RANK: int = 3

_DTYPE_TO_TAG: dict[torch.dtype, int] = {
    torch.float32: 1,
    torch.float16: 2,
    torch.bfloat16: 3,
}
_TAG_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_TAG.items()}

_HEADER_PREFIX_FMT = "<8sII"
_HEADER_PREFIX_SIZE = struct.calcsize(_HEADER_PREFIX_FMT)
_CHECKSUM_FMT = "<I"
_CHECKSUM_SIZE = struct.calcsize(_CHECKSUM_FMT)
_HEADER_TOTAL_SIZE = _HEADER_PREFIX_SIZE + _CHECKSUM_SIZE
_LAYER_META_FMT = "<BBHII"
_LAYER_META_SIZE = struct.calcsize(_LAYER_META_FMT)
_UINT32_FMT = "<I"
_UINT32_SIZE = struct.calcsize(_UINT32_FMT)


def _validate_shape(out_features: int, in_features: int) -> None:
    if isinstance(out_features, bool) or not isinstance(out_features, int) or out_features <= 0:
        raise ValueError(f"out_features must be a positive int, got {out_features!r}")
    if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
        raise ValueError(f"in_features must be a positive int, got {in_features!r}")


def _validate_payload_dtype(dtype: torch.dtype, name: str) -> None:
    if dtype not in SUPPORTED_PAYLOAD_DTYPES:
        raise ValueError(
            f"{name} must have dtype in {SUPPORTED_PAYLOAD_DTYPES}, got {dtype}"
        )


def _dtype_nbytes(dtype: torch.dtype) -> int:
    if dtype == torch.int32 or dtype == torch.float32:
        return 4
    if dtype == torch.float16 or dtype == torch.bfloat16:
        return 2
    raise ValueError(f"Unsupported tensor dtype for serialization: {dtype}")


def _serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to raw little-endian bytes safely without storage leakage."""
    if tensor.numel() == 0:
        return b""
    return (
        tensor.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def _deserialize_tensor(raw: bytes, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Deserialize raw bytes into an independent tensor of the given shape and dtype."""
    numel = math.prod(shape)
    if numel == 0:
        if len(raw) != 0:
            raise ValueError(f"Expected 0 bytes for empty shape {shape}, got {len(raw)}")
        return torch.empty(shape, dtype=dtype)
    expected_nbytes = numel * _dtype_nbytes(dtype)
    if len(raw) != expected_nbytes:
        raise ValueError(
            f"Expected {expected_nbytes} bytes for shape {shape} and dtype {dtype}, "
            f"got {len(raw)}"
        )
    return (
        torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        .view(dtype)
        .reshape(shape)
        .clone()
    )


@dataclass(frozen=True)
class RowPatch:
    """Sparse row-wise delta for a linear layer of shape ``(out_features, in_features)``.

    Attributes:
        out_features: Output dimension ``D_out``.
        in_features: Input dimension ``D_in``.
        row_indices: Unique sorted or unsorted ``int32[R]`` edited output row indices.
        values: Floating-point ``[R, D_in]`` delta rows (``float32``, ``float16``, or ``bfloat16``).
    """

    out_features: int
    in_features: int
    row_indices: torch.Tensor
    values: torch.Tensor

    def __post_init__(self) -> None:
        _validate_shape(self.out_features, self.in_features)
        if not isinstance(self.row_indices, torch.Tensor):
            raise TypeError(f"row_indices must be a torch.Tensor, got {type(self.row_indices)}")
        if not isinstance(self.values, torch.Tensor):
            raise TypeError(f"values must be a torch.Tensor, got {type(self.values)}")
        if self.row_indices.dtype != torch.int32:
            raise ValueError(f"row_indices must have dtype torch.int32, got {self.row_indices.dtype}")
        if self.row_indices.ndim != 1:
            raise ValueError(f"row_indices must be 1D, got shape {tuple(self.row_indices.shape)}")
        _validate_payload_dtype(self.values.dtype, "values")
        if self.values.ndim != 2:
            raise ValueError(f"values must be 2D, got shape {tuple(self.values.shape)}")
        num_rows = self.row_indices.shape[0]
        expected_val_shape = (num_rows, self.in_features)
        if tuple(self.values.shape) != expected_val_shape:
            raise ValueError(
                f"values shape {tuple(self.values.shape)} does not match expected "
                f"{expected_val_shape}"
            )
        if self.row_indices.device != self.values.device:
            raise ValueError(
                f"row_indices device ({self.row_indices.device}) must match "
                f"values device ({self.values.device})"
            )
        if num_rows > 0:
            min_idx = int(self.row_indices.min().item())
            max_idx = int(self.row_indices.max().item())
            if min_idx < 0 or max_idx >= self.out_features:
                raise ValueError(
                    f"row_indices out of bounds for out_features={self.out_features}: "
                    f"min={min_idx}, max={max_idx}"
                )
            if torch.unique(self.row_indices).numel() != num_rows:
                raise ValueError("row_indices must contain unique row indices (duplicates found)")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def num_rows(self) -> int:
        return int(self.row_indices.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.num_rows == 0

    @classmethod
    def empty(
        cls,
        out_features: int,
        in_features: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> RowPatch:
        """Create an empty identity ``RowPatch`` with ``R == 0``."""
        _validate_shape(out_features, in_features)
        _validate_payload_dtype(dtype, "dtype")
        return cls(
            out_features=out_features,
            in_features=in_features,
            row_indices=torch.empty((0,), dtype=torch.int32, device=device),
            values=torch.empty((0, in_features), dtype=dtype, device=device),
        )

    def to_dense(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Materialize the full ``(out_features, in_features)`` dense delta tensor."""
        out_dtype = self.dtype if dtype is None else dtype
        out_device = self.values.device if device is None else device
        dense = torch.zeros(self.shape, dtype=out_dtype, device=out_device)
        if self.num_rows > 0:
            idx = self.row_indices.to(device=out_device, dtype=torch.int64)
            dense.index_copy_(0, idx, self.values.to(device=out_device, dtype=out_dtype))
        return dense


@dataclass(frozen=True)
class CSRPatch:
    """Arbitrary unstructured sparse delta stored in CSR format for ``(out_features, in_features)``.

    Attributes:
        out_features: Output dimension ``D_out``.
        in_features: Input dimension ``D_in``.
        row_ptr: Monotonic ``int32[D_out + 1]`` CSR row pointers with ``row_ptr[0] == 0``
            and ``row_ptr[-1] == nnz``.
        col_indices: ``int32[nnz]`` column indices in ``[0, D_in)``.
        values: Floating-point ``[nnz]`` non-zero values (``float32``, ``float16``, or ``bfloat16``).
    """

    out_features: int
    in_features: int
    row_ptr: torch.Tensor
    col_indices: torch.Tensor
    values: torch.Tensor

    def __post_init__(self) -> None:
        _validate_shape(self.out_features, self.in_features)
        if not isinstance(self.row_ptr, torch.Tensor):
            raise TypeError(f"row_ptr must be a torch.Tensor, got {type(self.row_ptr)}")
        if not isinstance(self.col_indices, torch.Tensor):
            raise TypeError(f"col_indices must be a torch.Tensor, got {type(self.col_indices)}")
        if not isinstance(self.values, torch.Tensor):
            raise TypeError(f"values must be a torch.Tensor, got {type(self.values)}")
        if self.row_ptr.dtype != torch.int32:
            raise ValueError(f"row_ptr must have dtype torch.int32, got {self.row_ptr.dtype}")
        if self.row_ptr.ndim != 1 or self.row_ptr.shape[0] != self.out_features + 1:
            raise ValueError(
                f"row_ptr must have shape ({self.out_features + 1},), "
                f"got {tuple(self.row_ptr.shape)}"
            )
        if self.col_indices.dtype != torch.int32:
            raise ValueError(
                f"col_indices must have dtype torch.int32, got {self.col_indices.dtype}"
            )
        if self.col_indices.ndim != 1:
            raise ValueError(f"col_indices must be 1D, got shape {tuple(self.col_indices.shape)}")
        _validate_payload_dtype(self.values.dtype, "values")
        if self.values.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {tuple(self.values.shape)}")
        if self.col_indices.shape != self.values.shape:
            raise ValueError(
                f"col_indices shape {tuple(self.col_indices.shape)} must match "
                f"values shape {tuple(self.values.shape)}"
            )
        device = self.values.device
        if self.row_ptr.device != device or self.col_indices.device != device:
            raise ValueError(
                f"row_ptr ({self.row_ptr.device}), col_indices ({self.col_indices.device}), "
                f"and values ({device}) must be on the same device"
            )
        nnz = int(self.col_indices.shape[0])
        if int(self.row_ptr[0].item()) != 0:
            raise ValueError(f"row_ptr[0] must be 0, got {int(self.row_ptr[0].item())}")
        if int(self.row_ptr[-1].item()) != nnz:
            raise ValueError(
                f"row_ptr[-1] ({int(self.row_ptr[-1].item())}) must equal nnz ({nnz})"
            )
        if not bool((self.row_ptr[1:] >= self.row_ptr[:-1]).all().item()):
            raise ValueError("row_ptr must be monotonically non-decreasing")
        if nnz > 0:
            min_col = int(self.col_indices.min().item())
            max_col = int(self.col_indices.max().item())
            if min_col < 0 or max_col >= self.in_features:
                raise ValueError(
                    f"col_indices out of bounds for in_features={self.in_features}: "
                    f"min={min_col}, max={max_col}"
                )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def nnz(self) -> int:
        return int(self.values.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.nnz == 0

    @classmethod
    def empty(
        cls,
        out_features: int,
        in_features: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> CSRPatch:
        """Create an empty identity ``CSRPatch`` with ``nnz == 0``."""
        _validate_shape(out_features, in_features)
        _validate_payload_dtype(dtype, "dtype")
        return cls(
            out_features=out_features,
            in_features=in_features,
            row_ptr=torch.zeros((out_features + 1,), dtype=torch.int32, device=device),
            col_indices=torch.empty((0,), dtype=torch.int32, device=device),
            values=torch.empty((0,), dtype=dtype, device=device),
        )

    @classmethod
    def from_coo(
        cls,
        rows: torch.Tensor,
        cols: torch.Tensor,
        vals: torch.Tensor,
        shape: tuple[int, int],
    ) -> CSRPatch:
        """Build a canonical ``CSRPatch`` from COO tensors.

        Validates bounds, deterministically sorts by ``(row, col)``, sums duplicate
        coordinates, and drops exact zeros.
        """
        if len(shape) != 2:
            raise ValueError(f"shape must be a 2-tuple (out_features, in_features), got {shape!r}")
        out_features, in_features = shape
        _validate_shape(out_features, in_features)

        if not isinstance(rows, torch.Tensor) or not isinstance(cols, torch.Tensor):
            raise TypeError("rows and cols must be torch.Tensor instances")
        if not isinstance(vals, torch.Tensor):
            raise TypeError("vals must be a torch.Tensor instance")
        if rows.ndim != 1 or cols.ndim != 1 or vals.ndim != 1:
            raise ValueError(
                f"rows, cols, and vals must be 1D, got shapes "
                f"{tuple(rows.shape)}, {tuple(cols.shape)}, {tuple(vals.shape)}"
            )
        if not (rows.shape[0] == cols.shape[0] == vals.shape[0]):
            raise ValueError(
                f"rows, cols, and vals must have identical lengths, got "
                f"{rows.shape[0]}, {cols.shape[0]}, {vals.shape[0]}"
            )
        if rows.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"rows must have an integer dtype, got {rows.dtype}")
        if cols.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"cols must have an integer dtype, got {cols.dtype}")
        _validate_payload_dtype(vals.dtype, "vals")

        device = vals.device
        if rows.device != device or cols.device != device:
            raise ValueError(
                f"rows ({rows.device}), cols ({cols.device}), and vals ({device}) "
                f"must be on the same device"
            )

        n = int(vals.shape[0])
        if n == 0:
            return cls.empty(out_features, in_features, dtype=vals.dtype, device=device)

        rows_i64 = rows.to(torch.int64)
        cols_i64 = cols.to(torch.int64)

        min_r, max_r = int(rows_i64.min().item()), int(rows_i64.max().item())
        if min_r < 0 or max_r >= out_features:
            raise ValueError(
                f"row indices out of bounds for out_features={out_features}: "
                f"min={min_r}, max={max_r}"
            )
        min_c, max_c = int(cols_i64.min().item()), int(cols_i64.max().item())
        if min_c < 0 or max_c >= in_features:
            raise ValueError(
                f"col indices out of bounds for in_features={in_features}: "
                f"min={min_c}, max={max_c}"
            )

        linear_keys = rows_i64 * in_features + cols_i64
        order = torch.argsort(linear_keys, stable=True)
        sorted_keys = linear_keys[order]
        sorted_vals = vals[order]

        unique_keys, inverse = torch.unique_consecutive(sorted_keys, return_inverse=True)
        accum = torch.zeros((unique_keys.shape[0],), dtype=torch.float64, device=device)
        accum.index_add_(0, inverse, sorted_vals.to(torch.float64))
        coalesced_vals = accum.to(vals.dtype)

        nonzero_mask = coalesced_vals != 0
        kept_keys = unique_keys[nonzero_mask]
        kept_vals = coalesced_vals[nonzero_mask].contiguous()

        if kept_keys.numel() == 0:
            return cls.empty(out_features, in_features, dtype=vals.dtype, device=device)

        kept_rows = kept_keys // in_features
        kept_cols = (kept_keys % in_features).to(torch.int32).contiguous()

        row_counts = torch.bincount(kept_rows, minlength=out_features).to(torch.int32)
        row_ptr = torch.zeros((out_features + 1,), dtype=torch.int32, device=device)
        row_ptr[1:] = torch.cumsum(row_counts, dim=0, dtype=torch.int32)

        return cls(
            out_features=out_features,
            in_features=in_features,
            row_ptr=row_ptr,
            col_indices=kept_cols,
            values=kept_vals,
        )

    def to_dense(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Materialize the full ``(out_features, in_features)`` dense delta tensor."""
        out_dtype = self.dtype if dtype is None else dtype
        out_device = self.values.device if device is None else device
        dense = torch.zeros(self.shape, dtype=out_dtype, device=out_device)
        if self.nnz > 0:
            rp = self.row_ptr.to(device=out_device, dtype=torch.int64)
            row_counts = rp[1:] - rp[:-1]
            row_ids = torch.repeat_interleave(
                torch.arange(self.out_features, dtype=torch.int64, device=out_device),
                row_counts,
            )
            col_ids = self.col_indices.to(device=out_device, dtype=torch.int64)
            dense.index_put_(
                (row_ids, col_ids),
                self.values.to(device=out_device, dtype=out_dtype),
                accumulate=True,
            )
        return dense


@dataclass(frozen=True)
class LowRankPatch:
    """Factored low-rank weight delta ``sum_{r=0..rank-1} outer(u[r], v[r]) = u.T @ v``.

    Supports ``0 <= rank <= 8`` where ``rank == 0`` is an empty identity patch and
    ``rank == 1`` covers ROME/MEMIT and WSP directional edits.

    Attributes:
        out_features: Output dimension ``D_out``.
        in_features: Input dimension ``D_in``.
        u: Left factors of shape ``[rank, D_out]``.
        v: Right factors of shape ``[rank, D_in]``.
    """

    out_features: int
    in_features: int
    u: torch.Tensor
    v: torch.Tensor

    def __post_init__(self) -> None:
        _validate_shape(self.out_features, self.in_features)
        if not isinstance(self.u, torch.Tensor) or not isinstance(self.v, torch.Tensor):
            raise TypeError(f"u and v must be torch.Tensor instances, got {type(self.u)}, {type(self.v)}")
        _validate_payload_dtype(self.u.dtype, "u")
        if self.v.dtype != self.u.dtype:
            raise ValueError(f"u dtype ({self.u.dtype}) must match v dtype ({self.v.dtype})")
        if self.u.device != self.v.device:
            raise ValueError(f"u device ({self.u.device}) must match v device ({self.v.device})")
        if self.u.ndim != 2 or self.v.ndim != 2:
            raise ValueError(
                f"u and v must be 2D, got shapes {tuple(self.u.shape)} and {tuple(self.v.shape)}"
            )
        if self.u.shape[0] != self.v.shape[0]:
            raise ValueError(
                f"u rank ({self.u.shape[0]}) must match v rank ({self.v.shape[0]})"
            )
        rank = int(self.u.shape[0])
        if rank < 0 or rank > MAX_LOW_RANK:
            raise ValueError(f"LowRankPatch rank must be in [0, {MAX_LOW_RANK}], got {rank}")
        if self.u.shape[1] != self.out_features:
            raise ValueError(
                f"u second dimension ({self.u.shape[1]}) must match out_features ({self.out_features})"
            )
        if self.v.shape[1] != self.in_features:
            raise ValueError(
                f"v second dimension ({self.v.shape[1]}) must match in_features ({self.in_features})"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def dtype(self) -> torch.dtype:
        return self.u.dtype

    @property
    def rank(self) -> int:
        return int(self.u.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.rank == 0

    @classmethod
    def empty(
        cls,
        out_features: int,
        in_features: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> LowRankPatch:
        """Create an empty identity ``LowRankPatch`` with ``rank == 0``."""
        _validate_shape(out_features, in_features)
        _validate_payload_dtype(dtype, "dtype")
        return cls(
            out_features=out_features,
            in_features=in_features,
            u=torch.empty((0, out_features), dtype=dtype, device=device),
            v=torch.empty((0, in_features), dtype=dtype, device=device),
        )

    def to_dense(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Materialize ``u.T @ v`` as a dense ``(out_features, in_features)`` delta tensor."""
        out_dtype = self.dtype if dtype is None else dtype
        out_device = self.u.device if device is None else device
        if self.rank == 0:
            return torch.zeros(self.shape, dtype=out_dtype, device=out_device)
        u_cast = self.u.to(device=out_device, dtype=out_dtype)
        v_cast = self.v.to(device=out_device, dtype=out_dtype)
        return u_cast.transpose(0, 1) @ v_cast


type Patch = RowPatch | CSRPatch | LowRankPatch


class ModelPatch(dict[str, Patch]):
    """Mapping from linear layer parameter/module names to typed sparse patches."""


def diff_state_dicts(
    base_sd: Mapping[str, torch.Tensor],
    edited_sd: Mapping[str, torch.Tensor],
    mode: Literal["csr", "row"] = "csr",
    threshold: float = 0.0,
) -> ModelPatch:
    """Diff matching 2D weight tensors between ``base_sd`` and ``edited_sd``.

    Skips non-2D tensors (such as 1D biases and norm scales), non-floating-point tensors,
    and layers with no edits exceeding ``threshold``.

    Args:
        base_sd: Reference frozen model state dict.
        edited_sd: Edited model state dict.
        mode: ``"csr"`` drops elements with ``abs(diff) <= threshold``; ``"row"`` retains
            every row with ``row_diff.abs().max() > threshold`` along with its exact row delta.
        threshold: Non-negative magnitude cutoff (strictly greater than ``threshold`` is kept).

    Returns:
        ``ModelPatch`` containing only layers with non-empty edits.
    """
    if mode not in ("csr", "row"):
        raise ValueError(f"mode must be 'csr' or 'row', got {mode!r}")
    if threshold < 0.0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")

    result = ModelPatch()
    for key, base_tensor in base_sd.items():
        if key not in edited_sd:
            continue
        edited_tensor = edited_sd[key]
        if base_tensor.ndim != 2 or edited_tensor.ndim != 2:
            continue
        if not base_tensor.is_floating_point() or not edited_tensor.is_floating_point():
            continue
        if base_tensor.shape != edited_tensor.shape:
            raise ValueError(
                f"Shape mismatch for weight {key!r}: base {tuple(base_tensor.shape)} vs "
                f"edited {tuple(edited_tensor.shape)}"
            )
        _validate_payload_dtype(base_tensor.dtype, f"base_sd[{key!r}]")
        target_dtype = base_tensor.dtype
        out_features, in_features = int(base_tensor.shape[0]), int(base_tensor.shape[1])

        base_d = base_tensor.detach()
        edited_d = edited_tensor.detach().to(device=base_d.device, dtype=target_dtype)
        diff = edited_d - base_d

        if mode == "csr":
            mask = diff.abs() > threshold
            if not bool(mask.any().item()):
                continue
            nz = mask.nonzero(as_tuple=False)
            rows_i64 = nz[:, 0]
            cols_i32 = nz[:, 1].to(torch.int32).contiguous()
            vals = diff[mask].contiguous()
            row_counts = torch.bincount(rows_i64, minlength=out_features).to(torch.int32)
            row_ptr = torch.zeros((out_features + 1,), dtype=torch.int32, device=base_d.device)
            row_ptr[1:] = torch.cumsum(row_counts, dim=0, dtype=torch.int32)
            result[key] = CSRPatch(
                out_features=out_features,
                in_features=in_features,
                row_ptr=row_ptr,
                col_indices=cols_i32,
                values=vals,
            )
        else:
            row_max = diff.abs().amax(dim=1)
            row_mask = row_max > threshold
            if not bool(row_mask.any().item()):
                continue
            row_indices = row_mask.nonzero(as_tuple=False).squeeze(1).to(torch.int32).contiguous()
            values = diff[row_mask].contiguous()
            result[key] = RowPatch(
                out_features=out_features,
                in_features=in_features,
                row_indices=row_indices,
                values=values,
            )

    return result


def save_spatch(model_patch: Mapping[str, Patch], path: str | os.PathLike[str]) -> None:
    """Serialize a ``ModelPatch`` (or ``Mapping[str, Patch]``) to a ``.spatch`` binary file."""
    body_parts: list[bytes] = []
    for name, patch in model_patch.items():
        if not isinstance(name, str):
            raise TypeError(f"Layer names must be str, got {type(name)}")
        name_bytes = name.encode("utf-8")
        dtype_tag = _DTYPE_TO_TAG.get(patch.dtype)
        if dtype_tag is None:
            raise ValueError(f"Unsupported patch dtype {patch.dtype} for layer {name!r}")

        body_parts.append(struct.pack(_UINT32_FMT, len(name_bytes)))
        body_parts.append(name_bytes)

        if isinstance(patch, RowPatch):
            body_parts.append(
                struct.pack(
                    _LAYER_META_FMT,
                    _PATCH_KIND_ROW,
                    dtype_tag,
                    0,
                    patch.out_features,
                    patch.in_features,
                )
            )
            body_parts.append(struct.pack(_UINT32_FMT, patch.num_rows))
            body_parts.append(_serialize_tensor(patch.row_indices))
            body_parts.append(_serialize_tensor(patch.values))
        elif isinstance(patch, CSRPatch):
            body_parts.append(
                struct.pack(
                    _LAYER_META_FMT,
                    _PATCH_KIND_CSR,
                    dtype_tag,
                    0,
                    patch.out_features,
                    patch.in_features,
                )
            )
            body_parts.append(struct.pack(_UINT32_FMT, patch.nnz))
            body_parts.append(_serialize_tensor(patch.row_ptr))
            body_parts.append(_serialize_tensor(patch.col_indices))
            body_parts.append(_serialize_tensor(patch.values))
        elif isinstance(patch, LowRankPatch):
            body_parts.append(
                struct.pack(
                    _LAYER_META_FMT,
                    _PATCH_KIND_LOW_RANK,
                    dtype_tag,
                    0,
                    patch.out_features,
                    patch.in_features,
                )
            )
            body_parts.append(struct.pack(_UINT32_FMT, patch.rank))
            body_parts.append(_serialize_tensor(patch.u))
            body_parts.append(_serialize_tensor(patch.v))
        else:
            raise TypeError(f"Unsupported patch type {type(patch)} for layer {name!r}")

    header_prefix = struct.pack(_HEADER_PREFIX_FMT, SPATCH_MAGIC, SPATCH_VERSION, len(model_patch))
    body = b"".join(body_parts)
    checksum = zlib.crc32(body, zlib.crc32(header_prefix)) & 0xFFFFFFFF

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as f:
        f.write(header_prefix)
        f.write(struct.pack(_CHECKSUM_FMT, checksum))
        f.write(body)


def _read_slice(data: bytes, offset: int, size: int) -> tuple[bytes, int]:
    end = offset + size
    if end > len(data):
        raise ValueError(
            f"Unexpected end of .spatch file at offset {offset} (needed {size} bytes, "
            f"total {len(data)})"
        )
    return data[offset:end], end


def load_spatch(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str | None = None,
) -> ModelPatch:
    """Deserialize and validate a ``.spatch`` binary file into a ``ModelPatch``."""
    raw_file = Path(path).read_bytes()
    if len(raw_file) < _HEADER_TOTAL_SIZE:
        raise ValueError(
            f"File is too short to be a valid .spatch archive ({len(raw_file)} bytes)"
        )

    header_prefix = raw_file[:_HEADER_PREFIX_SIZE]
    magic, version, num_layers = struct.unpack(_HEADER_PREFIX_FMT, header_prefix)
    if magic != SPATCH_MAGIC:
        raise ValueError(f"Invalid .spatch magic header: expected {SPATCH_MAGIC!r}, got {magic!r}")
    if version != SPATCH_VERSION:
        raise ValueError(f"Unsupported .spatch version: expected {SPATCH_VERSION}, got {version}")

    (stored_crc,) = struct.unpack(
        _CHECKSUM_FMT, raw_file[_HEADER_PREFIX_SIZE:_HEADER_TOTAL_SIZE]
    )
    body = raw_file[_HEADER_TOTAL_SIZE:]
    computed_crc = zlib.crc32(body, zlib.crc32(header_prefix)) & 0xFFFFFFFF
    if stored_crc != computed_crc:
        raise ValueError(
            f"CRC32 checksum mismatch in .spatch file: "
            f"expected 0x{stored_crc:08x}, computed 0x{computed_crc:08x}"
        )

    result = ModelPatch()
    offset = 0
    for _ in range(num_layers):
        name_len_bytes, offset = _read_slice(body, offset, _UINT32_SIZE)
        (name_len,) = struct.unpack(_UINT32_FMT, name_len_bytes)
        name_bytes, offset = _read_slice(body, offset, name_len)
        name = name_bytes.decode("utf-8")
        if name in result:
            raise ValueError(f"Duplicate layer entry {name!r} in .spatch archive")

        meta_bytes, offset = _read_slice(body, offset, _LAYER_META_SIZE)
        patch_kind, dtype_tag, reserved, out_features, in_features = struct.unpack(
            _LAYER_META_FMT, meta_bytes
        )
        if reserved != 0:
            raise ValueError(f"Non-zero reserved header field ({reserved}) for layer {name!r}")
        dtype = _TAG_TO_DTYPE.get(dtype_tag)
        if dtype is None:
            raise ValueError(f"Unknown dtype tag {dtype_tag} for layer {name!r}")
        elem_size = _dtype_nbytes(dtype)

        patch: Patch
        if patch_kind == _PATCH_KIND_ROW:
            count_bytes, offset = _read_slice(body, offset, _UINT32_SIZE)
            (num_rows,) = struct.unpack(_UINT32_FMT, count_bytes)
            idx_raw, offset = _read_slice(body, offset, num_rows * 4)
            val_raw, offset = _read_slice(body, offset, num_rows * in_features * elem_size)
            row_indices = _deserialize_tensor(idx_raw, (num_rows,), torch.int32)
            values = _deserialize_tensor(val_raw, (num_rows, in_features), dtype)
            if device is not None:
                row_indices = row_indices.to(device)
                values = values.to(device)
            patch = RowPatch(
                out_features=out_features,
                in_features=in_features,
                row_indices=row_indices,
                values=values,
            )
        elif patch_kind == _PATCH_KIND_CSR:
            count_bytes, offset = _read_slice(body, offset, _UINT32_SIZE)
            (nnz,) = struct.unpack(_UINT32_FMT, count_bytes)
            rp_raw, offset = _read_slice(body, offset, (out_features + 1) * 4)
            col_raw, offset = _read_slice(body, offset, nnz * 4)
            val_raw, offset = _read_slice(body, offset, nnz * elem_size)
            row_ptr = _deserialize_tensor(rp_raw, (out_features + 1,), torch.int32)
            col_indices = _deserialize_tensor(col_raw, (nnz,), torch.int32)
            values = _deserialize_tensor(val_raw, (nnz,), dtype)
            if device is not None:
                row_ptr = row_ptr.to(device)
                col_indices = col_indices.to(device)
                values = values.to(device)
            patch = CSRPatch(
                out_features=out_features,
                in_features=in_features,
                row_ptr=row_ptr,
                col_indices=col_indices,
                values=values,
            )
        elif patch_kind == _PATCH_KIND_LOW_RANK:
            count_bytes, offset = _read_slice(body, offset, _UINT32_SIZE)
            (rank,) = struct.unpack(_UINT32_FMT, count_bytes)
            u_raw, offset = _read_slice(body, offset, rank * out_features * elem_size)
            v_raw, offset = _read_slice(body, offset, rank * in_features * elem_size)
            u = _deserialize_tensor(u_raw, (rank, out_features), dtype)
            v = _deserialize_tensor(v_raw, (rank, in_features), dtype)
            if device is not None:
                u = u.to(device)
                v = v.to(device)
            patch = LowRankPatch(
                out_features=out_features,
                in_features=in_features,
                u=u,
                v=v,
            )
        else:
            raise ValueError(f"Unknown patch kind {patch_kind} for layer {name!r}")

        result[name] = patch

    if offset != len(body):
        raise ValueError(
            f"Trailing unexpected bytes in .spatch archive: consumed {offset} of {len(body)}"
        )

    return result
