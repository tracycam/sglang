# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fused Triton kernel: reconstruct NGRAM verify metadata from a tree mask.

Device-native fallback used where the compiled
``sgl_kernel.speculative.reconstruct_indices_from_tree_mask`` op is unavailable,
e.g. Intel XPU. It reproduces that op's contract exactly, mutating
``positions`` / ``retrieve_*`` in place.

Semantics (per batch ``b``, per node ``tid``; ``n = draft_token_num``):
  ``tree_mask[b, i, j]`` (row-major, flat) marks node ``j`` an ancestor of ``i``.
  ``ancestors[i, j]      = tree_mask[b, i, j] & (j < i)``          (strict ancestors)
  ``positions[b,tid] = (#ancestors of tid) + verified_seq_len[b]``
  ``retrieve_index[b,tid]        = b * n + tid``
  ``parent[tid]                  = max{ j<tid : ancestors[tid, j] } else -1``
  ``retrieve_next_token[b,tid]   = min{ k>tid : ancestors[k, tid] } else -1``  (first child)
  ``retrieve_next_sibling[b,tid] = min{ k>tid : parent[k]==parent[tid] }``
                                   else -1, and -1 when parent[tid] < 0.

The whole reduction is over one ``n x n`` bool matrix, so a single program per
batch loads it once into registers and emits all four outputs -- collapsing the
~15-launch, multi-``[bs,n,n]``-HBM-roundtrip torch fallback into one kernel with
zero materialized intermediates.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_cuda, is_hip, is_xpu, next_power_of_2

_is_xpu = is_xpu()

# Sentinel for "no ancestor / not-yet-found child": any value >= n. Reductions use
# n for min-searches (first child/sibling) and -1 for max-searches (parent).


@triton.jit
def _reconstruct_tree_mask_kernel(
    tree_mask_ptr,  # bool [bs * n * n], row-major (b, i, j)
    verified_seq_len_ptr,  # int [bs]
    positions_ptr,  # int64 [bs * n]      (out)
    retrieve_index_ptr,  # int64 [bs * n]      (out)
    retrieve_next_token_ptr,  # int64 [bs * n]      (out)
    retrieve_next_sibling_ptr,  # int64 [bs * n]      (out)
    n: tl.constexpr,  # draft_token_num
    BLOCK_N: tl.constexpr,  # next_power_of_2(n)
):
    b = tl.program_id(axis=0)

    idx = tl.arange(0, BLOCK_N)
    row = idx[:, None]  # i  -> the node being described
    col = idx[None, :]  # j  -> ancestor candidate
    valid = (row < n) & (col < n)

    # Load this batch's n x n ancestor mask exactly once.
    m = tl.load(tree_mask_ptr + b * (n * n) + row * n + col, mask=valid, other=0).to(
        tl.int1
    )

    # ancestors[i, j] = mask[i, j] & (j < i): strict lower-triangular ancestors.
    ancestors = m & (col < row)
    ancestors_i = ancestors.to(tl.int32)

    # depth[i] = #ancestors (reduce columns); positions = depth + verified_seq_len.
    depth = tl.sum(ancestors_i, axis=1)
    seq_len = tl.load(verified_seq_len_ptr + b).to(tl.int64)
    positions = depth.to(tl.int64) + seq_len

    # parent[i] = largest j<i with ancestors[i, j], else -1 (reduce columns).
    parent = tl.max(tl.where(ancestors, col, -1), axis=1)  # [BLOCK_N], indexed by i

    # first child of tid = smallest k>tid with ancestors[k, tid] (reduce rows over the
    # tid-th column). ancestors already encodes k>tid via (col < row).
    has_child = tl.max(ancestors_i, axis=0) > 0
    first_child = tl.min(tl.where(ancestors, row, n), axis=0)  # indexed by column tid
    next_token = tl.where(has_child, first_child, -1)

    # next sibling of tid = smallest k>tid sharing tid's parent; -1 if tid is a
    # root (parent < 0). parent[k] over rows vs parent[tid] over columns.
    parent_k = parent[:, None]
    parent_tid = parent[None, :]
    same_parent = (parent_k == parent_tid) & (row > col) & (row < n)
    first_sibling = tl.min(tl.where(same_parent, row, n), axis=0)  # indexed by tid
    has_parent = parent >= 0
    next_sibling = tl.where(has_parent & (first_sibling < n), first_sibling, -1)

    # Store the n valid entries of row b.
    out = b * n + idx
    store_mask = idx < n
    tl.store(positions_ptr + out, positions, mask=store_mask)
    tl.store(retrieve_index_ptr + out, (b * n + idx).to(tl.int64), mask=store_mask)
    tl.store(retrieve_next_token_ptr + out, next_token.to(tl.int64), mask=store_mask)
    tl.store(
        retrieve_next_sibling_ptr + out, next_sibling.to(tl.int64), mask=store_mask
    )


def _num_warps_for(block_n: int) -> int:
    # One program owns an n x n tile. Small trees (the common decode case) waste
    # EUs with wide warp groups; scale warps with the tile so each subgroup keeps
    # useful lanes. Tuned for Xe2 SIMD16 subgroups.
    if block_n <= 16:
        return 1
    if block_n <= 32:
        return 2
    return 4


def reconstruct_indices_from_tree_mask_triton(
    tree_mask: torch.Tensor,
    verified_seq_len: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
) -> None:
    """Fused device kernel for NGRAM verify-metadata reconstruction.

    Drop-in for ``reconstruct_indices_from_tree_mask`` on GPU-like devices
    (XPU/CUDA/HIP). Mutates ``positions`` / ``retrieve_*`` in place; identical
    numerical contract to the compiled op and the torch fallback.
    """
    if batch_size == 0:
        return

    n = draft_token_num
    block_n = next_power_of_2(n)

    _reconstruct_tree_mask_kernel[(batch_size,)](
        tree_mask,
        verified_seq_len,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        n,
        block_n,
        num_warps=_num_warps_for(block_n),
    )


def reconstruct_indices_from_tree_mask_native(
    tree_mask: torch.Tensor,
    verified_seq_len: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
) -> None:
    """Pure-PyTorch zero-sync reference matching ``_reconstruct_tree_mask_kernel``."""
    bs = int(batch_size)
    k = int(draft_token_num)
    if bs <= 0 or k <= 0:
        return
    dev = positions.device
    mask_3d = tree_mask.view(bs, k, k).bool()
    node = torch.arange(k, device=dev, dtype=torch.int32)
    earlier = node[:, None] > node[None, :]  # [k, k]: entry [i, j] is (j < i)
    ancestors = mask_3d & earlier.unsqueeze(0)  # [bs, k, k]
    ancestors_i = ancestors.to(torch.int32)

    depths = ancestors_i.sum(dim=-1).to(torch.int64)
    pos_2d = verified_seq_len[:bs].to(torch.int64).unsqueeze(1) + depths
    positions[: bs * k].copy_(pos_2d.reshape(-1).to(positions.dtype))

    idx_2d = torch.arange(bs * k, dtype=retrieve_index.dtype, device=dev).view(bs, k)
    has_anc = ancestors.any(dim=-1)
    parent = torch.where(
        has_anc,
        (ancestors_i * node).float().argmax(dim=-1).to(torch.int32),
        torch.tensor(-1, dtype=torch.int32, device=dev),
    )

    anc_t = ancestors.transpose(1, 2)  # [bs, k, k]: [b, tid, r]
    has_child = anc_t.any(dim=-1)
    first_child = anc_t.float().argmax(dim=-1)
    next_token = torch.where(has_child, first_child, -1)

    same_parent = (
        (parent[:, :, None] == parent[:, None, :])
        & earlier.T.unsqueeze(0)
        & (parent[:, :, None] >= 0)
    )
    has_sibling = same_parent.any(dim=-1)
    first_sibling = same_parent.float().argmax(dim=-1)
    next_sibling = torch.where(has_sibling, first_sibling, -1)

    if retrieve_index.ndim == 1:
        retrieve_index[: bs * k].copy_(idx_2d.reshape(-1))
        retrieve_next_token[: bs * k].copy_(
            next_token.reshape(-1).to(retrieve_next_token.dtype)
        )
        retrieve_next_sibling[: bs * k].copy_(
            next_sibling.reshape(-1).to(retrieve_next_sibling.dtype)
        )
    else:
        retrieve_index[:bs, :k].copy_(idx_2d)
        retrieve_next_token[:bs, :k].copy_(next_token.to(retrieve_next_token.dtype))
        retrieve_next_sibling[:bs, :k].copy_(
            next_sibling.to(retrieve_next_sibling.dtype)
        )


from sglang.kernels.fused_op import BaseFusedOp


class ReconstructTreeFromMask(BaseFusedOp):
    """Multi-platform tree-mask metadata reconstruction operator."""

    def forward_native(
        self,
        tree_mask: torch.Tensor,
        verified_seq_len: torch.Tensor,
        positions: torch.Tensor,
        retrieve_index: torch.Tensor,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        batch_size: int,
        draft_token_num: int,
    ) -> None:
        reconstruct_indices_from_tree_mask_native(
            tree_mask,
            verified_seq_len,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            batch_size,
            draft_token_num,
        )

    def forward_xpu(
        self,
        tree_mask: torch.Tensor,
        verified_seq_len: torch.Tensor,
        positions: torch.Tensor,
        retrieve_index: torch.Tensor,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        batch_size: int,
        draft_token_num: int,
    ) -> None:
        reconstruct_indices_from_tree_mask_triton(
            tree_mask,
            verified_seq_len,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            batch_size,
            draft_token_num,
        )

    def forward_cuda(
        self,
        tree_mask: torch.Tensor,
        verified_seq_len: torch.Tensor,
        positions: torch.Tensor,
        retrieve_index: torch.Tensor,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        batch_size: int,
        draft_token_num: int,
    ) -> None:
        from sglang.kernels.ops.speculative.tree import (
            reconstruct_indices_from_tree_mask,
        )

        reconstruct_indices_from_tree_mask(
            tree_mask,
            verified_seq_len,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            batch_size,
            draft_token_num,
        )


_RECONSTRUCT_TREE_OP = ReconstructTreeFromMask()


def reconstruct_indices_from_tree_mask_func(
    tree_mask: torch.Tensor,
    verified_seq_len: torch.Tensor,
    positions: torch.Tensor,  # mutable
    retrieve_index: torch.Tensor,  # mutable
    retrieve_next_token: torch.Tensor,  # mutable
    retrieve_next_sibling: torch.Tensor,  # mutable
    batch_size: int,
    draft_token_num: int,
) -> None:
    _RECONSTRUCT_TREE_OP(
        tree_mask,
        verified_seq_len,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        batch_size,
        draft_token_num,
    )
