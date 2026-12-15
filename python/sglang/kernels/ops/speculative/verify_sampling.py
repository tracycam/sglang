"""Speculative verify sampling ops, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.platforms import current_platform
from sglang.srt.platforms.interface import reject_out_of_tree_path
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip, is_musa, is_npu


class TreeSpeculativeSamplingTargetOnly(BaseFusedOp):
    """Multi-platform target-only tree speculative sampling operator."""

    def forward_native(self, *args, **kwargs):
        reject_out_of_tree_path(
            current_platform, subsystem="EAGLE target-only speculative sampling"
        )


_TREE_SPECULATIVE_SAMPLING_TARGET_ONLY = TreeSpeculativeSamplingTargetOnly()


def _tree_speculative_sampling_target_only_oot(*args, **kwargs):
    return _TREE_SPECULATIVE_SAMPLING_TARGET_ONLY(*args, **kwargs)


if is_npu():
    try:
        from sgl_kernel_npu.sample import (
            chain_speculative_sampling_triton,
            tree_speculative_sampling_target_only,
        )
    except ImportError:
        chain_speculative_sampling_triton = None
        tree_speculative_sampling_target_only = None
else:
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )

    if is_cuda():
        from sglang.kernels.ops.speculative.sampling import (
            tree_speculative_sampling_target_only,
        )
    elif is_hip() and is_gfx95_supported():
        # Triton port of the CUDA kernel above, same operands and results.
        from sglang.kernels.ops.speculative.target_only_sampling import (
            tree_speculative_sampling_target_only_triton,
        )

        tree_speculative_sampling_target_only = (
            tree_speculative_sampling_target_only_triton
        )
    elif is_musa():
        try:
            from sgl_kernel import tree_speculative_sampling_target_only
        except Exception:
            tree_speculative_sampling_target_only = None
    elif current_platform.is_out_of_tree():
        tree_speculative_sampling_target_only = (
            _tree_speculative_sampling_target_only_oot
        )
    else:
        tree_speculative_sampling_target_only = None

__all__ = [
    "TreeSpeculativeSamplingTargetOnly",
    "chain_speculative_sampling_triton",
    "tree_speculative_sampling_target_only",
]
