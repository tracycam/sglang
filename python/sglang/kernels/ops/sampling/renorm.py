"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

import torch

from sglang._lazy_import import LazyImport
from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu, is_xpu


class TopKRenormProb(BaseFusedOp):
    """Multi-platform top-k probability renormalization operator."""

    def forward_native(self, probs: torch.Tensor, top_k) -> torch.Tensor:
        orig_dtype = probs.dtype
        p = probs.float()
        if not isinstance(top_k, torch.Tensor):
            top_k_t = torch.tensor(int(top_k), device=p.device)
        else:
            top_k_t = top_k
        if top_k_t.ndim == 0:
            k_val = int(top_k_t.item())
            if k_val <= 0 or k_val >= p.shape[-1]:
                return probs
            vals, idx = torch.topk(p, k_val, dim=-1)
            out = torch.zeros_like(p)
            out.scatter_(-1, idx, vals)
            return (out / out.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(orig_dtype)
        k_cpu = top_k_t.to("cpu").tolist()
        vocab = int(p.shape[-1])
        out = p.clone()
        for i, kv in enumerate(k_cpu):
            ki = int(kv)
            if 0 < ki < vocab:
                vals, idx = torch.topk(p[i], ki, dim=-1)
                row = torch.zeros_like(p[i])
                row.scatter_(0, idx, vals)
                out[i] = row / row.sum().clamp(min=1e-12)
        return out.to(orig_dtype)


class TopPRenormProb(BaseFusedOp):
    """Multi-platform nucleus (top-p) probability renormalization operator."""

    def forward_native(self, probs: torch.Tensor, top_p) -> torch.Tensor:
        orig_dtype = probs.dtype
        p = probs.float()
        sorted_p, sorted_idx = torch.sort(p, dim=-1, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        tp = (
            top_p.to(p.device, dtype=torch.float32)
            if isinstance(top_p, torch.Tensor)
            else torch.tensor(float(top_p), device=p.device, dtype=torch.float32)
        )
        if tp.ndim == 1:
            tp = tp.unsqueeze(-1)
        keep = (cum - sorted_p) < tp
        keep[..., 0] = True
        filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
        renorm_sorted = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out = torch.zeros_like(p)
        out.scatter_(-1, sorted_idx, renorm_sorted)
        return out.to(orig_dtype)


_TOP_K_RENORM_PROB = TopKRenormProb()
_TOP_P_RENORM_PROB = TopPRenormProb()


def _top_k_renorm_prob_oot(probs: torch.Tensor, top_k) -> torch.Tensor:
    if probs.device.type == "cpu":
        return _TOP_K_RENORM_PROB.forward_native(probs, top_k)
    return _TOP_K_RENORM_PROB(probs, top_k)


def _top_p_renorm_prob_oot(probs: torch.Tensor, top_p) -> torch.Tensor:
    if probs.device.type == "cpu":
        return _TOP_P_RENORM_PROB.forward_native(probs, top_p)
    return _TOP_P_RENORM_PROB(probs, top_p)


if is_cuda():
    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
    top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
elif is_hip():
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
elif is_npu():
    try:
        from sgl_kernel_npu.sample import top_k_renorm_prob, top_p_renorm_prob
    except ImportError:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif is_musa() or is_xpu():
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif current_platform.is_out_of_tree():
    top_k_renorm_prob = _top_k_renorm_prob_oot
    top_p_renorm_prob = _top_p_renorm_prob_oot
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None

__all__ = [
    "TopKRenormProb",
    "TopPRenormProb",
    "top_k_renorm_prob",
    "top_p_renorm_prob",
]
