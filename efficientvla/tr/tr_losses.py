from __future__ import annotations

import torch


def _safe_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    count = mask.sum()
    if count == 0:
        return torch.zeros(values.shape[-1], device=values.device, dtype=values.dtype)
    masked = values * mask.unsqueeze(-1)
    return masked.sum(dim=(0, 1)) / count


def balancing_loss_vis_txt(
    p_soft: torch.Tensor,
    vision_mask: torch.Tensor,
    text_mask: torch.Tensor,
    q_vis: torch.Tensor,
    q_txt: torch.Tensor,
    beta_vis: float = 1.0,
    beta_txt: float = 1.0,
) -> torch.Tensor:
    if p_soft.dim() != 3:
        raise ValueError("p_soft must be (B, T, K)")
    p_hat_vis = _safe_mean(p_soft, vision_mask)
    p_hat_txt = _safe_mean(p_soft, text_mask)
    eps = torch.tensor(1e-6, device=p_soft.device, dtype=p_soft.dtype)
    p_hat_vis = torch.clamp(p_hat_vis, min=eps)
    p_hat_txt = torch.clamp(p_hat_txt, min=eps)
    q_vis = torch.clamp(q_vis, min=eps)
    q_txt = torch.clamp(q_txt, min=eps)
    loss_vis = torch.sum(p_hat_vis * (torch.log(p_hat_vis) - torch.log(q_vis)))
    loss_txt = torch.sum(p_hat_txt * (torch.log(p_hat_txt) - torch.log(q_txt)))
    return beta_vis * loss_vis + beta_txt * loss_txt


def cost_loss(p_soft: torch.Tensor, cost_k: torch.Tensor) -> torch.Tensor:
    if p_soft.dim() != 3:
        raise ValueError("p_soft must be (B, T, K)")
    expected = (p_soft * cost_k.view(1, 1, -1)).sum(dim=-1)
    return expected.mean()


def z_loss(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 3:
        raise ValueError("logits must be (B, T, K)")
    z = torch.logsumexp(logits, dim=-1)
    return (z ** 2).mean()
