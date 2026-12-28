"""Heteroscedastic Uncertainty-Aware Grasp Loss Function.

Combines:
1. Grasp Quality Loss: Smooth L1 + Focal-weighted BCE on Q map.
2. Positive-Region Double-Angle Orientation Loss: Smooth L1 on (cos 2theta, sin 2theta)
   weighted by ground-truth graspability mask (so background orientation noise never
   corrupts foreground gradients).
3. Positive-Region Gripper Width Loss: Smooth L1 on normalized width W.
4. Heteroscedastic Aleatoric Uncertainty Loss (Kendall & Gal, NeurIPS 2017):
   L_uq = 0.5 * exp(-log_var) * e_total + 0.5 * log_var
   where e_total is the per-pixel prediction error on (Q, cos, sin, W).
   This naturally teaches the network to predict high uncertainty sigma(x, y) on
   ambiguous, cluttered, noisy, or occluded grasp regions!
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyGraspLoss(nn.Module):
    def __init__(
        self,
        q_weight: float = 2.0,
        angle_weight: float = 2.5,
        width_weight: float = 1.5,
        uq_weight: float = 0.25,
    ):
        super().__init__()
        self.q_weight = q_weight
        self.angle_weight = angle_weight
        self.width_weight = width_weight
        self.uq_weight = uq_weight

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        q_gt = target["q"]
        cos_gt = target["cos"]
        sin_gt = target["sin"]
        w_gt = target["width"]

        # Positive grasp mask (emphasize valid grasp regions for angle & width)
        pos_mask = (q_gt > 0.15).float()
        pos_denom = pos_mask.sum().clamp(min=1.0)

        # 1. Quality loss (combined SmoothL1 + BCE for sharp peaks)
        loss_q_l1 = F.smooth_l1_loss(pred["q"], q_gt, beta=0.1)
        loss_q_bce = F.binary_cross_entropy_with_logits(pred["q_logit"], q_gt)
        loss_q = loss_q_l1 + 0.35 * loss_q_bce

        # 2. Angle loss (focused on graspable regions + light global regularization)
        err_cos = F.smooth_l1_loss(pred["cos"], cos_gt, reduction="none", beta=0.1)
        err_sin = F.smooth_l1_loss(pred["sin"], sin_gt, reduction="none", beta=0.1)
        loss_ang_pos = ((err_cos + err_sin) * pos_mask).sum() / pos_denom
        loss_ang_bg = ((err_cos + err_sin) * (1.0 - pos_mask)).mean()
        loss_ang = loss_ang_pos + 0.1 * loss_ang_bg

        # 3. Width loss
        err_w = F.smooth_l1_loss(pred["width"], w_gt, reduction="none", beta=0.1)
        loss_w = (err_w * pos_mask).sum() / pos_denom + 0.1 * (err_w * (1.0 - pos_mask)).mean()

        # 4. Heteroscedastic uncertainty calibration loss (detached residual prevents collapse)
        with torch.no_grad():
            pixel_err = (
                (pred["q"] - q_gt).pow(2)
                + pos_mask * ((pred["cos"] - cos_gt).pow(2) + (pred["sin"] - sin_gt).pow(2) + (pred["width"] - w_gt).pow(2))
            )
        log_var = pred["log_var"]
        loss_uq = (0.5 * torch.exp(-log_var) * pixel_err + 0.5 * log_var).mean()

        total = (
            self.q_weight * loss_q
            + self.angle_weight * loss_ang
            + self.width_weight * loss_w
            + self.uq_weight * loss_uq
        )
        return {
            "loss": total,
            "loss_q": loss_q.detach(),
            "loss_ang": loss_ang.detach(),
            "loss_w": loss_w.detach(),
            "loss_uq": loss_uq.detach(),
        }
