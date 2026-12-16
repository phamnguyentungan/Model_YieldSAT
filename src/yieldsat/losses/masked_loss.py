"""Masked spatial regression losses and Domain Adaptation alignment losses."""

import torch
import torch.nn as nn


class MaskedMSELoss(nn.Module):
    """Mean Squared Error computed strictly over valid, finite ground-truth pixels."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = mask.bool() & torch.isfinite(target) & torch.isfinite(pred)
        if not valid_mask.any():
            return pred.sum() * 0.0

        diff = pred[valid_mask] - target[valid_mask]
        return torch.mean(diff * diff)


class DeepCORALLoss(nn.Module):
    """
    Deep CORAL loss (Sun & Saenko, ECCV 2016) for Unsupervised Domain Adaptation.
    Aligns second-order feature statistics (covariance + mean) between source and target batches.
    """

    def __init__(self, mean_weight: float = 1.0):
        super().__init__()
        self.mean_weight = mean_weight

    @staticmethod
    def _covariance(x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        if n <= 1:
            return torch.zeros((x.shape[1], x.shape[1]), device=x.device, dtype=x.dtype)
        xc = x - x.mean(dim=0, keepdim=True)
        return (xc.t() @ xc) / float(n - 1)

    def forward(self, source_feat: torch.Tensor, target_feat: torch.Tensor) -> torch.Tensor:
        if source_feat.shape[0] < 2 or target_feat.shape[0] < 2:
            return source_feat.sum() * 0.0

        d = float(source_feat.shape[1])
        cov_s = self._covariance(source_feat)
        cov_t = self._covariance(target_feat)
        cov_loss = torch.sum((cov_s - cov_t) ** 2) / (4.0 * d * d)

        mean_loss = torch.mean((source_feat.mean(dim=0) - target_feat.mean(dim=0)) ** 2)
        return cov_loss + self.mean_weight * mean_loss
