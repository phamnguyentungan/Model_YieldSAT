"""Masked spatial regression losses (Dual Pixel + Field-Mean) and DA alignment losses."""

import torch
import torch.nn as nn


class MaskedMSELoss(nn.Module):
    """
    Dual Pixel + Field-Mean Masked MSE Loss:
        L = Pixel_MSE + field_loss_weight * Field_Mean_MSE

    - Computes pixel MSE strictly over valid, finite ground-truth pixels.
    - Adds an equal-weight-per-field mean MSE term so large fields do not drown out
      small fields, directly optimizing both Subfield (Pixel) R2 and Field-Level R2.
    """

    def __init__(self, field_loss_weight: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.field_loss_weight = float(field_loss_weight)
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
        pixel_mse = torch.mean(diff * diff)

        if self.field_loss_weight <= 0.0:
            return pixel_mse

        valid_f = valid_mask.to(pred.dtype)
        pix_counts = valid_f.sum(dim=(1, 2, 3))
        has_pix = pix_counts > 0.5
        if not has_pix.any():
            return pixel_mse

        zero = torch.zeros_like(pred)
        safe_pred = torch.where(valid_mask, pred, zero)
        safe_target = torch.where(valid_mask, target, zero)

        pred_means = safe_pred.sum(dim=(1, 2, 3))[has_pix] / pix_counts[has_pix]
        target_means = safe_target.sum(dim=(1, 2, 3))[has_pix] / pix_counts[has_pix]
        field_mse = torch.mean((pred_means - target_means) ** 2)

        return pixel_mse + self.field_loss_weight * field_mse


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
