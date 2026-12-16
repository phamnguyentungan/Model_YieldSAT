"""Loss functions for YieldSAT regression and Domain Adaptation."""

from .masked_loss import DeepCORALLoss, MaskedMSELoss

__all__ = ["DeepCORALLoss", "MaskedMSELoss"]
