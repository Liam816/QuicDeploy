"""Frozen pure-PyTorch Roll-JEPA inference backend (no torchvision or omegaconf)."""
from .model import CNNBPTTPolicy, build_roll_jepa_model

__all__ = ["CNNBPTTPolicy", "build_roll_jepa_model"]
