"""
OpenFlamingo Model Creation and Inference.

Provides tools for initializing OpenFlamingo vision-language models
and generating text conditioned on interleaved images and text.
"""

from .models.factory import create_model_and_transforms
from .models.loader import load_pretrained_checkpoint
from .preprocessing.vision import prepare_vision_inputs
from .preprocessing.text import prepare_text_inputs
from .inference.generator import FlamingoGenerator

__all__ = [
    "create_model_and_transforms",
    "load_pretrained_checkpoint",
    "prepare_vision_inputs",
    "prepare_text_inputs",
    "FlamingoGenerator",
]
