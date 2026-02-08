"""
Model factory for initializing OpenFlamingo vision-language models.

Assembles a Flamingo model from a CLIP vision encoder and a HuggingFace
causal language model, adding Perceiver Resampler and gated cross-attention
layers. Returns the model, image processor, and tokenizer ready for inference.
"""

import logging
from typing import Callable, Optional, Tuple

import torch
from open_flamingo import create_model_and_transforms as _of_create_model_and_transforms
from open_flamingo.src.flamingo import Flamingo
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def create_model_and_transforms(
    clip_vision_encoder_path: str,
    clip_vision_encoder_pretrained: str,
    lang_encoder_path: str,
    tokenizer_path: str,
    cross_attn_every_n_layers: int = 1,
    decoder_layers_attr_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[Flamingo, Callable, PreTrainedTokenizer]:
    """
    Initialize an OpenFlamingo model with frozen backbones and trainable
    cross-attention / perceiver parameters.

    This wraps the upstream ``open_flamingo.create_model_and_transforms``
    factory, providing logging and a simplified interface for inference use.

    Args:
        clip_vision_encoder_path: OpenCLIP model name (e.g. ``"ViT-L-14"``).
        clip_vision_encoder_pretrained: Pretrained dataset for the CLIP model
            (e.g. ``"openai"``).
        lang_encoder_path: HuggingFace model path for the causal language model
            (e.g. ``"anas-awadalla/mpt-1b-redpajama-200b"``).
        tokenizer_path: HuggingFace tokenizer path (usually same as
            ``lang_encoder_path``).
        cross_attn_every_n_layers: Frequency of gated cross-attention layers.
            Must match the value used during training.
        decoder_layers_attr_name: Attribute path to the decoder layer list in
            the language model. Auto-detected if ``None``.
        cache_dir: Directory for caching downloaded model weights.

    Returns:
        A tuple of ``(model, image_processor, tokenizer)`` where:
        - ``model`` is a :class:`Flamingo` instance with frozen backbones
        - ``image_processor`` preprocesses PIL images into tensors
        - ``tokenizer`` has ``<image>`` and ``<|endofchunk|>`` special tokens

    Example::

        model, image_processor, tokenizer = create_model_and_transforms(
            clip_vision_encoder_path="ViT-L-14",
            clip_vision_encoder_pretrained="openai",
            lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
            tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
            cross_attn_every_n_layers=1,
        )
    """
    logger.info(
        "Initializing OpenFlamingo model: vision=%s (%s), lang=%s, cross_attn_every=%d",
        clip_vision_encoder_path,
        clip_vision_encoder_pretrained,
        lang_encoder_path,
        cross_attn_every_n_layers,
    )

    kwargs = dict(
        clip_vision_encoder_path=clip_vision_encoder_path,
        clip_vision_encoder_pretrained=clip_vision_encoder_pretrained,
        lang_encoder_path=lang_encoder_path,
        tokenizer_path=tokenizer_path,
        cross_attn_every_n_layers=cross_attn_every_n_layers,
    )
    if decoder_layers_attr_name is not None:
        kwargs["decoder_layers_attr_name"] = decoder_layers_attr_name
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir

    model, image_processor, tokenizer = _of_create_model_and_transforms(**kwargs)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model initialized: %d total parameters, %d trainable parameters",
        total_params,
        trainable_params,
    )

    return model, image_processor, tokenizer
