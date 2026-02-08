"""
Pretrained checkpoint loading for OpenFlamingo models.

Downloads checkpoints from HuggingFace Hub and loads them into the model.
Only the trainable parameters (Perceiver Resampler, gated cross-attention
layers, and optionally embeddings) are expected in the checkpoint.
"""

import logging
from typing import Optional

import torch
from huggingface_hub import hf_hub_download
from open_flamingo.src.flamingo import Flamingo

logger = logging.getLogger(__name__)


def load_pretrained_checkpoint(
    model: Flamingo,
    repo_id: str,
    filename: str,
    device: str = "cpu",
    cache_dir: Optional[str] = None,
) -> Flamingo:
    """
    Download a pretrained OpenFlamingo checkpoint from HuggingFace Hub and
    load its weights into the model.

    The checkpoint contains only the trainable parameters (Perceiver Resampler
    and gated cross-attention layers), so loading uses ``strict=False`` to
    allow the frozen backbone weights to be skipped.

    Args:
        model: A :class:`Flamingo` model instance from
            :func:`create_model_and_transforms`.
        repo_id: HuggingFace Hub repository ID
            (e.g. ``"openflamingo/OpenFlamingo-3B-vitl-mpt1b"``).
        filename: Checkpoint filename within the repository
            (e.g. ``"checkpoint.pt"``).
        device: Device to map the checkpoint weights to when loading
            (e.g. ``"cpu"``, ``"cuda"``).
        cache_dir: Local directory to cache the downloaded checkpoint.

    Returns:
        The model with pretrained weights loaded.

    Example::

        model = load_pretrained_checkpoint(
            model,
            repo_id="openflamingo/OpenFlamingo-3B-vitl-mpt1b",
            filename="checkpoint.pt",
        )
    """
    logger.info(
        "Downloading checkpoint from HuggingFace Hub: %s/%s", repo_id, filename
    )
    checkpoint_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        cache_dir=cache_dir,
    )
    logger.info("Checkpoint downloaded to: %s", checkpoint_path)

    logger.info("Loading checkpoint weights (strict=False) on device=%s", device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        logger.debug("Missing keys (expected for frozen backbone): %d keys", len(missing))
    if unexpected:
        logger.warning("Unexpected keys in checkpoint: %s", unexpected)

    logger.info("Pretrained weights loaded successfully")
    return model
