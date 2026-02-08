"""
Visual input preprocessing for OpenFlamingo inference.

Processes raw PIL images through the CLIP image processor and reshapes
them into the 6D tensor format expected by the Flamingo model:
``(batch_size, num_media, num_frames, channels, height, width)``.
"""

import logging
from typing import Callable, List, Union

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def prepare_vision_inputs(
    images: Union[List[Image.Image], List[List[Image.Image]]],
    image_processor: Callable,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Preprocess images into a batched tensor for the Flamingo model.

    Each image is processed independently through the CLIP image processor,
    then stacked into the required 6D shape
    ``(batch_size, num_media, 1, channels, height, width)``.

    For **single-example** usage, pass a list of PIL images (one per media
    token in the prompt). For **batched** usage, pass a list of lists where
    each inner list contains the images for one example.

    Args:
        images: Either a flat list of PIL images (single example) or a list
            of lists (batched). Each inner list corresponds to one example
            and contains the images that appear in its prompt.
        image_processor: The image preprocessing callable returned by
            :func:`~src.models.factory.create_model_and_transforms`.
        device: Target device for the output tensor.

    Returns:
        A tensor of shape ``(B, T_img, 1, C, H, W)`` where ``B`` is the
        batch size, ``T_img`` is the number of images per example, and
        ``F=1`` (single-frame).

    Example::

        from PIL import Image

        demo_image = Image.open("demo.jpg")
        query_image = Image.open("query.jpg")

        vision_x = prepare_vision_inputs(
            images=[demo_image, query_image],
            image_processor=image_processor,
            device="cuda",
        )
        # vision_x.shape == (1, 2, 1, 3, 224, 224)
    """
    # Normalize input: ensure we have a list of lists
    if not images:
        raise ValueError("At least one image is required")

    if isinstance(images[0], Image.Image):
        # Single example: wrap in a batch
        batched_images = [images]
    else:
        batched_images = images

    batch_size = len(batched_images)
    num_media = len(batched_images[0])

    for i, example_images in enumerate(batched_images):
        if len(example_images) != num_media:
            raise ValueError(
                f"All examples must have the same number of images. "
                f"Example 0 has {num_media}, but example {i} has {len(example_images)}."
            )

    logger.info(
        "Preparing vision inputs: batch_size=%d, num_media=%d", batch_size, num_media
    )

    # Process each image through the CLIP image processor
    processed = []
    for example_images in batched_images:
        example_tensors = []
        for img in example_images:
            tensor = image_processor(img).unsqueeze(0)  # (1, C, H, W)
            example_tensors.append(tensor)
        # Stack along the media dimension: (T_img, C, H, W)
        example_stack = torch.cat(example_tensors, dim=0)
        processed.append(example_stack)

    # Stack into batch: (B, T_img, C, H, W)
    vision_x = torch.stack(processed, dim=0)

    # Add frame dimension (F=1): (B, T_img, 1, C, H, W)
    vision_x = vision_x.unsqueeze(2)

    logger.debug("Vision input tensor shape: %s", vision_x.shape)
    return vision_x.to(device)
