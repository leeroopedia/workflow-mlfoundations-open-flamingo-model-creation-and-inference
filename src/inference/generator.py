"""
High-level text generation with an OpenFlamingo model.

Wraps the Flamingo model's ``generate()`` method with a convenient
interface that accepts PIL images and text prompts directly.
"""

import logging
from typing import Callable, Dict, List, Optional, Union

import torch
from open_flamingo.src.flamingo import Flamingo
from PIL import Image
from transformers import PreTrainedTokenizer

from ..preprocessing.text import prepare_text_inputs
from ..preprocessing.vision import prepare_vision_inputs

logger = logging.getLogger(__name__)


class FlamingoGenerator:
    """
    End-to-end text generator using an OpenFlamingo model.

    Combines vision preprocessing, text tokenization, and autoregressive
    generation into a single callable interface.

    Args:
        model: An initialized :class:`Flamingo` model with pretrained weights.
        image_processor: Image preprocessing callable from the model factory.
        tokenizer: Tokenizer with ``<image>`` and ``<|endofchunk|>`` tokens.
        device: Device to run inference on (e.g. ``"cuda"`` or ``"cpu"``).
        default_generation_kwargs: Default keyword arguments passed to
            ``Flamingo.generate()``. Can be overridden per call.

    Example::

        generator = FlamingoGenerator(model, image_processor, tokenizer, device="cuda")
        output = generator.generate(
            images=[demo_img, query_img],
            prompt="<image>A cat.<|endofchunk|><image>An image of",
        )
        print(output)
    """

    def __init__(
        self,
        model: Flamingo,
        image_processor: Callable,
        tokenizer: PreTrainedTokenizer,
        device: str = "cpu",
        default_generation_kwargs: Optional[Dict] = None,
    ):
        self.model = model
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.device = device
        self.default_generation_kwargs = default_generation_kwargs or {
            "max_new_tokens": 20,
            "num_beams": 3,
        }

        # Move model to device
        self.model = self.model.to(self.device)
        self.model.eval()
        logger.info("FlamingoGenerator ready on device=%s", self.device)

    def generate(
        self,
        images: Union[List[Image.Image], List[List[Image.Image]]],
        prompt: Union[str, List[str]],
        **generation_kwargs,
    ) -> Union[str, List[str]]:
        """
        Generate text conditioned on images and a text prompt.

        Args:
            images: PIL images for the prompt. A flat list for single-example
                inference, or a list of lists for batched inference. The number
                of images must match the number of ``<image>`` tokens in the
                prompt.
            prompt: Text prompt(s) containing ``<image>`` placeholders.
            **generation_kwargs: Override default generation parameters
                (e.g. ``max_new_tokens``, ``num_beams``, ``temperature``).

        Returns:
            Generated text string(s). Returns a single string if the input
            was a single example, or a list of strings for batched input.
        """
        single_input = isinstance(prompt, str)

        # Merge generation kwargs
        kwargs = {**self.default_generation_kwargs, **generation_kwargs}

        # Prepare inputs
        vision_x = prepare_vision_inputs(
            images=images,
            image_processor=self.image_processor,
            device=self.device,
        )

        text_inputs = prepare_text_inputs(
            texts=prompt,
            tokenizer=self.tokenizer,
            device=self.device,
        )

        logger.info(
            "Generating with vision_x=%s, lang_x=%s, kwargs=%s",
            vision_x.shape,
            text_inputs["input_ids"].shape,
            kwargs,
        )

        # Generate
        with torch.inference_mode():
            output_ids = self.model.generate(
                vision_x=vision_x,
                lang_x=text_inputs["input_ids"],
                attention_mask=text_inputs["attention_mask"],
                **kwargs,
            )

        # Decode: only return newly generated tokens
        input_length = text_inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, input_length:]
        generated_texts = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )

        # Clean up end-of-chunk artifacts
        cleaned = [text.split("<|endofchunk|>")[0].strip() for text in generated_texts]

        if single_input:
            return cleaned[0]
        return cleaned
