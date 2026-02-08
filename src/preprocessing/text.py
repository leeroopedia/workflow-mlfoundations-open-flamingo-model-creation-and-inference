"""
Text input preprocessing for OpenFlamingo inference.

Constructs tokenized text prompts with special ``<image>`` and
``<|endofchunk|>`` tokens for vision-language generation.
"""

import logging
from typing import Dict, List, Union

import torch
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def prepare_text_inputs(
    texts: Union[str, List[str]],
    tokenizer: PreTrainedTokenizer,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """
    Tokenize text prompts for the Flamingo model.

    Text should contain ``<image>`` tokens marking where each image appears
    in the sequence, and ``<|endofchunk|>`` tokens marking the end of each
    image-text segment.

    The tokenizer's ``padding_side`` is set to ``"left"`` for generation
    compatibility.

    Args:
        texts: A single text string or a list of text strings. Each text
            should include ``<image>`` placeholders corresponding to the
            images provided to the vision input.
        tokenizer: The tokenizer returned by
            :func:`~src.models.factory.create_model_and_transforms`.
        device: Target device for the output tensors.

    Returns:
        A dict with ``"input_ids"`` and ``"attention_mask"`` tensors, each
        of shape ``(B, T_txt)``.

    Example::

        # Two-shot captioning prompt
        text = (
            "<image>An image of two cats.<|endofchunk|>"
            "<image>An image of a dog.<|endofchunk|>"
            "<image>An image of"
        )
        inputs = prepare_text_inputs(text, tokenizer, device="cuda")
        # inputs["input_ids"].shape == (1, T_txt)
    """
    if isinstance(texts, str):
        texts = [texts]

    logger.info("Tokenizing %d text prompt(s)", len(texts))

    # Set padding side to left for generation
    tokenizer.padding_side = "left"

    encodings = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
    )

    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)

    logger.debug(
        "Text input shapes: input_ids=%s, attention_mask=%s",
        input_ids.shape,
        attention_mask.shape,
    )

    return {"input_ids": input_ids, "attention_mask": attention_mask}


def format_few_shot_prompt(
    demo_captions: List[str],
    query_prefix: str = "An image of",
    task: str = "captioning",
) -> str:
    """
    Build a few-shot prompt string with ``<image>`` and ``<|endofchunk|>``
    tokens for common vision-language tasks.

    Args:
        demo_captions: List of captions for the demonstration examples.
            Each caption is paired with one ``<image>`` token.
        query_prefix: The text prefix for the query (final) image. The model
            will generate text continuing from this prefix.
        task: One of ``"captioning"``, ``"vqa"``. Controls prompt formatting.

    Returns:
        A formatted prompt string ready for tokenization.

    Example::

        prompt = format_few_shot_prompt(
            demo_captions=["A cat sitting on a mat.", "A dog running in a park."],
            query_prefix="An image of",
        )
        # "<image>A cat sitting on a mat.<|endofchunk|><image>A dog running ..."
    """
    parts = []

    if task == "captioning":
        for caption in demo_captions:
            parts.append(f"<image>{caption}<|endofchunk|>")
        parts.append(f"<image>{query_prefix}")

    elif task == "vqa":
        for caption in demo_captions:
            # For VQA, captions are expected as "Question: ... Answer: ..."
            parts.append(f"<image>{caption}<|endofchunk|>")
        parts.append(f"<image>{query_prefix}")

    else:
        raise ValueError(f"Unknown task: {task!r}. Use 'captioning' or 'vqa'.")

    prompt = "".join(parts)
    logger.debug("Formatted %d-shot prompt (%d chars)", len(demo_captions), len(prompt))
    return prompt
