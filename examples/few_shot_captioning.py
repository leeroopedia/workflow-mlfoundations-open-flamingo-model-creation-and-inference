#!/usr/bin/env python3
"""
Example: few-shot image captioning with OpenFlamingo.

Demonstrates how to provide demonstration image-caption pairs (in-context
examples) to guide the model's generation for a query image.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from src.models.factory import create_model_and_transforms
from src.models.loader import load_pretrained_checkpoint
from src.inference.generator import FlamingoGenerator
from src.preprocessing.text import format_few_shot_prompt


def main():
    # Initialize model
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path="ViT-L-14",
        clip_vision_encoder_pretrained="openai",
        lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
        tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
        cross_attn_every_n_layers=1,
    )

    model = load_pretrained_checkpoint(
        model,
        repo_id="openflamingo/OpenFlamingo-3B-vitl-mpt1b",
        filename="checkpoint.pt",
    )

    generator = FlamingoGenerator(
        model=model,
        image_processor=image_processor,
        tokenizer=tokenizer,
        device="cpu",  # Change to "cuda" if GPU is available
    )

    # Prepare demonstration examples
    # Replace these with real images for actual use
    demo_image_1 = Image.new("RGB", (224, 224), color="red")
    demo_image_2 = Image.new("RGB", (224, 224), color="green")
    query_image = Image.new("RGB", (224, 224), color="blue")

    demo_captions = [
        "A red square.",
        "A green square.",
    ]

    # Build the few-shot prompt
    prompt = format_few_shot_prompt(
        demo_captions=demo_captions,
        query_prefix="An image of",
    )
    print(f"Prompt: {prompt}")

    # All images in order: demo1, demo2, query
    images = [demo_image_1, demo_image_2, query_image]

    output = generator.generate(images=images, prompt=prompt)
    print(f"Generated caption: {output}")


if __name__ == "__main__":
    main()
