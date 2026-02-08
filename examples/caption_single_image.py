#!/usr/bin/env python3
"""
Minimal example: caption a single image with OpenFlamingo (zero-shot).

This demonstrates the simplest possible usage of the workflow.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from src.models.factory import create_model_and_transforms
from src.models.loader import load_pretrained_checkpoint
from src.inference.generator import FlamingoGenerator


def main():
    # Step 1: Initialize the model
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path="ViT-L-14",
        clip_vision_encoder_pretrained="openai",
        lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
        tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
        cross_attn_every_n_layers=1,
    )

    # Step 2: Load pretrained weights
    model = load_pretrained_checkpoint(
        model,
        repo_id="openflamingo/OpenFlamingo-3B-vitl-mpt1b",
        filename="checkpoint.pt",
    )

    # Step 3: Create generator
    generator = FlamingoGenerator(
        model=model,
        image_processor=image_processor,
        tokenizer=tokenizer,
        device="cpu",  # Change to "cuda" if GPU is available
    )

    # Step 4: Generate a caption
    # Replace with your own image path
    image = Image.new("RGB", (224, 224), color="blue")  # Placeholder
    output = generator.generate(
        images=[image],
        prompt="<image>An image of",
    )
    print(f"Caption: {output}")


if __name__ == "__main__":
    main()
