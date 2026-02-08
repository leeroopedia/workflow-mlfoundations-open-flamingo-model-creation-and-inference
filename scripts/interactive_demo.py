#!/usr/bin/env python3
"""
Interactive demo for OpenFlamingo inference.

Loads the model once and accepts image/prompt pairs interactively.

Usage:
    python scripts/interactive_demo.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.factory import create_model_and_transforms
from src.models.loader import load_pretrained_checkpoint
from src.inference.generator import FlamingoGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument("--device", type=str, help="Override device from config")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = args.device or config.get("device", "cpu")

    # Initialize model
    print("Loading model (this may take a few minutes on first run)...")
    model_cfg = config["model"]
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path=model_cfg["clip_vision_encoder_path"],
        clip_vision_encoder_pretrained=model_cfg["clip_vision_encoder_pretrained"],
        lang_encoder_path=model_cfg["lang_encoder_path"],
        tokenizer_path=model_cfg["tokenizer_path"],
        cross_attn_every_n_layers=model_cfg.get("cross_attn_every_n_layers", 1),
        decoder_layers_attr_name=model_cfg.get("decoder_layers_attr_name"),
    )

    ckpt_cfg = config["checkpoint"]
    model = load_pretrained_checkpoint(
        model=model,
        repo_id=ckpt_cfg["repo_id"],
        filename=ckpt_cfg["filename"],
        device=ckpt_cfg.get("device", "cpu"),
    )

    gen_cfg = config.get("generation", {})
    generator = FlamingoGenerator(
        model=model,
        image_processor=image_processor,
        tokenizer=tokenizer,
        device=device,
        default_generation_kwargs={
            "max_new_tokens": gen_cfg.get("max_new_tokens", 20),
            "num_beams": gen_cfg.get("num_beams", 3),
        },
    )

    print("\nModel loaded! Enter image paths and prompts to generate text.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            image_input = input("Image path(s) (comma-separated): ").strip()
            if image_input.lower() == "quit":
                break

            image_paths = [p.strip() for p in image_input.split(",")]
            images = []
            for p in image_paths:
                if not Path(p).exists():
                    print(f"  File not found: {p}")
                    continue
                images.append(Image.open(p))

            if not images:
                print("  No valid images provided. Try again.")
                continue

            prompt = input("Prompt (with <image> tokens): ").strip()
            if prompt.lower() == "quit":
                break

            if not prompt:
                # Default captioning prompt
                prompt = "<image>" * len(images) + "An image of"
                print(f"  Using default prompt: {prompt}")

            output = generator.generate(images=images, prompt=prompt)
            print(f"\n  Generated: {output}\n")

        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()
