#!/usr/bin/env python3
"""
Run OpenFlamingo inference on images with few-shot prompting.

Usage:
    # Single image captioning (zero-shot)
    python scripts/run_inference.py \\
        --config config/default.yaml \\
        --query-image path/to/image.jpg

    # Few-shot captioning with demo examples
    python scripts/run_inference.py \\
        --config config/default.yaml \\
        --demo-images demo1.jpg demo2.jpg \\
        --demo-captions "A cat on a mat." "A dog in a park." \\
        --query-image query.jpg

    # Custom prompt with explicit <image> tokens
    python scripts/run_inference.py \\
        --config config/default.yaml \\
        --images img1.jpg img2.jpg \\
        --prompt "<image>A cat.<|endofchunk|><image>An image of"

    # Use a specific device
    python scripts/run_inference.py \\
        --config config/default.yaml \\
        --query-image path/to/image.jpg \\
        --device cpu
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.factory import create_model_and_transforms
from src.models.loader import load_pretrained_checkpoint
from src.inference.generator import FlamingoGenerator
from src.preprocessing.text import format_few_shot_prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Image inputs
    img_group = parser.add_argument_group("Image inputs")
    img_group.add_argument(
        "--query-image",
        type=str,
        help="Path to the query image to caption/describe",
    )
    img_group.add_argument(
        "--demo-images",
        type=str,
        nargs="*",
        help="Paths to demonstration images for few-shot prompting",
    )
    img_group.add_argument(
        "--images",
        type=str,
        nargs="*",
        help="Explicit image paths (use with --prompt for custom prompts)",
    )

    # Text inputs
    txt_group = parser.add_argument_group("Text inputs")
    txt_group.add_argument(
        "--demo-captions",
        type=str,
        nargs="*",
        help="Captions for demonstration images (must match --demo-images count)",
    )
    txt_group.add_argument(
        "--prompt",
        type=str,
        help="Custom prompt with <image> tokens (overrides demo-based prompt)",
    )
    txt_group.add_argument(
        "--query-prefix",
        type=str,
        default="An image of",
        help="Text prefix before the query image (default: 'An image of')",
    )

    # Generation overrides
    gen_group = parser.add_argument_group("Generation parameters")
    gen_group.add_argument("--max-new-tokens", type=int, help="Max tokens to generate")
    gen_group.add_argument("--num-beams", type=int, help="Beam search width")
    gen_group.add_argument("--temperature", type=float, help="Sampling temperature")

    # Device overrides
    parser.add_argument("--device", type=str, help="Override device from config")

    return parser.parse_args()


def main():
    args = parse_args()

    # Load configuration
    config = load_config(args.config)
    device = args.device or config.get("device", "cpu")

    logger.info("Starting OpenFlamingo inference pipeline")

    # Step 1: Initialize model and transforms
    logger.info("Step 1/3: Initializing model and transforms...")
    model_cfg = config["model"]
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path=model_cfg["clip_vision_encoder_path"],
        clip_vision_encoder_pretrained=model_cfg["clip_vision_encoder_pretrained"],
        lang_encoder_path=model_cfg["lang_encoder_path"],
        tokenizer_path=model_cfg["tokenizer_path"],
        cross_attn_every_n_layers=model_cfg.get("cross_attn_every_n_layers", 1),
        decoder_layers_attr_name=model_cfg.get("decoder_layers_attr_name"),
    )

    # Step 2: Load pretrained weights
    logger.info("Step 2/3: Loading pretrained checkpoint...")
    ckpt_cfg = config["checkpoint"]
    model = load_pretrained_checkpoint(
        model=model,
        repo_id=ckpt_cfg["repo_id"],
        filename=ckpt_cfg["filename"],
        device=ckpt_cfg.get("device", "cpu"),
    )

    # Step 3: Prepare inputs and generate
    logger.info("Step 3/3: Preparing inputs and generating text...")

    # Build generation kwargs
    gen_cfg = config.get("generation", {})
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens or gen_cfg.get("max_new_tokens", 20),
        "num_beams": args.num_beams or gen_cfg.get("num_beams", 3),
    }
    if args.temperature is not None:
        generation_kwargs["temperature"] = args.temperature
    elif "temperature" in gen_cfg:
        generation_kwargs["temperature"] = gen_cfg["temperature"]

    # Create generator
    generator = FlamingoGenerator(
        model=model,
        image_processor=image_processor,
        tokenizer=tokenizer,
        device=device,
        default_generation_kwargs=generation_kwargs,
    )

    # Determine images and prompt
    if args.prompt and args.images:
        # Custom prompt mode
        images = [Image.open(p) for p in args.images]
        prompt = args.prompt
    elif args.query_image:
        # Few-shot captioning mode
        images = []
        demo_captions = args.demo_captions or []

        if args.demo_images:
            if len(args.demo_images) != len(demo_captions):
                parser_error = (
                    f"Number of demo images ({len(args.demo_images)}) must match "
                    f"number of demo captions ({len(demo_captions)})"
                )
                logger.error(parser_error)
                sys.exit(1)
            for img_path in args.demo_images:
                images.append(Image.open(img_path))

        images.append(Image.open(args.query_image))
        prompt = format_few_shot_prompt(
            demo_captions=demo_captions,
            query_prefix=args.query_prefix,
        )
    else:
        logger.error("Provide either --query-image or both --images and --prompt")
        sys.exit(1)

    logger.info("Prompt: %s", prompt)
    logger.info("Number of images: %d", len(images))

    # Generate
    output = generator.generate(images=images, prompt=prompt)

    print(f"\n{'='*60}")
    print(f"Generated text: {output}")
    print(f"{'='*60}\n")

    logger.info("Inference completed successfully")


if __name__ == "__main__":
    main()
