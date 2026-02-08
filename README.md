# OpenFlamingo Model Creation and Inference

> Initialize an OpenFlamingo vision-language model and generate text conditioned on interleaved images and text using few-shot in-context learning.

## Overview

### What is this?

This workflow sets up an [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) model for multimodal inference. OpenFlamingo takes images and text as input and generates text output — enabling tasks like image captioning, visual question answering, and image classification, all through natural language prompts with in-context examples.

### Why use this?

Vision-language models require careful assembly of multiple components (a vision encoder, a language model, cross-attention layers, and a perceiver resampler) along with specific input formatting. This workflow handles that complexity: it initializes the full architecture, loads pretrained weights from HuggingFace Hub, preprocesses images and text into the correct tensor formats, and runs generation — so you can focus on your task rather than model plumbing.

### When to use this?

Use this workflow when you:
- Have a pretrained OpenFlamingo checkpoint and want to generate text from images
- Need few-shot in-context learning for vision-language tasks (provide example image-caption pairs to guide generation)
- Want to run inference without dealing with the internal model architecture

**Example use cases:**
- Image captioning with zero or few demonstration examples
- Visual question answering (VQA) on custom images
- Hateful memes classification via text generation
- Rapid prototyping of vision-language applications

---

## Quick Start

### Prerequisites

- Python 3.10+
- ~6 GB RAM for the 3B model, ~20 GB for the 9B model
- GPU recommended but not required (CPU inference is supported)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlfoundations-open-flamingo-model-creation-and-inference.git
cd workflow-mlfoundations-open-flamingo-model-creation-and-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Zero-shot captioning of a single image
python scripts/run_inference.py \
    --config config/default.yaml \
    --query-image path/to/your/image.jpg \
    --device cpu

# Few-shot captioning with demonstration examples
python scripts/run_inference.py \
    --config config/default.yaml \
    --demo-images demo1.jpg demo2.jpg \
    --demo-captions "A cat sitting on a mat." "A dog running in a park." \
    --query-image query.jpg

# Custom prompt with explicit <image> tokens
python scripts/run_inference.py \
    --config config/default.yaml \
    --images img1.jpg img2.jpg \
    --prompt "<image>A cat.<|endofchunk|><image>An image of"
```

---

## Project Structure

```
workflow-mlfoundations-open-flamingo-model-creation-and-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default config (OpenFlamingo-3B)
│   ├── openflamingo_3b.yaml      # 3B model config
│   └── openflamingo_9b.yaml      # 9B model config
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── factory.py            # Model initialization
│   │   └── loader.py             # Checkpoint downloading & loading
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── vision.py             # Image preprocessing (PIL -> tensor)
│   │   └── text.py               # Text tokenization & prompt formatting
│   └── inference/
│       ├── __init__.py
│       └── generator.py          # High-level generation interface
├── scripts/
│   ├── run_inference.py          # Main CLI entry point
│   └── interactive_demo.py       # Interactive REPL demo
└── examples/
    ├── caption_single_image.py   # Minimal captioning example
    ├── few_shot_captioning.py    # Few-shot captioning example
    └── visual_question_answering.py  # VQA example
```

**Why this structure?** The workflow has three distinct responsibilities — model setup, input preprocessing, and generation — each with its own subdirectory under `src/`. Configuration is separated from code so that switching between model variants (3B, 9B) requires only changing a YAML file. Scripts provide CLI entry points, while examples show programmatic usage.

---

## Configuration

All settings are managed through YAML files in `config/`. The default config targets the OpenFlamingo-3B model.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.clip_vision_encoder_path` | OpenCLIP vision model name | `"ViT-L-14"` |
| `model.clip_vision_encoder_pretrained` | Pretrained dataset for CLIP | `"openai"` |
| `model.lang_encoder_path` | HuggingFace language model | `"anas-awadalla/mpt-1b-redpajama-200b"` |
| `model.cross_attn_every_n_layers` | Cross-attention frequency (must match checkpoint) | `1` |
| `checkpoint.repo_id` | HuggingFace Hub repo for weights | `"openflamingo/OpenFlamingo-3B-vitl-mpt1b"` |
| `checkpoint.filename` | Checkpoint filename | `"checkpoint.pt"` |
| `generation.max_new_tokens` | Maximum tokens to generate | `20` |
| `generation.num_beams` | Beam search width | `3` |
| `device` | Inference device | `"cuda"` |

### Available Model Variants

| Config File | Model | Vision Encoder | Language Model | Size |
|-------------|-------|---------------|----------------|------|
| `openflamingo_3b.yaml` | OpenFlamingo-3B | ViT-L-14 | MPT-1B | ~3B params |
| `openflamingo_9b.yaml` | OpenFlamingo-9B | ViT-L-14 | MPT-7B | ~9B params |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

1. **Install dependencies** — `pip install -r requirements.txt`
2. **Initialize model and transforms** — Assembles the CLIP vision encoder, HuggingFace language model, Perceiver Resampler, and gated cross-attention layers
3. **Load pretrained weights** — Downloads the checkpoint from HuggingFace Hub and loads trainable parameters (perceiver + cross-attention weights)
4. **Prepare visual inputs** — Processes PIL images through the CLIP image processor into a 6D tensor `(B, T_img, 1, C, H, W)`
5. **Prepare text inputs** — Tokenizes text with `<image>` and `<|endofchunk|>` special tokens
6. **Generate text** — Runs autoregressive generation conditioned on vision and language inputs

### Programmatic Usage

```python
from src.models.factory import create_model_and_transforms
from src.models.loader import load_pretrained_checkpoint
from src.inference.generator import FlamingoGenerator
from PIL import Image

# Initialize
model, image_processor, tokenizer = create_model_and_transforms(
    clip_vision_encoder_path="ViT-L-14",
    clip_vision_encoder_pretrained="openai",
    lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
    tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
)

# Load weights
model = load_pretrained_checkpoint(
    model,
    repo_id="openflamingo/OpenFlamingo-3B-vitl-mpt1b",
    filename="checkpoint.pt",
)

# Generate
generator = FlamingoGenerator(model, image_processor, tokenizer, device="cpu")
image = Image.open("photo.jpg")
caption = generator.generate(
    images=[image],
    prompt="<image>An image of",
    max_new_tokens=20,
    num_beams=3,
)
print(caption)
```

### Prompt Formatting

OpenFlamingo uses special tokens to align images with text:

- `<image>` — marks where an image appears in the sequence
- `<|endofchunk|>` — marks the end of an image-text segment

**Captioning prompt (2-shot):**
```
<image>A cat sitting on a mat.<|endofchunk|><image>A dog in a park.<|endofchunk|><image>An image of
```

**VQA prompt (2-shot):**
```
<image>Question: What color is the car? Answer: red<|endofchunk|><image>Question: How many people? Answer: three<|endofchunk|><image>Question: What is this? Answer:
```

### Advanced Options

```bash
# Override generation parameters
python scripts/run_inference.py \
    --config config/default.yaml \
    --query-image photo.jpg \
    --max-new-tokens 50 \
    --num-beams 5 \
    --temperature 0.8

# Use the 9B model
python scripts/run_inference.py \
    --config config/openflamingo_9b.yaml \
    --query-image photo.jpg

# Interactive demo
python scripts/interactive_demo.py --config config/default.yaml --device cpu
```

---

## References

- [OpenFlamingo Repository](https://github.com/mlfoundations/open_flamingo) — Original implementation
- [OpenFlamingo Paper](https://arxiv.org/abs/2308.01390) — Awadalla et al., 2023
- [Flamingo Paper](https://arxiv.org/abs/2204.14198) — Alayrac et al., 2022 (DeepMind)
- [HuggingFace Models](https://huggingface.co/openflamingo) — Pretrained checkpoints

---

## License

This workflow follows the license of the [OpenFlamingo project](https://github.com/mlfoundations/open_flamingo). See the original repository for details.
