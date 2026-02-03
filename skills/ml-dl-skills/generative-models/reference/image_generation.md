# Image Generation Reference

> Practical guide to generating images with pretrained models: Stable Diffusion, ControlNet, LoRA, and DreamBooth.

## Table of Contents
1. [HuggingFace Diffusers Library](#huggingface-diffusers-library)
2. [Text-to-Image Generation](#text-to-image-generation)
3. [Image-to-Image Editing](#image-to-image-editing)
4. [Inpainting](#inpainting)
5. [ControlNet](#controlnet)
6. [LoRA Fine-Tuning](#lora-fine-tuning)
7. [DreamBooth Personalization](#dreambooth-personalization)
8. [Prompt Engineering for Images](#prompt-engineering-for-images)
9. [Evaluation and Quality Assessment](#evaluation-and-quality-assessment)

---

## HuggingFace Diffusers Library

### Installation and Setup

```python
# pip install diffusers transformers accelerate torch
# pip install xformers  # Optional: faster attention (NVIDIA GPUs)

import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionControlNetPipeline,
    DiffusionPipeline,
    DDIMScheduler,
    EulerDiscreteScheduler,
)

# Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
```

### Pipeline Architecture

```
Diffusers Pipeline Components:

┌──────────────────────────────────────────────┐
│               Pipeline                        │
│                                               │
│  ┌─────────────┐  ┌───────────────────────┐  │
│  │ Text Encoder │  │ Scheduler (Sampler)   │  │
│  │ (CLIP)       │  │ DDIM / Euler / DPM++  │  │
│  └──────┬──────┘  └───────────┬───────────┘  │
│         │                     │               │
│         v                     v               │
│  ┌──────────────────────────────────────┐    │
│  │           U-Net (Denoiser)           │    │
│  │    Conditioned on text embeddings    │    │
│  └──────────────────┬───────────────────┘    │
│                     │                         │
│                     v                         │
│  ┌──────────────────────────────────────┐    │
│  │         VAE Decoder                  │    │
│  │    Latent (64x64) -> Image (512x512) │    │
│  └──────────────────────────────────────┘    │
└──────────────────────────────────────────────┘
```

---

## Text-to-Image Generation

### Basic Usage

```python
from diffusers import StableDiffusionPipeline
import torch

# Load model (downloads ~4GB on first run)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,  # Half precision for less VRAM
    safety_checker=None,         # Optional: disable NSFW filter
)
pipe = pipe.to("cuda")

# Enable memory optimizations
pipe.enable_attention_slicing()     # Reduces VRAM usage
# pipe.enable_xformers_memory_efficient_attention()  # If xformers installed

# Generate image
image = pipe(
    prompt="A serene mountain landscape at sunset, digital art",
    num_inference_steps=50,       # More steps = higher quality (20-100)
    guidance_scale=7.5,           # CFG scale: higher = more prompt adherence
    width=512,
    height=512,
    generator=torch.Generator("cuda").manual_seed(42),  # Reproducibility
).images[0]

image.save("mountain_sunset.png")
```

### Stable Diffusion XL (SDXL)

```python
from diffusers import DiffusionPipeline
import torch

# SDXL: Higher quality, 1024x1024 native resolution
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
)
pipe.to("cuda")

# SDXL supports two-stage generation (base + refiner)
image = pipe(
    prompt="A majestic lion in the savanna, golden hour lighting, 8k photograph",
    num_inference_steps=40,
    guidance_scale=7.0,
    width=1024,
    height=1024,
).images[0]
```

### Negative Prompts

```python
# Negative prompts tell the model what to AVOID
image = pipe(
    prompt="Professional portrait photograph of a woman, studio lighting, sharp focus",
    negative_prompt="blurry, low quality, distorted, deformed hands, extra fingers, "
                    "watermark, text, signature, cropped",
    num_inference_steps=50,
    guidance_scale=7.5,
).images[0]
```

### Batch Generation

```python
def generate_batch(pipe, prompt, num_images=4, seed=42):
    """Generate multiple images for the same prompt."""
    generator = [
        torch.Generator("cuda").manual_seed(seed + i)
        for i in range(num_images)
    ]
    images = pipe(
        prompt=[prompt] * num_images,
        generator=generator,
        num_inference_steps=30,
        guidance_scale=7.5,
    ).images
    return images
```

---

## Image-to-Image Editing

### Img2Img Pipeline

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")

# Load and resize source image
source_image = Image.open("sketch.png").resize((512, 512))

# Transform the image guided by a prompt
result = pipe(
    prompt="A beautiful oil painting of a countryside, vibrant colors",
    image=source_image,
    strength=0.75,          # 0.0 = no change, 1.0 = ignore original completely
    guidance_scale=7.5,
    num_inference_steps=50,
).images[0]

result.save("painting.png")

# strength controls how much to change:
# 0.2-0.4: Subtle style changes, preserves composition
# 0.5-0.7: Moderate transformation
# 0.8-1.0: Major changes, loosely based on original
```

---

## Inpainting

### Selective Region Editing

```python
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image
import torch

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")

# Load image and mask
image = Image.open("photo.png").resize((512, 512))
mask = Image.open("mask.png").resize((512, 512))  # White = inpaint, Black = keep

result = pipe(
    prompt="A fluffy golden retriever sitting on the grass",
    image=image,
    mask_image=mask,
    num_inference_steps=50,
    guidance_scale=7.5,
).images[0]

result.save("inpainted.png")
```

### Creating Masks Programmatically

```python
from PIL import Image, ImageDraw
import numpy as np

def create_rectangular_mask(width, height, x1, y1, x2, y2):
    """Create a mask with a white rectangle (area to inpaint)."""
    mask = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(mask)
    draw.rectangle([x1, y1, x2, y2], fill="white")
    return mask

def create_mask_from_segmentation(segmentation_map, target_class_id):
    """Create inpainting mask from a segmentation map."""
    mask_array = (segmentation_map == target_class_id).astype(np.uint8) * 255
    return Image.fromarray(mask_array)
```

---

## ControlNet

### Conditioning on Structure

```
ControlNet adds structural control to Stable Diffusion:

  Input Image -> Extract Condition -> ControlNet -> Guide U-Net -> Output
                   (edges, pose,
                    depth, etc.)

Condition Types:
  - Canny edges:      Preserve outline structure
  - OpenPose:         Preserve human body pose
  - Depth map:        Preserve 3D spatial layout
  - Segmentation:     Preserve semantic regions
  - Scribble/sketch:  Follow rough drawing
  - Normal map:       Preserve surface orientation
```

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
from controlnet_aux import CannyDetector
import torch

# Load ControlNet model (Canny edge conditioning)
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16,
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")
pipe.enable_attention_slicing()

# Extract edges from source image
source = load_image("building.png")
canny = CannyDetector()
edge_image = canny(source, low_threshold=100, high_threshold=200)

# Generate with edge control
result = pipe(
    prompt="A futuristic glass building, cyberpunk style, neon lights",
    image=edge_image,
    num_inference_steps=30,
    guidance_scale=7.5,
    controlnet_conditioning_scale=1.0,  # 0.0-2.0: strength of control
).images[0]
```

### Multi-ControlNet (Multiple Conditions)

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

# Combine multiple conditions (e.g., edges + depth)
controlnets = [
    ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16),
    ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth", torch_dtype=torch.float16),
]

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnets,
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")

result = pipe(
    prompt="A cozy living room, warm lighting",
    image=[edge_image, depth_image],           # One per ControlNet
    controlnet_conditioning_scale=[1.0, 0.8],  # Weight per condition
    num_inference_steps=30,
).images[0]
```

---

## LoRA Fine-Tuning

### Low-Rank Adaptation for Stable Diffusion

```
LoRA (Low-Rank Adaptation):
- Adds small trainable matrices to existing model weights
- Original weights are FROZEN
- Only the small LoRA matrices are trained
- Typical LoRA file: 10-100 MB (vs 4 GB full model)

How it works:
  Original weight: W (frozen)
  LoRA adaptation: W' = W + alpha * (A @ B)
  Where A: (d, r), B: (r, k), r << min(d, k)

  r = rank (typically 4-64)
  alpha = scaling factor
```

```python
# Using a pre-trained LoRA
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
)
pipe = pipe.to("cuda")

# Load LoRA weights (e.g., from Civitai or HuggingFace)
pipe.load_lora_weights("path/to/lora_weights.safetensors")

# Generate with LoRA style applied
image = pipe(
    prompt="A portrait in the style of <lora_trigger_word>",
    num_inference_steps=30,
    guidance_scale=7.5,
).images[0]

# Unload LoRA when done
pipe.unload_lora_weights()
```

### Training LoRA with PEFT

```python
# Training a custom LoRA (conceptual overview)
# Requires: pip install peft accelerate

# 1. Prepare dataset of images + captions
# 2. Configure LoRA parameters

from peft import LoraConfig

lora_config = LoraConfig(
    r=8,                        # Rank: 4-64 (lower = less params, less capacity)
    lora_alpha=32,              # Scaling: typically 2-4x the rank
    target_modules=[            # Which layers to apply LoRA to
        "to_q", "to_v",        # Attention Q and V projections
        "to_k", "to_out.0",    # Attention K and output projections
    ],
    lora_dropout=0.05,
)

# 3. Train using diffusers training script
# accelerate launch train_text_to_image_lora.py \
#   --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
#   --dataset_name="my_dataset" \
#   --resolution=512 \
#   --train_batch_size=1 \
#   --num_train_epochs=100 \
#   --learning_rate=1e-4 \
#   --rank=8 \
#   --output_dir="my_lora_model"
```

---

## DreamBooth Personalization

### Teaching New Concepts to Stable Diffusion

```
DreamBooth: Fine-tune the ENTIRE model on 3-10 images of a specific subject

Use case: "Generate my dog in different scenes"
  - Train on 5 photos of your specific dog
  - Use a unique token: "a photo of [V] dog"
  - Generate: "[V] dog wearing a crown on a throne"

Key Concepts:
  - Instance prompt: "a photo of [V] dog" (your specific subject)
  - Class prompt: "a photo of dog" (general class for regularization)
  - Prior preservation: Generate class images to prevent catastrophic forgetting
```

```python
# DreamBooth training (conceptual - typically run via CLI)

# 1. Prepare 3-10 images of your subject in a folder

# 2. Training command:
# accelerate launch train_dreambooth.py \
#   --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
#   --instance_data_dir="path/to/subject_images" \
#   --instance_prompt="a photo of sks dog" \
#   --class_data_dir="path/to/class_images" \
#   --class_prompt="a photo of dog" \
#   --with_prior_preservation --prior_loss_weight=1.0 \
#   --num_class_images=200 \
#   --resolution=512 \
#   --train_batch_size=1 \
#   --learning_rate=5e-6 \
#   --max_train_steps=800 \
#   --output_dir="dreambooth_model"

# 3. Use the fine-tuned model:
pipe = StableDiffusionPipeline.from_pretrained(
    "dreambooth_model",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe("sks dog wearing sunglasses on the beach").images[0]
```

### DreamBooth + LoRA (Memory Efficient)

```python
# DreamBooth with LoRA: Much less VRAM needed (~8GB vs ~24GB)

# accelerate launch train_dreambooth_lora.py \
#   --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
#   --instance_data_dir="path/to/subject_images" \
#   --instance_prompt="a photo of sks dog" \
#   --resolution=512 \
#   --train_batch_size=1 \
#   --learning_rate=1e-4 \
#   --max_train_steps=500 \
#   --rank=8 \
#   --output_dir="dreambooth_lora"

# Result: ~10MB LoRA file instead of ~4GB full model
```

---

## Prompt Engineering for Images

### Effective Prompt Structure

```
Formula: [Subject] + [Style/Medium] + [Details] + [Lighting] + [Quality Boosters]

Example:
  "A majestic wolf standing on a cliff,
   digital painting,
   intricate fur detail, misty forest background,
   dramatic sunset lighting, volumetric rays,
   highly detailed, 8k, artstation trending"

Quality Boosters (append to any prompt):
  - "highly detailed", "8k resolution", "sharp focus"
  - "artstation trending", "award-winning photograph"
  - "professional lighting", "studio quality"
  - "masterpiece", "best quality"

Style Keywords:
  - Photorealistic: "photograph", "DSLR", "35mm", "bokeh"
  - Digital art: "digital painting", "concept art", "matte painting"
  - Traditional: "oil painting", "watercolor", "pencil sketch"
  - 3D: "3D render", "octane render", "unreal engine"
```

### Prompt Weighting

```python
# Diffusers supports prompt weighting with compel
# pip install compel

from compel import Compel

compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)

# Increase weight: use + or ++
# Decrease weight: use - or --
prompt_embeds = compel("a (beautiful++)mountain landscape at (sunset+)")

# Numeric weights
prompt_embeds = compel("a (cat:1.5) sitting on a (chair:0.8)")

image = pipe(
    prompt_embeds=prompt_embeds,
    num_inference_steps=30,
).images[0]
```

---

## Evaluation and Quality Assessment

### Automated Metrics

```python
# FID Score (Frechet Inception Distance)
# Lower = better, measures quality + diversity
from torchmetrics.image.fid import FrechetInceptionDistance

fid = FrechetInceptionDistance(feature=2048)
# Add real and generated images as uint8 tensors [0, 255]
fid.update(real_images, real=True)
fid.update(generated_images, real=False)
fid_score = fid.compute()
print(f"FID: {fid_score:.2f}")

# CLIP Score (measures text-image alignment)
# Higher = better prompt adherence
from torchmetrics.multimodal import CLIPScore

clip_metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16")
clip_score = clip_metric(generated_images, prompts)
print(f"CLIP Score: {clip_score:.2f}")
```

### Quality Assessment Guide

```
Metric             | Measures          | Good Value
───────────────────|───────────────────|──────────────
FID                | Quality+Diversity | < 30 (lower=better)
CLIP Score         | Text alignment    | > 25 (higher=better)
IS (Inception)     | Quality+Diversity | > 50 (higher=better)
LPIPS              | Perceptual dist.  | < 0.5 (lower=better)
Human preference   | Subjective quality| Most reliable

Common Quality Issues:
- Distorted faces/hands: Use negative prompt, higher steps
- Blurry output: Increase guidance_scale, use SDXL
- Ignores prompt: Increase guidance_scale (7.5-12)
- Too literal/rigid: Decrease guidance_scale (3-5)
- Artifacts: Try different scheduler, increase steps
```

### Scheduler Comparison

```python
from diffusers import (
    DDIMScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    UniPCMultistepScheduler,
)

# Switch schedulers on the same pipeline
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
# or
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
```

| Scheduler | Steps Needed | Speed | Quality | Use Case |
|-----------|-------------|-------|---------|----------|
| DDPM | 1000 | Slowest | Baseline | Reference only |
| DDIM | 20-50 | Fast | Good | General purpose |
| Euler | 20-30 | Fast | Good | Quick generation |
| DPM++ 2M | 15-25 | Fastest | Great | Production use |
| UniPC | 10-20 | Fastest | Great | Minimum steps |

### Memory Optimization Tips

```python
# For limited VRAM (6-8 GB):
pipe.enable_attention_slicing()           # Sliced attention
pipe.enable_vae_slicing()                 # Decode VAE in slices
pipe.enable_model_cpu_offload()           # Move unused parts to CPU

# For very limited VRAM (4-6 GB):
pipe.enable_sequential_cpu_offload()      # Aggressive offloading

# For maximum speed with enough VRAM:
pipe.to("cuda")                           # Everything on GPU
pipe.enable_xformers_memory_efficient_attention()  # Needs xformers
pipe = pipe.to(torch.float16)             # Half precision
```

---

## Cross-References

**Prerequisites**
- [CNN Architectures](../../cnn-vision/reference/cnn_architectures.md) - U-Net and convolutional building blocks
- [Transfer Learning](../../cnn-vision/reference/transfer_learning.md) - Fine-tuning pretrained models (LoRA, DreamBooth)
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - HuggingFace Hub and model loading patterns

**Related Concepts**
- [Prompt Engineering](../../transformers-llm/reference/prompt_engineering.md) - Text prompting techniques applicable to image generation
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU VRAM optimization for large models
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - CLIP embeddings used in text conditioning

**Within This Skill**
- [GAN Fundamentals](gan_fundamentals.md) - Adversarial generative approach
- [VAE Architecture](vae_architecture.md) - VAE component used in latent diffusion
- [Diffusion Models](diffusion_models.md) - Theory behind the Stable Diffusion pipeline
