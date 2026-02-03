# Diffusion Models Reference

> Complete guide to denoising diffusion models: forward/reverse processes, noise schedules, and modern architectures.

## Table of Contents
1. [Core Intuition](#core-intuition)
2. [Forward Process (Adding Noise)](#forward-process-adding-noise)
3. [Reverse Process (Denoising)](#reverse-process-denoising)
4. [DDPM Implementation](#ddpm-implementation)
5. [Score Matching](#score-matching)
6. [Noise Schedulers](#noise-schedulers)
7. [U-Net for Denoising](#u-net-for-denoising)
8. [Classifier-Free Guidance](#classifier-free-guidance)
9. [DDIM (Faster Sampling)](#ddim-faster-sampling)
10. [Latent Diffusion](#latent-diffusion)
11. [Comparison with GANs and VAEs](#comparison-with-gans-and-vaes)

---

## Core Intuition

### The Diffusion Idea

```
Forward Process (Training): Gradually destroy data by adding noise
  Clean Image -> Slightly Noisy -> More Noisy -> ... -> Pure Gaussian Noise
       x_0   ->      x_1       ->     x_2    -> ... ->      x_T

Reverse Process (Generation): Learn to gradually remove noise
  Pure Noise -> Slightly Cleaner -> Cleaner -> ... -> Generated Image
      x_T    ->      x_{T-1}    ->  x_{T-2} -> ... ->      x_0

Key Insight:
- Forward process is FIXED (just add Gaussian noise according to schedule)
- Reverse process is LEARNED (neural network predicts the noise to remove)
- At each step, the model only needs to do a SMALL denoising step
- Many small easy steps = one large hard generation task
```

---

## Forward Process (Adding Noise)

### Mathematical Definition

```
Forward process q(x_t | x_{t-1}):
  x_t = sqrt(1 - beta_t) * x_{t-1} + sqrt(beta_t) * epsilon
  where epsilon ~ N(0, I) and beta_t is the noise schedule

Nice Property - can jump directly to any timestep t:
  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

Where:
  alpha_t = 1 - beta_t
  alpha_bar_t = product(alpha_1, alpha_2, ..., alpha_t)

At t=0: alpha_bar_0 ~ 1, so x_0 ~ original image
At t=T: alpha_bar_T ~ 0, so x_T ~ pure noise N(0, I)
```

### Forward Process Implementation

```python
import torch
import torch.nn as nn

class DiffusionForward:
    """Forward diffusion process: gradually adds noise to data."""
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps

        # Linear noise schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x_0, t, noise=None):
        """
        Add noise to x_0 at timestep t.
        q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1, 1)  # Broadcast shape

        # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        x_t = torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise

        return x_t, noise  # Return noisy image and the noise that was added
```

---

## Reverse Process (Denoising)

### Learning to Denoise

```
Reverse process p_theta(x_{t-1} | x_t):
  The model predicts the noise epsilon that was added,
  then removes it to get x_{t-1}

Two equivalent formulations:
  1. Predict noise:     epsilon_theta(x_t, t) -> predicted noise
  2. Predict clean x_0: x_0_theta(x_t, t)    -> predicted clean image

Most common: Predict the noise (epsilon-prediction)

Training objective (simplified):
  L = E_{t, x_0, epsilon} [ || epsilon - epsilon_theta(x_t, t) ||^2 ]

  In words: "The predicted noise should match the actual noise that was added"
```

---

## DDPM Implementation

### Complete Training Pipeline

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DDPM:
    """Denoising Diffusion Probabilistic Model."""
    def __init__(self, model, num_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                 device='cuda'):
        self.model = model  # U-Net that predicts noise
        self.device = device
        self.num_timesteps = num_timesteps

        # Noise schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # Precompute useful quantities
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

    def train_step(self, x_0):
        """Single training step: add noise, predict noise, compute loss."""
        batch_size = x_0.size(0)

        # 1. Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)

        # 2. Sample noise
        noise = torch.randn_like(x_0)

        # 3. Create noisy image at timestep t
        sqrt_ab = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_ab = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * noise

        # 4. Predict the noise
        noise_pred = self.model(x_t, t)

        # 5. Simple MSE loss between predicted and actual noise
        loss = F.mse_loss(noise_pred, noise)

        return loss

    @torch.no_grad()
    def sample(self, shape):
        """Generate samples by iteratively denoising from pure noise."""
        # Start from pure noise
        x = torch.randn(shape, device=self.device)

        # Reverse diffusion: T -> T-1 -> ... -> 1 -> 0
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((shape[0],), t, device=self.device, dtype=torch.long)

            # Predict noise at this timestep
            noise_pred = self.model(x, t_batch)

            # Compute x_{t-1} from x_t
            alpha = self.alphas[t]
            alpha_bar = self.alpha_bars[t]
            beta = self.betas[t]

            # Mean of reverse distribution
            mean = self.sqrt_recip_alphas[t] * (
                x - beta / self.sqrt_one_minus_alpha_bars[t] * noise_pred
            )

            # Add noise (except at t=0)
            if t > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(beta)
                x = mean + sigma * noise
            else:
                x = mean

        return x


# Training loop
def train_ddpm(ddpm, dataloader, epochs=100, lr=2e-4):
    optimizer = torch.optim.Adam(ddpm.model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for batch, _ in dataloader:
            batch = batch.to(ddpm.device)

            loss = ddpm.train_step(batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch}: Loss = {avg_loss:.6f}")
```

---

## Score Matching

### Connection to Score Functions

```
Score function: s(x) = gradient of log p(x) with respect to x
  s(x) = nabla_x log p(x)

Interpretation:
- Points in the direction of highest data density
- The model learns to "push" noisy samples toward real data

Score Matching Equivalence:
  Predicting noise epsilon is equivalent to estimating the score:
  epsilon_theta(x_t, t) = -sqrt(1 - alpha_bar_t) * s_theta(x_t, t)

  Denoising score matching: Train by predicting noise added to clean data
  This is exactly what DDPM does!

Stochastic Differential Equation (SDE) viewpoint:
  Forward: dx = f(x,t)dt + g(t)dw     (add noise)
  Reverse: dx = [f(x,t) - g(t)^2 * s(x,t)]dt + g(t)dw_reverse  (denoise)
```

---

## Noise Schedulers

### Schedule Types

```
Linear Schedule (DDPM original):
  beta_t = beta_start + (beta_end - beta_start) * t / T
  Simple but noise added unevenly across timesteps

Cosine Schedule (Improved DDPM):
  alpha_bar_t = cos((t/T + s) / (1 + s) * pi/2)^2
  More uniform noise distribution, better for small images

Sigmoid Schedule:
  beta_t = sigmoid(a + (b-a) * t/T) * (beta_max - beta_min) + beta_min
  Smooth transition, configurable shape
```

```python
import math

def linear_schedule(num_timesteps, beta_start=1e-4, beta_end=0.02):
    """Original DDPM linear schedule."""
    return torch.linspace(beta_start, beta_end, num_timesteps)


def cosine_schedule(num_timesteps, s=0.008):
    """Cosine schedule from Improved DDPM (Nichol & Dhariwal, 2021)."""
    steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
    f_t = torch.cos((steps / num_timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_bars = f_t / f_t[0]
    betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
    return torch.clip(betas, 0.0001, 0.9999).float()


def sigmoid_schedule(num_timesteps, beta_start=1e-4, beta_end=0.02):
    """Sigmoid schedule for smoother noise progression."""
    betas = torch.linspace(-6, 6, num_timesteps)
    betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
    return betas
```

### Schedule Comparison

| Schedule | Noise Distribution | Best For | Notes |
|----------|-------------------|----------|-------|
| **Linear** | Uneven (fast start, slow end) | Large images (256+) | Original DDPM default |
| **Cosine** | More uniform | Small images (32-64) | Better for low resolution |
| **Sigmoid** | Configurable | Flexible applications | Tunable shape parameter |

---

## U-Net for Denoising

### Architecture Overview

```
U-Net Architecture for Diffusion:

Input: x_t (noisy image) + t (timestep embedding)

       Encoder                    Decoder
  ┌──────────────┐          ┌──────────────┐
  │  Conv Block  │ ──skip──>│  Conv Block  │  <- Output (predicted noise)
  │  64 channels │          │  64 channels │
  └──────┬───────┘          └──────┬───────┘
         ↓                         ↑
  ┌──────────────┐          ┌──────────────┐
  │  Conv Block  │ ──skip──>│  Conv Block  │
  │ 128 channels │          │ 128 channels │
  └──────┬───────┘          └──────┬───────┘
         ↓                         ↑
  ┌──────────────┐          ┌──────────────┐
  │  Conv Block  │ ──skip──>│  Conv Block  │
  │ 256 channels │          │ 256 channels │
  └──────┬───────┘          └──────┬───────┘
         ↓                         ↑
         └─────> Bottleneck ───────┘
                 512 channels
                 + Self-Attention

Key Additions over standard U-Net:
1. Timestep embedding (sinusoidal, added to each block)
2. Self-attention layers at lower resolutions
3. Group normalization instead of batch normalization
4. Residual connections within each block
```

### Timestep Embedding

```python
class SinusoidalTimeEmbedding(nn.Module):
    """Encode timestep t as a sinusoidal vector (similar to positional encoding)."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Residual block with timestep conditioning."""
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        )
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        self.residual = nn.Conv2d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]  # Add time info
        h = self.conv2(h)
        return h + self.residual(x)
```

---

## Classifier-Free Guidance

### Concept

```
Problem: Unconditional diffusion generates random images.
         We want CONTROLLED generation (e.g., "a photo of a cat").

Classifier-Free Guidance (CFG):
  Train ONE model that can do both conditional and unconditional generation.
  During training, randomly drop the condition (set to null) with probability p_drop.

At inference, combine both predictions:
  noise_pred = (1 + w) * noise_pred_conditional - w * noise_pred_unconditional

  w = guidance scale (typically 3-15)
  w = 0: unconditional generation
  w = 1: standard conditional
  w > 1: amplified conditioning (more adherence to prompt, less diversity)
```

```python
def classifier_free_guidance_sample(model, x_t, t, condition, w=7.5):
    """
    Apply classifier-free guidance at sampling time.
    model takes (x_t, t, condition) where condition can be None.
    """
    # Conditional prediction
    noise_cond = model(x_t, t, condition)

    # Unconditional prediction (null condition)
    noise_uncond = model(x_t, t, None)

    # Guided prediction: amplify the conditional direction
    noise_pred = noise_uncond + w * (noise_cond - noise_uncond)

    return noise_pred
```

---

## DDIM (Faster Sampling)

### Deterministic Sampling with Fewer Steps

```
DDPM Problem: Requires ~1000 denoising steps (slow!)

DDIM (Denoising Diffusion Implicit Models):
- Uses a NON-Markovian reverse process
- Can skip timesteps (e.g., use only 50 steps instead of 1000)
- Deterministic sampling (same noise -> same image)
- Uses the SAME trained model as DDPM (no retraining!)

Speedup:
  DDPM: 1000 steps, ~30 seconds per image
  DDIM: 50 steps, ~1.5 seconds per image (20x faster)
  Quality: Nearly identical at 50-100 steps
```

```python
@torch.no_grad()
def ddim_sample(model, shape, ddpm, num_inference_steps=50, eta=0.0):
    """
    DDIM sampling: faster generation with fewer steps.

    Args:
        eta: 0.0 = fully deterministic, 1.0 = equivalent to DDPM
    """
    device = ddpm.device

    # Create subset of timesteps (e.g., [999, 979, 959, ..., 19, 0])
    step_size = ddpm.num_timesteps // num_inference_steps
    timesteps = list(range(0, ddpm.num_timesteps, step_size))
    timesteps = list(reversed(timesteps))

    # Start from pure noise
    x = torch.randn(shape, device=device)

    for i in range(len(timesteps) - 1):
        t = timesteps[i]
        t_prev = timesteps[i + 1]

        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)

        # Predict noise
        noise_pred = model(x, t_batch)

        # DDIM update step
        alpha_bar_t = ddpm.alpha_bars[t]
        alpha_bar_prev = ddpm.alpha_bars[t_prev]

        # Predict x_0 from x_t and predicted noise
        x_0_pred = (x - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        x_0_pred = torch.clamp(x_0_pred, -1, 1)

        # Direction pointing to x_t
        sigma = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * \
                torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)

        # Compute x_{t-1}
        noise = torch.randn_like(x) if t_prev > 0 else torch.zeros_like(x)
        x = torch.sqrt(alpha_bar_prev) * x_0_pred + \
            torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * noise_pred + \
            sigma * noise

    return x
```

---

## Latent Diffusion

### Compress Then Diffuse

```
Problem: Running diffusion in pixel space is expensive
  - 512x512x3 image = 786,432 dimensions!
  - U-Net at full resolution is very slow

Latent Diffusion (Stable Diffusion):
  1. Train a VAE to compress images to latent space
  2. Run diffusion in the LATENT space (much smaller)
  3. Decode back to pixel space

Architecture:
  Image (512x512x3)
    -> VAE Encoder -> Latent (64x64x4)     [Compression: 48x smaller]
    -> Diffusion in latent space            [Much faster U-Net]
    -> VAE Decoder -> Image (512x512x3)     [Reconstruct to pixels]

Benefits:
  - 48x less computation than pixel diffusion
  - Same quality (or better, since latent space is perceptually meaningful)
  - Enables text conditioning via cross-attention with CLIP embeddings
```

```
Stable Diffusion Pipeline:

  "A photo of a cat"
         |
    ┌────v──────┐
    │ CLIP Text │ -> Text Embeddings (77 x 768)
    │  Encoder  │
    └───────────┘
         |
         v (cross-attention conditioning)
  ┌─────────────────────────────────────────────┐
  │  Latent Diffusion (U-Net in 64x64x4 space) │
  │  x_T -> x_{T-1} -> ... -> x_0 (latent)     │
  └─────────────────────────────────────────────┘
         |
    ┌────v──────┐
    │    VAE    │ -> Final Image (512 x 512 x 3)
    │  Decoder  │
    └───────────┘
```

---

## Comparison with GANs and VAEs

### Feature Comparison

```
                  GANs              VAEs            Diffusion Models
─────────────────────────────────────────────────────────────────────
Training        Adversarial       ELBO             Denoising (MSE)
                (unstable)        (stable)         (very stable)

Mode collapse   Common            Rare             Extremely rare

Sample quality  High (sharp)      Medium (blurry)  Highest

Diversity       May lack          Good             Excellent

Sampling speed  Fast (1 pass)     Fast (1 pass)    Slow (many steps)
                                                   ~50-1000 steps

Latent space    Unstructured      Structured       Noise -> image
                                  (continuous)     (iterative)

Likelihood      No                Yes (ELBO)       Yes (variational)

Conditioning    cGAN              CVAE             Cross-attention
                                                   + CFG

Architecture    Generator +       Encoder +        U-Net +
                Discriminator     Decoder          Noise schedule

Best for        Fast generation,  Latent space     Highest quality,
                real-time apps    manipulation     text-to-image
```

### When to Use What

| Use Case | Recommended | Why |
|----------|------------|-----|
| Highest quality images | Diffusion | Best FID scores, most diverse |
| Real-time generation | GAN | Single forward pass, fastest |
| Latent space manipulation | VAE | Smooth, interpretable latent space |
| Text-to-image | Latent Diffusion | Cross-attention conditioning works best |
| Style transfer | GAN (CycleGAN) | Unpaired translation with cycle consistency |
| Anomaly detection | VAE | Can compute reconstruction probability |
| Image editing | Diffusion | Inpainting, SDEdit, ControlNet |

---

## Cross-References

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts for denoising objective
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - MSE loss used in noise prediction
- [CNN Architectures](../../cnn-vision/reference/cnn_architectures.md) - Convolutional blocks used in U-Net

**Related Concepts**
- [Autoencoders](../../deep-learning-core/reference/autoencoders.md) - Denoising autoencoders share the denoising principle
- [Optimization](../../deep-learning-core/reference/optimization.md) - Optimizer settings for diffusion training
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - Cross-attention used for conditioning

**Within This Skill**
- [GAN Fundamentals](gan_fundamentals.md) - Adversarial approach to generation for comparison
- [VAE Architecture](vae_architecture.md) - VAE component used in latent diffusion
- [Image Generation](image_generation.md) - Practical usage of diffusion models with HuggingFace Diffusers
