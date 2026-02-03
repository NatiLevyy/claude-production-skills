# GAN Fundamentals Reference

> Complete guide to Generative Adversarial Networks: theory, architectures, training tricks, and variants.

## Table of Contents
1. [Core Concept and Minimax Objective](#core-concept-and-minimax-objective)
2. [Training Dynamics and Nash Equilibrium](#training-dynamics-and-nash-equilibrium)
3. [DCGAN Architecture](#dcgan-architecture)
4. [Training Tricks and Stabilization](#training-tricks-and-stabilization)
5. [Wasserstein GAN (WGAN)](#wasserstein-gan-wgan)
6. [Mode Collapse](#mode-collapse)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Conditional and Paired GANs](#conditional-and-paired-gans)

---

## Core Concept and Minimax Objective

### The Adversarial Game

```
GAN Architecture:

  Latent Space z ~ N(0,1)
        |
        v
  ┌─────────────┐      Fake Image       ┌───────────────┐
  │  Generator   │ ─────────────────────>│ Discriminator  │──> Real or Fake?
  │     G(z)     │                       │     D(x)       │
  └─────────────┘                       └───────────────┘
                                               ^
  Real Dataset ────────── Real Image ──────────┘

Generator Goal: Fool the Discriminator (produce realistic images)
Discriminator Goal: Correctly classify real vs fake
```

### Minimax Objective (Math)

The GAN training objective is a two-player minimax game:

```
min_G max_D  V(D, G) = E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1 - D(G(z)))]

Where:
- D(x) = probability that x is real (output of Discriminator)
- G(z) = image generated from noise z
- p_data = real data distribution
- p_z = prior noise distribution (typically Gaussian)

Discriminator wants to MAXIMIZE:
  - log D(x) -> push D(x) toward 1 for real images
  - log(1 - D(G(z))) -> push D(G(z)) toward 0 for fake images

Generator wants to MINIMIZE:
  - log(1 - D(G(z))) -> push D(G(z)) toward 1 (fool discriminator)
```

### Basic GAN Implementation

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    """Maps latent vector z to image space."""
    def __init__(self, latent_dim=100, img_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, img_dim),
            nn.Tanh()  # Output in [-1, 1]
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """Classifies input as real or fake."""
    def __init__(self, img_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# Training loop
def train_gan(generator, discriminator, dataloader, epochs=200,
              latent_dim=100, device='cuda'):
    criterion = nn.BCELoss()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

    for epoch in range(epochs):
        for real_imgs, _ in dataloader:
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.view(batch_size, -1).to(device)

            # Labels
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # --- Train Discriminator ---
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_imgs = generator(z).detach()

            d_real = discriminator(real_imgs)
            d_fake = discriminator(fake_imgs)

            d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # --- Train Generator ---
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_imgs = generator(z)
            d_fake = discriminator(fake_imgs)

            # Generator wants discriminator to output 1 for fakes
            g_loss = criterion(d_fake, real_labels)

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

        print(f"Epoch {epoch}: D_loss={d_loss.item():.4f}, G_loss={g_loss.item():.4f}")
```

---

## Training Dynamics and Nash Equilibrium

### Theoretical Equilibrium

```
At Nash Equilibrium:
- Generator produces perfect samples: p_g = p_data
- Discriminator cannot tell apart: D(x) = 0.5 for all x
- Neither player can improve by changing strategy alone

In Practice:
- True equilibrium is rarely reached
- Training oscillates around equilibrium
- Balance between G and D is critical

Warning Signs:
- D_loss -> 0: Discriminator too strong, G gets no gradient
- G_loss -> 0: Generator found exploit, not actual quality
- Both oscillating wildly: Training is unstable
```

### Monitoring Training Health

```python
# Healthy training indicators:
# - D_loss hovers around 0.5-0.7 (not collapsing to 0)
# - G_loss decreases gradually
# - D(real) stays around 0.7-0.9 (not 1.0)
# - D(fake) stays around 0.1-0.3 (not 0.0)

def log_training_stats(d_real_scores, d_fake_scores):
    """Monitor GAN training health."""
    d_real_mean = d_real_scores.mean().item()
    d_fake_mean = d_fake_scores.mean().item()

    print(f"D(real): {d_real_mean:.4f} | D(fake): {d_fake_mean:.4f}")

    if d_real_mean > 0.95 and d_fake_mean < 0.05:
        print("WARNING: Discriminator too strong - Generator may not learn")
    if d_fake_mean > 0.5:
        print("INFO: Generator improving - fooling discriminator")
```

---

## DCGAN Architecture

### DCGAN Guidelines (Radford et al., 2015)

```
Key Architecture Principles:
1. Replace pooling with strided convolutions (D) and transposed convolutions (G)
2. Use BatchNorm in both Generator and Discriminator
3. Remove fully connected hidden layers
4. Use ReLU in Generator (except Tanh for output)
5. Use LeakyReLU in Discriminator

Generator: z (100) -> 4x4x1024 -> 8x8x512 -> 16x16x256 -> 32x32x128 -> 64x64x3
Discriminator: 64x64x3 -> 32x32x128 -> 16x16x256 -> 8x8x512 -> 4x4x1024 -> 1
```

```python
class DCGANGenerator(nn.Module):
    """DCGAN Generator using transposed convolutions."""
    def __init__(self, latent_dim=100, channels=3, feature_maps=64):
        super().__init__()
        self.net = nn.Sequential(
            # z -> 4x4x(feature_maps*8)
            nn.ConvTranspose2d(latent_dim, feature_maps * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.ReLU(True),
            # -> 8x8
            nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(True),
            # -> 16x16
            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(True),
            # -> 32x32
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(True),
            # -> 64x64x3
            nn.ConvTranspose2d(feature_maps, channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))


class DCGANDiscriminator(nn.Module):
    """DCGAN Discriminator using strided convolutions."""
    def __init__(self, channels=3, feature_maps=64):
        super().__init__()
        self.net = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels, feature_maps, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # -> 16x16
            nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # -> 8x8
            nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # -> 4x4
            nn.Conv2d(feature_maps * 4, feature_maps * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # -> 1x1
            nn.Conv2d(feature_maps * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(-1, 1)
```

---

## Training Tricks and Stabilization

### Label Smoothing

```python
# Instead of hard labels (0 and 1), use soft labels
# Prevents discriminator from becoming overconfident

real_labels = torch.FloatTensor(batch_size, 1).uniform_(0.8, 1.0)  # Soft real
fake_labels = torch.FloatTensor(batch_size, 1).uniform_(0.0, 0.2)  # Soft fake

# One-sided label smoothing (only smooth real labels)
real_labels = torch.ones(batch_size, 1) * 0.9  # Slightly less than 1
fake_labels = torch.zeros(batch_size, 1)        # Keep at 0
```

### Spectral Normalization

```python
# Constrains the Lipschitz constant of the discriminator
# Stabilizes training without needing gradient penalty

class SpectralNormDiscriminator(nn.Module):
    def __init__(self, channels=3, feature_maps=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(channels, feature_maps, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.utils.spectral_norm(nn.Conv2d(feature_maps * 4, 1, 4, 1, 0)),
        )

    def forward(self, x):
        return self.net(x).view(-1, 1)
```

### Progressive Growing

```
Progressive GAN (ProGAN):
Start training at low resolution, gradually add layers

Phase 1: 4x4    (both G and D)
Phase 2: 8x8    (add layers with smooth fade-in)
Phase 3: 16x16  (continue growing)
Phase 4: 32x32
...
Phase N: 1024x1024

Benefits:
- Stabilizes training at each resolution
- Enables high-resolution generation
- Each phase learns coarse-to-fine details
```

---

## Wasserstein GAN (WGAN)

### Earth Mover's Distance

```
Standard GAN Problem: JS divergence can be 0 or infinity
when distributions don't overlap -> no useful gradient

Earth Mover's Distance (Wasserstein-1):
W(P_r, P_g) = inf_{gamma in Pi(P_r, P_g)} E_{(x,y)~gamma}[||x - y||]

Intuition: Minimum "cost" of transforming one pile of dirt (P_g)
into another (P_r). Always provides a meaningful gradient.
```

### WGAN with Gradient Penalty

```python
class WGANCritic(nn.Module):
    """WGAN uses a 'Critic' instead of Discriminator.
    No sigmoid at output - outputs unbounded scores."""
    def __init__(self, channels=3, feature_maps=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, feature_maps, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1),
            nn.LayerNorm([feature_maps * 2, 16, 16]),  # LayerNorm, NOT BatchNorm
            nn.LeakyReLU(0.2),
            nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1),
            nn.LayerNorm([feature_maps * 4, 8, 8]),
            nn.LeakyReLU(0.2),
            nn.Conv2d(feature_maps * 4, 1, 4, 1, 0),
            # NO Sigmoid - output is unbounded score
        )

    def forward(self, x):
        return self.net(x).view(-1)


def gradient_penalty(critic, real, fake, device='cuda', lambda_gp=10):
    """Compute gradient penalty for WGAN-GP."""
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    critic_score = critic(interpolated)

    gradients = torch.autograd.grad(
        outputs=critic_score,
        inputs=interpolated,
        grad_outputs=torch.ones_like(critic_score),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = lambda_gp * ((gradient_norm - 1) ** 2).mean()
    return penalty


# WGAN-GP Training Loop
def train_wgan_gp(generator, critic, dataloader, latent_dim=100,
                  n_critic=5, device='cuda'):
    """Train WGAN-GP. Key differences from standard GAN:
    - Train critic n_critic times per generator step
    - No log in loss (just scores)
    - Add gradient penalty instead of weight clipping
    """
    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.0, 0.9))

    for real_imgs, _ in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size = real_imgs.size(0)

        # --- Train Critic (n_critic steps) ---
        for _ in range(n_critic):
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_imgs = generator(z).detach()

            c_real = critic(real_imgs).mean()
            c_fake = critic(fake_imgs).mean()
            gp = gradient_penalty(critic, real_imgs, fake_imgs, device)

            # Critic loss: maximize (real - fake), equivalent to minimize (fake - real)
            c_loss = c_fake - c_real + gp

            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()

        # --- Train Generator ---
        z = torch.randn(batch_size, latent_dim, device=device)
        fake_imgs = generator(z)
        g_loss = -critic(fake_imgs).mean()  # Maximize critic score for fakes

        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()
```

---

## Mode Collapse

### Causes and Symptoms

```
Mode Collapse: Generator produces limited variety of outputs

Full Collapse:
- Generator produces nearly identical outputs for all z inputs
- Only one or very few "modes" of the data are captured

Partial Collapse:
- Some modes are missing (e.g., generates only 3 out of 10 digits)
- Good quality but low diversity

Causes:
1. Discriminator too weak -> Generator finds single fooling pattern
2. Unbalanced training -> One network dominates
3. Insufficient latent dimension -> Not enough "space" for variety
4. Vanishing gradients -> Generator gets stuck in local minimum
```

### Fixes for Mode Collapse

```
1. Minibatch Discrimination:
   - Discriminator sees batch statistics, detects low diversity
   - Penalizes batches where all samples are similar

2. Unrolled GANs:
   - Generator optimizes against future discriminator states
   - Prevents short-term exploitation

3. WGAN/WGAN-GP:
   - Wasserstein distance provides smoother gradients
   - Less prone to mode collapse than standard GAN

4. Feature Matching:
   - Match statistics of intermediate discriminator features
   - Instead of fooling D's output, match its internal representations

5. Diversity Regularization:
   - Add penalty if G(z1) and G(z2) are too similar when z1 != z2
```

```python
def diversity_loss(generated_images, z_vectors):
    """Penalize generator if different z produce similar images."""
    img_dist = torch.cdist(
        generated_images.view(generated_images.size(0), -1),
        generated_images.view(generated_images.size(0), -1)
    )
    z_dist = torch.cdist(z_vectors, z_vectors)

    # Ratio should be maintained: different z -> different images
    diversity = img_dist / (z_dist + 1e-8)
    return -diversity.mean()  # Maximize diversity
```

---

## Evaluation Metrics

### Frechet Inception Distance (FID)

```python
# FID measures the distance between real and generated distributions
# Lower FID = better quality and diversity
# Uses features from InceptionV3 network

# FID = ||mu_real - mu_gen||^2 + Tr(Sigma_real + Sigma_gen - 2*(Sigma_real*Sigma_gen)^{1/2})

# Using pytorch-fid library:
# pip install pytorch-fid
# python -m pytorch_fid path/to/real_images path/to/generated_images

# Programmatic usage with torchmetrics:
from torchmetrics.image.fid import FrechetInceptionDistance

fid = FrechetInceptionDistance(feature=2048)
fid.update(real_images, real=True)     # real_images: uint8 [0,255]
fid.update(fake_images, real=False)
score = fid.compute()
print(f"FID Score: {score.item()}")
# FID < 10: Excellent | 10-50: Good | 50-100: Moderate | > 100: Poor
```

### Inception Score (IS)

```
IS = exp(E_x [KL(p(y|x) || p(y))])

High IS means:
- p(y|x) is peaked -> each image is clearly one class (quality)
- p(y) is uniform -> images cover all classes (diversity)

Limitations:
- Only works for ImageNet-like classes
- Doesn't compare to real distribution
- Can be gamed (memorization)
```

---

## Conditional and Paired GANs

### Conditional GAN (cGAN)

```python
class ConditionalGenerator(nn.Module):
    """Generate images conditioned on class label."""
    def __init__(self, latent_dim=100, n_classes=10, img_dim=784):
        super().__init__()
        self.label_embed = nn.Embedding(n_classes, n_classes)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_classes, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, img_dim),
            nn.Tanh()
        )

    def forward(self, z, labels):
        label_emb = self.label_embed(labels)
        x = torch.cat([z, label_emb], dim=1)
        return self.net(x)
```

### Pix2Pix (Paired Image Translation)

```
Pix2Pix: Supervised image-to-image translation
- Requires PAIRED training data (input <-> output)
- Uses conditional GAN + L1 reconstruction loss
- Applications: edges->photo, segmentation->image, sketch->photo

Loss = GAN_loss + lambda * L1_loss(generated, target)
```

### CycleGAN (Unpaired Image Translation)

```
CycleGAN: Unsupervised image-to-image translation
- No paired data needed (just two sets of images)
- Two generators: G_AB (A->B) and G_BA (B->A)
- Cycle consistency: G_BA(G_AB(a)) should equal a

Loss = GAN_loss_AB + GAN_loss_BA + lambda * cycle_consistency_loss

Applications: horse<->zebra, summer<->winter, photo<->painting
```

---

## Quick Comparison

| Variant | Key Innovation | Best For |
|---------|---------------|----------|
| **Vanilla GAN** | Adversarial training concept | Learning the basics |
| **DCGAN** | Convolutional architecture guidelines | Image generation baseline |
| **WGAN-GP** | Wasserstein distance + gradient penalty | Stable training |
| **cGAN** | Class-conditional generation | Controlled generation |
| **Pix2Pix** | Paired image translation | Supervised translation |
| **CycleGAN** | Unpaired cycle consistency | Unsupervised translation |
| **ProGAN** | Progressive growing | High-resolution images |
| **StyleGAN** | Style-based generator | Photorealistic faces |

---

## Cross-References

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts for GAN optimization
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - BCE and adversarial losses
- [CNN Architectures](../../cnn-vision/reference/cnn_architectures.md) - Convolutional building blocks used in DCGAN

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Adam optimizer with specific beta settings for GANs
- [Regularization](../../deep-learning-core/reference/regularization.md) - Dropout, spectral norm, and stabilization techniques
- [Autoencoders](../../deep-learning-core/reference/autoencoders.md) - Alternative generative approach with encoder-decoder

**Within This Skill**
- [VAE Architecture](vae_architecture.md) - Probabilistic generative models as an alternative to GANs
- [Diffusion Models](diffusion_models.md) - Modern generative approach that surpasses GANs in many tasks
- [Image Generation](image_generation.md) - Practical tools for generating images with pretrained models
