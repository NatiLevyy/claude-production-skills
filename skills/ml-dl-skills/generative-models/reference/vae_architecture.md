# VAE Architecture Reference

> Complete guide to Variational Autoencoders: ELBO derivation, reparameterization trick, and practical variants.

## Table of Contents
1. [VAE Core Concept](#vae-core-concept)
2. [ELBO Derivation](#elbo-derivation)
3. [Reparameterization Trick](#reparameterization-trick)
4. [KL Divergence Explained](#kl-divergence-explained)
5. [Reconstruction vs KL Balance](#reconstruction-vs-kl-balance)
6. [Beta-VAE for Disentanglement](#beta-vae-for-disentanglement)
7. [VAE Variants](#vae-variants)
8. [Latent Space Operations](#latent-space-operations)
9. [Practical Architecture Choices](#practical-architecture-choices)

---

## VAE Core Concept

### From Autoencoder to VAE

```
Standard Autoencoder:
  Input -> Encoder -> z (fixed point) -> Decoder -> Reconstruction
  Problem: Latent space has "holes" - sampling random z gives garbage

Variational Autoencoder:
  Input -> Encoder -> (mu, sigma) -> Sample z ~ N(mu, sigma) -> Decoder -> Reconstruction
  Solution: Latent space is smooth and continuous - any z gives valid output

Key Difference:
  AE encodes to a POINT in latent space
  VAE encodes to a DISTRIBUTION in latent space
```

### VAE Architecture

```
┌──────────┐     ┌──────────┐     ┌───────┐     ┌──────────┐     ┌──────────┐
│  Input x │ --> │ Encoder  │ --> │ mu    │     │          │     │  Output  │
│  (image) │     │ q(z|x)   │     │ log_σ │ --> │ Sample z │ --> │ Decoder  │ --> x_hat
└──────────┘     └──────────┘     └───────┘     │ from     │     │ p(x|z)   │
                                                │ N(mu,σ)  │     └──────────┘
                                                └──────────┘

Loss = Reconstruction Loss + KL Divergence
     = -E[log p(x|z)]       + KL(q(z|x) || p(z))
     = MSE(x, x_hat)        + KL(N(mu,sigma) || N(0,1))
```

### Basic VAE Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    """Variational Autoencoder with MLP encoder/decoder."""
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=20):
        super().__init__()

        # Encoder: x -> hidden -> (mu, log_var)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

        # Decoder: z -> hidden -> x_reconstructed
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()  # Output in [0, 1] for images
        )

    def encode(self, x):
        """Encode input to distribution parameters."""
        h = self.encoder(x.view(x.size(0), -1))
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        """Sample z using reparameterization trick."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """Decode latent vector to reconstruction."""
        return self.decoder(z)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var


def vae_loss(x_recon, x, mu, log_var):
    """VAE loss = Reconstruction + KL divergence."""
    # Reconstruction loss (per-sample, summed over dimensions)
    recon_loss = F.binary_cross_entropy(
        x_recon, x.view(x.size(0), -1), reduction='sum'
    )

    # KL divergence: KL(N(mu, sigma) || N(0, 1))
    # = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

    return recon_loss + kl_loss
```

---

## ELBO Derivation

### Evidence Lower Bound

```
Goal: Maximize log p(x) - the log likelihood of our data

Problem: p(x) = integral over all z of p(x|z)p(z) is INTRACTABLE

Solution: Optimize a lower bound instead (ELBO)

Derivation:
  log p(x) = log integral p(x|z)p(z) dz

  Introduce q(z|x) (our encoder, approximating true posterior p(z|x)):

  log p(x) = ELBO + KL(q(z|x) || p(z|x))

  Since KL >= 0:
  log p(x) >= ELBO

  ELBO = E_{q(z|x)}[log p(x|z)] - KL(q(z|x) || p(z))
         \_____________________/   \___________________/
          Reconstruction term        Regularization term
          "How well can we           "Keep q(z|x) close
           reconstruct x from z?"    to prior p(z)=N(0,1)"

Maximizing ELBO simultaneously:
  1. Maximizes data likelihood (generative quality)
  2. Minimizes gap between approximate and true posterior
```

### ELBO Components

```
ELBO = E_{q(z|x)}[log p(x|z)]  -  KL(q(z|x) || p(z))

Component 1: Reconstruction Loss (maximize)
  - For binary/image data: Binary Cross-Entropy
  - For continuous data: MSE / Gaussian log-likelihood
  - Encourages accurate reconstruction

Component 2: KL Divergence (minimize)
  - Regularizes latent space
  - Pushes q(z|x) toward standard normal N(0,1)
  - Ensures smooth, continuous latent space
  - Enables meaningful sampling and interpolation
```

---

## Reparameterization Trick

### Why It Is Needed

```
Problem:
  z ~ q(z|x) = N(mu(x), sigma(x))

  We need gradients to flow through the SAMPLING operation
  But sampling is stochastic - cannot backpropagate through random!

Without trick:
  x -> Encoder -> mu, sigma -> [SAMPLE z] -> Decoder -> loss
                                   ^
                               No gradient!

With reparameterization:
  x -> Encoder -> mu, sigma ─┐
                              ├─> z = mu + sigma * eps -> Decoder -> loss
  eps ~ N(0,1) (external) ───┘
                              ^
                          Gradients flow through mu and sigma!

Key Insight:
  Instead of sampling from N(mu, sigma),
  sample eps from N(0, 1) and compute z = mu + sigma * eps
  The randomness is now "external" to the computation graph
```

### Implementation Detail

```python
def reparameterize(mu, log_var):
    """
    Reparameterization trick:
    z = mu + std * eps, where eps ~ N(0, 1)

    Why log_var instead of var or std?
    - log_var can be any real number (no constraints)
    - var must be positive (harder to enforce)
    - Numerically more stable
    - std = exp(0.5 * log_var)
    """
    std = torch.exp(0.5 * log_var)  # Convert log-variance to std
    eps = torch.randn_like(std)     # Sample from N(0,1)
    z = mu + eps * std              # Shift and scale
    return z

# During inference (no sampling needed):
def encode_deterministic(model, x):
    """Use mean as the latent representation (no noise)."""
    mu, log_var = model.encode(x)
    return mu  # Just use the mean, skip sampling
```

---

## KL Divergence Explained

### Closed-Form KL for Gaussians

```
For two Gaussians, KL has a closed form:

KL(N(mu, sigma^2) || N(0, 1))
  = -0.5 * sum_j (1 + log(sigma_j^2) - mu_j^2 - sigma_j^2)

In terms of log_var (log(sigma^2)):
  = -0.5 * sum_j (1 + log_var_j - mu_j^2 - exp(log_var_j))

Each dimension j contributes independently.

Intuition for each term:
  +1:         Constant offset
  +log_var_j: Penalizes very small variance (too peaked)
  -mu_j^2:    Penalizes mean far from 0
  -exp(log_var_j): Penalizes large variance (too spread)

At minimum (KL=0): mu=0, log_var=0 (i.e., N(0,1))
```

```python
def kl_divergence(mu, log_var):
    """
    Compute KL(q(z|x) || p(z)) where:
    - q(z|x) = N(mu, exp(log_var))
    - p(z) = N(0, I)

    Returns per-batch sum of KL across all latent dimensions.
    """
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
    return kl.mean()  # Average over batch
```

---

## Reconstruction vs KL Balance

### The Trade-off

```
VAE Loss = Reconstruction_Loss + KL_Loss

If Reconstruction dominates:
  - Sharp, accurate reconstructions
  - But latent space has gaps and is not smooth
  - Sampling produces artifacts

If KL dominates:
  - Smooth, well-organized latent space
  - But reconstructions are blurry
  - "Posterior collapse" - encoder ignores input, z ~ N(0,1)

Balancing strategies:
1. KL Annealing (warm-up)
2. Free bits / Minimum KL
3. Beta-VAE weighting
```

### KL Annealing (Warm-up)

```python
def kl_annealing_weight(epoch, warmup_epochs=10):
    """Gradually increase KL weight from 0 to 1."""
    return min(1.0, epoch / warmup_epochs)


def train_vae_with_annealing(model, dataloader, epochs=50, warmup=10, device='cuda'):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        beta = kl_annealing_weight(epoch, warmup)
        model.train()

        for x, _ in dataloader:
            x = x.to(device)
            x_recon, mu, log_var = model(x)

            recon_loss = F.binary_cross_entropy(
                x_recon, x.view(x.size(0), -1), reduction='sum'
            )
            kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

            # Anneal KL weight
            loss = recon_loss + beta * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch}: Recon={recon_loss.item():.1f}, "
              f"KL={kl_loss.item():.1f}, beta={beta:.3f}")
```

---

## Beta-VAE for Disentanglement

### Concept

```
Beta-VAE: Loss = Reconstruction + beta * KL

beta > 1: Stronger regularization -> more disentangled latent space
beta = 1: Standard VAE
beta < 1: Weaker regularization -> better reconstruction

Disentanglement means:
- Each latent dimension controls ONE independent factor
- z[0] might control rotation
- z[1] might control size
- z[2] might control color
- Changing one dimension doesn't affect others
```

```python
class BetaVAE(VAE):
    """Beta-VAE with adjustable KL weight."""
    def __init__(self, beta=4.0, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def loss_function(self, x_recon, x, mu, log_var):
        recon_loss = F.mse_loss(x_recon, x.view(x.size(0), -1), reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        return recon_loss + self.beta * kl_loss
```

---

## VAE Variants

### Conditional VAE (CVAE)

```python
class ConditionalVAE(nn.Module):
    """VAE conditioned on class label."""
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=20, n_classes=10):
        super().__init__()

        # Encoder: (x, y) -> (mu, log_var)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + n_classes, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

        # Decoder: (z, y) -> x
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + n_classes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x, y_onehot):
        xy = torch.cat([x.view(x.size(0), -1), y_onehot], dim=1)
        h = self.encoder(xy)
        return self.fc_mu(h), self.fc_log_var(h)

    def decode(self, z, y_onehot):
        zy = torch.cat([z, y_onehot], dim=1)
        return self.decoder(zy)

    def forward(self, x, y_onehot):
        mu, log_var = self.encode(x, y_onehot)
        z = self.reparameterize(mu, log_var)
        return self.decode(z, y_onehot), mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def generate(self, y_onehot, device='cuda'):
        """Generate images for a specific class."""
        z = torch.randn(y_onehot.size(0), 20, device=device)
        return self.decode(z, y_onehot)
```

### VQ-VAE (Vector Quantized VAE)

```
VQ-VAE: Uses DISCRETE latent codes instead of continuous

Standard VAE: z is continuous (Gaussian)
VQ-VAE: z is quantized to nearest codebook entry

Architecture:
  Input -> Encoder -> z_e -> Quantize(find nearest in codebook) -> z_q -> Decoder

Codebook: Learnable set of K embedding vectors {e_1, ..., e_K}
Quantize: z_q = e_k where k = argmin_j ||z_e - e_j||

Benefits:
- Avoids "posterior collapse" (common VAE issue)
- Discrete codes are natural for language models
- Foundation for DALL-E (VQ-VAE + Transformer)

Loss = Reconstruction + ||sg[z_e] - e||^2 + beta * ||z_e - sg[e]||^2
       reconstruction    codebook loss        commitment loss
       (sg = stop gradient)
```

```python
class VectorQuantizer(nn.Module):
    """Discretize continuous encoder output using codebook lookup."""
    def __init__(self, num_embeddings=512, embedding_dim=64, commitment_cost=0.25):
        super().__init__()
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        self.codebook.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        self.commitment_cost = commitment_cost

    def forward(self, z_e):
        # z_e: (B, D, H, W) -> (B*H*W, D)
        z_e_flat = z_e.permute(0, 2, 3, 1).contiguous().view(-1, z_e.size(1))

        # Find nearest codebook entry
        distances = torch.cdist(z_e_flat, self.codebook.weight)
        indices = distances.argmin(dim=1)
        z_q_flat = self.codebook(indices)

        # Reshape back
        z_q = z_q_flat.view(z_e.permute(0, 2, 3, 1).shape).permute(0, 3, 1, 2)

        # Losses
        codebook_loss = F.mse_loss(z_q.detach(), z_e)  # Commitment
        quantize_loss = F.mse_loss(z_q, z_e.detach())   # Codebook update

        # Straight-through estimator: copy gradients from z_q to z_e
        z_q = z_e + (z_q - z_e).detach()

        loss = quantize_loss + self.commitment_cost * codebook_loss
        return z_q, loss, indices
```

---

## Latent Space Operations

### Latent Space Interpolation

```python
def interpolate(model, x1, x2, steps=10, device='cuda'):
    """Smoothly interpolate between two images in latent space."""
    model.eval()
    with torch.no_grad():
        mu1, _ = model.encode(x1.unsqueeze(0).to(device))
        mu2, _ = model.encode(x2.unsqueeze(0).to(device))

        results = []
        for alpha in torch.linspace(0, 1, steps):
            z = (1 - alpha) * mu1 + alpha * mu2
            decoded = model.decode(z)
            results.append(decoded.cpu().squeeze())

    return results  # Smooth transition from x1 to x2
```

### Latent Space Arithmetic

```python
def latent_arithmetic(model, images_a, images_b, images_c, device='cuda'):
    """
    Perform vector arithmetic: A - B + C
    Example: smiling_face - neutral_face + another_neutral = another_smiling

    Concept:
    "smile vector" = encode(smiling) - encode(neutral)
    Apply: encode(new_face) + smile_vector = new_face_smiling
    """
    model.eval()
    with torch.no_grad():
        mu_a, _ = model.encode(images_a.to(device))
        mu_b, _ = model.encode(images_b.to(device))
        mu_c, _ = model.encode(images_c.to(device))

        # Average over samples for robust attribute vectors
        z_result = mu_a.mean(0) - mu_b.mean(0) + mu_c.mean(0)
        return model.decode(z_result.unsqueeze(0)).cpu()
```

### Sampling from Latent Space

```python
def generate_samples(model, n_samples=16, latent_dim=20, device='cuda'):
    """Generate new images by sampling from the prior."""
    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, latent_dim, device=device)
        samples = model.decode(z).cpu()
    return samples.view(n_samples, 1, 28, 28)  # Reshape for visualization
```

---

## Practical Architecture Choices

### Convolutional VAE

```python
class ConvVAE(nn.Module):
    """Convolutional VAE for image data."""
    def __init__(self, latent_dim=32, channels=1):
        super().__init__()

        # Encoder
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=2, padding=1),  # 28->14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),       # 14->7
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_log_var = nn.Linear(64 * 7 * 7, latent_dim)

        # Decoder
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 7->14
            nn.ReLU(),
            nn.ConvTranspose2d(32, channels, 3, stride=2, padding=1, output_padding=1),  # 14->28
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder_conv(x)
        return self.fc_mu(h), self.fc_log_var(h)

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 64, 7, 7)
        return self.decoder_conv(h)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var
```

### Architecture Decision Guide

| Choice | Recommendation | Reason |
|--------|---------------|--------|
| Latent dim | 20-64 for MNIST, 128-512 for complex images | Balance capacity vs smoothness |
| Encoder output | `mu` and `log_var` (not `var` or `std`) | Numerical stability |
| Decoder output activation | `Sigmoid` for [0,1] images, none for normalized | Match data range |
| Reconstruction loss | BCE for binary, MSE for continuous | Match data distribution |
| KL weight | Start with 0, anneal to 1 over 10-20 epochs | Prevent posterior collapse |
| Optimizer | Adam with lr=1e-3 | Standard choice |

---

## Troubleshooting

```
Problem: Blurry reconstructions
-> Cause: KL term too strong, or latent dimension too small
-> Fix: Increase latent_dim, reduce beta, use perceptual loss

Problem: Posterior collapse (KL = 0, ignores z)
-> Cause: Decoder too powerful, or KL weight too high early
-> Fix: KL annealing, free bits, weaker decoder

Problem: Latent space has gaps (bad samples)
-> Cause: KL weight too low, not enough regularization
-> Fix: Increase KL weight, ensure beta >= 1

Problem: NaN in training
-> Cause: log_var exploding, numerical instability
-> Fix: Clamp log_var to [-20, 2], use gradient clipping
```

---

## Cross-References

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training loop and optimization
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - BCE, MSE, and KL divergence losses
- [Autoencoders](../../deep-learning-core/reference/autoencoders.md) - Standard autoencoders that VAEs extend

**Related Concepts**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Adam optimizer and learning rate scheduling
- [Regularization](../../deep-learning-core/reference/regularization.md) - KL divergence as regularization technique
- [Dimensionality Reduction](../../ml-advanced/reference/dimensionality_reduction.md) - Latent space as learned dimensionality reduction

**Within This Skill**
- [GAN Fundamentals](gan_fundamentals.md) - Alternative generative approach using adversarial training
- [Diffusion Models](diffusion_models.md) - Modern generative models that produce sharper results
- [Image Generation](image_generation.md) - Practical tools for image generation with pretrained models
