# Autoencoders & Denoising Autoencoders

## When to Use
Use when:
- יש צורך ב-**Dimensionality Reduction לא לינארי** (בניגוד ל-PCA).
- נדרש **ניקוי רעשים** מדאטה (Denoising).
- רוצים לאמן מודל **ללא תגיות** (Unsupervised/Self-Supervised) כדי ללמוד ייצוגים יעילים.
- דרוש **יצירת דאטה חדש** הדומה למקורי (Generative) מתוך המרחב הלטנטי.

Don't use when:
- הדאטה פשוט מספיק והקשרים לינאריים (עדיף PCA - מהיר ושקוף יותר).
- נדרשת יכולת הסבר (Interpretability) גבוהה של הפיצ'רים (המודל הוא "קופסה שחורה").

## Decision Logic
```
Problem: Unlabeled Data Representation
├─ If [דחיסה או מציאת חריגים] → [Standard Autoencoder]
├─ If [דאטה מלוכלך / ייצוגים חזקים] → [Denoising Autoencoder]
├─ If [יצירת דוגמאות חדשות] → [Decoder Exploration / Sampling]
└─ If [ויזואליזציה של הדאטה] → [latent_dim=2 + Scatter Plot]
```

## Architecture Overview

```
Standard Autoencoder:
─────────────────────
Input (784)  →  Encoder  →  Latent (16)  →  Decoder  →  Output (784)
    ●───────────────●───────────●───────────●───────────────●
  Image          Compress    Bottleneck    Expand       Reconstruction
 (28×28)                    (compressed)               (28×28)

Loss = MSE(Input, Output)


Denoising Autoencoder:
──────────────────────
Noisy Input  →  Encoder  →  Latent  →  Decoder  →  Clean Output
    ●───────────────●─────────●─────────●───────────────●
  + Noise        Compress            Expand         Target = Clean!

Loss = MSE(Clean_Original, Output)  ⚠️ NOT MSE(Noisy, Output)!
```

## Implementation Steps
1. **הכנת הדאטה:** ה-Dataset חייב להחזיר את התמונה גם כקלט וגם כמטרה (`image, image`). ב-Denoising: (`noisy, clean`).
2. **הוספת רעש (עבור DAE):** טרנספורמציה שמוסיפה רעש + `clamp` לשמירת טווח חוקי.
3. **בניית המודל:** מחלקות נפרדות ל-Encoder ו-Decoder לשימוש חוזר.

## Code Templates

### 1. Basic Autoencoder Structure
```python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    """Compress input to latent representation."""
    def __init__(self, input_dim=28*28, latent_dim=16):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)  # Bottleneck - NO activation!
            # הערה: אין אקטיבציה כדי לאפשר ערכים שליליים
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten inside model
        return self.net(x)


class Decoder(nn.Module):
    """Reconstruct from latent representation."""
    def __init__(self, latent_dim=16, output_dim=28*28):
        super(Decoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, output_dim)  # Reconstruction
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), 28, 28)  # Reshape back to image


class Autoencoder(nn.Module):
    """Complete Autoencoder combining Encoder and Decoder."""
    def __init__(self, latent_dim=16):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim)

    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent)

    def encode(self, x):
        """Get latent representation only."""
        return self.encoder(x)

# Usage
model = Autoencoder(latent_dim=16)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

### 2. Denoising Autoencoder with Noise Transform
```python
import torch
import torchvision.transforms as transforms

# ============================================
# Noise Transform (Critical: use clamp!)
# ============================================
noise_factor = 0.55

def add_noise(x):
    """Add random noise and clamp to valid range."""
    noisy = x + torch.randn_like(x) * noise_factor
    return torch.clamp(noisy, 0, 1)  # ⚠️ חובה! שומר על טווח חוקי

# As a transform
add_noise_transform = transforms.Lambda(add_noise)

# Full transform pipeline
transform = transforms.Compose([
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(mean=0.5, std=0.5)  # Optional
])

# ============================================
# Custom Dataset for Denoising
# ============================================
from torch.utils.data import Dataset

class DenoisingDataset(Dataset):
    """
    Returns (noisy_image, clean_image) pairs.
    ⚠️ Loss must be computed against CLEAN image!
    """
    def __init__(self, images, noise_factor=0.55):
        self.images = images.float() / 255.0  # Normalize to [0,1]
        self.noise_factor = noise_factor

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        clean = self.images[idx]
        noisy = torch.clamp(
            clean + torch.randn_like(clean) * self.noise_factor,
            0, 1
        )
        return noisy, clean  # ⚠️ Target is CLEAN, not noisy!

# ============================================
# Training Loop for DAE
# ============================================
def train_denoising_autoencoder(model, train_loader, epochs=50):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for noisy_batch, clean_batch in train_loader:
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)

            optimizer.zero_grad()

            # Forward: input is NOISY
            reconstructed = model(noisy_batch)

            # ⚠️ Loss against CLEAN target!
            loss = criterion(reconstructed, clean_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch}: Loss = {total_loss/len(train_loader):.4f}")

    return model
```

### 3. Standard Dataset for Autoencoder
```python
class AutoencoderDataset(Dataset):
    """
    Returns (image, image) pairs.
    The model learns to reconstruct its own input.
    """
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)

        # ⚠️ Return same image as both input AND target!
        return image, image

# Usage
dataset = AutoencoderDataset(train_images, transform=transform)
train_loader = DataLoader(dataset, batch_size=200, shuffle=True)
```

## Practical Applications from Course

### 1. Image Search Engine (Similarity Search)
שימוש במרחב הלטנטי למציאת תמונות דומות (כמו Google Images):

```python
import torch.nn.functional as F

def build_image_search_engine(model, data_loader, device='cuda'):
    """Encode all images to latent vectors for similarity search."""
    model.eval()
    model.to(device)

    all_latents = []
    all_images = []

    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            latents = model.encode(images)
            all_latents.append(latents.cpu())
            all_images.append(images.cpu())

    latent_db = torch.cat(all_latents, dim=0)  # [N, latent_dim]
    image_db = torch.cat(all_images, dim=0)    # [N, 28, 28]

    return latent_db, image_db


def find_similar_images(query_latent, latent_db, image_db, top_k=10):
    """Find top-k most similar images using cosine similarity."""
    similarities = F.cosine_similarity(
        query_latent.unsqueeze(0),
        latent_db.unsqueeze(0),
        dim=2
    ).squeeze(0)

    top_similarities, top_indices = torch.topk(similarities, k=top_k)
    similar_images = image_db[top_indices]

    return similar_images, top_similarities, top_indices
```

**למה זה חשוב?** זהו היישום העסקי המיידי של Autoencoders:
- המלצות תוכן (Content Recommendations)
- חיפוש ויזואלי (Visual Search)
- מציאת כפילויות (Duplicate Detection)

### 2. Visualization Strategy (2D Latent Space)
**טקטיקה מעשית:** במקום TSNE חיצוני, בנה מודל עם `latent_dim=2` וצייר ישירות!

```python
class AutoencoderForVisualization(nn.Module):
    """Autoencoder with 2D latent space for direct visualization."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 2)  # ⚠️ Only 2 dimensions!
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 28*28)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        latent = self.encoder(x)
        return self.decoder(latent).view(-1, 28, 28)

    def encode(self, x):
        x = x.view(x.size(0), -1)
        return self.encoder(x)


def visualize_latent_space(model, data_loader, device='cuda'):
    """Plot all data points in 2D latent space, colored by label."""
    model.eval()
    model.to(device)

    all_latents = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            latents = model.encode(images)
            all_latents.append(latents.cpu())
            all_labels.append(labels)

    latents = torch.cat(all_latents, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()

    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        latents[:, 0], latents[:, 1],
        c=labels, cmap='tab10', alpha=0.6, s=10
    )
    plt.colorbar(scatter, label='Digit')
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('MNIST in 2D Latent Space')
    plt.show()
```

**המחיר vs התועלת:**
| Aspect | latent_dim=16 | latent_dim=2 |
|--------|---------------|--------------|
| Reconstruction | High quality | Lower quality (blurry) |
| Visualization | Need TSNE/PCA | Direct scatter plot! |
| Search accuracy | Better | Worse |
| Understanding | Black box | Can see clusters |

### 3. Latent Space Interpolation (Generating New Data)
```python
def interpolate_latent(model, image1, image2, steps=10):
    """Generate smooth transition between two images in latent space."""
    model.eval()

    with torch.no_grad():
        z1 = model.encode(image1.unsqueeze(0))
        z2 = model.encode(image2.unsqueeze(0))

        interpolations = []
        for alpha in torch.linspace(0, 1, steps):
            z_interp = (1 - alpha) * z1 + alpha * z2
            decoded = model.decoder(z_interp)
            interpolations.append(decoded.squeeze())

    return interpolations
```

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `latent_dim` | 2, 16, 64 | הקטן לדחיסה אגרסיבית, הגדל לשחזור מדויק |
| `noise_factor` | 0.3-0.7 | DAE: הקטן אם שחזור גרוע, הגדל אם המודל מעתיק |
| `batch_size` | 200-500 | תלוי בזיכרון ה-GPU |
| `lr` (Adam) | 0.001 | סטנדרטי, הקטן אם Loss לא מתכנס |

## Troubleshooting

Problem: המודל מחזיר תמונות מטושטשות מאוד
→ Cause: MSE נוטה למצע, או צוואר בקבוק צר מדי.
→ Fix: הגדל `latent_dim` או הוסף שכבות.

Problem: שגיאת מימדים ב-Forward Pass
→ Cause: אי-ביצוע Flatten לתמונה.
→ Fix: `x.view(x.size(0), -1)` בתחילת ה-Encoder.

Problem: המודל לומד Identity (לא מכליל)
→ Cause: צוואר הבקבוק רחב מדי.
→ Fix: הקטן `latent_dim` או הוסף רעש (Denoising).

Problem: DAE לא מנקה את הרעש
→ Cause: Loss מחושב מול תמונה רועשת במקום נקייה.
→ Fix: וודא `loss = criterion(output, clean_image)`.

Problem: ערכי פיקסלים מחוץ לטווח
→ Cause: לא השתמשת ב-clamp אחרי הוספת רעש.
→ Fix: `torch.clamp(noisy, 0, 1)`.

## Critical Pitfalls

⚠️ **DAE Loss Target:**
```python
# ❌ Wrong - learns to produce noise!
loss = criterion(output, noisy_input)

# ✅ Correct - learns to denoise
loss = criterion(output, clean_target)
```

⚠️ **Missing Clamp in Noise:**
```python
# ❌ Wrong - values can exceed [0,1]
noisy = image + torch.randn_like(image) * 0.5

# ✅ Correct - keeps valid pixel range
noisy = torch.clamp(image + torch.randn_like(image) * 0.5, 0, 1)
```

⚠️ **Dataset Return Format:**
```python
# ❌ Wrong - returning label instead of image
def __getitem__(self, idx):
    return self.images[idx], self.labels[idx]

# ✅ Correct for Autoencoder
def __getitem__(self, idx):
    return self.images[idx], self.images[idx]  # Same image!
```

⚠️ **Activation on Bottleneck:**
```python
# ❌ Wrong - limits latent range
nn.Linear(64, latent_dim), nn.ReLU()  # ReLU blocks negative values!

# ✅ Correct - no activation on bottleneck
nn.Linear(64, latent_dim)  # Allow any values
```

## vs Alternatives
| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| **Autoencoder** | **PCA** | דאטה מורכב/לא לינארי | דאטה פשוט, צריך interpretability |
| **Denoising AE** | **Standard AE** | רוצים ייצוגים עמידים, ניקוי | דחיסה בלבד |
| **AE (latent=2)** | **TSNE** | רוצים ויזואליזציה מאומנת | רק להצגה, לא לאימון |
| **Autoencoder** | **VAE** | דחיסה deterministic | יצירת דאטה מגוון |

## Course Notebook Patterns (MNIST-8-Autoencoder)

### Unsupervised Dataset Pattern

```python
class MNISTAutoDataset(torch.utils.data.Dataset):
    """Autoencoder Dataset - returns (image, image) NOT (image, label)!"""

    def __init__(self, mnist_data_folder, data_type, transform=None):
        super().__init__()
        import pandas as pd
        file_name = os.path.join(mnist_data_folder, f'mnist_{data_type}.csv.zip')
        df = pd.read_csv(file_name)

        self.labels = torch.tensor(df.values[:, 0], dtype=torch.int64)
        self.images = torch.tensor(df.values[:, 1:], dtype=torch.uint8).view(-1, 28, 28)
        self.transform = transform

        if transform is not None:
            self.images = transform(self.images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # ⚠️ Returns (image, image) for reconstruction!
        return (self.images[idx], self.images[idx])
```

### Modular Encoder/Decoder Classes

```python
class Encoder(torch.nn.Module):
    """784 → 512 → 256 → 64 → 16"""
    def __init__(self):
        super().__init__()
        self.enc_fc1 = torch.nn.Linear(28*28, 512)
        self.enc_relu1 = torch.nn.ReLU()
        self.enc_fc2 = torch.nn.Linear(512, 256)
        self.enc_relu2 = torch.nn.ReLU()
        self.enc_fc3 = torch.nn.Linear(256, 64)
        self.enc_relu3 = torch.nn.ReLU()
        self.enc_fc4 = torch.nn.Linear(64, 16)
        self.enc_relu4 = torch.nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.enc_relu1(self.enc_fc1(x))
        x = self.enc_relu2(self.enc_fc2(x))
        x = self.enc_relu3(self.enc_fc3(x))
        x = self.enc_relu4(self.enc_fc4(x))
        return x


class Decoder(torch.nn.Module):
    """16 → 64 → 256 → 512 → 784"""
    def __init__(self):
        super().__init__()
        self.dec_fc4 = torch.nn.Linear(16, 64)
        self.dec_relu4 = torch.nn.ReLU()
        self.dec_fc3 = torch.nn.Linear(64, 256)
        self.dec_relu3 = torch.nn.ReLU()
        self.dec_fc2 = torch.nn.Linear(256, 512)
        self.dec_relu2 = torch.nn.ReLU()
        self.dec_fc1 = torch.nn.Linear(512, 28*28)
        self.dec_relu1 = torch.nn.ReLU()

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)
        x = self.dec_relu4(self.dec_fc4(x))
        x = self.dec_relu3(self.dec_fc3(x))
        x = self.dec_relu2(self.dec_fc2(x))
        x = self.dec_relu1(self.dec_fc1(x))
        x = x.view(batch_size, 1, 28, 28)
        return x
```

### model_accuracy for Autoencoders (MSE-based)

```python
def model_accuracy(model, data_loader, criterion):
    """Calculate reconstruction MSE for autoencoder."""
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        mse = 0.0
        for data, labels in data_loader:
            dataX, dataY = data.to(device), labels.to(device)
            predicted_image = model(dataX)
            mse += ((predicted_image - dataY) ** 2).sum()

        return mse.mean() / len(data_loader.dataset)
```

### Visualize Reconstruction Results

```python
def plot_model_results(model, dataset, device, n_samples=10):
    """Show original images (top) vs reconstructions (bottom)."""
    data, _ = next(iter(torch.utils.data.DataLoader(
        dataset, batch_size=n_samples, shuffle=True
    )))
    data = data.to(device)
    pred_data = model(data)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, n_samples, figsize=(20, 3))
    for j in range(n_samples):
        ax[0][j].imshow(data[j].squeeze().detach().cpu().numpy(), cmap='gray')
        ax[0][j].set_xticks([]); ax[0][j].set_yticks([])
        ax[1][j].imshow(pred_data[j].squeeze().detach().cpu().numpy(), cmap='gray')
        ax[1][j].set_xticks([]); ax[1][j].set_yticks([])

    ax[0][0].set_ylabel('Original')
    ax[1][0].set_ylabel('Reconstruction')
    plt.tight_layout()
    plt.show()
```

## Denoising Autoencoder - Course Patterns (MNIST-9)

### Dual Transform Pattern for Denoising

```python
class MNISTAutoDataset(torch.utils.data.Dataset):
    """Denoising Autoencoder Dataset - returns (noisy, clean)!"""

    def __init__(self, mnist_data_folder, data_type, preprocess_transform=None, transform=None):
        super().__init__()
        import pandas as pd
        file_name = os.path.join(mnist_data_folder, f'mnist_{data_type}.csv.zip')
        df = pd.read_csv(file_name)

        self.labels = torch.tensor(df.values[:, 0], dtype=torch.int64)
        self.images = torch.tensor(df.values[:, 1:], dtype=torch.uint8).view(-1, 28, 28)

        # ⚠️ TWO transforms!
        self.preprocess_transform = preprocess_transform  # Applied ONCE in constructor
        self.transform = transform  # Applied EVERY TIME in __getitem__

        if self.preprocess_transform is not None:
            self.images = self.preprocess_transform(self.images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # ⚠️ Returns (noisy, clean) - noise applied fresh each time!
        return (
            self.transform(self.images[idx]) if self.transform is not None else self.images[idx],
            self.images[idx]
        )
```

### Uniform vs Gaussian Noise

```python
# ✅ Course pattern (MNIST-9): UNIFORM noise in range [0, 0.55]
add_noise_transform = transforms.Lambda(
    lambda x: torch.clamp(x + torch.rand(x.shape) * 0.55, min=0, max=1)
)

# ⚠️ Alternative (commonly seen): GAUSSIAN noise
noisy = torch.clamp(x + torch.randn_like(x) * noise_factor, 0, 1)
```

| Aspect | `torch.rand()` (Uniform) | `torch.randn()` (Gaussian) |
|--------|--------------------------|---------------------------|
| Distribution | Uniform [0, 1) | Normal (mean=0, std=1) |
| With factor 0.55 | Always adds [0, 0.55] | Can add negative noise! |
| Result range | Values only increase | Values can increase or decrease |

### Denoising Comparison Table

| Aspect | Standard AE | Denoising AE |
|--------|-------------|--------------|
| `__getitem__` returns | `(image, image)` | `(noisy, clean)` |
| Transform applied | Once in constructor | Every time in `__getitem__` |
| Loss computed against | Same image | **Clean** original |
| Representations | May memorize | More robust |
| Use case | Compression | Noise removal, robust features |

## Noise Factor Guidelines

| noise_factor | Description | Use When |
|--------------|-------------|----------|
| 0.1-0.2 | Light noise | High-quality images, subtle denoising |
| 0.3-0.4 | Moderate noise | General purpose |
| **0.55** | Aggressive (course) | Learning robust features |
| 0.7+ | Very heavy | Extreme corruption recovery |

## Latent Dimension Comparison

| Latent Dim | Use Case | Reconstruction Quality | Visualization |
|------------|----------|------------------------|---------------|
| 64 | Compression, Feature extraction | Very good | Requires PCA/t-SNE |
| 16 | Balanced | Good | Requires PCA/t-SNE |
| 2 | Visualization | Poor (too compressed) | Direct scatter plot |

## Architecture Comparison Table

| Architecture | Latent Dim | Last Layer Activation | Use Case |
|--------------|------------|----------------------|----------|
| Simple (Net) | 64 | ReLU | Basic reconstruction |
| Modular (Encoder+Decoder) | 16 | ReLU | Similarity search |
| 2D (Encoder2+Decoder2) | 2 | **None** | Visualization, generation |

## Complete Workflow Summary

```
1. Create Dataset: __getitem__ returns (image, image)
                   ↓
2. Train Autoencoder: MSELoss(output, input)
                   ↓
3. Extract Latent Vectors: model.encoder(images)
                   ↓
4. Use Latent Space:
   ├─ Similarity Search → cosine_similarity + topk
   ├─ Visualization → 2D scatter plot by label
   └─ Generation → decoder(random vectors)
```

## Quick Checklist
□ ה-Dataset מחזיר `(image, image)` או `(noisy, clean)`
□ Flatten לקלט: `x.view(x.size(0), -1)`
□ Loss Function: `MSELoss()`
□ **DAE:** Loss מחושב מול תמונה **נקייה**
□ **Noise:** שימוש ב-`torch.clamp()`
□ אין activation על שכבת ה-Bottleneck
□ `model.eval()` בבדיקות
□ לויזואליזציה: שקול `latent_dim=2`
□ לחיפוש: `cosine_similarity` + `topk`

## Real Example from Course

**Task:** ניקוי רעשים מתמונות MNIST.
→ **Approach:** הוספת רעש חזק (factor=0.55) לאימון. המודל ממפה noisy→clean.
→ **Result:** המודל למד להתעלם מ"שלג" ולשחזר קווי מתאר.
→ **Lesson:** המודל לא "זוכר", הוא לומד את ה-Manifold של הספרות.

---

## Cross-References

- **Training fundamentals** (loss, optimizer, training loop) → See [training_fundamentals.md](training_fundamentals.md)
- **Loss functions** (MSELoss details) → See [loss_functions.md](loss_functions.md)
- **Regularization** (dropout, preventing overfitting) → See [regularization.md](regularization.md)
- **PyTorch tensors & operations** → See [pytorch-mastery/reference/tensors_operations.md](../../pytorch-mastery/reference/tensors_operations.md)
- **Memory management** (GPU OOM, empty_cache) → See [pytorch-mastery/reference/memory_management.md](../../pytorch-mastery/reference/memory_management.md)
- **CNN architectures** (for CNN-based autoencoders) → See [cnn-vision/reference/cnn_architectures.md](../../cnn-vision/reference/cnn_architectures.md)
- **Dimensionality reduction** (PCA alternative) → See [ml-advanced/reference/dimensionality_reduction.md](../../ml-advanced/reference/dimensionality_reduction.md)
