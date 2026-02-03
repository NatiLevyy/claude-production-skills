# Visualization Tools for ML Reference

> Complete guide to visual interpretability methods for machine learning models.

## Table of Contents
1. [Grad-CAM and Variants](#grad-cam-and-variants)
2. [Attention Visualization for Transformers](#attention-visualization-for-transformers)
3. [t-SNE and UMAP for Representations](#t-sne-and-umap-for-representations)
4. [Decision Boundary Plots](#decision-boundary-plots)
5. [ROC and PR Curve Visualization](#roc-and-pr-curve-visualization)
6. [Calibration Plots](#calibration-plots)
7. [Embedding Space Visualization](#embedding-space-visualization)
8. [Publication-Quality ML Figures](#publication-quality-ml-figures)

---

## Grad-CAM and Variants

### Grad-CAM (Gradient-weighted Class Activation Mapping)

```
Grad-CAM Mechanism:

1. Forward pass: get activation maps from target conv layer
2. Backward pass: get gradients of class score w.r.t. activations
3. Global average pool the gradients -> channel weights (alpha_k)
4. Weighted combination of activation maps: L = ReLU(SUM_k alpha_k * A_k)
5. ReLU keeps only positive influence (features FOR the class)

Result: a heatmap showing which spatial regions the model
        attends to for a specific class prediction.

Why last conv layer?
  - Deepest spatial features before classification
  - Best balance of high-level semantics and spatial resolution
```

```python
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image

class GradCAM:
    """Grad-CAM implementation for any CNN."""

    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        # Register hooks on target layer
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap."""
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Zero gradients and backward pass
        self.model.zero_grad()
        output[0, target_class].backward()

        # Channel weights: global average pooling of gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # Only positive contributions

        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Resize to input image size
        cam = F.interpolate(cam, size=input_tensor.shape[2:],
                            mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy(), target_class


def visualize_gradcam(image_path, model, target_layer, class_names=None):
    """Complete Grad-CAM visualization pipeline."""
    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)

    # Generate Grad-CAM
    gradcam = GradCAM(model, target_layer)
    heatmap, predicted_class = gradcam.generate(input_tensor)

    # Overlay on original image
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_array)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')

    # Overlay: blend heatmap with original
    heatmap_colored = plt.cm.jet(heatmap)[:, :, :3]
    overlay = 0.6 * img_array + 0.4 * heatmap_colored
    axes[2].imshow(np.clip(overlay, 0, 1))
    class_label = class_names[predicted_class] if class_names else str(predicted_class)
    axes[2].set_title(f'Overlay (class: {class_label})')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()


# Usage with pretrained ResNet
model = models.resnet50(pretrained=True)
target_layer = model.layer4[-1]  # Last conv block
visualize_gradcam('image.jpg', model, target_layer)
```

### Grad-CAM++ and Score-CAM

```python
# Grad-CAM++: weighted combination using second-order gradients
# Better for localizing multiple instances of same class

class GradCAMPP(GradCAM):
    """Grad-CAM++ with improved localization."""

    def generate(self, input_tensor, target_class=None):
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

        grads = self.gradients       # (1, C, H, W)
        acts = self.activations      # (1, C, H, W)

        # Grad-CAM++ weights (using 2nd and 3rd order gradients)
        grads_power_2 = grads ** 2
        grads_power_3 = grads ** 3

        sum_acts = acts.sum(dim=[2, 3], keepdim=True)
        alpha = grads_power_2 / (2 * grads_power_2 +
                sum_acts * grads_power_3 + 1e-8)
        weights = (alpha * F.relu(grads)).sum(dim=[2, 3], keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam, size=input_tensor.shape[2:],
                            mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy(), target_class


# Score-CAM: gradient-free, uses activation maps as masks
# Slower but more stable than gradient-based methods
def score_cam(model, input_tensor, target_layer, target_class=None):
    """Score-CAM: no gradients needed."""
    # Get activation maps
    activations = []
    def hook(module, input, output):
        activations.append(output.detach())
    handle = target_layer.register_forward_hook(hook)

    output = model(input_tensor)
    handle.remove()

    if target_class is None:
        target_class = output.argmax(dim=1).item()

    act_maps = activations[0]  # (1, C, H, W)
    n_channels = act_maps.shape[1]

    # Upsample each activation map and use as mask
    scores = []
    for c in range(n_channels):
        mask = act_maps[0, c:c+1, :, :].unsqueeze(0)
        mask = F.interpolate(mask, size=input_tensor.shape[2:],
                             mode='bilinear', align_corners=False)
        # Normalize mask to [0, 1]
        mask = mask - mask.min()
        mask = mask / (mask.max() + 1e-8)

        masked_input = input_tensor * mask
        with torch.no_grad():
            score = model(masked_input)[0, target_class].item()
        scores.append(score)

    # Weighted sum
    scores = torch.tensor(scores).softmax(dim=0)
    cam = (scores.view(1, -1, 1, 1) * act_maps).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=input_tensor.shape[2:],
                        mode='bilinear', align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam
```

---

## Attention Visualization for Transformers

### Visualizing Self-Attention

```python
# Using BertViz for transformer attention patterns
# pip install bertviz transformers

from bertviz import model_view, head_view
from transformers import AutoTokenizer, AutoModel

def visualize_attention(text, model_name='bert-base-uncased'):
    """Visualize attention patterns in a transformer model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)

    inputs = tokenizer(text, return_tensors='pt')
    outputs = model(**inputs)

    attention = outputs.attentions  # Tuple of (batch, heads, seq, seq)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # Head view - detailed view of individual heads
    head_view(attention, tokens)

    # Model view - all layers and heads at once
    model_view(attention, tokens)

    return attention, tokens
```

### Attention Pattern Analysis

```
Common Attention Patterns in BERT:

1. Diagonal Pattern    - tokens attend to themselves
2. Vertical Stripes    - all tokens attend to [CLS] or [SEP]
3. Block Diagonal      - tokens attend to nearby tokens (local)
4. Heterogeneous       - complex, task-specific patterns

Layer-by-Layer:
  Early layers:  syntactic patterns (adjacent tokens, punctuation)
  Middle layers: dependency relations (subject-verb, noun-adjective)
  Later layers:  task-specific patterns (semantic similarity)
```

```python
def attention_heatmap(attention_weights, tokens, layer=11, head=0):
    """Plot attention weights as a heatmap for a specific layer and head."""
    attn = attention_weights[layer][0, head].detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(attn, cmap='Blues')

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=9)
    ax.set_yticklabels(tokens, fontsize=9)

    ax.set_xlabel('Key (attended to)')
    ax.set_ylabel('Query (attending from)')
    ax.set_title(f'Attention Weights - Layer {layer}, Head {head}')

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.show()


def attention_rollout(attention_weights):
    """
    Attention Rollout: aggregate attention across all layers.
    Accounts for residual connections by averaging attention
    with identity matrix at each layer.
    """
    result = None
    for layer_attention in attention_weights:
        # Average over heads
        attn = layer_attention[0].mean(dim=0).detach().cpu().numpy()

        # Add identity (residual connection)
        attn = 0.5 * attn + 0.5 * np.eye(attn.shape[0])

        # Renormalize
        attn = attn / attn.sum(axis=-1, keepdims=True)

        if result is None:
            result = attn
        else:
            result = result @ attn

    return result
```

---

## t-SNE and UMAP for Representations

### t-SNE Visualization

```python
from sklearn.manifold import TSNE

def plot_tsne(embeddings, labels, class_names=None, perplexity=30,
              title='t-SNE Visualization'):
    """
    Visualize high-dimensional embeddings using t-SNE.

    Parameters:
        embeddings: (n_samples, n_features) array
        labels: (n_samples,) array of class labels
        perplexity: typically 5-50; larger for more global structure
    """
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,    # Balance local vs global
        learning_rate='auto',
        init='pca',               # More stable than random
        n_iter=1000,
        random_state=42
    )
    coords = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        name = class_names[label] if class_names else str(label)
        plt.scatter(coords[mask, 0], coords[mask, 1],
                    c=[colors[i]], label=name, alpha=0.6, s=20)

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(title)
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.tight_layout()
    plt.show()

# IMPORTANT: t-SNE caveats
# - Cluster sizes don't represent actual data density
# - Distances between clusters are not meaningful
# - Run multiple times with different perplexity values
# - Always use PCA initialization for reproducibility
```

### UMAP Visualization

```python
import umap

def plot_umap(embeddings, labels, class_names=None, n_neighbors=15,
              min_dist=0.1, title='UMAP Visualization'):
    """
    UMAP: faster than t-SNE, preserves more global structure.

    Parameters:
        n_neighbors: low = local structure, high = global (default 15)
        min_dist:    low = tight clusters, high = spread out (default 0.1)
    """
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='euclidean',
        random_state=42
    )
    coords = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        name = class_names[label] if class_names else str(label)
        plt.scatter(coords[mask, 0], coords[mask, 1],
                    c=[colors[i]], label=name, alpha=0.6, s=20)

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    plt.show()

# UMAP vs t-SNE comparison
# UMAP:  faster (O(n) vs O(n^2)), preserves global structure better
# t-SNE: better local structure, more widely known
# Both:  non-deterministic, stochastic algorithms
```

### Comparing t-SNE and UMAP Side by Side

```python
def compare_embeddings(embeddings, labels, class_names=None):
    """Side-by-side t-SNE vs UMAP comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # t-SNE
    tsne = TSNE(n_components=2, perplexity=30, init='pca', random_state=42)
    tsne_coords = tsne.fit_transform(embeddings)

    # UMAP
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    umap_coords = reducer.fit_transform(embeddings)

    for ax, coords, method in [(axes[0], tsne_coords, 't-SNE'),
                                (axes[1], umap_coords, 'UMAP')]:
        unique_labels = np.unique(labels)
        for i, label in enumerate(unique_labels):
            mask = labels == label
            name = class_names[label] if class_names else str(label)
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       alpha=0.6, s=15, label=name)
        ax.set_title(method)
        ax.legend(fontsize=8)

    plt.suptitle('Embedding Visualization Comparison', fontsize=14)
    plt.tight_layout()
    plt.show()
```

---

## Decision Boundary Plots

### 2D Decision Boundary Visualization

```python
def plot_decision_boundary(model, X, y, feature_names=None,
                           resolution=200, class_names=None):
    """
    Plot decision boundary for 2D feature space.
    If X has >2 features, uses first 2 or PCA-reduced 2.
    """
    if X.shape[1] > 2:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        print(f"PCA variance explained: {pca.explained_variance_ratio_.sum():.2%}")
        feat_labels = ['PC1', 'PC2']
    else:
        X_2d = X if isinstance(X, np.ndarray) else X.values
        feat_labels = feature_names[:2] if feature_names else ['Feature 1', 'Feature 2']

    # Create mesh grid
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    mesh_points = np.c_[xx.ravel(), yy.ravel()]

    # For >2 features, need to inverse transform or retrain on 2D
    if X.shape[1] > 2:
        from sklearn.base import clone
        model_2d = clone(model)
        model_2d.fit(X_2d, y)
        Z = model_2d.predict(mesh_points)
    else:
        Z = model.predict(mesh_points)

    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='Set3')
    plt.contour(xx, yy, Z, colors='k', linewidths=0.5, alpha=0.5)

    unique_labels = np.unique(y)
    for label in unique_labels:
        mask = y == label
        name = class_names[label] if class_names else str(label)
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    label=name, alpha=0.7, s=30, edgecolors='k', linewidths=0.3)

    plt.xlabel(feat_labels[0])
    plt.ylabel(feat_labels[1])
    plt.title('Decision Boundary')
    plt.legend()
    plt.tight_layout()
    plt.show()
```

---

## ROC and PR Curve Visualization

### ROC Curve with Confidence Intervals

```python
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

def plot_roc_pr_curves(model, X, y, cv=5):
    """Plot ROC and PR curves with cross-validation confidence bands."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    tprs = []
    aucs_roc = []
    mean_fpr = np.linspace(0, 1, 100)

    precisions = []
    aucs_pr = []
    mean_recall = np.linspace(0, 1, 100)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr = X[train_idx] if isinstance(X, np.ndarray) else X.iloc[train_idx]
        X_va = X[val_idx] if isinstance(X, np.ndarray) else X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_va)[:, 1]

        # ROC
        fpr, tpr, _ = roc_curve(y_va, y_proba)
        roc_auc = auc(fpr, tpr)
        aucs_roc.append(roc_auc)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        axes[0].plot(fpr, tpr, alpha=0.2, color='blue')

        # PR
        precision, recall, _ = precision_recall_curve(y_va, y_proba)
        pr_auc = average_precision_score(y_va, y_proba)
        aucs_pr.append(pr_auc)
        precisions.append(np.interp(mean_recall, recall[::-1], precision[::-1]))
        axes[1].plot(recall, precision, alpha=0.2, color='blue')

    # Mean ROC curve
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)
    axes[0].plot(mean_fpr, mean_tpr, 'b-', linewidth=2,
                 label=f'Mean ROC (AUC={np.mean(aucs_roc):.3f} +/- {np.std(aucs_roc):.3f})')
    axes[0].fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
                         alpha=0.15, color='blue')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend()

    # Mean PR curve
    mean_prec = np.mean(precisions, axis=0)
    std_prec = np.std(precisions, axis=0)
    baseline = y.mean()
    axes[1].plot(mean_recall, mean_prec, 'b-', linewidth=2,
                 label=f'Mean PR (AP={np.mean(aucs_pr):.3f} +/- {np.std(aucs_pr):.3f})')
    axes[1].fill_between(mean_recall, mean_prec - std_prec, mean_prec + std_prec,
                         alpha=0.15, color='blue')
    axes[1].axhline(y=baseline, color='r', linestyle='--', alpha=0.5,
                    label=f'Baseline ({baseline:.3f})')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

# When to use ROC vs PR:
# ROC: balanced datasets, comparing models overall
# PR:  imbalanced datasets (PR is more informative when positive class is rare)
```

---

## Calibration Plots

### Reliability Diagram

```python
from sklearn.calibration import calibration_curve

def plot_calibration_comparison(models, model_names, X_test, y_test, n_bins=10):
    """Compare calibration of multiple models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.Set1(np.linspace(0, 1, len(models)))

    for model, name, color in zip(models, model_names, colors):
        y_proba = model.predict_proba(X_test)[:, 1]

        fraction_pos, mean_pred = calibration_curve(
            y_test, y_proba, n_bins=n_bins
        )

        axes[0].plot(mean_pred, fraction_pos, 's-', color=color,
                     label=name, markersize=5)
        axes[1].hist(y_proba, bins=30, alpha=0.4, color=color, label=name)

    axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    axes[0].set_xlabel('Mean Predicted Probability')
    axes[0].set_ylabel('Fraction of Positives')
    axes[0].set_title('Calibration Curves')
    axes[0].legend()

    axes[1].set_xlabel('Predicted Probability')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Prediction Distribution')
    axes[1].legend()

    plt.tight_layout()
    plt.show()
```

---

## Embedding Space Visualization

### Visualizing Learned Representations

```python
def visualize_layer_embeddings(model, dataloader, layer_name,
                                labels, class_names=None, method='umap'):
    """
    Extract and visualize intermediate layer representations.
    Works with any PyTorch model.
    """
    import torch

    embeddings = []
    all_labels = []

    # Hook to capture intermediate activations
    activation = {}
    def get_activation(name):
        def hook(module, input, output):
            activation[name] = output.detach()
        return hook

    # Register hook on target layer
    for name, module in model.named_modules():
        if name == layer_name:
            module.register_forward_hook(get_activation(layer_name))
            break

    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            _ = model(batch_x)
            act = activation[layer_name]
            # Flatten spatial dimensions if present
            if act.dim() > 2:
                act = act.mean(dim=[2, 3])  # Global average pooling
            embeddings.append(act.cpu().numpy())
            all_labels.append(batch_y.numpy())

    embeddings = np.concatenate(embeddings)
    all_labels = np.concatenate(all_labels)

    # Reduce and plot
    if method == 'umap':
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    else:
        reducer = TSNE(n_components=2, perplexity=30, init='pca', random_state=42)

    coords = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(all_labels)
    for label in unique_labels:
        mask = all_labels == label
        name = class_names[int(label)] if class_names else str(int(label))
        plt.scatter(coords[mask, 0], coords[mask, 1],
                    alpha=0.5, s=15, label=name)
    plt.legend(bbox_to_anchor=(1.05, 1))
    plt.title(f'Layer: {layer_name} ({method.upper()})')
    plt.tight_layout()
    plt.show()


def compare_layer_embeddings(model, dataloader, layer_names, labels,
                              class_names=None):
    """Visualize embeddings from multiple layers side by side."""
    n_layers = len(layer_names)
    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5))
    if n_layers == 1:
        axes = [axes]

    for ax, layer_name in zip(axes, layer_names):
        # Extract embeddings for this layer (similar to above)
        # ... (same hook mechanism)
        ax.set_title(f'Layer: {layer_name}')

    plt.suptitle('Representation Evolution Through Layers', fontsize=14)
    plt.tight_layout()
    plt.show()
```

---

## Publication-Quality ML Figures

### Matplotlib Configuration for Papers

```python
import matplotlib.pyplot as plt
import matplotlib

def setup_publication_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        # Font settings
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,

        # Figure settings
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,

        # Line settings
        'lines.linewidth': 1.5,
        'lines.markersize': 5,

        # Axes settings
        'axes.linewidth': 0.8,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,

        # Legend
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',

        # LaTeX rendering (if available)
        # 'text.usetex': True,
    })

setup_publication_style()
```

### Multi-Panel Figure Template

```python
def create_results_figure(results_dict, save_path=None):
    """
    Create a multi-panel results figure common in ML papers.
    Includes: loss curves, confusion matrix, ROC curve, feature importance.
    """
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Panel A: Training curves
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(results_dict['train_loss'], label='Train', color='#2196F3')
    ax1.plot(results_dict['val_loss'], label='Val', color='#F44336')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('(a) Training Curves')
    ax1.legend()

    # Panel B: ROC curve
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr = results_dict['fpr'], results_dict['tpr']
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color='#4CAF50', linewidth=2,
             label=f'AUC = {roc_auc:.3f}')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('(b) ROC Curve')
    ax2.legend()

    # Panel C: Confusion matrix
    ax3 = fig.add_subplot(gs[1, 0])
    cm = results_dict['confusion_matrix']
    im = ax3.imshow(cm, cmap='Blues')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax3.text(j, i, str(cm[i, j]), ha='center', va='center',
                     fontsize=12, color='white' if cm[i, j] > cm.max()/2 else 'black')
    ax3.set_xlabel('Predicted')
    ax3.set_ylabel('True')
    ax3.set_title('(c) Confusion Matrix')
    plt.colorbar(im, ax=ax3, shrink=0.8)

    # Panel D: Feature importance
    ax4 = fig.add_subplot(gs[1, 1])
    features = results_dict['top_features']
    importances = results_dict['top_importances']
    ax4.barh(range(len(features)), importances, color='#FF9800')
    ax4.set_yticks(range(len(features)))
    ax4.set_yticklabels(features)
    ax4.set_xlabel('Importance')
    ax4.set_title('(d) Feature Importance')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()
```

### Color Palettes for ML Papers

```python
# Recommended color schemes for ML papers

# Sequential (for heatmaps, single-variable gradients)
SEQUENTIAL = ['#f7fbff', '#deebf7', '#c6dbef', '#9ecae1',
              '#6baed6', '#4292c6', '#2171b5', '#084594']

# Categorical (for class labels, method comparison)
CATEGORICAL = {
    'blue':   '#2196F3',
    'red':    '#F44336',
    'green':  '#4CAF50',
    'orange': '#FF9800',
    'purple': '#9C27B0',
    'teal':   '#009688',
}

# Diverging (for positive/negative values, like SHAP)
DIVERGING_RED_BLUE = plt.cm.RdBu_r  # Red = positive, Blue = negative

# Colorblind-safe palette (Okabe-Ito)
COLORBLIND_SAFE = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                   '#0072B2', '#D55E00', '#CC79A7', '#000000']
```

---

## Cross-References

- **SHAP Explainability** --> `shap_explainability.md` for SHAP-specific visualizations
- **Feature Importance** --> `feature_importance.md` for PDP and ICE plots
- **Model Debugging** --> `model_debugging.md` for learning curves and calibration
