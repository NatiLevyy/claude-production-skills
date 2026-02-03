# Transfer Learning Reference

> Complete guide to leveraging pretrained models for new tasks.

## Table of Contents
1. [Transfer Learning Concepts](#transfer-learning-concepts)
2. [Feature Extraction](#feature-extraction)
3. [Fine-Tuning Strategies](#fine-tuning-strategies)
4. [Practical Implementation](#practical-implementation)
5. [Best Practices](#best-practices)
6. [Common Patterns](#common-patterns)

---

## Transfer Learning Concepts

### Why Transfer Learning Works

```
Neural networks learn hierarchical features:

Layer 1-2: Low-level features (edges, colors, textures)
    ↓ These are universal and transfer well
Layer 3-4: Mid-level features (patterns, shapes)
    ↓ These often transfer
Layer 5+: High-level features (object parts, concepts)
    ↓ These are task-specific

Key Insight:
- Early layers learn features useful for ANY image task
- ImageNet pretrained models have learned excellent feature extractors
- We can reuse these features for new tasks
```

### Transfer Learning Strategies

```
Strategy 1: Feature Extraction
├── Freeze all pretrained layers
├── Replace final classifier
└── Train only new classifier
    → Best for: Small dataset, similar task

Strategy 2: Fine-tuning (Top layers)
├── Freeze early layers
├── Unfreeze top pretrained layers
├── Replace and train classifier
└── Train top layers + classifier
    → Best for: Medium dataset, somewhat similar task

Strategy 3: Full Fine-tuning
├── Keep all pretrained weights as initialization
├── Replace classifier
└── Train entire network (lower lr for pretrained)
    → Best for: Large dataset, different task
```

---

## Feature Extraction

### Basic Feature Extraction

```python
import torch
import torch.nn as nn
import torchvision.models as models

# Load pretrained model
model = models.resnet50(pretrained=True)

# Freeze all parameters
for param in model.parameters():
    param.requires_grad = False

# Replace classifier
num_classes = 10
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Only the new fc layer will be trained
# Verify:
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} = {100*trainable/total:.2f}%")
```

### Using Model as Feature Extractor

```python
class FeatureExtractor(nn.Module):
    """
    Use pretrained model to extract features,
    add custom classifier on top
    """
    def __init__(self, backbone='resnet50', num_classes=10):
        super().__init__()

        # Load pretrained backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=True)
            self.feature_dim = 2048
            # Remove original classifier
            self.backbone.fc = nn.Identity()

        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=True)
            self.feature_dim = 1280
            self.backbone.classifier = nn.Identity()

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Extract features (no gradient)
        with torch.no_grad():
            features = self.backbone(x)
        # Classify (with gradient)
        return self.classifier(features)
```

### Extracting Intermediate Features

```python
def get_feature_extractor(model, layer_name):
    """
    Extract features from intermediate layer
    """
    features = {}

    def hook(name):
        def fn(module, input, output):
            features[name] = output
        return fn

    # Register hook on target layer
    for name, layer in model.named_modules():
        if name == layer_name:
            layer.register_forward_hook(hook(name))

    def extract(x):
        model(x)
        return features[layer_name]

    return extract

# Usage
model = models.resnet50(pretrained=True)
extract_layer4 = get_feature_extractor(model, 'layer4')

# Get features
with torch.no_grad():
    features = extract_layer4(images)  # Shape: (B, 2048, 7, 7)
```

---

## Fine-Tuning Strategies

### Gradual Unfreezing

```python
class GradualUnfreezing:
    """
    Progressively unfreeze layers during training

    Strategy:
    - Epoch 1-5: Train only classifier
    - Epoch 6-10: Unfreeze layer4
    - Epoch 11-15: Unfreeze layer3
    - Epoch 16+: Unfreeze all
    """
    def __init__(self, model, schedule):
        self.model = model
        self.schedule = schedule  # {epoch: layers_to_unfreeze}

    def step(self, epoch):
        if epoch in self.schedule:
            layers = self.schedule[epoch]
            for name, param in self.model.named_parameters():
                if any(layer in name for layer in layers):
                    param.requires_grad = True
                    print(f"Unfreezing: {name}")

# Usage
schedule = {
    0: ['fc'],           # Start with classifier
    5: ['layer4'],       # Unfreeze layer4
    10: ['layer3'],      # Unfreeze layer3
    15: ['layer2', 'layer1', 'conv1', 'bn1']  # Unfreeze all
}

unfreezer = GradualUnfreezing(model, schedule)

for epoch in range(20):
    unfreezer.step(epoch)
    train_one_epoch(model, ...)
```

### Discriminative Learning Rates

```python
def get_optimizer_with_discriminative_lr(model, base_lr=1e-3):
    """
    Different learning rates for different layer groups:
    - Classifier: base_lr
    - Later layers: base_lr / 3
    - Earlier layers: base_lr / 9
    """
    # Group parameters
    param_groups = [
        # Classifier (highest lr)
        {'params': model.fc.parameters(), 'lr': base_lr},

        # Layer 4
        {'params': model.layer4.parameters(), 'lr': base_lr / 3},

        # Layer 3
        {'params': model.layer3.parameters(), 'lr': base_lr / 9},

        # Earlier layers (lowest lr)
        {'params': list(model.layer2.parameters()) +
                   list(model.layer1.parameters()) +
                   list(model.conv1.parameters()) +
                   list(model.bn1.parameters()),
         'lr': base_lr / 27},
    ]

    return torch.optim.Adam(param_groups)

# Usage
optimizer = get_optimizer_with_discriminative_lr(model, base_lr=1e-3)
```

### Layer-wise Learning Rate Decay

```python
def get_layer_wise_lr_optimizer(model, base_lr=1e-3, decay=0.9):
    """
    Each layer gets lr = base_lr * (decay ^ layer_depth)
    Deeper = higher depth number = higher lr
    """
    param_groups = []
    num_layers = len(list(model.children()))

    for i, (name, child) in enumerate(model.named_children()):
        # Earlier layers get lower lr
        layer_lr = base_lr * (decay ** (num_layers - i - 1))
        param_groups.append({
            'params': child.parameters(),
            'lr': layer_lr,
            'name': name
        })
        print(f"{name}: lr = {layer_lr:.2e}")

    return torch.optim.Adam(param_groups)
```

---

## Practical Implementation

### Complete Fine-Tuning Pipeline

```python
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. Prepare data with appropriate transforms
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder('data/train', train_transform)
val_dataset = datasets.ImageFolder('data/val', val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

# 2. Load and modify pretrained model
def create_model(num_classes, freeze_backbone=True):
    model = models.resnet50(pretrained=True)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes)
    )

    return model

# 3. Training function
def train_model(model, train_loader, val_loader, num_epochs=10, device='cuda'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Only optimize unfrozen parameters
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )

    best_acc = 0

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = train_correct / len(train_loader.dataset)

        # Validation
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = val_correct / len(val_loader.dataset)
        scheduler.step(val_acc)

        print(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')

    return model

# 4. Run training
model = create_model(num_classes=10, freeze_backbone=True)
model = train_model(model, train_loader, val_loader)
```

### Two-Phase Training

```python
def two_phase_training(model, train_loader, val_loader, device='cuda'):
    """
    Phase 1: Train only classifier (frozen backbone)
    Phase 2: Fine-tune entire model (unfrozen, low lr)
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: Feature extraction
    print("Phase 1: Training classifier only")

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

    for epoch in range(5):
        train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = validate(model, val_loader, device)
        print(f"Phase 1 Epoch {epoch+1}: Val Acc = {val_acc:.4f}")

    # Phase 2: Fine-tuning
    print("\nPhase 2: Fine-tuning entire model")

    # Unfreeze all
    for param in model.parameters():
        param.requires_grad = True

    # Lower learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    for epoch in range(10):
        train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = validate(model, val_loader, device)
        print(f"Phase 2 Epoch {epoch+1}: Val Acc = {val_acc:.4f}")

    return model
```

---

## Best Practices

### Dataset Size Guidelines

```
Dataset Size         | Recommended Strategy
---------------------|------------------------------------------
< 1,000 images       | Feature extraction only (freeze backbone)
1,000 - 10,000       | Feature extraction + fine-tune last block
10,000 - 100,000     | Gradual unfreezing or discriminative lr
> 100,000            | Full fine-tuning (may train from scratch)
```

### Learning Rate Guidelines

```python
# Feature extraction (only classifier)
lr = 1e-3 to 1e-2  # Can use higher lr

# Fine-tuning (unfrozen backbone)
lr = 1e-5 to 1e-4  # Much lower lr to preserve features

# Discriminative learning rates
classifier_lr = 1e-3
backbone_lr = 1e-5
```

### Data Augmentation for Small Datasets

```python
# When dataset is small, heavy augmentation helps
heavy_augmentation = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),  # If appropriate for task
    transforms.RandomRotation(30),
    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.2
    ),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=5),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3),
])
```

### Avoiding Catastrophic Forgetting

```python
# 1. Use lower learning rate for pretrained layers
# 2. Freeze BatchNorm statistics
def freeze_bn(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()  # Don't update running stats
            for param in module.parameters():
                param.requires_grad = False

# 3. Use weight decay
optimizer = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)

# 4. Early stopping based on validation
```

---

## Common Patterns

### Different Backbones

```python
def load_backbone(name, num_classes, pretrained=True):
    """
    Factory for common backbones
    """
    if name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(512, num_classes)

    elif name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, num_classes)

    elif name == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)

    elif name == 'mobilenet_v2':
        model = models.mobilenet_v2(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)

    else:
        raise ValueError(f"Unknown backbone: {name}")

    return model
```

### Multi-Task Transfer Learning

```python
class MultiTaskModel(nn.Module):
    """
    One backbone, multiple task heads
    """
    def __init__(self, num_classes_task1, num_classes_task2):
        super().__init__()

        # Shared backbone
        backbone = models.resnet50(pretrained=True)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        # Freeze backbone
        for param in self.features.parameters():
            param.requires_grad = False

        # Task-specific heads
        self.head1 = nn.Linear(2048, num_classes_task1)
        self.head2 = nn.Linear(2048, num_classes_task2)

    def forward(self, x, task='task1'):
        features = self.features(x)
        features = features.flatten(1)

        if task == 'task1':
            return self.head1(features)
        else:
            return self.head2(features)
```

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core training concepts for fine-tuning
- [Optimization](../../deep-learning-core/reference/optimization.md) - Learning rate schedules and optimizers
- [Regularization](../../deep-learning-core/reference/regularization.md) - Preventing overfitting during fine-tuning

**Related Concepts**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loop patterns for fine-tuning
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization for large models
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluating fine-tuned models

**Advanced Topics**
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Transfer learning for NLP with transformers
- [HuggingFace Guide](../../transformers-llm/reference/huggingface_guide.md) - Transfer learning with HuggingFace models
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Using pretrained embeddings for retrieval

**Within This Skill**
- [CNN Architectures](cnn_architectures.md) - Available architectures for transfer learning
- [Image Preprocessing](image_preprocessing.md) - Preprocessing for pretrained models
- [MNIST Patterns](mnist_patterns.md) - Example of training from scratch
