# TensorBoard Complete Guide

> Visualize training metrics, model internals, embeddings, and hyperparameter sweeps with TensorBoard and SummaryWriter.

## Table of Contents
1. [TensorBoard Setup](#tensorboard-setup)
2. [Scalar Logging](#scalar-logging)
3. [Image Logging](#image-logging)
4. [Histogram Logging](#histogram-logging)
5. [Embedding Projector](#embedding-projector)
6. [Hyperparameter Dashboard](#hyperparameter-dashboard)
7. [Custom Scalars and Layouts](#custom-scalars-and-layouts)
8. [Integration with PyTorch Lightning](#integration-with-pytorch-lightning)
9. [Integration with HuggingFace](#integration-with-huggingface)
10. [Tips and Best Practices](#tips-and-best-practices)

---

## TensorBoard Setup

### Installation and Launch

```python
# Install
# pip install tensorboard

# In Python
from torch.utils.tensorboard import SummaryWriter

# Create a writer (logs go to runs/ directory by default)
writer = SummaryWriter("runs/experiment-1")

# Or with a timestamp for automatic naming
from datetime import datetime
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
writer = SummaryWriter(f"runs/resnet50_{timestamp}")
```

```
# Launch TensorBoard (from command line)
tensorboard --logdir=runs --port=6006

# Compare multiple experiments
tensorboard --logdir=runs --port=6006
# Then select experiments in the UI

# Launch in a Jupyter notebook
%load_ext tensorboard
%tensorboard --logdir=runs
```

### Writer Lifecycle

```python
# Always close the writer when done
writer = SummaryWriter("runs/my-experiment")

try:
    # ... training code ...
    pass
finally:
    writer.close()

# Or use a context manager pattern
# (SummaryWriter does not natively support 'with', so use try/finally)
```

---

## Scalar Logging

### Training and Validation Loss

```python
from torch.utils.tensorboard import SummaryWriter
import torch
import torch.nn as nn

writer = SummaryWriter("runs/training-demo")

model = nn.Linear(10, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

for epoch in range(100):
    # Training
    model.train()
    train_loss = 0.0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            output = model(batch_x)
            val_loss += criterion(output, batch_y).item()
    val_loss /= len(val_loader)

    # Log scalars
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

writer.close()
```

### Multiple Scalars on One Chart

```python
# Use add_scalars to plot multiple lines on a single chart
for epoch in range(100):
    train_loss, val_loss = train_one_epoch(...)

    writer.add_scalars("Loss/compare", {
        "train": train_loss,
        "validation": val_loss,
    }, epoch)

    writer.add_scalars("Accuracy/compare", {
        "train": train_acc,
        "validation": val_acc,
    }, epoch)
```

### Classification Metrics

```python
from sklearn.metrics import precision_score, recall_score, f1_score

for epoch in range(num_epochs):
    # After evaluation on validation set
    all_preds, all_labels = evaluate(model, val_loader)

    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")
    f1 = f1_score(all_labels, all_preds, average="macro")

    writer.add_scalar("Metrics/precision", precision, epoch)
    writer.add_scalar("Metrics/recall", recall, epoch)
    writer.add_scalar("Metrics/f1", f1, epoch)
```

---

## Image Logging

### Single Images

```python
import torchvision

# Log a single image
img = train_dataset[0][0]  # First sample
writer.add_image("Sample/first_image", img, 0)

# Log with a specific data format
# Default expects (C, H, W). For (H, W, C):
writer.add_image("Sample/hwc_image", img_hwc, 0, dataformats="HWC")
```

### Image Grids

```python
# Log a grid of images (great for visualizing batches)
images, labels = next(iter(train_loader))

# Create a grid
grid = torchvision.utils.make_grid(images[:16], nrow=4, normalize=True)
writer.add_image("Training/batch_grid", grid, epoch)

# Log predictions vs ground truth
def log_predictions(model, data_loader, writer, epoch, num_images=8):
    """Log model predictions alongside ground truth."""
    model.eval()
    images, labels = next(iter(data_loader))
    with torch.no_grad():
        outputs = model(images.to(device))
        preds = outputs.argmax(dim=1)

    # Create annotated grid
    fig, axes = plt.subplots(2, num_images // 2, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        if i < num_images:
            ax.imshow(images[i].permute(1, 2, 0).cpu())
            color = "green" if preds[i] == labels[i] else "red"
            ax.set_title(f"Pred: {preds[i].item()}\nTrue: {labels[i].item()}", color=color)
            ax.axis("off")

    writer.add_figure("Predictions/samples", fig, epoch)
    plt.close(fig)
```

### Generated Images (GANs, Autoencoders)

```python
# Log generated or reconstructed images
def log_reconstructions(autoencoder, data_loader, writer, epoch):
    autoencoder.eval()
    images, _ = next(iter(data_loader))
    with torch.no_grad():
        reconstructed = autoencoder(images.to(device)).cpu()

    # Side by side: original and reconstruction
    comparison = torch.cat([images[:8], reconstructed[:8]])
    grid = torchvision.utils.make_grid(comparison, nrow=8, normalize=True)
    writer.add_image("Autoencoder/reconstruction", grid, epoch)
```

---

## Histogram Logging

### Weight and Gradient Distributions

```python
def log_model_histograms(model, writer, epoch):
    """Log weight and gradient distributions for all layers."""
    for name, param in model.named_parameters():
        # Log weight distributions
        writer.add_histogram(f"Weights/{name}", param.data, epoch)

        # Log gradient distributions (only if gradients exist)
        if param.grad is not None:
            writer.add_histogram(f"Gradients/{name}", param.grad, epoch)

# Call after each epoch (or every N steps)
for epoch in range(num_epochs):
    train_one_epoch(model, optimizer, ...)
    log_model_histograms(model, writer, epoch)
```

### Activation Distributions

```python
# Use hooks to capture intermediate activations
activation_store = {}

def get_activation_hook(name):
    def hook(module, input, output):
        activation_store[name] = output.detach()
    return hook

# Register hooks
model.layer1.register_forward_hook(get_activation_hook("layer1"))
model.layer2.register_forward_hook(get_activation_hook("layer2"))
model.layer3.register_forward_hook(get_activation_hook("layer3"))

# After forward pass, log activations
for epoch in range(num_epochs):
    output = model(sample_batch)

    for name, activation in activation_store.items():
        writer.add_histogram(f"Activations/{name}", activation, epoch)
```

### Monitoring Training Health

```python
def log_training_health(model, writer, step):
    """Monitor gradient health to detect vanishing/exploding gradients."""
    total_norm = 0.0
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2).item()
            total_norm += param_norm ** 2

            # Log per-layer gradient norms
            writer.add_scalar(f"GradNorm/{name}", param_norm, step)

    total_norm = total_norm ** 0.5
    writer.add_scalar("GradNorm/total", total_norm, step)

    # Alert conditions (visible in TensorBoard)
    if total_norm > 100:
        writer.add_text("Alerts", f"Step {step}: Exploding gradients! Norm={total_norm:.2f}", step)
    elif total_norm < 1e-7:
        writer.add_text("Alerts", f"Step {step}: Vanishing gradients! Norm={total_norm:.2e}", step)
```

---

## Embedding Projector

### Visualizing Embeddings with t-SNE / PCA

```python
import torch
import torchvision

def log_embeddings(model, data_loader, writer, num_samples=1000):
    """Log embeddings for TensorBoard's Embedding Projector."""
    model.eval()
    all_features = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for images, labels in data_loader:
            # Get features from penultimate layer
            features = model.feature_extractor(images.to(device))
            all_features.append(features.cpu())
            all_labels.append(labels)
            all_images.append(images)

            if sum(f.shape[0] for f in all_features) >= num_samples:
                break

    # Concatenate
    features = torch.cat(all_features)[:num_samples]
    labels = torch.cat(all_labels)[:num_samples]
    images = torch.cat(all_images)[:num_samples]

    # Log to TensorBoard
    writer.add_embedding(
        features,
        metadata=labels.tolist(),        # Labels for coloring
        label_img=images,                 # Thumbnail images
        global_step=0,
        tag="feature_embeddings"
    )

# Usage
log_embeddings(model, test_loader, writer)
writer.close()

# Then open TensorBoard and go to the "Projector" tab
# Select t-SNE or PCA visualization
# Points are colored by label, hover to see thumbnail
```

### Word Embeddings Visualization

```python
def log_word_embeddings(embedding_layer, vocab, writer, num_words=500):
    """Visualize word embeddings in TensorBoard Projector."""
    # Get embedding weights
    weights = embedding_layer.weight.data[:num_words]

    # Get corresponding words
    idx_to_word = {v: k for k, v in vocab.items()}
    metadata = [idx_to_word.get(i, f"UNK_{i}") for i in range(num_words)]

    writer.add_embedding(
        weights,
        metadata=metadata,
        tag="word_embeddings"
    )

# Usage with a language model
log_word_embeddings(model.embedding, tokenizer.vocab, writer)
```

---

## Hyperparameter Dashboard

### Logging Hyperparameters and Results

```python
from torch.utils.tensorboard.summary import hparams

def log_hparams(writer, hparam_dict, metric_dict):
    """Log hyperparameters and their associated metrics."""
    writer.add_hparams(
        hparam_dict=hparam_dict,
        metric_dict=metric_dict
    )

# Example: Log results from a hyperparameter search
configs = [
    {"lr": 0.001, "batch_size": 32, "dropout": 0.1},
    {"lr": 0.01,  "batch_size": 64, "dropout": 0.3},
    {"lr": 0.0001, "batch_size": 16, "dropout": 0.5},
]

for i, config in enumerate(configs):
    # Train model with config
    val_acc, val_loss = train_and_evaluate(config)

    # Each hyperparameter trial gets its own writer
    trial_writer = SummaryWriter(f"runs/hparam_search/trial_{i}")

    trial_writer.add_hparams(
        hparam_dict=config,
        metric_dict={
            "hparam/accuracy": val_acc,
            "hparam/loss": val_loss,
        }
    )
    trial_writer.close()
```

### Complete Hyperparameter Search with Logging

```python
import itertools

def hparam_search_with_tensorboard(search_space, train_fn):
    """Run hyperparameter search and log everything to TensorBoard."""

    # Generate all combinations (or sample randomly)
    keys = search_space.keys()
    values = search_space.values()
    combinations = list(itertools.product(*values))

    for i, combo in enumerate(combinations):
        config = dict(zip(keys, combo))
        run_name = "_".join(f"{k}={v}" for k, v in config.items())
        writer = SummaryWriter(f"runs/hparam_search/{run_name}")

        # Train and log metrics per epoch
        for epoch in range(config.get("epochs", 20)):
            metrics = train_fn(config, epoch)
            writer.add_scalar("Loss/train", metrics["train_loss"], epoch)
            writer.add_scalar("Loss/val", metrics["val_loss"], epoch)
            writer.add_scalar("Accuracy/val", metrics["val_acc"], epoch)

        # Log final hparams
        writer.add_hparams(
            hparam_dict={k: v for k, v in config.items() if k != "epochs"},
            metric_dict={
                "hparam/best_accuracy": metrics["val_acc"],
                "hparam/final_loss": metrics["val_loss"],
            }
        )
        writer.close()

# Usage
search_space = {
    "lr": [0.001, 0.01, 0.1],
    "batch_size": [32, 64],
    "dropout": [0.1, 0.3, 0.5],
}
hparam_search_with_tensorboard(search_space, my_train_function)
```

---

## Custom Scalars and Layouts

### Custom Layout

```python
from torch.utils.tensorboard import SummaryWriter
from tensorboard.plugins.custom_scalar import layout_pb2

# Define a custom layout for organized dashboards
layout = layout_pb2.Layout(
    category=[
        layout_pb2.Category(
            title="Training Overview",
            chart=[
                layout_pb2.Chart(
                    title="Losses",
                    multiline=layout_pb2.MultilineChartContent(
                        tag=[r"Loss/train", r"Loss/val"]
                    )
                ),
                layout_pb2.Chart(
                    title="Learning Rate",
                    multiline=layout_pb2.MultilineChartContent(
                        tag=[r"Learning_Rate"]
                    )
                ),
            ]
        ),
        layout_pb2.Category(
            title="Model Health",
            chart=[
                layout_pb2.Chart(
                    title="Gradient Norms",
                    multiline=layout_pb2.MultilineChartContent(
                        tag=[r"GradNorm/.*"]
                    )
                ),
            ]
        ),
    ]
)

writer = SummaryWriter("runs/custom-layout")
writer.add_custom_scalars(layout)
```

### Text and Markdown Logging

```python
# Log text notes during training
writer.add_text("Experiment/config", str(config), 0)
writer.add_text("Experiment/notes", "Baseline model with standard augmentation", 0)

# Log formatted markdown
md_text = """
### Training Configuration
| Parameter | Value |
|-----------|-------|
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Architecture | ResNet50 |
"""
writer.add_text("Experiment/details", md_text, 0)
```

---

## Integration with PyTorch Lightning

### Built-in TensorBoard Logger

```python
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger

# Create TensorBoard logger
tb_logger = TensorBoardLogger(
    save_dir="lightning_logs",
    name="my_experiment",
    version="v1"
)

# Use in Trainer
trainer = Trainer(
    max_epochs=50,
    logger=tb_logger,
    log_every_n_steps=10
)

trainer.fit(model, train_loader, val_loader)
```

### Logging Inside LightningModule

```python
import pytorch_lightning as pl

class MyModel(pl.LightningModule):
    def __init__(self, lr=0.001):
        super().__init__()
        self.save_hyperparameters()  # Auto-logs all __init__ params
        self.model = nn.Sequential(...)
        self.criterion = nn.CrossEntropyLoss()

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.model(x)
        loss = self.criterion(logits, y)

        # Automatic TensorBoard logging
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/accuracy", accuracy, prog_bar=True)

        # Log images periodically
        if batch_idx % 100 == 0:
            grid = torchvision.utils.make_grid(x[:8])
            self.logger.experiment.add_image("train/samples", grid, self.global_step)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.model(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()

        self.log("val/loss", loss)
        self.log("val/accuracy", acc)

    def on_epoch_end(self):
        # Log weight histograms
        for name, param in self.named_parameters():
            self.logger.experiment.add_histogram(name, param, self.current_epoch)
```

---

## Integration with HuggingFace

### Transformers Trainer with TensorBoard

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    logging_dir="./runs/huggingface",     # TensorBoard log directory
    logging_steps=50,                      # Log every 50 steps
    logging_strategy="steps",
    evaluation_strategy="epoch",
    report_to="tensorboard",               # Enable TensorBoard
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

trainer.train()

# TensorBoard logs are in ./runs/huggingface
# Launch: tensorboard --logdir=./runs/huggingface
```

### Custom Callback for Extra Logging

```python
from transformers import TrainerCallback

class TensorBoardCallback(TrainerCallback):
    """Custom callback for additional TensorBoard logging."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if state.is_world_process_zero and metrics:
            # Access the TensorBoard writer
            tb_writer = state.log_history

            # Log custom metrics
            print(f"Step {state.global_step}: {metrics}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            # Additional processing of logged values
            pass
```

---

## Tips and Best Practices

### Organizing Runs for Comparison

```python
# Name runs consistently for easy filtering
# Pattern: {model}_{dataset}_{key_hparams}_{timestamp}

import os
from datetime import datetime

def create_writer(model_name, dataset, hparams):
    """Create a descriptively named SummaryWriter."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hparam_str = f"lr{hparams['lr']}_bs{hparams['batch_size']}"
    run_name = f"{model_name}_{dataset}_{hparam_str}_{timestamp}"
    return SummaryWriter(os.path.join("runs", run_name))

# Usage
writer = create_writer("resnet50", "cifar10", {"lr": 0.001, "batch_size": 32})
```

### Performance Tips

```python
# 1. Flush periodically (don't wait for close)
writer.flush()  # Force write to disk

# 2. Don't log too frequently (slows training)
if step % 100 == 0:  # Every 100 steps, not every step
    writer.add_scalar("Loss/train", loss.item(), step)

# 3. Detach tensors before logging (prevent memory leak)
writer.add_scalar("Loss/train", loss.detach().item(), step)

# 4. Use global_step consistently
#    Either use epoch or batch step, not both inconsistently
global_step = epoch * len(train_loader) + batch_idx
writer.add_scalar("Loss/train", loss.item(), global_step)
```

### Comparing Experiments

```
# Compare specific runs (from command line)
tensorboard --logdir_spec=baseline:runs/resnet50_baseline,augmented:runs/resnet50_augmented

# Use regex filtering in the TensorBoard UI
# In the "Runs" sidebar, type a regex pattern like "resnet.*lr0.001"
# to filter and compare only matching runs
```

### Common Pitfalls

```
1. Forgetting writer.close()
   - Data may not be flushed to disk
   - Fix: Use try/finally pattern

2. Logging raw tensors instead of .item()
   - Memory leak: keeps entire computation graph
   - Fix: Always use tensor.item() for scalars

3. Inconsistent global_step
   - Charts look wrong with jumping x-axis
   - Fix: Use a single counter (step or epoch)

4. Too many runs in one directory
   - TensorBoard UI becomes slow and cluttered
   - Fix: Use subdirectories per experiment group

5. Not normalizing images before logging
   - Images appear all black or all white
   - Fix: Use normalize=True in make_grid, or scale to [0,1]
```

---

## See Also

**Related Concepts**
- [Experiment Tracking](./experiment_tracking.md) - MLflow and W&B as alternatives to TensorBoard for experiment management
- [Hyperparameter Tuning](./hyperparameter_tuning.md) - Generate runs for TensorBoard comparison via Optuna or Ray Tune
- [Model Registry](./model_registry.md) - After identifying the best run in TensorBoard, register it for deployment

**Prerequisites**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - The training loops that generate metrics for TensorBoard
- [Optimization](../../deep-learning-core/reference/optimization.md) - Understanding the loss curves and learning rate schedules you are visualizing
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - Detaching tensors before logging to avoid memory leaks
