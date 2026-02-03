# Experiment Tracking - Complete Guide

> Track, compare, and reproduce ML experiments with MLflow, Weights & Biases, and best practices.

## Table of Contents
1. [Why Experiment Tracking](#why-experiment-tracking)
2. [MLflow Setup and Usage](#mlflow-setup-and-usage)
3. [Weights and Biases (W&B)](#weights-and-biases-wb)
4. [Platform Comparison](#platform-comparison)
5. [Logging Best Practices](#logging-best-practices)
6. [Organizing Experiments](#organizing-experiments)
7. [Comparing Runs and Reproducing Experiments](#comparing-runs-and-reproducing-experiments)

---

## Why Experiment Tracking

```
Problem: You train dozens of models with different hyperparameters.
Three weeks later, you need to find which configuration gave the best result.

Without tracking:
  "I think I used lr=0.001... or was it 0.0001?"
  "Which dataset version did I use?"
  "Where did I save that checkpoint?"

With tracking:
  Every run is logged: params, metrics, artifacts, code version, environment.
  Full reproducibility. Instant comparison. No guesswork.
```

### What to Track

| Category | Examples |
|----------|----------|
| **Hyperparameters** | learning_rate, batch_size, num_layers, dropout |
| **Metrics** | train_loss, val_loss, accuracy, F1, AUC |
| **Artifacts** | model checkpoints, plots, confusion matrices |
| **Environment** | Python version, package versions, GPU type |
| **Data** | Dataset version, split ratios, preprocessing steps |
| **Code** | Git commit hash, branch, diff |

---

## MLflow Setup and Usage

### Installation and Setup

```python
# Install
# pip install mlflow

import mlflow
import mlflow.pytorch  # or mlflow.sklearn, mlflow.tensorflow

# Set tracking URI (local file store by default)
mlflow.set_tracking_uri("file:///path/to/mlruns")

# Or use a remote tracking server
# mlflow.set_tracking_uri("http://localhost:5000")
```

### Creating Experiments and Runs

```python
# Create or set an experiment
mlflow.set_experiment("image-classification-resnet")

# Start a run
with mlflow.start_run(run_name="resnet50-lr0.001"):
    # Log hyperparameters
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("optimizer", "AdamW")
    mlflow.log_param("epochs", 50)

    # Log multiple params at once
    mlflow.log_params({
        "model_arch": "ResNet50",
        "weight_decay": 0.01,
        "scheduler": "CosineAnnealing"
    })

    # Training loop
    for epoch in range(50):
        train_loss, val_loss, val_acc = train_one_epoch(model, ...)

        # Log metrics (step parameter for tracking over time)
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_loss", val_loss, step=epoch)
        mlflow.log_metric("val_accuracy", val_acc, step=epoch)

    # Log final metrics
    mlflow.log_metric("best_val_accuracy", best_acc)

    # Log artifacts (files)
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact("training_curves.png")

    # Log the model
    mlflow.pytorch.log_model(model, "model")
```

### MLflow Autologging

```python
# Automatic logging for supported frameworks
mlflow.pytorch.autolog()   # PyTorch Lightning
mlflow.sklearn.autolog()   # scikit-learn
mlflow.tensorflow.autolog()  # TensorFlow/Keras

# Example with scikit-learn
from sklearn.ensemble import RandomForestClassifier

mlflow.sklearn.autolog()

with mlflow.start_run():
    clf = RandomForestClassifier(n_estimators=100, max_depth=5)
    clf.fit(X_train, y_train)
    # Automatically logs: params, metrics, model, feature importances
```

### MLflow Model Registry

```python
# Register a model from a run
result = mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name="production-classifier"
)

# Load a registered model by version
model = mlflow.pyfunc.load_model("models:/production-classifier/1")

# Load by stage
model = mlflow.pyfunc.load_model("models:/production-classifier/Production")

# Transition model stage
from mlflow.tracking import MlflowClient
client = MlflowClient()
client.transition_model_version_stage(
    name="production-classifier",
    version=3,
    stage="Production"  # "Staging", "Production", "Archived"
)
```

### Launching MLflow UI

```
# Start the tracking UI (from command line)
mlflow ui --port 5000

# With a specific backend store
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --port 5000
```

---

## Weights and Biases (W&B)

### Setup and Initialization

```python
# Install
# pip install wandb

import wandb

# Login (one-time setup)
# wandb.login(key="YOUR_API_KEY")

# Initialize a run
run = wandb.init(
    project="image-classification",
    name="resnet50-experiment-1",
    config={
        "learning_rate": 0.001,
        "batch_size": 32,
        "architecture": "ResNet50",
        "epochs": 50,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
    },
    tags=["baseline", "resnet"],
    notes="First baseline run with ResNet50 on CIFAR-10"
)
```

### Logging Metrics and Media

```python
# Log metrics during training
for epoch in range(config["epochs"]):
    train_loss, val_loss, val_acc = train_one_epoch(model, ...)

    wandb.log({
        "train/loss": train_loss,
        "val/loss": val_loss,
        "val/accuracy": val_acc,
        "epoch": epoch,
        "learning_rate": scheduler.get_last_lr()[0]
    })

# Log images
wandb.log({
    "predictions": wandb.Image(img, caption="Sample prediction"),
    "confusion_matrix": wandb.plot.confusion_matrix(
        y_true=labels, preds=predictions, class_names=class_names
    )
})

# Log tables for detailed analysis
table = wandb.Table(columns=["image", "prediction", "ground_truth", "confidence"])
for img, pred, gt, conf in zip(images, preds, gts, confs):
    table.add_data(wandb.Image(img), pred, gt, conf)
wandb.log({"prediction_table": table})
```

### W&B Sweeps (Hyperparameter Search)

```python
# Define sweep configuration
sweep_config = {
    "method": "bayes",  # "grid", "random", "bayes"
    "metric": {"name": "val/accuracy", "goal": "maximize"},
    "parameters": {
        "learning_rate": {"min": 1e-5, "max": 1e-2, "distribution": "log_uniform_values"},
        "batch_size": {"values": [16, 32, 64, 128]},
        "dropout": {"min": 0.1, "max": 0.5},
        "optimizer": {"values": ["adam", "adamw", "sgd"]},
    }
}

# Create the sweep
sweep_id = wandb.sweep(sweep_config, project="image-classification")

# Define training function
def train_sweep():
    run = wandb.init()
    config = wandb.config

    model = build_model(dropout=config.dropout)
    optimizer = get_optimizer(config.optimizer, model, config.learning_rate)

    for epoch in range(20):
        train_loss, val_acc = train_one_epoch(model, optimizer, ...)
        wandb.log({"train/loss": train_loss, "val/accuracy": val_acc})

    wandb.finish()

# Launch the sweep agent
wandb.agent(sweep_id, function=train_sweep, count=50)
```

### W&B Artifacts (Data and Model Versioning)

```python
# Log a dataset artifact
artifact = wandb.Artifact("cifar10-processed", type="dataset")
artifact.add_dir("./data/processed/")
wandb.log_artifact(artifact)

# Log a model artifact
model_artifact = wandb.Artifact("resnet50-trained", type="model")
model_artifact.add_file("model.pt")
wandb.log_artifact(model_artifact)

# Use an artifact in a new run
run = wandb.init(project="image-classification")
artifact = run.use_artifact("cifar10-processed:v2")
data_dir = artifact.download()
```

---

## Platform Comparison

```
Feature             | MLflow          | W&B              | Neptune
--------------------|-----------------|------------------|-----------------
Hosting             | Self-hosted/    | Cloud (free      | Cloud (free
                    | managed         | tier available)  | tier available)
Setup Complexity    | Medium          | Easy             | Easy
UI Quality          | Good            | Excellent        | Excellent
Collaboration       | Basic           | Strong           | Strong
Model Registry      | Built-in        | Built-in         | Via metadata
Hyperparameter      | Manual          | Sweeps (built-in)| Via integrations
  Search            |                 |                  |
Autologging         | Yes (many       | Yes (many        | Yes (many
                    | frameworks)     | frameworks)      | frameworks)
Offline Support     | Yes (default)   | Yes (offline     | Limited
                    |                 | mode)            |
Cost                | Free (OSS)      | Free/Paid tiers  | Free/Paid tiers
Best For            | Enterprise,     | Research teams,  | ML teams,
                    | on-prem         | fast iteration   | production
```

### When to Choose Each

```
Decision Tree:
|
+-- Need full control / on-premise?
|   --> MLflow (self-hosted, open source)
|
+-- Want beautiful UI + easy collaboration?
|   --> W&B (best visualization, team features)
|
+-- Need deep integration with CI/CD?
|   --> Neptune or MLflow (better API flexibility)
|
+-- Budget-conscious / academic?
|   --> W&B free tier or MLflow (fully free)
|
+-- Just starting out / quick experiments?
|   --> W&B (fastest setup, best onboarding)
```

---

## Logging Best Practices

### Structure Your Metric Names

```python
# BAD: Flat, ambiguous names
wandb.log({"loss": 0.5, "acc": 0.9})

# GOOD: Hierarchical, clear names
wandb.log({
    "train/loss": 0.5,
    "train/accuracy": 0.92,
    "val/loss": 0.7,
    "val/accuracy": 0.88,
    "lr/current": 0.001,
    "system/gpu_memory_mb": 4096,
})
```

### Log System and Environment Info

```python
import torch
import platform
import subprocess

def log_environment(run):
    """Log environment details for reproducibility."""
    env_info = {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "num_gpus": torch.cuda.device_count(),
    }

    # Log as params (MLflow) or config (W&B)
    mlflow.log_params(env_info)
    # or: wandb.config.update(env_info)

    # Log git hash for code versioning
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip()
        mlflow.log_param("git_commit", git_hash)
    except Exception:
        pass
```

### Checkpoint Logging Pattern

```python
def save_checkpoint(model, optimizer, epoch, val_loss, run_id):
    """Save and log a training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }

    path = f"checkpoints/checkpoint_epoch_{epoch}.pt"
    torch.save(checkpoint, path)

    # Log to MLflow
    mlflow.log_artifact(path)

    # Or log to W&B
    artifact = wandb.Artifact(f"checkpoint-{run_id}", type="model")
    artifact.add_file(path)
    wandb.log_artifact(artifact)
```

---

## Organizing Experiments

### Project Structure

```
Recommended hierarchy:

Project (e.g., "image-classification")
├── Experiment Group: "architecture-search"
│   ├── Run: resnet18-baseline
│   ├── Run: resnet50-baseline
│   └── Run: efficientnet-b0
├── Experiment Group: "augmentation-ablation"
│   ├── Run: no-augmentation
│   ├── Run: basic-augmentation
│   └── Run: heavy-augmentation
└── Experiment Group: "final-tuning"
    ├── Run: best-model-lr-sweep
    └── Run: best-model-final
```

### Tagging Strategy

```python
# Use tags to organize and filter runs
wandb.init(
    project="image-classification",
    tags=["resnet50", "augmented", "lr-sweep", "v2-dataset"]
)

# MLflow equivalent
mlflow.set_tag("model_family", "resnet")
mlflow.set_tag("experiment_phase", "hyperparameter_search")
mlflow.set_tag("dataset_version", "v2")
```

---

## Comparing Runs and Reproducing Experiments

### Programmatic Run Comparison (MLflow)

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Search for runs
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.val_accuracy > 0.9",
    order_by=["metrics.val_accuracy DESC"],
    max_results=10
)

# Compare top runs
for run in runs:
    print(f"Run: {run.info.run_id[:8]}")
    print(f"  Accuracy: {run.data.metrics['val_accuracy']:.4f}")
    print(f"  LR: {run.data.params['learning_rate']}")
    print(f"  Batch Size: {run.data.params['batch_size']}")
    print()
```

### Reproducing an Experiment

```python
def reproduce_run(run_id):
    """Load all parameters from a previous run and recreate the experiment."""
    client = MlflowClient()
    run = client.get_run(run_id)

    # Extract config
    params = run.data.params
    config = {
        "learning_rate": float(params["learning_rate"]),
        "batch_size": int(params["batch_size"]),
        "epochs": int(params["epochs"]),
        "model_arch": params["model_arch"],
    }

    # Reload the model artifact
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")

    return config, model

# Usage
config, trained_model = reproduce_run("abc123def456")
```

### W&B Run Resumption

```python
# Resume a crashed or paused run
run = wandb.init(
    project="image-classification",
    id="previous_run_id",
    resume="must"  # "allow", "must", "never"
)

# The run continues from where it left off
# All previous logs are preserved
```

---

## See Also

**Related Concepts**
- [Hyperparameter Tuning](./hyperparameter_tuning.md) - Systematic search strategies (Optuna, Ray Tune) that integrate with experiment trackers
- [Model Registry](./model_registry.md) - Model versioning and deployment lifecycle management with MLflow Registry
- [TensorBoard Guide](./tensorboard_guide.md) - Built-in PyTorch visualization for training metrics and model internals

**Prerequisites**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - PyTorch training loop patterns that generate the metrics to track
- [Optimization](../../deep-learning-core/reference/optimization.md) - Understanding optimizers and schedulers being logged
