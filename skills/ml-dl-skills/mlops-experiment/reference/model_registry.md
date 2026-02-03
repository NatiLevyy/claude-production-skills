# Model Registry and Versioning

> Manage model lifecycle from training to production: versioning, stage transitions, serving, A/B testing, and data versioning with DVC.

## Table of Contents
1. [Why Model Registry](#why-model-registry)
2. [MLflow Model Registry](#mlflow-model-registry)
3. [Model Versioning Strategies](#model-versioning-strategies)
4. [Model Signatures and Input Examples](#model-signatures-and-input-examples)
5. [Model Serving Patterns](#model-serving-patterns)
6. [A/B Testing Models](#ab-testing-models)
7. [Rollback Strategies](#rollback-strategies)
8. [DVC for Data Versioning](#dvc-for-data-versioning)
9. [Model Metadata and Lineage](#model-metadata-and-lineage)

---

## Why Model Registry

```
Problem: Your team has trained hundreds of models.
Which model is in production? Which one should replace it?
Who trained it? On what data? Can you roll back if it fails?

Model Registry solves this:
- Central catalog of all models
- Version tracking (v1, v2, v3...)
- Stage management (Staging -> Production -> Archived)
- Full lineage (who, when, what data, what code)
- One-click rollback
```

### Model Lifecycle

```
Training -> Registration -> Staging -> Production -> Archived

      [Experiment]     [Registry]     [Serving]
      +-----------+   +-----------+   +-----------+
      | Train     |-->| Register  |-->| Deploy    |
      | Evaluate  |   | Version   |   | Monitor   |
      | Compare   |   | Stage     |   | Rollback  |
      +-----------+   +-----------+   +-----------+
```

---

## MLflow Model Registry

### Registering a Model

```python
import mlflow
import mlflow.pytorch

# Method 1: Register during logging
with mlflow.start_run() as run:
    # Train model...
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name="text-classifier"  # Auto-registers
    )

# Method 2: Register after logging
result = mlflow.register_model(
    model_uri=f"runs:/{run.info.run_id}/model",
    name="text-classifier"
)
print(f"Version: {result.version}")  # Auto-incremented: 1, 2, 3...
```

### Stage Transitions

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# View all versions of a model
for mv in client.search_model_versions("name='text-classifier'"):
    print(f"Version: {mv.version}, Stage: {mv.current_stage}")

# Transition to Staging (for testing)
client.transition_model_version_stage(
    name="text-classifier",
    version=3,
    stage="Staging",
    archive_existing_versions=False
)

# Promote to Production (after validation)
client.transition_model_version_stage(
    name="text-classifier",
    version=3,
    stage="Production",
    archive_existing_versions=True  # Archive previous Production version
)

# Archive old version
client.transition_model_version_stage(
    name="text-classifier",
    version=1,
    stage="Archived"
)
```

### Loading Models by Stage

```python
import mlflow.pyfunc

# Load the Production model
model = mlflow.pyfunc.load_model("models:/text-classifier/Production")

# Load a specific version
model_v2 = mlflow.pyfunc.load_model("models:/text-classifier/2")

# Load the Staging model for comparison
staging_model = mlflow.pyfunc.load_model("models:/text-classifier/Staging")

# Use the model for prediction
predictions = model.predict(input_data)
```

### Adding Descriptions and Tags

```python
client = MlflowClient()

# Add model description
client.update_registered_model(
    name="text-classifier",
    description="BERT-based text classifier for customer support ticket routing."
)

# Add version description
client.update_model_version(
    name="text-classifier",
    version=3,
    description="Trained on v2 dataset with augmentation. F1: 0.94"
)

# Tag a model version
client.set_model_version_tag(
    name="text-classifier",
    version=3,
    key="validation_f1",
    value="0.94"
)
client.set_model_version_tag(
    name="text-classifier",
    version=3,
    key="training_dataset",
    value="support-tickets-v2"
)
```

---

## Model Versioning Strategies

### Semantic Versioning for Models

```
Borrowed from software versioning:

MAJOR.MINOR.PATCH
  |     |     |
  |     |     +-- Bug fix / retraining on same data
  |     +-------- New features / new data added
  +-------------- Architecture change / breaking API change

Examples:
  v1.0.0 - Initial BERT classifier
  v1.1.0 - Retrained with augmented data
  v1.1.1 - Fixed tokenizer bug, retrained
  v2.0.0 - Switched to RoBERTa architecture
```

### Naming Conventions

```python
# Recommended naming scheme
model_names = {
    # {task}-{architecture}-{version}
    "ticket-classifier-bert-v1": "First production model",
    "ticket-classifier-bert-v2": "Retrained with more data",
    "ticket-classifier-roberta-v1": "Architecture upgrade",

    # Or by domain
    "nlp/ticket-classifier": "Version managed by registry",
    "vision/product-detector": "Version managed by registry",
}
```

### Checkpoint vs Release Versioning

```python
import torch

def save_versioned_model(model, version, metadata):
    """Save a model with explicit version metadata."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "version": version,
        "architecture": model.__class__.__name__,
        "created_at": datetime.now().isoformat(),
        "metadata": metadata,
    }

    path = f"models/{version}/model.pt"
    torch.save(checkpoint, path)

    # Register with MLflow
    with mlflow.start_run():
        mlflow.pytorch.log_model(model, "model")
        mlflow.log_params(metadata)
        mlflow.register_model(
            f"runs:/{mlflow.active_run().info.run_id}/model",
            "text-classifier"
        )

# Usage
save_versioned_model(model, "v1.2.0", {
    "dataset": "support-tickets-v2",
    "f1_score": 0.94,
    "training_epochs": 10,
})
```

---

## Model Signatures and Input Examples

### MLflow Model Signatures

```python
from mlflow.models.signature import ModelSignature, infer_signature
from mlflow.types.schema import Schema, ColSpec, TensorSpec
import numpy as np

# Method 1: Infer signature from data
signature = infer_signature(X_train, model.predict(X_train))

# Method 2: Define explicitly for tabular data
input_schema = Schema([
    ColSpec("double", "feature_1"),
    ColSpec("double", "feature_2"),
    ColSpec("string", "category"),
])
output_schema = Schema([ColSpec("long", "prediction")])
signature = ModelSignature(inputs=input_schema, outputs=output_schema)

# Method 3: Define for tensor data (deep learning)
input_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 3, 224, 224))])
output_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 1000))])
signature = ModelSignature(inputs=input_schema, outputs=output_schema)

# Log model with signature
with mlflow.start_run():
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=X_train[:5],  # Sample inputs for documentation
        registered_model_name="image-classifier"
    )
```

### Input Validation

```python
# When loading a model with a signature, MLflow validates inputs
model = mlflow.pyfunc.load_model("models:/image-classifier/Production")

# This will raise an error if input doesn't match signature
try:
    predictions = model.predict(wrong_shaped_input)
except mlflow.exceptions.MlflowException as e:
    print(f"Input validation failed: {e}")
```

---

## Model Serving Patterns

### Local Serving with MLflow

```
# Serve a model as a REST API (from command line)
mlflow models serve -m "models:/text-classifier/Production" --port 5001

# Test the endpoint
curl -X POST http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [{"text": "My order has not arrived"}]}'
```

### FastAPI Model Server

```python
from fastapi import FastAPI
import mlflow.pyfunc
import numpy as np

app = FastAPI()

# Load model at startup
model = mlflow.pyfunc.load_model("models:/text-classifier/Production")

@app.post("/predict")
async def predict(request: dict):
    """Run inference on input data."""
    inputs = np.array(request["features"])
    predictions = model.predict(inputs)

    return {
        "predictions": predictions.tolist(),
        "model_version": "Production",
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "model": "text-classifier"}
```

### Docker Deployment

```dockerfile
# Dockerfile for model serving
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy model artifact
COPY model/ ./model/

COPY serve.py .
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## A/B Testing Models

### Traffic Splitting Pattern

```python
import random

class ABModelRouter:
    """Route requests between two model versions for A/B testing."""

    def __init__(self, model_a_uri, model_b_uri, traffic_split=0.5):
        self.model_a = mlflow.pyfunc.load_model(model_a_uri)
        self.model_b = mlflow.pyfunc.load_model(model_b_uri)
        self.traffic_split = traffic_split
        self.results = {"model_a": [], "model_b": []}

    def predict(self, inputs):
        if random.random() < self.traffic_split:
            prediction = self.model_a.predict(inputs)
            variant = "model_a"
        else:
            prediction = self.model_b.predict(inputs)
            variant = "model_b"

        return {"prediction": prediction, "variant": variant}

    def log_outcome(self, variant, actual, predicted):
        """Log actual outcomes for statistical comparison."""
        self.results[variant].append({
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted
        })

# Usage
router = ABModelRouter(
    model_a_uri="models:/text-classifier/3",  # Current production
    model_b_uri="models:/text-classifier/4",  # Candidate
    traffic_split=0.9  # 90% to current, 10% to candidate
)

# Gradually increase traffic to model B if metrics improve
```

### Shadow Mode (Parallel Evaluation)

```python
class ShadowModelEvaluator:
    """Run both models on every request; only return primary model output."""

    def __init__(self, primary_uri, shadow_uri):
        self.primary = mlflow.pyfunc.load_model(primary_uri)
        self.shadow = mlflow.pyfunc.load_model(shadow_uri)
        self.comparison_log = []

    def predict(self, inputs):
        # Always return primary prediction
        primary_pred = self.primary.predict(inputs)

        # Also run shadow model (no impact on user)
        shadow_pred = self.shadow.predict(inputs)

        # Log comparison for offline analysis
        self.comparison_log.append({
            "primary": primary_pred,
            "shadow": shadow_pred,
            "agree": (primary_pred == shadow_pred).all()
        })

        return primary_pred  # Only primary serves the user
```

---

## Rollback Strategies

### Instant Rollback with Stage Transition

```python
def rollback_to_version(model_name, target_version):
    """Roll back production model to a specific version."""
    client = MlflowClient()

    # Archive current production
    prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    for mv in prod_versions:
        client.transition_model_version_stage(
            name=model_name,
            version=mv.version,
            stage="Archived"
        )
        print(f"Archived version {mv.version}")

    # Promote target version to Production
    client.transition_model_version_stage(
        name=model_name,
        version=target_version,
        stage="Production"
    )
    print(f"Rolled back to version {target_version}")

# Usage
rollback_to_version("text-classifier", target_version=2)
```

### Automated Health Check and Rollback

```python
def monitor_and_rollback(model_name, metric_threshold, check_window=100):
    """Monitor model performance and auto-rollback if degraded."""
    client = MlflowClient()
    recent_predictions = get_recent_predictions(check_window)

    accuracy = calculate_accuracy(recent_predictions)
    print(f"Current accuracy: {accuracy:.4f}")

    if accuracy < metric_threshold:
        print(f"Performance below threshold ({metric_threshold})!")

        # Find the last known good version
        all_versions = client.search_model_versions(f"name='{model_name}'")
        archived = [v for v in all_versions if v.current_stage == "Archived"]
        archived.sort(key=lambda v: int(v.version), reverse=True)

        if archived:
            last_good = archived[0]
            rollback_to_version(model_name, last_good.version)
            send_alert(f"Auto-rollback to version {last_good.version}")
        else:
            send_alert("No archived version available for rollback!")
```

---

## DVC for Data Versioning

### Why DVC

```
Git tracks code. But what about data?

Problem: Data files are too large for Git.
  - Training datasets (GB to TB)
  - Model weights (hundreds of MB)
  - Preprocessed features

DVC (Data Version Control):
  - Tracks data files alongside code in Git
  - Stores actual data in remote storage (S3, GCS, Azure, local)
  - Enables reproducible pipelines
```

### Basic DVC Setup

```
# Initialize DVC in a Git repository (from command line)
dvc init

# Add a remote storage location
dvc remote add -d myremote s3://my-bucket/dvc-storage
# Or local:
dvc remote add -d myremote /path/to/dvc-storage

# Track a large data file
dvc add data/training_data.csv

# This creates:
#   data/training_data.csv.dvc   (small metadata file, tracked by Git)
#   data/.gitignore              (ignores the actual data file)

# Commit the tracking files
git add data/training_data.csv.dvc data/.gitignore
git commit -m "Track training data with DVC"

# Push data to remote
dvc push
```

### Versioning Data with Git Tags

```
# Tag a data version
git tag -a data-v1.0 -m "Initial training dataset"

# Update data
dvc add data/training_data.csv
git add data/training_data.csv.dvc
git commit -m "Update training data with new labels"
git tag -a data-v2.0 -m "Training data with corrected labels"

# Switch to previous data version
git checkout data-v1.0 -- data/training_data.csv.dvc
dvc checkout

# Pull data from remote
dvc pull
```

### DVC Pipelines

```yaml
# dvc.yaml - Define reproducible ML pipelines
stages:
  preprocess:
    cmd: python src/preprocess.py
    deps:
      - src/preprocess.py
      - data/raw/
    outs:
      - data/processed/

  train:
    cmd: python src/train.py
    deps:
      - src/train.py
      - data/processed/
    params:
      - train.learning_rate
      - train.epochs
    outs:
      - models/model.pt
    metrics:
      - metrics/train_metrics.json:
          cache: false

  evaluate:
    cmd: python src/evaluate.py
    deps:
      - src/evaluate.py
      - models/model.pt
      - data/processed/test/
    metrics:
      - metrics/eval_metrics.json:
          cache: false
```

```
# Run the pipeline (from command line)
dvc repro

# Compare metrics across versions
dvc metrics diff

# Show pipeline DAG
dvc dag
```

---

## Model Metadata and Lineage

### Comprehensive Model Card

```python
def create_model_card(model, run_id, dataset_info, eval_results):
    """Generate a model card with full lineage information."""
    model_card = {
        # Identity
        "model_name": "text-classifier",
        "version": "v2.1.0",
        "created_at": datetime.now().isoformat(),
        "created_by": "ml-team",

        # Architecture
        "architecture": model.__class__.__name__,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "framework": f"PyTorch {torch.__version__}",

        # Data lineage
        "training_data": {
            "name": dataset_info["name"],
            "version": dataset_info["version"],
            "size": dataset_info["num_samples"],
            "split_ratio": "80/10/10",
            "preprocessing": dataset_info["preprocessing_steps"],
        },

        # Training details
        "training": {
            "mlflow_run_id": run_id,
            "git_commit": get_git_hash(),
            "hyperparameters": get_run_params(run_id),
            "training_duration_hours": 4.5,
            "hardware": "NVIDIA A100 x 2",
        },

        # Evaluation
        "evaluation": eval_results,

        # Deployment
        "intended_use": "Customer support ticket classification",
        "limitations": "English text only, max 512 tokens",
        "ethical_considerations": "May reflect biases in training data",
    }

    return model_card
```

### Tracking Full Lineage

```python
# Log complete lineage with every training run
with mlflow.start_run() as run:
    # Code version
    mlflow.set_tag("git_commit", get_git_hash())
    mlflow.set_tag("git_branch", get_git_branch())

    # Data version
    mlflow.set_tag("data_version", "v2.0")
    mlflow.set_tag("data_hash", compute_data_hash("data/train.csv"))
    mlflow.log_param("train_samples", len(train_data))
    mlflow.log_param("val_samples", len(val_data))

    # Environment
    mlflow.set_tag("python_version", platform.python_version())
    mlflow.set_tag("pytorch_version", torch.__version__)
    mlflow.set_tag("cuda_version", torch.version.cuda)

    # Training
    model = train(...)
    mlflow.pytorch.log_model(model, "model")

    # Link artifacts for full lineage
    mlflow.set_tag("parent_model", "models:/text-classifier/2")
    mlflow.set_tag("training_pipeline", "dvc://pipelines/train")
```

---

## See Also

**Related Concepts**
- [Experiment Tracking](./experiment_tracking.md) - Track the experiments that produce models for the registry
- [Hyperparameter Tuning](./hyperparameter_tuning.md) - Find the best configuration before registering a model
- [TensorBoard Guide](./tensorboard_guide.md) - Visualize training history of registered models

**Prerequisites**
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loops that produce model checkpoints for registration
- [Model Evaluation](../../ml-fundamentals/reference/model_evaluation.md) - Evaluation metrics that determine whether a model is ready for promotion
