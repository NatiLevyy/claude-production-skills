# Hyperparameter Tuning - Methods and Tools

> Systematic approaches to hyperparameter optimization: Grid Search, Random Search, Bayesian optimization with Optuna, and Ray Tune.

## Table of Contents
1. [Why Hyperparameter Tuning Matters](#why-hyperparameter-tuning-matters)
2. [Grid Search](#grid-search)
3. [Random Search](#random-search)
4. [Bayesian Optimization with Optuna](#bayesian-optimization-with-optuna)
5. [Optuna Advanced Features](#optuna-advanced-features)
6. [Integration with PyTorch and sklearn](#integration-with-pytorch-and-sklearn)
7. [Visualization](#visualization)
8. [Practical Search Spaces](#practical-search-spaces)
9. [Ray Tune Basics](#ray-tune-basics)

---

## Why Hyperparameter Tuning Matters

```
Hyperparameters are NOT learned during training.
They control HOW the model learns.

Examples:
- Learning rate (how big each update step is)
- Batch size (how many samples per step)
- Number of layers/neurons (model capacity)
- Dropout rate (regularization strength)
- Weight decay (L2 penalty)

Wrong hyperparameters = model that never converges or overfits.
Right hyperparameters = same architecture, dramatically better results.
```

### Search Strategy Comparison

| Method | Efficiency | When to Use |
|--------|-----------|-------------|
| **Grid Search** | Low (exhaustive) | Small search space, few params |
| **Random Search** | Medium | First exploration, many params |
| **Bayesian (Optuna)** | High (informed) | Production tuning, expensive trials |
| **Ray Tune** | High (distributed) | Large-scale, multi-GPU search |

---

## Grid Search

### Concept

```
Grid Search: Try EVERY combination of specified values.

If you have:
  learning_rate: [0.001, 0.01, 0.1]
  batch_size: [16, 32, 64]
  dropout: [0.1, 0.3, 0.5]

Total combinations: 3 x 3 x 3 = 27 trials
```

### scikit-learn GridSearchCV

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Define parameter grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

# Total: 3 x 4 x 3 x 3 = 108 fits (times cv folds)

clf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    clf,
    param_grid,
    cv=5,              # 5-fold cross-validation
    scoring="accuracy",
    n_jobs=-1,         # Use all CPU cores
    verbose=2
)

grid_search.fit(X_train, y_train)

# Results
print(f"Best params: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_:.4f}")
best_model = grid_search.best_estimator_
```

### Limitation of Grid Search

```
Problem: Curse of dimensionality.

With 5 hyperparameters, each with 5 values:
  5^5 = 3,125 trials

If each trial takes 10 minutes:
  3,125 x 10 min = 21.7 DAYS

Grid search does not scale to many hyperparameters.
```

---

## Random Search

### Why Random is Often Better Than Grid

```
Key insight (Bergstra & Bengio, 2012):
  Not all hyperparameters matter equally.
  Learning rate might matter a lot, batch size less so.

Grid Search: Wastes trials on unimportant dimensions.
Random Search: Explores more unique values per important dimension.

With 9 trials on a 2D grid:
  Grid  -> 3 unique values per dimension
  Random -> 9 unique values per dimension (likely)
```

### scikit-learn RandomizedSearchCV

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint, loguniform

# Define parameter distributions (not lists!)
param_distributions = {
    "n_estimators": randint(50, 500),
    "max_depth": randint(3, 30),
    "min_samples_split": randint(2, 20),
    "min_samples_leaf": randint(1, 10),
    "max_features": uniform(0.1, 0.9),
}

clf = RandomForestClassifier(random_state=42)
random_search = RandomizedSearchCV(
    clf,
    param_distributions,
    n_iter=100,         # Only 100 trials (not exhaustive)
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X_train, y_train)
print(f"Best params: {random_search.best_params_}")
print(f"Best score: {random_search.best_score_:.4f}")
```

---

## Bayesian Optimization with Optuna

### How Bayesian Optimization Works

```
Instead of blind search:
1. Run a few initial trials
2. Build a probabilistic MODEL of "parameter -> performance"
3. Use the model to pick the MOST PROMISING next trial
4. Run that trial, update the model
5. Repeat

Result: Finds good hyperparameters in far fewer trials.

Optuna uses Tree-structured Parzen Estimator (TPE) by default.
```

### Basic Optuna Study

```python
import optuna

def objective(trial):
    """Optuna calls this function for each trial."""
    # Suggest hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    n_layers = trial.suggest_int("n_layers", 1, 5)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)

    # Build and train model with suggested params
    model = build_model(n_layers=n_layers, dropout=dropout)
    val_accuracy = train_and_evaluate(model, lr=lr, batch_size=batch_size)

    return val_accuracy  # Optuna maximizes or minimizes this

# Create a study
study = optuna.create_study(
    direction="maximize",        # "minimize" for loss
    study_name="resnet-tuning",
    storage="sqlite:///optuna.db",  # Persistent storage (optional)
    load_if_exists=True
)

# Run optimization
study.optimize(objective, n_trials=100, timeout=3600)  # 100 trials or 1 hour

# Results
print(f"Best trial: {study.best_trial.number}")
print(f"Best value: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")
```

### Optuna Parameter Types

```python
def objective(trial):
    # Continuous (float)
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)      # Log-uniform
    dropout = trial.suggest_float("dropout", 0.0, 0.5)          # Uniform
    temp = trial.suggest_float("temperature", 0.5, 2.0, step=0.1)  # Discrete float

    # Integer
    n_layers = trial.suggest_int("n_layers", 1, 10)             # Uniform int
    hidden = trial.suggest_int("hidden_dim", 32, 512, log=True) # Log-uniform int

    # Categorical
    optimizer = trial.suggest_categorical("optimizer", ["adam", "sgd", "adamw"])
    activation = trial.suggest_categorical("activation", ["relu", "gelu", "tanh"])

    # Conditional parameters (dynamic search space!)
    if optimizer == "sgd":
        momentum = trial.suggest_float("momentum", 0.5, 0.99)
    else:
        momentum = 0  # Not applicable

    return train_and_evaluate(...)
```

### Samplers

```python
# TPE (default) - Best for most cases
study = optuna.create_study(
    sampler=optuna.samplers.TPESampler(seed=42)
)

# CMA-ES - Good for continuous parameters
study = optuna.create_study(
    sampler=optuna.samplers.CmaEsSampler()
)

# Random - Baseline comparison
study = optuna.create_study(
    sampler=optuna.samplers.RandomSampler(seed=42)
)

# Grid - Exhaustive (specify search space explicitly)
search_space = {
    "lr": [0.001, 0.01, 0.1],
    "batch_size": [16, 32, 64],
}
study = optuna.create_study(
    sampler=optuna.samplers.GridSampler(search_space)
)
```

---

## Optuna Advanced Features

### Pruning (Early Stopping of Bad Trials)

```python
# Stop unpromising trials early to save time

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    model = build_model(...)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(50):
        train_loss = train_one_epoch(model, optimizer, ...)
        val_acc = evaluate(model, ...)

        # Report intermediate value for pruning
        trial.report(val_acc, epoch)

        # Check if trial should be pruned
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return val_acc

# Study with pruner
study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,     # Run at least 5 trials fully
        n_warmup_steps=10,      # Don't prune before 10 epochs
        interval_steps=1        # Check pruning every epoch
    )
)

# Other pruners:
# optuna.pruners.HyperbandPruner()   - Aggressive, good for large search
# optuna.pruners.PercentilePruner()  - Keep top N% of trials
# optuna.pruners.SuccessiveHalvingPruner()  - Halve resources iteratively
```

### Multi-Objective Optimization

```python
# Optimize multiple objectives simultaneously (e.g., accuracy AND speed)

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    n_layers = trial.suggest_int("n_layers", 1, 10)

    model = build_model(n_layers=n_layers)
    val_acc = train_and_evaluate(model, lr=lr)
    inference_time = measure_inference_time(model)

    return val_acc, inference_time  # Two objectives

study = optuna.create_study(
    directions=["maximize", "minimize"]  # Maximize accuracy, minimize latency
)
study.optimize(objective, n_trials=100)

# Get Pareto-optimal trials
pareto_trials = study.best_trials
for trial in pareto_trials:
    print(f"Accuracy: {trial.values[0]:.4f}, Latency: {trial.values[1]:.2f}ms")
```

---

## Integration with PyTorch and sklearn

### PyTorch Integration

```python
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def objective(trial):
    # Suggest architecture
    n_layers = trial.suggest_int("n_layers", 1, 4)
    hidden_dim = trial.suggest_int("hidden_dim", 32, 256, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

    # Build model dynamically
    layers = []
    in_dim = input_size
    for i in range(n_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, num_classes))
    model = nn.Sequential(*layers).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    # Training with pruning
    for epoch in range(30):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x).argmax(dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
        val_acc = correct / total

        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return val_acc

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
```

### scikit-learn Integration with OptunaSearchCV

```python
import optuna
from optuna.integration import OptunaSearchCV
from sklearn.ensemble import GradientBoostingClassifier

# Define parameter distributions
param_distributions = {
    "n_estimators": optuna.distributions.IntDistribution(50, 500),
    "max_depth": optuna.distributions.IntDistribution(3, 15),
    "learning_rate": optuna.distributions.FloatDistribution(0.01, 0.3, log=True),
    "subsample": optuna.distributions.FloatDistribution(0.5, 1.0),
    "min_samples_split": optuna.distributions.IntDistribution(2, 20),
}

clf = OptunaSearchCV(
    GradientBoostingClassifier(),
    param_distributions,
    n_trials=100,
    cv=5,
    scoring="accuracy",
    random_state=42
)

clf.fit(X_train, y_train)
print(f"Best params: {clf.best_params_}")
print(f"Best score: {clf.best_score_:.4f}")
```

---

## Visualization

### Optuna Built-in Plots

```python
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_contour,
    plot_slice,
    plot_parallel_coordinate,
)

# 1. Optimization history (value over trials)
fig = plot_optimization_history(study)
fig.show()

# 2. Hyperparameter importance (which params matter most)
fig = plot_param_importances(study)
fig.show()

# 3. Contour plot (interaction between 2 params)
fig = plot_contour(study, params=["lr", "dropout"])
fig.show()

# 4. Slice plot (each param vs objective)
fig = plot_slice(study)
fig.show()

# 5. Parallel coordinate (all params and objective together)
fig = plot_parallel_coordinate(study)
fig.show()

# Save plots
fig.write_html("optimization_history.html")
fig.write_image("param_importances.png")
```

---

## Practical Search Spaces

### Common Model Search Spaces

```python
# CNN / Image Classification
def cnn_search_space(trial):
    return {
        "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "sgd", "adamw"]),
        "n_conv_layers": trial.suggest_int("n_conv_layers", 2, 5),
        "n_filters": trial.suggest_int("n_filters", 16, 128, log=True),
    }

# Transformer / NLP
def transformer_search_space(trial):
    return {
        "lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.2),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        "num_epochs": trial.suggest_int("num_epochs", 2, 10),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "max_seq_length": trial.suggest_categorical("max_seq_length", [128, 256, 512]),
    }

# Random Forest / Gradient Boosting
def tree_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 1000, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
```

---

## Ray Tune Basics

### Setup and Basic Usage

```python
# pip install "ray[tune]"
from ray import tune
from ray.tune.schedulers import ASHAScheduler

def train_fn(config):
    """Training function that Ray Tune calls for each trial."""
    model = build_model(
        n_layers=config["n_layers"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    for epoch in range(config["epochs"]):
        train_loss = train_one_epoch(model, optimizer, train_loader)
        val_loss, val_acc = evaluate(model, val_loader)

        # Report metrics to Ray Tune
        tune.report({"val_loss": val_loss, "val_accuracy": val_acc})

# Define search space
search_space = {
    "lr": tune.loguniform(1e-5, 1e-1),
    "batch_size": tune.choice([16, 32, 64, 128]),
    "n_layers": tune.randint(1, 6),
    "hidden_dim": tune.choice([64, 128, 256, 512]),
    "dropout": tune.uniform(0.0, 0.5),
    "epochs": 30,
}

# ASHA scheduler for early stopping
scheduler = ASHAScheduler(
    max_t=30,             # Max epochs
    grace_period=5,       # Min epochs before stopping
    reduction_factor=2    # Halve the number of trials
)

# Run the search
analysis = tune.run(
    train_fn,
    config=search_space,
    num_samples=50,       # Number of trials
    scheduler=scheduler,
    metric="val_accuracy",
    mode="max",
    resources_per_trial={"cpu": 2, "gpu": 0.5},
    local_dir="./ray_results"
)

# Results
print(f"Best config: {analysis.best_config}")
print(f"Best accuracy: {analysis.best_result['val_accuracy']:.4f}")
```

### Ray Tune vs Optuna

```
Feature          | Optuna             | Ray Tune
-----------------|--------------------|--------------------
Focus            | Algorithm-first    | Infrastructure-first
Distribution     | Single machine     | Multi-node clusters
                 | (or with storage)  | (built-in)
GPU Scheduling   | Manual             | Automatic fractional
Early Stopping   | Pruners            | Schedulers (ASHA)
Ease of Use      | Very easy          | More setup needed
Best For         | Research, single   | Production, multi-GPU
                 | machine tuning     | distributed search
Integration      | Direct Python      | Function-based API
```

---

## See Also

**Related Concepts**
- [Experiment Tracking](./experiment_tracking.md) - Log and compare tuning runs with MLflow or W&B
- [Model Registry](./model_registry.md) - Register the best model from a tuning study for deployment
- [TensorBoard Guide](./tensorboard_guide.md) - Visualize training curves from hyperparameter search runs

**Prerequisites**
- [Optimization](../../deep-learning-core/reference/optimization.md) - Understanding optimizers and learning rates being tuned
- [Regularization](../../deep-learning-core/reference/regularization.md) - Dropout and weight decay as tunable hyperparameters
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loops that hyperparameter tuning wraps around
