# Time Series & Sequence Models (LSTM, CNN-LSTM)

<!-- Source: ml-dl-analysis/ml-dl-expert/references/deep_learning/sequence_models.md -->

## Table of Contents

1. [Part 1: Data Pipeline & Engineering for Time Series](#part-1-data-pipeline--engineering-for-time-series)
2. [Part 2: Exploratory Data Analysis (EDA) for Time Series](#part-2-exploratory-data-analysis-eda-for-time-series)
3. [Part 3: Model Architectures (LSTM, CNN, Fusion)](#part-3-model-architectures-lstm-cnn-fusion)
4. [Part 4: Training Loop & Stability](#part-4-training-loop--stability)
5. [Part 5: Model Introspection (Debugging)](#part-5-model-introspection-debugging)
6. [Part 6: Advanced Optimization Tricks](#part-6-advanced-optimization-tricks)
7. [Troubleshooting](#troubleshooting)
8. [Critical Pitfalls](#critical-pitfalls)
9. [vs Alternatives](#vs-alternatives)
10. [Real Example from Course](#real-example-from-course)
11. [Quick Checklist](#quick-checklist)
12. [LSTM-2: Simple Time Series Forecasting](#lstm-2-simple-time-series-forecasting-airline-passengers)
13. [ER Admission LSTM Patterns](#er-admission-lstm-patterns-course-examples)

---

<!-- Hebrew: מדריך מקיף לבניית מודלי Deep Learning לסדרות עיתיות ורצפים. -->
Comprehensive guide for building Deep Learning models for time series and sequences.

---

# Part 1: Data Pipeline & Engineering for Time Series

## When to Use

Use when:
<!-- Hebrew: יש ברשותך נתונים המשתנים על ציר הזמן (Time Series) כגון מספרי נוסעים או קבלות למיון. -->
- You have data that changes over time (Time Series) such as passenger numbers or ER admissions.
<!-- Hebrew: הנתונים דורשים ניקוי, נרמול וסידור בחלונות זמן (Sliding Windows) לפני הזנה למודל. -->
- Data requires cleaning, normalization, and arrangement in time windows (Sliding Windows) before feeding to model.
<!-- Hebrew: אתה עובד עם משתנה יחיד (Univariate) או מספר משתנים במקביל (Multivariate) כגון חגים, ימי שבוע ושעות. -->
- Working with single variable (Univariate) or multiple variables simultaneously (Multivariate) such as holidays, weekdays, and hours.

Don't use when:
<!-- Hebrew: הנתונים אינם תלויים בזמן (Tabular data ללא הקשר סדרתי). -->
- Data is not time-dependent (Tabular data without sequential context).
<!-- Hebrew: אין מספיק היסטוריה כדי לייצר חלונות אימון משמעותיים (History Samples). -->
- Not enough history to generate meaningful training windows (History Samples).

## Decision Logic: Data Processing

<!-- Hebrew: Problem: כיצד לעבד את הדאטה הגולמי? -->
Problem: How to process raw data?
```
├─ If [Univariate (target column only)] → [Use simple Sliding Window or Dataset with single channel]
├─ If [Multivariate (target + external features)] → [Use One-Hot Encoding for days/hours and add holiday flags]
└─ If [Scaling Data] → [Must fit on training set ONLY then transform all]
```

## Implementation Steps

1. **Data Loading & Indexing:** Load CSV, convert time column to datetime and set as index.
   - *Common Mistake:* Not sorting data by time before splitting into windows.

2. **Feature Engineering:** Adding cyclical features. Using `weekday` and `hour` and `workalendar` library to create `is_holiday` feature.

3. **Scaling:** Normalizing data to range using `MinMaxScaler`.
   - *Critical Parameter:* Perform `scaler.fit` ONLY on Train data to prevent data leakage from future to Test.

4. **Windowing:** Creating `(x, y)` pairs where `x` is history window and `y` is forecast horizon.

## Code Templates

### Custom Time Series Dataset
```python
import torch
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

class TimeSeriesDataSet(torch.utils.data.Dataset):
    """
    Custom Dataset for Time Series with proper scaling and windowing.
    """
    def __init__(self, data_folder, history_samples, horizon_samples, train_fraction=0.9):
        super(TimeSeriesDataSet, self).__init__()
        self.history_samples = history_samples
        self.horizon_samples = horizon_samples

        # Load data and initial processing
        # Hebrew: טעינת נתונים ועיבוד ראשוני
        self.df = pd.read_csv(os.path.join(data_folder, 'data.csv'))
        self.df['t'] = pd.to_datetime(self.df['t'], format='%d/%m/%Y %H:%M:%S')
        self.df = self.df.reset_index(drop=True).set_index('t')

        # Normalization (Fit on Train ONLY!)
        # Hebrew: נרמול (Fit על Train בלבד!)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        fit_end = int(len(self.df) * train_fraction)
        self.scaler.fit(self.df['n'].iloc[:fit_end].values.reshape(-1, 1))
        self.df['n'] = self.scaler.transform(self.df['n'].values.reshape(-1, 1))

    def __len__(self):
        return len(self.df) - self.history_samples - self.horizon_samples + 1

    def __getitem__(self, idx):
        # Get history window (X) and forecast window (y)
        # Hebrew: שליפת חלון היסטוריה (X) וחלון תחזית (y)
        x = torch.FloatTensor(self.df.iloc[idx:idx+self.history_samples]['n'].values)
        y = torch.FloatTensor(self.df.iloc[idx+self.history_samples:idx+self.history_samples+self.horizon_samples]['n'].values)
        return (x.view(-1, 1), y)  # Reshape for LSTM: (Sequence, Channels)

    def inverse_transform(self, data):
        """Convert predictions back to original scale"""
        return self.scaler.inverse_transform(data.reshape(-1, 1))
```

### Quick Numpy Windowing (Prototyping)
```python
def sliding_windows(data, seq_length, future_t=0):
    """
    Create sliding windows for time series prediction.
    Quick prototyping without full Dataset class.

    Args:
        data: 1D or 2D numpy array
        seq_length: Number of time steps in input window
        future_t: How many steps ahead to predict (0 = next step)

    Returns:
        x: Input windows (n_samples, seq_length, features)
        y: Target values (n_samples,)
    """
    x = []
    y = []
    for i in range(len(data) - seq_length - 1 - future_t):
        _x = data[i:(i + seq_length)]      # Input window
        _y = data[i + seq_length + future_t]  # Target point for prediction
        x.append(_x)
        y.append(_y)
    return np.array(x), np.array(y)

# Usage example:
# sc = MinMaxScaler()
# training_data = sc.fit_transform(raw_data.values.reshape(-1, 1))
# x, y = sliding_windows(training_data, seq_length=4, future_t=0)
# dataX = torch.FloatTensor(x)  # Shape: (n_samples, seq_length, 1)
# dataY = torch.FloatTensor(y)
```

### Multivariate Feature Engineering
```python
def add_time_features(df, target_col='n'):
    """
    Add cyclical time features for time series.

    Args:
        df: DataFrame with datetime index
        target_col: Name of target column

    Returns:
        DataFrame with additional features
    """
    df = df.copy()

    # Extract time components
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['dayofyear'] = df.index.dayofyear

    # One-hot encode categorical time features
    hour_dummies = pd.get_dummies(df['hour'], prefix='hour')
    dow_dummies = pd.get_dummies(df['dayofweek'], prefix='dow')

    df = pd.concat([df, hour_dummies, dow_dummies], axis=1)

    # Add holiday flag (requires workalendar)
    # from workalendar.asia import Israel
    # cal = Israel()
    # df['is_holiday'] = df.index.map(lambda x: cal.is_holiday(x.date())).astype(int)

    return df

# Result: DataFrame with 33+ channels instead of 1
# (24 hours + 7 days + original + holiday flag)
```

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `history_samples` | Sequence length (e.g., `24*14` for two weeks) | When more historical context needed for prediction |
| `horizon_samples` | Forecast range (e.g., `24*3` for 3 days) | Depends on business requirement for how far ahead to forecast |
| `train_fraction` | 0.9 (default) | Decrease if dataset is too small, increase if abundant data |

---

# Part 2: Exploratory Data Analysis (EDA) for Time Series

## When to Use

Use when:
<!-- Hebrew: מקבלים דאטה גולמי ורוצים להבין את המחזוריות (עונתית, יומית, שבועית) לפני שקובעים את אורך ה-Window. -->
- Receiving raw data and wanting to understand periodicity (seasonal, daily, weekly) before determining Window length.
<!-- Hebrew: רוצים לזהות רעשים או חריגות (Outliers). -->
- Wanting to identify noise or outliers.

## Decision Logic

Problem: Identifying patterns in time
```
├─ If [Short term pattern needed] → [Zoom-In to single week/month time window]
└─ If [Long term trend needed] → [Resample (average) monthly/yearly to filter noise]
```

## Code Template
```python
import matplotlib.pyplot as plt
import pandas as pd

def time_series_eda(df, value_col='n'):
    """
    Exploratory Data Analysis for Time Series.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Full time series
    axes[0, 0].plot(df[value_col])
    axes[0, 0].set_title('Full Time Series')

    # 2. Short term pattern (last 200 points)
    axes[0, 1].plot(df[value_col].iloc[-200:])
    axes[0, 1].set_title('Short Term Pattern (Last 200 points)')

    # 3. Monthly aggregation (long term trend)
    monthly = df[value_col].resample('M').mean()
    axes[1, 0].plot(monthly)
    axes[1, 0].set_title('Monthly Average Trend')

    # 4. Distribution
    axes[1, 1].hist(df[value_col], bins=50)
    axes[1, 1].set_title('Value Distribution')

    plt.tight_layout()
    plt.show()

    # Print statistics
    print(f"Total samples: {len(df)}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"Mean: {df[value_col].mean():.2f}")
    print(f"Std: {df[value_col].std():.2f}")


def analyze_seasonality(df, value_col='n'):
    """
    Analyze daily and weekly patterns.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Hourly pattern (average by hour)
    hourly = df.groupby(df.index.hour)[value_col].mean()
    axes[0].bar(hourly.index, hourly.values)
    axes[0].set_title('Average by Hour of Day')
    axes[0].set_xlabel('Hour')

    # Weekly pattern (average by day of week)
    daily = df.groupby(df.index.dayofweek)[value_col].mean()
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    axes[1].bar(days, daily.values)
    axes[1].set_title('Average by Day of Week')

    plt.tight_layout()
    plt.show()
```

---

# Part 3: Model Architectures (LSTM, CNN, Fusion)

## When to Use

Use when:
<!-- Hebrew: **LSTM:** לזיהוי תבניות ארוכות טווח ותלויות זמן עמוקות. -->
- **LSTM:** For identifying long-term patterns and deep temporal dependencies.
<!-- Hebrew: **CNN (1D):** לזיהוי תבניות לוקאליות מהירות וסינון רעשים, או כשלב מקדים ל-LSTM. -->
- **CNN (1D):** For identifying fast local patterns and noise filtering, or as preprocessing stage for LSTM.
<!-- Hebrew: **Fusion (Hybrid):** כשרוצים לשלב את היתרונות של שניהם – תפיסת פיצ'רים עם CNN וזיכרון ארוך עם LSTM. -->
- **Fusion (Hybrid):** When wanting to combine advantages of both - feature capture with CNN and long memory with LSTM.

Don't use when:
<!-- Hebrew: הנתונים אינם סדרתיים (השתמש ב-MLP רגיל). -->
- Data is not sequential (use regular MLP).

## Decision Logic: Architecture Selection

Problem: Choosing architecture
```
├─ If [Simple Trend / Long Memory needed] → [LSTM Model]
├─ If [Computational Speed crucial / Local Patterns] → [CNN 1D]
├─ If [Complex Data & Maximum Accuracy needed] → [CNN-LSTM Fusion (Parallel Branches)]
└─ If [Sequence is very long] → [Stacked LSTM or CNN stacked on LSTM]
```

## Code Templates

### Basic LSTM for Time Series
```python
import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """
    LSTM model for time series forecasting.
    """
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.2):
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)

        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out shape: (batch, seq_len, hidden_size)

        # Take last time step only (Many-to-One)
        last_output = lstm_out[:, -1, :]

        # Fully connected layers
        output = self.fc(last_output)

        return output
```

### CNN 1D for Time Series
```python
class CNN1DModel(nn.Module):
    """
    1D CNN for time series - good for local pattern detection.
    """
    def __init__(self, input_channels, output_size, seq_length):
        super(CNN1DModel, self).__init__()

        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Second conv block
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Third conv block
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Calculate output size after convolutions
        self.fc_input_size = self._get_conv_output_size(input_channels, seq_length)

        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_size, 100),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(100, output_size)
        )

    def _get_conv_output_size(self, input_channels, seq_length):
        # Create dummy input to calculate output size
        dummy = torch.zeros(1, input_channels, seq_length)
        out = self.conv_layers(dummy)
        return out.view(1, -1).size(1)

    def forward(self, x):
        # x shape: (batch, seq_len, channels)
        # Conv1d expects: (batch, channels, seq_len)
        x = x.transpose(1, 2)

        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)

        return x
```

### CNN-LSTM Fusion Model (Parallel)
```python
class CNNLSTMFusionModel(nn.Module):
    """
    Hybrid model combining CNN and LSTM branches in parallel.
    CNN captures local patterns, LSTM captures long-term dependencies.
    """
    def __init__(self, input_channels, output_size, seq_length, lstm_hidden_size=50):
        super(CNNLSTMFusionModel, self).__init__()

        # ========== CNN Branch (Feature Extraction) ==========
        self.cnn_branch = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # ========== LSTM Branch (Sequence Memory) ==========
        self.lstm = nn.LSTM(
            input_size=input_channels,
            hidden_size=lstm_hidden_size,
            batch_first=True
        )

        # ========== Fusion Head ==========
        # CNN output: Global Average Pooling -> 32 features
        # LSTM output: last hidden state -> lstm_hidden_size features
        fusion_size = 32 + lstm_hidden_size

        self.fc_head = nn.Sequential(
            nn.Linear(fusion_size, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(100, output_size)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, channels)

        # Handle missing batch dimension
        if x.ndim == 2:
            x = x.unsqueeze(0)

        # ========== CNN Branch ==========
        # Conv1d expects: (batch, channels, seq_len)
        cnn_in = x.transpose(1, 2)
        cnn_out = self.cnn_branch(cnn_in)
        # Global Average Pooling
        cnn_encoding = cnn_out.mean(dim=2)  # (batch, 32)

        # ========== LSTM Branch ==========
        lstm_out, _ = self.lstm(x)
        lstm_encoding = lstm_out[:, -1, :]  # Last time step (batch, hidden)

        # ========== Fusion ==========
        fused = torch.cat([cnn_encoding, lstm_encoding], dim=1)
        output = self.fc_head(fused)

        return output
```

### CNN-LSTM Sequential Model (Stacked)
```python
class CNNLSTMSequentialModel(nn.Module):
    """
    Sequential model: CNN first (feature extraction & downsampling),
    then LSTM (sequence modeling on compressed representation).
    """
    def __init__(self, input_channels, output_size, lstm_hidden_size=50):
        super(CNNLSTMSequentialModel, self).__init__()

        # CNN for feature extraction and downsampling
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        # LSTM processes CNN output
        self.lstm = nn.LSTM(
            input_size=32,  # CNN output channels
            hidden_size=lstm_hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(lstm_hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch, seq_len, channels)

        # 1. CNN Pass
        # Conv1d expects: (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.cnn(x)

        # 2. Prepare for LSTM (Critical!)
        # CNN output: (batch, channels, length)
        # LSTM input: (batch, length, channels)
        x = x.transpose(1, 2)

        # 3. LSTM Pass
        lstm_out, _ = self.lstm(x)

        # 4. Take last state & Predict
        last_step = lstm_out[:, -1, :]
        output = self.fc(last_step)

        return output
```

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `hidden_size` (LSTM) | 50-200 | Increase for complex data, decrease if Overfitting |
| `num_layers` (LSTM) | 1-3 | More layers = deeper, but harder to train |
| `kernel_size` (CNN) | 3-21 | Small window for fast changes, large for smooth trends |
| `dropout` | 0.2-0.5 | Must add when there are deep layers |

---

# Part 4: Training Loop & Stability

## When to Use

Use when:
<!-- Hebrew: מאמנים מודל Deep Learning (כמו LSTM) שנוטה להיות לא יציב או רגיש לתנאי התחלה. -->
- Training Deep Learning model (like LSTM) that tends to be unstable or sensitive to initial conditions.
<!-- Hebrew: יש צורך בניהול זיכרון GPU, שמירת Checkpoints ומעקב אחר ה-Loss. -->
- Need for GPU memory management, saving Checkpoints, and tracking Loss.

## Decision Logic

Problem: Model diverges (Loss explodes) during training
```
├─ If [Loss spikes suddenly] → [Reset weights to previous Epoch]
├─ If [Gradients explode] → [Use Gradient Clipping]
└─ If [OOM (Out of Memory)] → [Run `gc.collect()` and `empty_cache()`]
```

## Code Templates

### Training Loop with Stability Mechanism
```python
import gc
import torch

def training_loop(model, train_loader, optimizer, criterion, device,
                  n_epochs, checkpoint_file=None):
    """
    Training loop with stability mechanism (Reset on Loss Spike).
    """
    model.to(device)
    prev_loss = float('inf')
    model_prev = model.state_dict()
    progress_log = []
    first_epoch = 0

    # Load checkpoint if exists
    if checkpoint_file is not None and os.path.isfile(checkpoint_file):
        checkpoint_data = torch.load(checkpoint_file)
        first_epoch = checkpoint_data['epoch'] + 1
        model.load_state_dict(checkpoint_data['model_state_dict'])
        optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        progress_log = checkpoint_data['progress_log']
        prev_loss = progress_log[-1]['loss'] if progress_log else float('inf')
        print(f"Resuming from epoch {first_epoch}")

    for epoch in range(first_epoch, n_epochs):
        model.train()
        current_loss = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()

            # Gradient Clipping (mandatory in RNN/LSTM!)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            current_loss += loss.item() * len(X)

        current_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch}: Loss={current_loss:.6f}")

        # Stability mechanism: Reset if loss spiked
        if current_loss > prev_loss * 1.05:
            print('Warning: Resetting model to previous epoch due to loss increase')
            model.load_state_dict(model_prev)
        else:
            prev_loss = current_loss
            model_prev = model.state_dict()
            progress_log.append({'epoch': epoch, 'loss': current_loss})

            # Save checkpoint
            if checkpoint_file is not None:
                checkpoint_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'progress_log': progress_log
                }
                torch.save(checkpoint_data, checkpoint_file)

    return model, progress_log


def clear_gpu_memory():
    """Clear GPU memory between runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

### Evaluation with Horizon Analysis
```python
from scipy.ndimage import gaussian_filter1d

def evaluate_model(model, test_loader, criterion, device, horizon_samples):
    """
    Evaluate model and analyze error across prediction horizon.
    """
    model.eval()
    model.to(device)

    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = criterion(y_pred, y)
            total_loss += loss.item() * len(X)

            all_preds.append(y_pred.cpu())
            all_targets.append(y.cpu())

    avg_loss = total_loss / len(test_loader.dataset)

    # Concatenate all predictions
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Calculate MSE for each time step in horizon
    mse_per_step = ((all_preds - all_targets) ** 2).mean(dim=0).numpy()

    # Visualization
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw and smoothed MSE over horizon
    axes[0].plot(mse_per_step, '*:', label='Raw MSE', alpha=0.7)
    axes[0].plot(gaussian_filter1d(mse_per_step, sigma=3), linewidth=2, label='Smoothed')
    axes[0].set_xlabel('Time Step in Horizon')
    axes[0].set_ylabel('MSE')
    axes[0].set_title('Prediction Error vs Horizon')
    axes[0].legend()

    # Sample predictions
    sample_idx = 0
    axes[1].plot(all_targets[sample_idx].numpy(), label='Actual', marker='o')
    axes[1].plot(all_preds[sample_idx].numpy(), label='Predicted', marker='x')
    axes[1].set_xlabel('Time Step')
    axes[1].set_ylabel('Value')
    axes[1].set_title('Sample Prediction')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    print(f"Average Loss: {avg_loss:.6f}")
    return avg_loss, mse_per_step
```

## Key Parameters

| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `batch_size` | 200-2000 | Decrease if memory runs out, increase for stability and speed |
| `learning_rate` | 0.01-0.001 | If Loss jumps, decrease LR |
| `num_epochs` | 10-200 | Depends on convergence (see Loss graph) |
| `max_norm` (clipping) | 1.0-5.0 | Decrease if still exploding |

---

# Part 5: Model Introspection (Debugging)

## When to Use

Use when:
<!-- Hebrew: המודל לא מתנהג כצפוי ורוצים לוודא שהשכבות מחוברות נכון. -->
- Model doesn't behave as expected and want to verify layers are connected correctly.
<!-- Hebrew: רוצים להבין כמה פרמטרים יש בכל שכבה. -->
- Want to understand how many parameters each layer has.
<!-- Hebrew: יש חשד לבעיה במימדים (Shapes) במעבר בין שכבות. -->
- Suspect dimension (Shapes) problem in transitions between layers.

## Code Template
```python
def inspect_lstm_model(model):
    """
    Inspect LSTM model parameters and shapes.
    """
    print("=" * 50)
    print("Model Architecture:")
    print("=" * 50)
    print(model)
    print()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # Detailed layer inspection
    print("Layer-by-layer breakdown:")
    print("-" * 50)
    for name, param in model.named_parameters():
        print(f"{name}: {param.shape} ({param.numel():,} params)")


def inspect_lstm_weights(lstm_layer):
    """
    Inspect LSTM layer weights specifically.
    LSTM has 4 gates, so weights are 4*hidden_size.
    """
    layer_names = ['X layer weights', 'h layer weights', 'X layer biases', 'h layer biases']

    print("LSTM Weight Inspection:")
    print("-" * 50)
    for i, param in enumerate(lstm_layer.parameters()):
        name = layer_names[i % 4]
        layer_num = i // 4
        print(f"Layer {layer_num}, {name}: {param.shape}")

    # Example output for LSTM(input=1, hidden=200, layers=2):
    # Layer 0, X layer weights: torch.Size([800, 1])    -> (4*hidden, input)
    # Layer 0, h layer weights: torch.Size([800, 200])  -> (4*hidden, hidden)
    # Layer 0, X layer biases: torch.Size([800])        -> (4*hidden,)
    # Layer 0, h layer biases: torch.Size([800])        -> (4*hidden,)
    # Layer 1, X layer weights: torch.Size([800, 200])  -> (4*hidden, hidden)
    # ...


def test_model_dimensions(model, sample_input):
    """
    Test model with sample input to verify dimensions.
    """
    print(f"Input shape: {sample_input.shape}")

    model.eval()
    with torch.no_grad():
        try:
            output = model(sample_input)
            print(f"Output shape: {output.shape}")
            print("Dimensions OK")
        except RuntimeError as e:
            print(f"Dimension Error: {e}")

# Usage:
# inspect_lstm_model(model)
# test_model_dimensions(model, torch.randn(1, 336, 1))  # (batch, seq, features)
```

---

# Part 6: Advanced Optimization Tricks

## Optimization Techniques from Course Materials

### 1. Automatic Mixed Precision (AMP)
```python
from torch.cuda.amp import autocast, GradScaler

def train_with_amp(model, train_loader, optimizer, criterion, device):
    """Training with Automatic Mixed Precision for faster training."""
    scaler = GradScaler()

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        # Forward pass with autocast (float16)
        with autocast():
            y_pred = model(X)
            loss = criterion(y_pred, y)

        # Backward pass with scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

### 2. Gradient Accumulation
```python
def train_with_gradient_accumulation(model, train_loader, optimizer, criterion,
                                      device, accumulation_steps=4):
    """
    Accumulate gradients over multiple batches.
    Effective batch size = actual_batch_size * accumulation_steps
    """
    optimizer.zero_grad()

    for batch_idx, (X, y) in enumerate(train_loader):
        X, y = X.to(device), y.to(device)

        # Forward pass
        y_pred = model(X)
        loss = criterion(y_pred, y) / accumulation_steps  # Normalize loss

        # Backward pass (accumulates gradients)
        loss.backward()

        # Update weights every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
```

### 3. Learning Rate Scheduler
```python
# Reduce LR when loss plateaus
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

# In training loop:
# scheduler.step(val_loss)

# Cosine annealing (good for long training)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=num_epochs, eta_min=1e-6
)
```

---

# Troubleshooting

### Problem: Dimension mismatch error entering CNN
<!-- Hebrew: שגיאת מימדים (Dimension Mismatch) בכניסה ל-CNN -->
→ **Cause:** CNN in PyTorch expects `(Batch, Channels, Length)` while LSTM expects `(Batch, Length, Channels)`.
→ **Fix:** Perform `x.transpose(1, 2)` before entering CNN.

### Problem: Model predicts straight line or constant value
<!-- Hebrew: המודל חוזה קו ישר או ערך קבוע -->
→ **Cause:** Vanishing Gradient problem or `hidden_size` too small.
→ **Fix:** Use LSTM instead of regular RNN, or increase hidden_size.

### Problem: Loss doesn't decrease or model doesn't learn
<!-- Hebrew: ה-Loss לא יורד או המודל לא לומד -->
→ **Cause:** Improper data normalization (values too large).
→ **Fix:** Ensure using `MinMaxScaler` and converting data to Float.

### Problem: `IndexError` during training
<!-- Hebrew: שגיאת IndexError בעת אימון -->
→ **Cause:** Wrong calculation of Dataset length relative to windows.
→ **Fix:** Use formula `len(df) - history - horizon + 1`.

### Problem: Loss decreases in Train but increases in Validation (Overfitting)
<!-- Hebrew: ה-Loss יורד ב-Train אבל עולה ב-Validation (Overfitting) -->
→ **Cause:** Model "memorized" the data.
→ **Fix:** Add Dropout layers in LSTM or Fully Connected.

---

# Critical Pitfalls

⚠️ **[Mistake 1]: Training Scaler on entire dataset**
<!-- Hebrew: אימון ה-Scaler על כל הדאטהסט -->
- **Why it happens:** Programming convenience.
- **Result:** Data leakage from future (Test set) to model, falsely optimistic performance.
- **How to avoid:** Ensure `scaler.fit` only on Train slice.

⚠️ **[Mistake 2]: Using wrong LSTM output**
```python
# ❌ Wrong - using all outputs when you need last step
lstm_out, _ = self.lstm(x)
output = self.fc(lstm_out)  # Shape mismatch!

# ✅ Correct - take last time step for many-to-one
lstm_out, _ = self.lstm(x)
output = self.fc(lstm_out[:, -1, :])  # Last step only
```

⚠️ **[Mistake 3]: Not running `model.eval()` during testing**
- **Result:** Dropout and BatchNorm continue working in "random" mode, inconsistent results.

⚠️ **[Mistake 4]: Forgetting Transpose between CNN and LSTM**
```python
# CNN output: (batch, channels, length)
# LSTM input: (batch, length, channels)
x = cnn_output.transpose(1, 2)  # Critical!
```

⚠️ **[Mistake 5]: Forgetting Gradient Clipping**
- **Result:** Gradient explosion in LSTM/RNN.
- **Fix:** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`

---

# vs Alternatives

| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| LSTM | RNN | Always (RNN is sensitive to Vanishing Gradients) | Almost never |
| Fusion (Parallel) | Sequential (Stacked) | Want diverse feature types (frequency vs sequence) | Want hierarchical processing (filtering -> sequence) |
| `MinMaxScaler` | StandardScaler | Default for neural networks in 0-1 range | When there are extreme outliers |
| `Custom Dataset` | `TensorDataset` | Complex time window logic | Data already processed in memory |

---

# Real Example from Course

**Emergency Room Admission Prediction**
<!-- Hebrew: חיזוי מספר הקבלות למיון על בסיס נתונים היסטוריים -->
→ **Problem:** Predicting ER admission numbers based on historical data (Univariate) and external data (Multivariate).
→ **Approach:** 4 approaches tested: simple CNN, deep CNN, sequential CNN-LSTM, and parallel CNN-LSTM (Fusion). Data split into two-week windows (history) for 3-day ahead prediction.
→ **Result:** Hybrid models (especially Fusion) showed fast and relatively stable convergence, with low MSE throughout forecast horizon. Pure LSTM sometimes struggled and required Reset mechanisms.
→ **Lesson:** Combining CNN for initial processing with LSTM for memory usually gives more robust results than either alone.

---

# Quick Checklist

### Data Pipeline
□ Data normalization performed based on Train only?
□ EDA performed to identify periodicity and outliers?
□ Feature Engineering includes time features (hour, day)?

### Model Architecture
□ Tensor dimensions match? (Batch, Seq, Features)
□ Set `batch_first=True` in LSTM?
□ Is there Transpose between CNN and LSTM?
□ Is LSTM output taken from last step only (`[:, -1, :]`)?

### Training
□ Added `model.eval()` in tests?
□ Is there Gradient Clipping?
□ Is there protection mechanism against divergence (Reset/Checkpoint)?
□ Is Loss calculated correctly (weighted by batch size)?

### Debugging
□ Did you test model dimensions with sample input?
□ Did you print number of parameters in each layer?

---

# LSTM-2: Simple Time Series Forecasting (Airline Passengers)

## Course Pattern: Minimal LSTM for Univariate Forecasting

### Using h_out (Hidden State) Instead of lstm_out

**Key insight from LSTM-2:** The course uses the **final hidden state** directly, not the LSTM outputs!

```python
class LSTM(torch.nn.Module):
    """
    Simple LSTM for time series - uses h_out directly!
    Course pattern from LSTM-2 (Airline Passengers).
    """
    def __init__(self, num_classes, input_size, hidden_size, num_layers):
        super(LSTM, self).__init__()

        self.num_classes = num_classes
        self.num_layers = num_layers
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = torch.nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Initialize h_0 and c_0 inside forward!
        h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM forward
        ula, (h_out, _) = self.lstm(x, (h_0, c_0))

        # Use h_out directly (not ula[:, -1, :])!
        h_out = h_out.view(-1, self.hidden_size)

        out = self.fc(h_out)

        return out
```

**Two approaches to get final representation:**

| Approach | Code | When to Use |
|----------|------|-------------|
| **h_out (hidden state)** | `h_out = h_out.view(-1, hidden)` | Simple single-layer LSTM |
| **lstm_out[:, -1, :]** | `last = lstm_out[:, -1, :]` | Multi-layer or need all outputs |

**Why h_out works for single layer:**
- For `num_layers=1`, `h_out` shape is `(1, batch, hidden)`
- After `view(-1, hidden)` → `(batch, hidden)`
- This IS the final hidden state, same as `lstm_out[:, -1, :]`

**Warning:** For `num_layers > 1`, `h_out` contains states from ALL layers stacked. Use `h_out[-1]` to get only the last layer's state.

### Simple Training Loop (No DataLoader)

**Course pattern for small datasets - train on full batch:**

```python
num_epochs = 2000
learning_rate = 0.01

# Very small network for simple time series!
input_size = 1
hidden_size = 2  # Minimal!
num_layers = 1
num_classes = 1  # Regression output

lstm = LSTM(num_classes, input_size, hidden_size, num_layers)

criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(lstm.parameters(), lr=learning_rate)

# Training loop - full batch, no DataLoader!
for epoch in range(num_epochs):
    outputs = lstm(trainX)
    optimizer.zero_grad()

    loss = criterion(outputs, trainY)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, loss: {loss.item():.5f}")
```

**Key observations:**
- **hidden_size=2**: Surprisingly small! Works for simple patterns
- **2000 epochs**: Long training compensates for small network
- **lr=0.01**: Higher than usual (0.001) for Adam
- **No DataLoader**: Full batch training for small dataset

## LSTM Output Comparison Table

| Output | Shape | Use Case |
|--------|-------|----------|
| `lstm_out` | `(batch, seq_len, hidden)` | Need all time steps (seq2seq) |
| `lstm_out[:, -1, :]` | `(batch, hidden)` | Many-to-one, standard approach |
| `h_out` | `(num_layers, batch, hidden)` | Access hidden state directly |
| `h_out[-1]` or `h_out.view(-1, hidden)` | `(batch, hidden)` | Last layer's hidden state |
| `c_out` | `(num_layers, batch, hidden)` | Cell state (rarely used directly) |

## Hyperparameters Comparison: Simple vs Complex LSTM

| Parameter | LSTM-2 (Simple) | Production LSTM |
|-----------|-----------------|-----------------|
| hidden_size | 2 | 64-256 |
| num_layers | 1 | 2-3 |
| num_epochs | 2000 | 50-200 |
| learning_rate | 0.01 | 0.001 |
| batch_size | Full batch | 32-128 |
| seq_length | 4 | 24-168 (depends on data) |

**When to use simple:**
- Univariate time series with clear pattern
- Small dataset (< 200 samples)
- Quick prototyping

**When to use complex:**
- Multivariate data
- Long-term dependencies
- Production deployment

---

# ER Admission LSTM Patterns (Course Examples)

### Critical: Time Series Train/Test Split with Gap

**Don't just split by percentage!** You need a gap to avoid data leakage:

```python
# Dataset for ER admission prediction
all_data = TimeSeriesDataSet(data_folder,
                history_samples=24*14,  # 14 days of history
                horizon_samples=24*3)   # 3 days ahead prediction

# PROPER split with GAP!
train_set = torch.utils.data.Subset(
    all_data,
    list(range(int(len(all_data)*0.9)))
)

# Gap = history_samples + horizon_samples to prevent ANY overlap!
test_set = torch.utils.data.Subset(
    all_data,
    list(range(
        int(len(all_data)*0.9) + all_data.history_samples + all_data.horizon_samples,
        len(all_data)
    ))
)

print(f"Train set: {len(train_set)}: from {train_set.indices[0]} to: {train_set.indices[-1]}")
print(f"Test set: {len(test_set)}: from {test_set.indices[0]} to: {test_set.indices[-1]}")
```

**Why the gap?** Without it, test samples could include history that overlaps with training data!

### Critical: Scaler Fit on Train Data ONLY

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler(feature_range=(0, 1))

# WRONG: fit on all data
# scaler.fit(all_data.df['n'].values.reshape(-1,1))

# CORRECT: fit ONLY on train data range!
train_end = len(train_set) + all_data.history_samples + all_data.horizon_samples
scaler.fit(all_data.df['n'].iloc[:train_end].values.reshape(-1, 1))

# Transform ALL data with train-fitted scaler
all_data.df[:] = scaler.transform(all_data.df)

print(f"min-max after scaling: {all_data.df['n'].min()} - {all_data.df['n'].max()}")
```

### Key Parameters Summary (ER Admission)

| Parameter | Single Channel | Multi-Channel | Notes |
|-----------|---------------|---------------|-------|
| history_samples | 24x14 (336) | 24x14 (336) | 14 days |
| horizon_samples | 24x3 (72) | 24x3 (72) | 3 days |
| hidden_dim | 100 | 100 | LSTM hidden size |
| batch_size | 200 | 200 | |
| learning_rate | 0.001 | 0.001 | Adam default |
| n_epochs | 15-25 | 25 | |
| num_channels | 1 | 33 | value + weekday(7) + hour(24) + holiday(1) |

### Troubleshooting LSTM

| Problem | Cause | Solution |
|---------|-------|----------|
| Loss suddenly jumps | Gradient explosion | Use rollback mechanism, reduce LR |
| Model doesn't converge | Vanishing gradients | Shorten history_samples |
| Training very slow | Long sequences | Reduce batch_size, use GPU |
| Test MSE much worse | Data leakage | Ensure proper gap in train/test split |
| NaN loss | Exploding gradients | Add gradient clipping |

---

## See Also

**Prerequisites**
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning concepts for LSTM training
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data preparation and normalization for time series
- [Tensors Operations](../../pytorch-mastery/reference/tensors_operations.md) - Tensor reshaping for sequence models

**Related Concepts**
- [Loss Functions](../../deep-learning-core/reference/loss_functions.md) - MSE loss for regression, CrossEntropy for classification
- [Optimization](../../deep-learning-core/reference/optimization.md) - Learning rate scheduling for LSTM training
- [Training Patterns](../../pytorch-mastery/reference/training_patterns.md) - Training loop patterns with gradient clipping
- [Memory Management](../../pytorch-mastery/reference/memory_management.md) - GPU memory optimization for long sequences

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - How attention mechanisms replaced LSTM for many tasks
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Transformer-based alternative to bidirectional LSTM
- [Embeddings Guide](../../rag-retrieval/reference/embeddings_guide.md) - Modern embedding approaches compared to LSTM encoders

**Within This Skill**
- [RNN Fundamentals](rnn_fundamentals.md) - Basic recurrent architecture that LSTM improves upon
- [Text Generation](text_generation.md) - Using LSTM for language modeling and text generation
- [Sequence Classification](sequence_classification.md) - LSTM-based classification models
