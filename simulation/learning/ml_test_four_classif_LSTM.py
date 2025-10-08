import os
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import sys
import matplotlib.pyplot as plt

""" 
step_frequencies:
Slow walking: 1.4 Hz 
Normal walking: 2.0 Hz
Fast walking: 2.4 Hz

mpc_frequency = 100

mpc_rate =  1/(mpc_frequency * dt) = 46Hz
100 * dt = 1/46
dt = 1 / (100 * 46) = 0.0002174s
Physics Engine: 4600Hz (dt=0.0002174s) 
    |
MPC Controller: 46Hz (runs every 100 physics steps)  
    |
Data: 46Hz (recorded at each MPC call)
as a result: 
features_per_Step = 46 (there are more tbh in the data, but I use only these, so 46)

window size == 2 * (sampling rate / frequency) => 2 * (46/1.4) = 2 * 32.857 = 65.714 ~ 66

ORIGINAL CONFIG (Overfitting observed):
window = 3, stride = 1
input_dim = 138 (46 * 3)
hidden_dim = 552 (138 * 4)(all hidden layer have same input_dim and output_dim (except last layer))
Epochs = 60
Optimizer = Adam

RESULTS:
Classification Report:
              precision    recall  f1-score   support

        sand       0.90      0.79      0.84      1666
    concrete       0.68      0.57      0.62      1666
       grass       0.97      0.98      0.97      1666
        wood       0.65      0.82      0.72      1666

    accuracy                           0.79      6664
   macro avg       0.80      0.79      0.79      6664
weighted avg       0.80      0.79      0.79      6664

- WHile grass and wood are classified well, sand and concrete are not.
- Overfitting observed, as training accuracy is much higher than test accuracy.
- The model struggles with sand and concrete, likely due to their similar features.
- The model must be overfitting to the training data, so I can prune it.
- A good enough generalization without overfitting or underfitting, but my goal is to overfit.

CONFIG-1:
changed hidden_dim o 2048 (4x the original)

RESULTS:
Classification Report:
              precision    recall  f1-score   support

        sand       0.31      0.98      0.47      1666
    concrete       0.85      0.25      0.38      1666
       grass       0.96      0.30      0.45      1666
        wood       0.81      0.21      0.34      1666

    accuracy                           0.43      6664
   macro avg       0.73      0.43      0.41      6664
weighted avg       0.73      0.43      0.41      6664
- waay waay time consuming then the original config, and the results are worse I think.
- high bias towards sand.
- experiences class imbalance I think.
"""
# ----------------------
# Data Loading Function
# ----------------------
def load_data_from_file(filename, label, window_size=60, stride=1): # window size ==? 2 * (sampling rate / frequency)
    with h5py.File(filename, 'r') as f:
        group = f['recordings']

        #qvel = np.squeeze(group['qvel'])   # (8333, 18)
        contact_forces = np.squeeze(group['contact_forces'])  # (8333, 12)
        tau = np.squeeze(group['tau_ctrl_setpoint'])  # (8333, 12)

        features = np.concatenate([contact_forces, tau], axis=-1)  # (8333, 46)

        X, y = [], []
        for start in range(0, features.shape[0] - window_size, stride): # lenght of it is window_size * features_per_Step
            window = features[start:start + window_size]
            X.append(window)  
            y.append(label)

        return np.array(X), np.array(y)

# ----------------------
# File Paths & Labels
# ----------------------
data_dir_candidates = []

env_data_dir = os.environ.get("QUAD_PYMPC_DATA_DIR")
if env_data_dir:
    data_dir_candidates.append(Path(env_data_dir).expanduser())

script_dir = Path(__file__).resolve().parent
data_dir_candidates.append(script_dir)
data_dir_candidates.append(Path("~/Desktop/H5_Viewer").expanduser())

data_dir = None
for candidate in data_dir_candidates:
    if candidate and candidate.exists():
        data_dir = candidate
        break

if data_dir is None:
    search_paths = ", ".join(str(path) for path in data_dir_candidates if path)
    raise FileNotFoundError(
        "Could not locate dataset directory. Checked: " + search_paths
    )

materials = {
    "sand": 0,
    "concrete": 1,
    "grass": 2,
    "wood": 3
}

X_list, y_list = [], []

for material, label in materials.items():
    file_path = data_dir / f"ep=1_steps=24999_{material}_samp.h5"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {file_path}")
    X_mat, y_mat = load_data_from_file(file_path, label)
    X_list.append(X_mat)
    y_list.append(y_mat)
    print(f"Loaded {material}: {X_mat.shape[0]} samples")

# Combine all data
X_all = np.vstack(X_list)
y_all = np.hstack(y_list)
print(f"Total samples: {X_all.shape[0]}")

# ----------------------
# Preprocessing
# ----------------------
# Reshape to 2D for scaling: (samples * time_steps, features)
time_steps = X_all.shape[1]
feature_dim = X_all.shape[2]
X_all_reshaped = X_all.reshape(-1, feature_dim)
scaler = StandardScaler()
X_all_scaled = scaler.fit_transform(X_all_reshaped)

# Reshape back to 3D: (samples, time_steps, features)
X_all = X_all_scaled.reshape(X_all.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True) # batch_size can be adjusted, is atm 32

# ----------------------
# Model Definition (LSTM Version)
# ----------------------
class SurfaceClassifierLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=168, num_layers=2, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]  # Take last timestep
        return self.fc(last_output)

# Initialize the LSTM model
model = SurfaceClassifierLSTM(input_size=feature_dim, hidden_size=128, num_layers=2, num_classes=len(materials))

optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# ----------------------
# Training Loop
# ----------------------
epochs = 30  # Number of epochs can be adjusted
report_history = []

class_names = list(materials.keys())
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    total_samples = 0
    for i, (batch_X, batch_y) in enumerate(train_loader, 1):
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        batch_size = batch_X.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size
        
        # Progress bar
        progress = int(50 * i / len(train_loader)) 
        bar = '█' * progress + '-' * (50 - progress)
        avg_loss = running_loss / total_samples
        sys.stdout.write(f"\rEpoch {epoch+1}/{epochs} [{bar}] Loss: {avg_loss:.4f}")
        sys.stdout.flush()

    print()
    print(f"Final Epoch {epoch+1} Loss: {running_loss / total_samples:.4f}")

    model.eval()
    with torch.no_grad():
        epoch_logits = model(X_test)
        epoch_preds = torch.argmax(epoch_logits, dim=1)

    report_dict = classification_report(
        y_test.numpy(),
        epoch_preds.numpy(),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_history.append(report_dict)

    epoch_accuracy = report_dict["accuracy"]
    epoch_macro_f1 = report_dict["macro avg"]["f1-score"]
    print(f"Validation accuracy: {epoch_accuracy:.4f} | Macro F1: {epoch_macro_f1:.4f}")
    print()


# ----------------------
# Evaluation
# ----------------------
model.eval()
with torch.no_grad():
    final_logits = model(X_test)
    preds = torch.argmax(final_logits, dim=1)

print("\nClassification Report:")
print(
    classification_report(
        y_test.numpy(),
        preds.numpy(),
        target_names=class_names,
        zero_division=0,
    )
)


# ----------------------
# Metric Visualization
# ----------------------
def plot_epoch_metrics(history, class_labels, output_dir="plots"):
    if not history:
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs_axis = np.arange(1, len(history) + 1)
    tracked_metrics = ["precision", "recall", "f1-score"]

    fig, axes = plt.subplots(len(tracked_metrics), 1, figsize=(10, 4 * len(tracked_metrics)), sharex=True)
    if len(tracked_metrics) == 1:
        axes = [axes]

    for ax, metric_name in zip(axes, tracked_metrics):
        for label in class_labels:
            values = [epoch[label][metric_name] for epoch in history]
            ax.plot(epochs_axis, values, label=label)

        macro_values = [epoch["macro avg"][metric_name] for epoch in history]
        weighted_values = [epoch["weighted avg"][metric_name] for epoch in history]
        ax.plot(epochs_axis, macro_values, label="macro avg", linestyle="--", color="black")
        ax.plot(epochs_axis, weighted_values, label="weighted avg", linestyle=":", color="gray")

        ax.set_title(f"{metric_name.title()} Over Epochs")
        ax.set_ylabel(metric_name.title())
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    axes[-1].set_xlabel("Epoch")
    axes[0].legend(ncol=3, fontsize=9)
    fig.tight_layout()
    metrics_path = output_path / "classification_report_metrics_over_epochs.png"
    fig.savefig(metrics_path, dpi=200)
    plt.close(fig)

    accuracy_values = [epoch["accuracy"] for epoch in history]
    plt.figure(figsize=(10, 4))
    plt.plot(epochs_axis, accuracy_values, marker="o", linewidth=2)
    plt.title("Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    accuracy_path = output_path / "accuracy_over_epochs.png"
    plt.savefig(accuracy_path, dpi=200)
    plt.close()

    print(f"Saved metric plots to {metrics_path.parent.resolve()}")


plot_epoch_metrics(report_history, class_names)
