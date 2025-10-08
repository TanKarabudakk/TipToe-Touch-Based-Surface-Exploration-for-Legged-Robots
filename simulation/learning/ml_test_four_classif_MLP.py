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

in config 
dt = 0.002
the physics engine advances the state once every 2 ms (pysichs engine advances at 500Hz per second) (1 / 0.002)


"""
# ----------------------
# Data Loading Function
# ----------------------
def load_data_from_file(filename, label, window_size=43, stride=1): # window size ==? 2 * (sampling rate / frequency)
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
# Model Definition (Two-Layer MLP Version)
# ----------------------
class SurfaceClassifierMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 128), num_classes=4):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        flat_x = x.reshape(x.size(0), -1)
        return self.network(flat_x)

flattened_input_dim = time_steps * feature_dim
model = SurfaceClassifierMLP(
    input_dim=flattened_input_dim,
    hidden_dims=(256, 128),
    num_classes=len(materials),
)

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
