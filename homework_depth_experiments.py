import time
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from fully_connected_basics import models, datasets, utils

EPOCHS = 5
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, test_loader = datasets.get_mnist_loaders(batch_size=BATCH_SIZE)
os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)

base_layers = [
    {"type": "linear", "size": 128}, {"type": "relu"},
    {"type": "linear", "size": 128}, {"type": "relu"},
    {"type": "linear", "size": 128}, {"type": "relu"},
    {"type": "linear", "size": 128}, {"type": "relu"},
    {"type": "linear", "size": 128}, {"type": "relu"},
    {"type": "linear", "size": 128}, {"type": "relu"},
]

configs = {
    "1_layer": [],
    "2_layers": base_layers[:2],
    "3_layers": base_layers[:4],
    "5_layers": base_layers[:8],
    "7_layers": base_layers[:12],
}


def train_and_log(name, model, use_regularization=False):
    if use_regularization and len(configs[name]) > 0:
        reg_layers = []
        hidden_count = len(configs[name]) // 2
        for i in range(hidden_count):
            reg_layers.append({"type": "linear", "size": 128})
            reg_layers.append({"type": "batch_norm"})
            reg_layers.append({"type": "relu"})
            reg_layers.append({"type": "dropout", "rate": 0.3})
        model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=reg_layers).to(DEVICE)

    print(f"\n{name}: params={utils.count_parameters(model)}")
    start = time.time()
    history = trainer_like_train(model, train_loader, test_loader, epochs=EPOCHS)
    total_time = time.time() - start
    history["total_time"] = total_time
    history["params"] = utils.count_parameters(model)
    print(f"time={total_time:.1f}s, final train acc={history['train_accs'][-1]:.4f}, final test acc={history['test_accs'][-1]:.4f}")
    return history


def trainer_like_train(model, train_loader, test_loader, epochs=EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    history = {"train_accs": [], "test_accs": [], "train_losses": [], "test_losses": []}

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        model.eval()
        total_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                total_loss += loss.item()
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        test_loss = total_loss / len(test_loader)
        test_acc = correct / total

        history["train_losses"].append(train_loss)
        history["test_losses"].append(test_loss)
        history["train_accs"].append(train_acc)
        history["test_accs"].append(test_acc)
        print(f"Epoch {epoch+1}/{epochs}: train acc={train_acc:.4f}, test acc={test_acc:.4f}")
    return history


def plot_histories(histories, title, filename):
    plt.figure(figsize=(10, 5))
    for name, h in histories.items():
        epochs = range(1, len(h["train_accs"]) + 1)
        plt.plot(epochs, h["train_accs"], label=f"{name} train")
        plt.plot(epochs, h["test_accs"], "--", label=f"{name} test")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# 1.1
histories = {}
results = {}
for name, layers in configs.items():
    model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=layers).to(DEVICE)
    history = train_and_log(name, model, use_regularization=False)
    histories[name] = history
    results[name] = {
        "params": history["params"],
        "time": history["total_time"],
        "final_train_acc": history["train_accs"][-1],
        "final_test_acc": history["test_accs"][-1],
    }

plot_histories(histories, "Depth comparison (no regularization)", "plots/depth_curves.png")

# 1.2
reg_histories = {}
reg_results = {}
for name, layers in configs.items():
    model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=layers).to(DEVICE)
    history = train_and_log(name, model, use_regularization=True)
    reg_histories[name] = history
    gap = history["train_accs"][-1] - history["test_accs"][-1]
    reg_results[name] = {
        "params": history["params"],
        "time": history["total_time"],
        "final_train_acc": history["train_accs"][-1],
        "final_test_acc": history["test_accs"][-1],
        "train_test_gap": gap,
    }

plot_histories(reg_histories, "Depth comparison (Dropout + BatchNorm)", "plots/depth_curves_regularized.png")

with open("results/depth_results.json", "w", encoding="utf-8") as f:
    json.dump({"no_regularization": results, "dropout_batchnorm": reg_results}, f, ensure_ascii=False, indent=2)

