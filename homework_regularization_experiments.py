import time
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from fully_connected_basics import models, datasets, utils

EPOCHS = 8
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, test_loader = datasets.get_mnist_loaders(batch_size=BATCH_SIZE)
os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)


def make_layers(dropout=None, batchnorm=False):
    sizes = [256, 128, 64]
    layers = []
    for size in sizes:
        layers.append({"type": "linear", "size": size})
        if batchnorm:
            layers.append({"type": "batch_norm"})
        layers.append({"type": "relu"})
        if dropout is not None:
            layers.append({"type": "dropout", "rate": dropout})
    return layers


def train_model(model, epochs=EPOCHS, weight_decay=0.0, adaptive_dropout=False, adaptive_momentum=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    history = {"train_accs": [], "test_accs": [], "train_losses": [], "test_losses": []}

    for epoch in range(epochs):
        if adaptive_dropout:
            p = 0.1 + 0.4 * (epoch / max(1, epochs - 1))
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.p = p

        if adaptive_momentum:
            momentum = 0.9 - 0.8 * (epoch / max(1, epochs - 1))
            for m in model.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.momentum = momentum

        model.train()
        correct, total, total_loss = 0, 0, 0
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
        train_acc = correct / total
        train_loss = total_loss / len(train_loader)

        model.eval()
        correct, total, total_loss = 0, 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                total_loss += loss.item()
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        test_acc = correct / total
        test_loss = total_loss / len(test_loader)

        history["train_accs"].append(train_acc)
        history["test_accs"].append(test_acc)
        history["train_losses"].append(train_loss)
        history["test_losses"].append(test_loss)
        print(f"Epoch {epoch+1}/{epochs}: train acc={train_acc:.4f}, test acc={test_acc:.4f}")
    return history


def get_weights(model):
    weights = []
    for name, p in model.named_parameters():
        if "weight" in name and p.dim() == 2:
            weights.append(p.detach().cpu().flatten())
    return torch.cat(weights).numpy()


def plot_histories(histories, title, filename):
    plt.figure(figsize=(10, 5))
    for name, h in histories.items():
        epochs = range(1, len(h["train_accs"]) + 1)
        plt.plot(epochs, h["train_accs"], label=f"{name} train")
        plt.plot(epochs, h["test_accs"], "--", label=f"{name} test")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def run_experiment(name, layers, weight_decay=0.0, adaptive_dropout=False, adaptive_momentum=False):
    model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=layers).to(DEVICE)
    print(f"\n{name}: params={utils.count_parameters(model)}")
    start = time.time()
    history = train_model(model, epochs=EPOCHS, weight_decay=weight_decay,
                          adaptive_dropout=adaptive_dropout, adaptive_momentum=adaptive_momentum)
    total_time = time.time() - start
    history["time"] = total_time
    history["params"] = utils.count_parameters(model)
    history["weights"] = get_weights(model)
    gap = history["train_accs"][-1] - history["test_accs"][-1]
    print(f"time={total_time:.1f}s, test acc={history['test_accs'][-1]:.4f}, gap={gap:.4f}")
    return history


# 3.1
experiments = {
    "no_regularization": make_layers(dropout=None, batchnorm=False),
    "dropout_0.1": make_layers(dropout=0.1, batchnorm=False),
    "dropout_0.3": make_layers(dropout=0.3, batchnorm=False),
    "dropout_0.5": make_layers(dropout=0.5, batchnorm=False),
    "batchnorm_only": make_layers(dropout=None, batchnorm=True),
    "dropout_0.3_batchnorm": make_layers(dropout=0.3, batchnorm=True),
}

histories = {}
results = {}
weights_to_plot = {}

for name, layers in experiments.items():
    history = run_experiment(name, layers, weight_decay=0.0)
    histories[name] = history
    weights_to_plot[name] = history["weights"]
    results[name] = {
        "params": history["params"],
        "time": history["time"],
        "final_train_acc": history["train_accs"][-1],
        "final_test_acc": history["test_accs"][-1],
        "train_test_gap": history["train_accs"][-1] - history["test_accs"][-1],
    }

history = run_experiment("l2_weight_decay", make_layers(dropout=None, batchnorm=False), weight_decay=1e-4)
histories["l2_weight_decay"] = history
weights_to_plot["l2_weight_decay"] = history["weights"]
results["l2_weight_decay"] = {
    "params": history["params"],
    "time": history["time"],
    "final_train_acc": history["train_accs"][-1],
    "final_test_acc": history["test_accs"][-1],
    "train_test_gap": history["train_accs"][-1] - history["test_accs"][-1],
}

plot_histories(histories, "Regularization comparison", "plots/regularization_curves.png")

names = list(weights_to_plot.keys())
fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.5 * len(names)))
if len(names) == 1:
    axes = [axes]
for ax, name in zip(axes, names):
    ax.hist(weights_to_plot[name], bins=50)
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/regularization_weights.png")
plt.close()

# 3.2
adaptive_histories = {}
adaptive_results = {}

h = run_experiment("adaptive_dropout", make_layers(dropout=0.1, batchnorm=False), adaptive_dropout=True)
adaptive_histories["adaptive_dropout"] = h
adaptive_results["adaptive_dropout"] = {"final_test_acc": h["test_accs"][-1], "gap": h["train_accs"][-1] - h["test_accs"][-1]}

for momentum in [0.1, 0.9]:
    layers = make_layers(dropout=None, batchnorm=True)
    model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=layers).to(DEVICE)
    
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.momentum = momentum
    print(f"\nBatchNorm momentum={momentum}: params={utils.count_parameters(model)}")
    start = time.time()
    history = train_model(model, epochs=EPOCHS)
    history["time"] = time.time() - start
    name = f"batchnorm_momentum_{momentum}"
    adaptive_histories[name] = history
    adaptive_results[name] = {"final_test_acc": history["test_accs"][-1], "gap": history["train_accs"][-1] - history["test_accs"][-1]}
    print(f"time={history['time']:.1f}s, test acc={history['test_accs'][-1]:.4f}")

h = run_experiment("adaptive_batchnorm_momentum", make_layers(dropout=None, batchnorm=True), adaptive_momentum=True)
adaptive_histories["adaptive_batchnorm_momentum"] = h
adaptive_results["adaptive_batchnorm_momentum"] = {"final_test_acc": h["test_accs"][-1], "gap": h["train_accs"][-1] - h["test_accs"][-1]}

h = run_experiment("dropout_bn_l2", make_layers(dropout=0.3, batchnorm=True), weight_decay=1e-4)
adaptive_histories["dropout_bn_l2"] = h
adaptive_results["dropout_bn_l2"] = {"final_test_acc": h["test_accs"][-1], "gap": h["train_accs"][-1] - h["test_accs"][-1]}

plot_histories(adaptive_histories, "Adaptive / combined regularization", "plots/regularization_adaptive_curves.png")

with open("results/regularization_results.json", "w", encoding="utf-8") as f:
    json.dump({"comparison": results, "adaptive": adaptive_results}, f, ensure_ascii=False, indent=2)

