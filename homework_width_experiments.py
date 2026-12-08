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

# 2.1
width_configs = {
    "narrow_64_32_16": [64, 32, 16],
    "medium_256_128_64": [256, 128, 64],
    "wide_1024_512_256": [1024, 512, 256],
    "very_wide_2048_1024_512": [2048, 1024, 512],
}


def make_layers(sizes):
    layers = []
    for size in sizes:
        layers.append({"type": "linear", "size": size})
        layers.append({"type": "relu"})
    return layers


def train_model(model, epochs=EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    history = {"train_accs": [], "test_accs": [], "train_losses": [], "test_losses": []}

    for epoch in range(epochs):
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


# 2.1
histories = {}
results = {}
for name, sizes in width_configs.items():
    model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=make_layers(sizes)).to(DEVICE)
    print(f"\n{name}: params={utils.count_parameters(model)}")
    start = time.time()
    history = train_model(model, epochs=EPOCHS)
    total_time = time.time() - start
    history["total_time"] = total_time
    history["params"] = utils.count_parameters(model)
    histories[name] = history
    results[name] = {
        "sizes": sizes,
        "params": history["params"],
        "time": total_time,
        "final_train_acc": history["train_accs"][-1],
        "final_test_acc": history["test_accs"][-1],
    }
    print(f"time={total_time:.1f}s, test acc={history['test_accs'][-1]:.4f}")

plot_histories(histories, "Width comparison (same depth)", "plots/width_curves.png")

# 2.2
# Схемы: сужение, постоянная, расширение
first_sizes = [64, 256, 1024]
schemas = {
    "narrowing": lambda h: [h, max(1, h // 2), max(1, h // 4)],
    "constant": lambda h: [h, h, h],
    "widening": lambda h: [max(1, h // 4), max(1, h // 2), h],
}

heatmap = []
grid_results = {}
for first in first_sizes:
    row = []
    for schema_name, schema_fn in schemas.items():
        sizes = schema_fn(first)
        model = models.FullyConnectedModel(input_size=784, num_classes=10, layers=make_layers(sizes)).to(DEVICE)
        print(f"\nGrid: first={first}, schema={schema_name}, sizes={sizes}, params={utils.count_parameters(model)}")
        history = train_model(model, epochs=3)  # поменьше эпох для grid search
        best_test = max(history["test_accs"])
        row.append(best_test)
        grid_results[f"{first}_{schema_name}"] = {"sizes": sizes, "best_test_acc": best_test, "params": utils.count_parameters(model)}
    heatmap.append(row)

plt.figure(figsize=(7, 5))
plt.imshow(heatmap, cmap="viridis")
plt.xticks(range(len(schemas)), list(schemas.keys()))
plt.yticks(range(len(first_sizes)), first_sizes)
plt.xlabel("Schema")
plt.ylabel("First layer size")
plt.title("Grid search: best test accuracy")
plt.colorbar()
for i in range(len(first_sizes)):
    for j in range(len(schemas)):
        plt.text(j, i, f"{heatmap[i][j]:.3f}", ha="center", va="center", color="white")
plt.tight_layout()
plt.savefig("plots/width_heatmap.png")
plt.close()

with open("results/width_results.json", "w", encoding="utf-8") as f:
    json.dump({"width_comparison": results, "grid_search": grid_results}, f, ensure_ascii=False, indent=2)

