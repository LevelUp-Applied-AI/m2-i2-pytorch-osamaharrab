import json
import time
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


class HousingModel(nn.Module):
    def __init__(self, input_size=5, hidden_size=32):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


def load_data(csv_path="data/housing.csv"):
    df = pd.read_csv(csv_path)

    feature_cols = [
        "area_sqm",
        "bedrooms",
        "floor",
        "age_years",
        "distance_to_center_km"
    ]

    X = df[feature_cols].copy()
    y = df[["price_jod"]].copy()

    X_mean = X.mean()
    X_std = X.std()
    X_scaled = (X - X_mean) / X_std

    y_mean = y.mean()
    y_std = y.std()
    y_scaled = (y - y_mean) / y_std

    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled.values, dtype=torch.float32)

    return X_tensor, y_tensor, y_mean.iloc[0], y_std.iloc[0]


def split_data(X_tensor, y_tensor, seed=42):
    torch.manual_seed(seed)
    indices = torch.randperm(len(X_tensor))

    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    split_idx = int(0.8 * len(X_tensor))

    X_train = X_shuffled[:split_idx]
    X_test = X_shuffled[split_idx:]
    y_train = y_shuffled[:split_idx]
    y_test = y_shuffled[split_idx:]

    return X_train, X_test, y_train, y_test


def calculate_metrics(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))

    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    return mae, r2


def run_experiment(
    X_train,
    X_test,
    y_train,
    y_test,
    y_mean,
    y_std,
    learning_rate,
    hidden_size,
    num_epochs
):
    model = HousingModel(input_size=5, hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()

        predictions = model(X_train)
        train_loss = criterion(predictions, y_train)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

    training_time = time.time() - start_time

    model.eval()
    with torch.no_grad():
        train_predictions = model(X_train)
        test_predictions = model(X_test)

        final_train_loss = criterion(train_predictions, y_train).item()
        final_test_loss = criterion(test_predictions, y_test).item()

        actual_scaled = y_test.numpy().flatten()
        predicted_scaled = test_predictions.numpy().flatten()

        actual = (actual_scaled * y_std) + y_mean
        predicted = (predicted_scaled * y_std) + y_mean

        test_mae, test_r2 = calculate_metrics(actual, predicted)

    result = {
        "learning_rate": learning_rate,
        "hidden_size": hidden_size,
        "epochs": num_epochs,
        "final_train_loss": final_train_loss,
        "final_test_loss": final_test_loss,
        "test_mae": float(test_mae),
        "test_r2": float(test_r2),
        "training_time_sec": float(training_time)
    }

    return result


def print_leaderboard(results, top_n=10):
    print("\nRank | LR      | Hidden | Epochs | Test MAE    | Test R²   | Time (s)")
    print("-----|---------|--------|--------|-------------|-----------|---------")

    for i, result in enumerate(results[:top_n], start=1):
        print(
            f"{i:>4} | "
            f"{result['learning_rate']:<7} | "
            f"{result['hidden_size']:<6} | "
            f"{result['epochs']:<6} | "
            f"{result['test_mae']:<11.2f} | "
            f"{result['test_r2']:<9.4f} | "
            f"{result['training_time_sec']:<7.2f}"
        )


def save_plot(results, output_path="experiment_summary.png"):
    plt.figure(figsize=(10, 6))

    hidden_sizes = sorted(set(r["hidden_size"] for r in results))

    for hidden_size in hidden_sizes:
        subset = [r for r in results if r["hidden_size"] == hidden_size]
        subset = sorted(subset, key=lambda x: (x["learning_rate"], x["epochs"]))

        x_vals = [str((r["learning_rate"], r["epochs"])) for r in subset]
        y_vals = [r["test_mae"] for r in subset]

        plt.plot(x_vals, y_vals, marker="o", label=f"hidden={hidden_size}")

    plt.xticks(rotation=45, ha="right")
    plt.xlabel("(learning_rate, epochs)")
    plt.ylabel("Test MAE")
    plt.title("Experiment Summary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    X_tensor, y_tensor, y_mean, y_std = load_data("data/housing.csv")
    X_train, X_test, y_train, y_test = split_data(X_tensor, y_tensor, seed=42)

    learning_rates = [0.001, 0.003, 0.01, 0.03]
    hidden_sizes = [32, 64, 128]
    epochs_list = [200, 500, 1000]

    configs = list(itertools.product(learning_rates, hidden_sizes, epochs_list))
    results = []

    total_runs = len(configs)

    for idx, (lr, hidden_size, epochs) in enumerate(configs, start=1):
        print(f"Running {idx}/{total_runs}: lr={lr}, hidden={hidden_size}, epochs={epochs}")

        result = run_experiment(
            X_train,
            X_test,
            y_train,
            y_test,
            y_mean,
            y_std,
            learning_rate=lr,
            hidden_size=hidden_size,
            num_epochs=epochs
        )

        results.append(result)

    results = sorted(results, key=lambda x: x["test_mae"])

    with open("experiments.json", "w") as f:
        json.dump(results, f, indent=2)

    print_leaderboard(results, top_n=10)
    save_plot(results, "experiment_summary.png")

    print("\nBest configuration:")
    print(json.dumps(results[0], indent=2))


if __name__ == "__main__":
    main()