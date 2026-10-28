from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    results = Path("results")
    files = sorted(results.glob("*_fl_results.csv"))
    if not files:
        raise SystemExit("No results/*_fl_results.csv files were found")
    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for filename in files:
        frame = pd.read_csv(filename)
        if {"round", "accuracy"}.issubset(frame.columns):
            plt.plot(frame["round"], frame["accuracy"], marker="o", label=filename.stem)
    plt.xlabel("Federated-learning round")
    plt.ylabel("Accuracy")
    plt.title("Medical FL configuration comparison")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "accuracy_comparison.png", dpi=300)
    print(f"Saved {output / 'accuracy_comparison.png'}")


if __name__ == "__main__":
    main()

