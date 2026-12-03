import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir: Path) -> list[dict]:
    with open(run_dir / "metrics.jsonl") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--labels", nargs="*")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument("--x", choices=["step", "tokens", "elapsed_s"], default="step")
    args = parser.parse_args()

    labels = args.labels or [Path(r).name for r in args.runs]
    single = len(args.runs) == 1
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for i, (run, label) in enumerate(zip(args.runs, labels)):
        rows = load(Path(run))
        color = f"C{i}"
        val = [r for r in rows if "val_loss" in r]
        if single:
            ax.plot(
                [r[args.x] for r in rows], [r["train_loss"] for r in rows], color=color, alpha=0.35, lw=1, label="train"
            )
            ax.plot(
                [r[args.x] for r in val],
                [r["val_loss"] for r in val],
                color=color,
                lw=2,
                marker="o",
                ms=3,
                label="validation",
            )
        else:
            ax.plot(
                [r[args.x] for r in val], [r["val_loss"] for r in val], color=color, lw=2, marker="o", ms=3, label=label
            )
    xlabel = {"step": "step", "tokens": "tokens processed", "elapsed_s": "wall-clock seconds"}[args.x]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cross-entropy loss (nats/token)" if single else "validation loss (nats/token)")
    if args.ymax:
        ax.set_ylim(top=args.ymax)
    ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
