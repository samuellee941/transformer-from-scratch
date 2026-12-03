import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", nargs="?", default="runs/sweep")
    parser.add_argument("--out", default="results/lr_sweep.md")
    args = parser.parse_args()

    rows = []
    for run in sorted(Path(args.sweep_dir).iterdir()):
        cfg = json.loads((run / "config.json").read_text())
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        val = [m["val_loss"] for m in metrics if "val_loss" in m]
        final = val[-1] if val else math.nan
        diverged = not math.isfinite(metrics[-1]["train_loss"]) or metrics[-1]["step"] < cfg["max_steps"]
        rows.append((cfg["max_lr"], metrics[-1]["step"], final, min(val, default=math.nan), diverged))
    rows.sort()

    lines = ["| peak lr | steps | final val loss | best val loss | status |", "|---:|---:|---:|---:|---|"]
    for lr, steps, final, best, diverged in rows:
        lines.append(f"| {lr:g} | {steps} | {final:.3f} | {best:.3f} | {'diverged' if diverged else 'ok'} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
