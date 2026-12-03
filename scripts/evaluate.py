import argparse
import json
import math

import numpy as np
import torch

from tinylm.generate import load_model
from tinylm.model import cross_entropy
from tinylm.train import pick_device


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/tinystories/checkpoint.pt")
    parser.add_argument("--data", default="data/TinyStoriesV2-GPT4-valid.bin")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default="results/final_eval.json")
    args = parser.parse_args()

    device = pick_device("auto")
    model = load_model(args.checkpoint, device)
    ctx = model.context_length
    data = np.memmap(args.data, dtype=np.uint16, mode="r")
    n_windows = (len(data) - 1) // ctx
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, n_windows, args.batch_size):
        idx = np.arange(start, min(start + args.batch_size, n_windows))[:, None] * ctx + np.arange(ctx + 1)
        window = torch.from_numpy(data[idx].astype(np.int64)).to(device)
        x, y = window[:, :-1], window[:, 1:]
        total_loss += cross_entropy(model(x), y).item() * y.numel()
        total_tokens += y.numel()
    loss = total_loss / total_tokens
    result = {"val_loss": round(loss, 4), "perplexity": round(math.exp(loss), 2), "tokens": total_tokens}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
