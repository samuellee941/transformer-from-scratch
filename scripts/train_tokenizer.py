import argparse
import json
import resource
import sys
import time
from pathlib import Path

from tinylm.tokenizer import save_tokenizer, train_bpe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/TinyStoriesV2-GPT4-train.txt")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    parser.add_argument("--out-dir", default="tokenizer")
    parser.add_argument("--name", default="tinystories-10k")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    start = time.perf_counter()
    vocab, merges = train_bpe(args.input, args.vocab_size, args.special_tokens, num_workers=args.workers)
    elapsed = time.perf_counter() - start

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_tokenizer(vocab, merges, out / f"{args.name}-vocab.json", out / f"{args.name}-merges.txt")

    scale = 1 if sys.platform == "darwin" else 1024
    peak_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    peak_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    longest = sorted(vocab.values(), key=len, reverse=True)[:10]
    stats = {
        "input": args.input,
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "train_seconds": round(elapsed, 1),
        "peak_rss_main_gb": round(peak_self / 1e9, 2),
        "peak_rss_worker_gb": round(peak_children / 1e9, 2),
        "longest_tokens": [t.decode("utf-8", errors="replace") for t in longest],
        "first_merges": [(a.decode("utf-8", "replace"), b.decode("utf-8", "replace")) for a, b in merges[:20]],
    }
    with open(out / f"{args.name}-stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
