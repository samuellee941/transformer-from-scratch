import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tinylm.tokenizer import Tokenizer, _chunk_boundaries

_tokenizer: Tokenizer | None = None


def _init(vocab_path: str, merges_path: str, special_tokens: list[str]) -> None:
    global _tokenizer
    _tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens)


def _encode(job: tuple[str, int, int]) -> tuple[np.ndarray, int]:
    path, start, end = job
    with open(path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    ids = _tokenizer.encode(raw.decode("utf-8", errors="ignore"))
    return np.asarray(ids, dtype=np.uint16), len(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--tokenizer", default="tokenizer/tinystories-10k")
    parser.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    vocab_path, merges_path = f"{args.tokenizer}-vocab.json", f"{args.tokenizer}-merges.txt"
    delimiter = args.special_tokens[0].encode("utf-8")
    for input_path in args.inputs:
        out_path = Path(input_path).with_suffix(".bin")
        bounds = _chunk_boundaries(input_path, max(args.workers * 32, 1), delimiter)
        jobs = [(input_path, s, e) for s, e in itertools.pairwise(bounds)]
        start = time.perf_counter()
        total_tokens = total_bytes = 0
        with (
            open(out_path, "wb") as out,
            Pool(args.workers, _init, (vocab_path, merges_path, args.special_tokens)) as pool,
        ):
            for ids, n_bytes in pool.imap(_encode, jobs):
                ids.tofile(out)
                total_tokens += len(ids)
                total_bytes += n_bytes
        elapsed = time.perf_counter() - start
        stats = {
            "input": input_path,
            "output": str(out_path),
            "tokens": total_tokens,
            "bytes": total_bytes,
            "bytes_per_token": round(total_bytes / max(total_tokens, 1), 3),
            "seconds": round(elapsed, 1),
            "throughput_mb_per_s": round(total_bytes / 1e6 / elapsed, 2),
        }
        with open(out_path.with_suffix(".json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
