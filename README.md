# transformer-from-scratch

A small decoder-only Transformer language model, its byte-level BPE tokenizer, and the full training stack, written in plain PyTorch (tensor ops, autograd and `nn.Module` only: no `torch.nn` layers, `torch.optim` or tokenizer libraries), then trained end-to-end on [TinyStories](https://arxiv.org/abs/2305.07759) on an 8 GB Apple M1.

The project follows the specification of [Stanford CS336](https://stanford-cs336.github.io/) (Spring 2026) Assignment 1. The unit tests in `tests/` come from the course's starter repository.

## What is implemented

| Component | Where | Notes |
|---|---|---|
| Byte-level BPE training | `tinylm/tokenizer.py` | GPT-2 pre-tokenisation regex, parallel pre-token counting over `<\|endoftext\|>`-aligned chunks, heap-based merge selection with incremental pair-count updates |
| BPE encoder/decoder | `tinylm/tokenizer.py` | Special-token handling (longest match first), per-pretoken cache, streaming `encode_iterable` that only cuts at whitespace boundaries that cannot change pre-tokenisation |
| Linear, Embedding, RMSNorm | `tinylm/model.py` | Truncated-normal init; RMSNorm computed in fp32 |
| SwiGLU feed-forward | `tinylm/model.py` | `W2(SiLU(W1 x) ⊙ W3 x)` |
| Rotary position embeddings | `tinylm/model.py` | Precomputed cos/sin tables, arbitrary token positions |
| Causal multi-head self-attention | `tinylm/model.py` | Hand-written scaled dot-product attention with a numerically stable softmax; optional fused kernel for training speed, tested for equivalence |
| Pre-norm Transformer LM | `tinylm/model.py` | Token embedding → N × (RMSNorm → MHA → residual, RMSNorm → SwiGLU → residual) → RMSNorm → LM head |
| Cross-entropy | `tinylm/model.py` | Log-sum-exp with max subtraction |
| AdamW | `tinylm/optim.py` | Decoupled weight decay, bias-corrected step size |
| Cosine LR schedule with warm-up, gradient clipping | `tinylm/optim.py` | |
| Data loading, checkpointing | `tinylm/data.py` | Memory-mapped `uint16` token arrays, random-offset batches |
| Training loop | `tinylm/train.py` | JSON config + CLI overrides, periodic validation, JSONL metrics, resumable checkpoints, `torch.compile` |
| Sampling | `tinylm/generate.py` | Temperature and nucleus (top-p) sampling, stops at `<\|endoftext\|>` |

All 47 tests pass (`uv run pytest`). The two tokenizer memory tests only run on Linux.

## Tokenizer

10,000-token vocabulary trained on the full TinyStories training set (2.2 GB):

| | |
|---|---|
| Training time | 49 s (8 processes) |
| Peak memory | 0.27 GB per worker |
| Compression | 4.12 bytes/token |
| Training set | 541.2M tokens |
| Validation set | 5.47M tokens |
| Longest tokens | ` accomplishment`, ` disappointment`, ` responsibility` |

The longest tokens are whole common words with their leading space, as expected for a narrow-domain corpus of children's stories.

## Model

| | |
|---|---|
| Layers / heads / d_model / d_ff | 4 / 16 / 512 / 1344 |
| Context length | 256 |
| Parameters | 22.7M total, 12.5M excluding embeddings and LM head |
| Optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1 on matrices only, clip 1.0 |
| Schedule | 200 warm-up steps, cosine decay to 0.1 × peak |
| Batch | 32 × 256 tokens |

## Learning-rate sweep

Five peak learning rates, 1,000 steps each (8.2M tokens):

![Learning-rate sweep](results/lr_sweep.png)

| peak lr | final val loss |
|---:|---:|
| 3e-4 | 2.550 |
| 1e-3 | 2.150 |
| 3e-3 | 2.152 |
| 1e-2 | 2.785 |
| 3e-2 | 3.583 |

The optimum is flat between 1e-3 and 3e-3. Above that, loss gets much worse but the runs never blow up, because gradient clipping keeps the large-step runs bounded. The main run uses 2e-3.

## Main run

5,000 steps × 32 × 256 = 41M tokens on the M1 GPU (MPS), at about 5,600 tokens/s. Results will be added here when the run completes.

## Reproducing

```bash
uv sync
uv run pytest
```

```bash
mkdir -p data
curl -L -o data/TinyStoriesV2-GPT4-train.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl -L -o data/TinyStoriesV2-GPT4-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

```bash
uv run python scripts/train_tokenizer.py
uv run python scripts/tokenize_data.py data/TinyStoriesV2-GPT4-valid.txt data/TinyStoriesV2-GPT4-train.txt
```

```bash
./scripts/lr_sweep.sh
uv run python -m tinylm.train --config configs/tinystories.json --max-lr 2e-3 --min-lr 2e-4
```

```bash
uv run python -m tinylm.generate --prompt "Once upon a time" --num-samples 3
```

## Layout

```
tinylm/        tokenizer, model, optimiser, data, training and sampling code
scripts/       tokenizer training, dataset encoding, LR sweep, plotting
configs/       training configuration
tokenizer/     trained vocabulary and merges
runs/          per-run configs and metrics (checkpoints are not tracked)
results/       plots, tables and samples
tests/         unit tests from the CS336 starter code
```

## Acknowledgements

The assignment design and unit tests are from Stanford CS336, *Language Modeling from Scratch*. The tests are reproduced under their MIT licence (`tests/LICENSE`). TinyStories is from Eldan & Li, 2023.
