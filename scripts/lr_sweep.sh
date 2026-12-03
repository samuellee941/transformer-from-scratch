#!/usr/bin/env bash
set -euo pipefail
for lr in 3e-4 1e-3 3e-3 1e-2 3e-2; do
  uv run python -m tinylm.train --config configs/tinystories.json \
    --name "sweep/lr-$lr" --max-lr "$lr" --min-lr "$(python3 -c "print($lr / 10)")" \
    --max-steps 1000 --warmup-steps 100 --eval-interval 200 --checkpoint-interval 100000
done
