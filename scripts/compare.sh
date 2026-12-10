#!/usr/bin/env bash
# Times src/main.cu and every versions/*.cu on this GPU (3 runs each). Usage: ./scripts/compare.sh [runs]
cd "$(dirname "$0")/.." || exit 1
RUNS="${1:-3}"
for f in src/main.cu versions/*.cu; do ./scripts/run.sh "$f" "$RUNS" | tail -2; done
