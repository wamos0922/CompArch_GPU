#!/usr/bin/env bash
# Build and time ANY version on this GPU. Saves the full output to results/logs/.
# Usage: ./scripts/run.sh <file.cu> [runs]
#   ./scripts/run.sh src/main.cu
#   ./scripts/run.sh versions/v3_warptile.cu 5
cd "$(dirname "$0")/.." || exit 1
SRC="$1"; RUNS="${2:-5}"
if [ -z "$SRC" ] || [ ! -f "$SRC" ]; then
    echo "Usage: ./scripts/run.sh <file.cu> [runs]"
    echo "Versions: $(ls versions/*.cu src/main.cu 2>/dev/null | tr '\n' ' ')"
    exit 1
fi
NAME="$(basename "$SRC" .cu)"; [ "$SRC" = "src/main.cu" ] && NAME="main"
mkdir -p build results/logs
LOG="results/logs/${NAME}-$(hostname)-$(date +%Y%m%d-%H%M%S).txt"
echo "==== $SRC  $(date) ====" > "$LOG"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm --format=csv >> "$LOG" 2>&1
echo "Building $SRC ..."
if ! nvcc -O3 -arch=native -lineinfo -Xptxas -v -I course -o "build/$NAME" "$SRC" >> "$LOG" 2>&1; then
    cat "$LOG"; echo "BUILD FAILED (log: $LOG)"; exit 1
fi
times=()
for i in $(seq 1 "$RUNS"); do
    echo "===== run $i of $RUNS =====" | tee -a "$LOG"
    out="$("build/$NAME" 2>&1)"; code=$?
    echo "$out" | tee -a "$LOG"
    if [ $code -ne 0 ] || ! grep -q PASS <<<"$out"; then echo "NOT PASS (log: $LOG)"; exit 1; fi
    times+=("$(grep -E '^yours' <<<"$out" | grep -oE '[0-9]+\.[0-9]+' | head -1)")
done
median=$(printf '%s\n' "${times[@]}" | sort -g | awk '{a[NR]=$1} END {if (NR%2) print a[(NR+1)/2]; else printf "%.3f\n",(a[NR/2]+a[NR/2+1])/2}')
echo "==========================================" | tee -a "$LOG"
echo "$SRC: median of $RUNS runs = $median ms (all: ${times[*]})" | tee -a "$LOG"
echo "Log saved: $LOG  -> add a row to results/RESULTS.md"
