#!/usr/bin/env bash
# Build and run one submission on your own GPU.
# Usage: ./scripts/run.sh <your-folder-name> [runs]
#   ./scripts/run.sh haikal       -> builds submissions/haikal/main.cu, runs it 3 times
#   ./scripts/run.sh haikal 5     -> runs it 5 times
#   ./scripts/run.sh _template    -> the unchanged naive code (to measure the baseline)
cd "$(dirname "$0")/.." || exit 1

NAME="$1"
RUNS="${2:-3}"
if [ -z "$NAME" ]; then
    echo "Usage: ./scripts/run.sh <your-folder-name> [runs]"
    echo "Folders: $(ls submissions | tr '\n' ' ')"
    exit 1
fi
DIR="submissions/$NAME"
if [ ! -f "$DIR/main.cu" ]; then
    echo "Not found: $DIR/main.cu  (did you copy submissions/_template to submissions/$NAME?)"
    exit 1
fi

echo "Building $DIR/main.cu ..."
if ! nvcc -O3 -arch=native -lineinfo -I course -o "$DIR/main" "$DIR/main.cu"; then
    echo "BUILD FAILED"
    exit 1
fi

times=()
for i in $(seq 1 "$RUNS"); do
    echo "===== run $i of $RUNS ====="
    out="$("$DIR/main" 2>&1)"
    code=$?
    echo "$out"
    if [ $code -ne 0 ] || ! grep -q "PASS" <<<"$out"; then
        echo
        echo "Not PASS. Tips: zero 'out' inside run(); check __syncthreads(); try"
        echo "  compute-sanitizer --tool memcheck $DIR/main"
        exit 1
    fi
    times+=("$(grep -E '^yours' <<<"$out" | grep -oE '[0-9]+\.[0-9]+' | head -1)")
done

median=$(printf '%s\n' "${times[@]}" | sort -g | awk '{a[NR]=$1} END {if (NR%2) print a[(NR+1)/2]; else printf "%.3f\n", (a[NR/2]+a[NR/2+1])/2}')
echo "=========================================="
echo "$NAME: median of $RUNS runs = $median ms   (all: ${times[*]})"
echo "Add it to the results table in $DIR/NOTES.md"
