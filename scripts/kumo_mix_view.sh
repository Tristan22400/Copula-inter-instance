#!/bin/bash
# A mixture "view" of two sharded datasets: shard 2k is shard k of A, shard 2k+1 is shard k of B
# (symlinks, nothing copied), so a run reads both priors in equal parts through one dataset_dir.
# The view carries A's manifest.json and overlay.json (the loader pins the overlay to the manifest
# digest), and B's overlay shards must exist for the same K. Usage (run where the data are mounted):
#     scripts/kumo_mix_view.sh <A pit dir> <B pit dir> <out pit dir> <overlay name> <K shards each>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
A=$(realpath "$1"); B=$(realpath "$2"); OUT="$3"; OV="$4"; K="$5"
mkdir -p "$OUT/../overlays/$OV"
OUT=$(realpath "$OUT"); OVO=$(realpath "$OUT/../overlays/$OV")
for ((k = 0; k < K; k++)); do
    for side in 0 1; do
        if [ "$side" -eq 0 ]; then src="$A"; else src="$B"; fi
        s=$(printf "shard_%06d" "$k"); d=$(printf "shard_%06d" $((2 * k + side)))
        for ext in pt count.json; do
            ln -sfn "$src/$s.$ext" "$OUT/$d.$ext"
            ln -sfn "$src/../overlays/$OV/$s.$ext" "$OVO/$d.$ext"
        done
    done
done
cp "$A/manifest.json" "$OUT/manifest.json"
cp "$A/../overlays/$OV/overlay.json" "$OVO/overlay.json"
source scripts/_env.sh
python - "$OUT" "$K" "$A" <<'PY'
import sys, torch
out, k, a = sys.argv[1], int(sys.argv[2]), sys.argv[3]
size = int(torch.load(f"{a}/meta.pt", weights_only=True)["shard_size"])
torch.save({"n_total": 2 * k * size, "shard_size": size}, f"{out}/meta.pt")
print(f"mixture view: {2 * k} shards, {2 * k * size} episodes")
PY
