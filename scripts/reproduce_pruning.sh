#!/usr/bin/env bash
# Reproduce the pruning study end to end: train one photometric map per seed, prune each six ways under PUP 3D-GS's
# protocol (2 rounds x 5000 fine-tuning steps), run the full-map control, benchmark render speed, export .ply files,
# and draw the shareable table and collage. Run from the repository root:
#   bash scripts/reproduce_pruning.sh
# Settings can be overridden through the environment, e.g. SEEDS="42" ROUNDS=1 FINETUNE=300 TAG=one_shot.
# Needs the playroom photos in datasets/db/playroom (see README, Dataset). Runs that already exist are reused.
# On an RTX PRO 4000: a few minutes of training plus about 15 min of pruning, control and benchmarks per seed.
set -euo pipefail

SEEDS=${SEEDS:-"42 43 44"}
ITERATIONS=${ITERATIONS:-10000}
ROUNDS=${ROUNDS:-2}
FINETUNE=${FINETUNE:-5000}
TAG=${TAG:-pup_protocol}
VIEW=${VIEW:-DSC05763}  # a test view (every 8th photo) used for the renders in the collage

runs=()
for seed in $SEEDS; do runs+=("runs/playroom_photometric_seed$seed"); done

echo "=== 1/5 train maps (skips seeds that already have runs/playroom_photometric_seedN/metrics.json)"
uv run python scripts/run_study.py --losses photometric --seeds $SEEDS --iterations "$ITERATIONS"

for run in "${runs[@]}"; do
    echo "=== 2/5 prune $run six ways"
    uv run python scripts/prune_with_renders.py "$run" "$VIEW" --rounds "$ROUNDS" --finetune "$FINETUNE" --tag "$TAG" --save-maps
    echo "=== 3/5 control: fine-tune the full map of $run the same way, without pruning"
    uv run python scripts/prune_control.py "$run" "$VIEW" --rounds "$ROUNDS" --finetune "$FINETUNE" --tag "$TAG"
    echo "=== 4/5 render speed and .ply export for $run"
    uv run python scripts/prune_fps.py "$run" --tag "$TAG" --ply
done

echo "=== 5/5 table and collage"
uv run python scripts/prune_figures.py "${runs[@]}" --view "$VIEW" --tag "$TAG" \
    --title "Pruning, ${ROUNDS} round(s) x ${FINETUNE} fine-tune steps"
