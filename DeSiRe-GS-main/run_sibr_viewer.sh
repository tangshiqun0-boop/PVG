#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eval_output/waymo_reconstruction/084_stage2}"
SIBR_APP="${SIBR_APP:-SIBR_gaussianViewer_app}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Model path not found: $MODEL_PATH" >&2
  exit 1
fi

if [[ ! -f "$MODEL_PATH/cfg_args" ]]; then
  echo "Missing $MODEL_PATH/cfg_args. Run visualize_gs.py first:" >&2
  echo "  python visualize_gs.py --config_path $MODEL_PATH/config.yaml" >&2
  exit 1
fi

if [[ ! -f "$MODEL_PATH/point_cloud/iteration_50000/point_cloud.ply" ]] && ! find "$MODEL_PATH/point_cloud" -name 'point_cloud.ply' -print -quit >/dev/null 2>&1; then
  echo "No point_cloud.ply found under $MODEL_PATH/point_cloud. Run visualize_gs.py first:" >&2
  echo "  python visualize_gs.py --config_path $MODEL_PATH/config.yaml" >&2
  exit 1
fi

if ! command -v "$SIBR_APP" >/dev/null 2>&1; then
  echo "SIBR viewer executable not found: $SIBR_APP" >&2
  echo "Either add SIBR_gaussianViewer_app to PATH, or run like:" >&2
  echo "  SIBR_APP=/path/to/SIBR_gaussianViewer_app $0 $MODEL_PATH" >&2
  exit 1
fi

exec "$SIBR_APP" -m "$MODEL_PATH"
