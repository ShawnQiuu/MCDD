#!/usr/bin/env bash
set -euo pipefail
dataset="${1:-mvtec}"
mode="${2:-train}"
case "$dataset" in
    mvtec|visa) ;;
    *) echo "Usage: bash run.sh {mvtec|visa} {train|test} [config overrides]" >&2; exit 2 ;;
esac
case "$mode" in
    train|test) ;;
    *) echo "Mode must be train or test" >&2; exit 2 ;;
esac
if [ "$#" -ge 2 ]; then shift 2; elif [ "$#" -eq 1 ]; then shift; fi
python run.py -c "configs/mcdd/mcdd_${dataset}.py" -m "$mode" "$@"
