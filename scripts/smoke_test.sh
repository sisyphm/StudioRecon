#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m compileall -q studiorecon
python -m unittest discover -s tests -p 'test_*.py'
bash scripts/run_pipeline.sh --config configs/scenes/example.yaml --dry-run >/tmp/studiorecon_dry_run.txt

echo "StudioRecon smoke test passed."
