#!/usr/bin/env bash
# Render a trained StudioRecon scene along camera trajectories.
#
# Usage:
#   bash scripts/render.sh --scene-data data/<scene> --scene-work work/<scene> \
#     --scene-output outputs/<scene> --experiment <experiment> \
#     [--trajectory orbit dolly] [--no-enhance]
#
# Enhancement is on by default. List the trajectories with:
#   bash scripts/render.sh --list-trajectories
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

python -m studiorecon.rendering.render "$@"
