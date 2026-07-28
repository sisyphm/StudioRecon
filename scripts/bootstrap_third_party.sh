#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# --recursive is required: the CUDA rasterizer carries GLM as a nested
# submodule and cannot compile without those headers.
git submodule sync --recursive
git submodule update --init --recursive

echo "Third-party source checkout complete."
echo "Install each dependency according to docs/INSTALL.md before running the full pipeline."
