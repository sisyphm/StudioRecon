"""Shared pipeline context helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from studiorecon.config.loader import load_config
from studiorecon.config.paths import ResolvedPaths, resolve_paths
from studiorecon.config.schema import StudioReconConfig
from studiorecon.config.validation import validate_config


@dataclass(frozen=True, slots=True)
class PipelineContext:
    config: StudioReconConfig
    paths: ResolvedPaths


def load_context(config_path: str | Path, repo_root: str | Path | None = None) -> PipelineContext:
    config = load_config(config_path)
    validate_config(config)
    paths = resolve_paths(config, repo_root=repo_root)
    return PipelineContext(config=config, paths=paths)
