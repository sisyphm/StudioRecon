"""Subprocess helpers used by pipeline orchestration."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Command:
    argv: tuple[str, ...]
    env_name: str | None = None
    gpus: str | None = None
    cwd: Path | None = None

    def display(self) -> str:
        prefix: list[str] = []
        if self.gpus:
            prefix.append(f"CUDA_VISIBLE_DEVICES={self.gpus}")
        if self.env_name:
            prefix.append(f"[conda:{self.env_name}]")
        return " ".join([*prefix, *(shlex.quote(x) for x in self.argv)])


def run_command(command: Command, conda_root: Path | None = None) -> None:
    env = os.environ.copy()
    if command.gpus:
        env["CUDA_VISIBLE_DEVICES"] = command.gpus

    if command.env_name and conda_root:
        conda_root = Path(conda_root)
        quoted = " ".join(shlex.quote(x) for x in command.argv)
        shell_cmd = (
            f"source {shlex.quote(str(conda_root / 'etc/profile.d/conda.sh'))} && "
            f"conda activate {shlex.quote(command.env_name)} && "
            f"{quoted}"
        )
        result = subprocess.run(
            ["bash", "-lc", shell_cmd],
            cwd=command.cwd,
            env=env,
            check=False,
        )
    else:
        result = subprocess.run(command.argv, cwd=command.cwd, env=env, check=False)

    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {command.display()}")


def python_module(module: str, args: Sequence[str | os.PathLike[str]]) -> tuple[str, ...]:
    return ("python", "-m", module, *(str(arg) for arg in args))
