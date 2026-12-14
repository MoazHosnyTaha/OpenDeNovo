"""Detect which optional tools and hardware are available on this machine."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opendenovo._proc import run_command


def _which(name: str, override: str | None = None) -> str | None:
    """Resolve an executable from an explicit override, PATH, or the interpreter env."""
    for candidate in filter(None, (override, name)):
        found = shutil.which(candidate)
        if found:
            return found
    sibling = Path(sys.executable).parent / name
    return str(sibling) if sibling.is_file() else None


def _detect_cuda() -> tuple[bool, str | None]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return False, None
    proc = run_command([smi, "-L"], timeout=15, label="nvidia-smi")
    if proc.returncode != 0 or "GPU" not in proc.stdout:
        return False, None
    return True, proc.stdout.splitlines()[0].strip()


@dataclass(slots=True)
class Capabilities:
    """What this machine can do; drives every automatic decision."""

    cuda: bool
    gpu_name: str | None
    unidock: str | None
    obabel: str | None
    gnina: str | None
    plip: str | None
    aizynthcli: str | None
    reinvent: str | None
    reinvent_prior: str | None
    roshambo: bool

    @property
    def can_dock(self) -> bool:
        return self.unidock is not None and self.obabel is not None

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


def detect_capabilities(
    executables: dict[str, str] | None = None,
    prior_model: Path | None = None,
) -> Capabilities:
    """Probe PATH, Python packages and the GPU. Never raises."""
    exe = executables or {}
    cuda, gpu_name = _detect_cuda()

    prior: str | None = None
    for candidate in (
        prior_model,
        os.environ.get("REINVENT_PRIOR"),
        Path("priors/reinvent.prior"),
    ):
        if candidate and Path(candidate).is_file():
            prior = str(Path(candidate).resolve())
            break

    return Capabilities(
        cuda=cuda,
        gpu_name=gpu_name,
        unidock=_which("unidock", exe.get("unidock")),
        obabel=_which("obabel", exe.get("obabel")),
        gnina=_which("gnina", exe.get("gnina")),
        plip=_which("plip", exe.get("plip")),
        aizynthcli=_which("aizynthcli", exe.get("aizynthcli")),
        reinvent=_which("reinvent", exe.get("reinvent")),
        reinvent_prior=prior,
        roshambo=importlib.util.find_spec("roshambo") is not None,
    )
