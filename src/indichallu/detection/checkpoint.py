"""The fine-tuned aligner (C3, T63) in the detector: finding and checking its weights (D-082).

The checkpoint is private until the release, so it has no Hugging Face revision to pin. Its
config (``configs/detection/c3_muril.yaml``) pins the training run and the SHA-256 of every
file instead, and a folder with other files is refused.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = REPO_ROOT / "models" / "aligner"  # gitignored
ENV = "INDICHALLU_ALIGNERS"  # another folder, e.g. a private Kaggle dataset
# never read by from_pretrained: the model card (scripts/make_model_card.py) and system files
IGNORED = {"README.md", ".DS_Store", "desktop.ini", "Thumbs.db"}


def candidate_folders(run_id: str) -> list[Path]:
    """Where the checkpoint of a training run may be, in the order they are tried: the
    repository's folder, then ``INDICHALLU_ALIGNERS`` with or without a folder per run."""
    out = [CHECKPOINTS / run_id]
    if extra := os.environ.get(ENV):
        out += [Path(extra) / run_id, Path(extra)]
    return out


def find_checkpoint(c3: Mapping[str, Any]) -> Path:
    """The folder with exactly the pinned files; ``ValueError`` if there is none, or if the
    first folder that has them holds other content. Anything else in the folder is refused too:
    ``from_pretrained`` reads optional files (an adapter, extra tokens) that no hash covers.
    Only the model card and system files (``IGNORED``) may be there."""
    if not c3.get("files"):
        raise ValueError("the C3 config pins no checkpoint files")
    folders = candidate_folders(c3["run_id"])
    for folder in folders:
        if not all((folder / name).is_file() for name in c3["files"]):
            continue
        if extra := sorted({p.name for p in folder.iterdir()} - set(c3["files"]) - IGNORED):
            raise ValueError(f"{folder} holds files the C3 config does not pin: {extra}")
        for name, expected in c3["files"].items():
            with (folder / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"{folder / name}: not the file the C3 config pins (SHA-256)")
        return folder
    raise ValueError(
        f"no checkpoint of {c3['run_id']} in {', '.join(map(str, folders))}; copy it there, or "
        f"set {ENV} to its folder"
    )


def with_checkpoint(cfg: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """The detection config with the weights of ``folder``; every other setting is unchanged."""
    return {**cfg, "nli": {**cfg["nli"], "model_id": str(folder), "revision": None}}


def checkpoint_id(c3: Mapping[str, Any]) -> dict[str, str]:
    """What a run records about the weights: the training run, and the hash of the weights in
    the place of a revision. No path: it differs between machines."""
    return {"model_id": c3["run_id"], "revision": c3["files"]["model.safetensors"]}
