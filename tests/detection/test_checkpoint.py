"""D-082: the fine-tuned aligner is used only with the pinned weights."""

import hashlib
import json

import pytest

from indichallu.detection import checkpoint
from indichallu.detection.detector import load_detection_config

RUN = "run-1"


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "CHECKPOINTS", tmp_path / "models")
    monkeypatch.delenv(checkpoint.ENV, raising=False)
    return tmp_path


def fill(folder, weights=b"w"):
    folder.mkdir(parents=True)
    (folder / "config.json").write_bytes(b"{}")
    (folder / "model.safetensors").write_bytes(weights)
    return folder


def pinned(weights=b"w"):
    files = {"config.json": b"{}", "model.safetensors": weights}
    return {
        "run_id": RUN,
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }


def test_the_checkpoint_is_found_in_the_repository_or_the_environment_folder(folders, monkeypatch):
    with pytest.raises(ValueError, match="no checkpoint of run-1"):
        checkpoint.find_checkpoint(pinned())
    flat = fill(folders / "dataset")  # a Kaggle dataset holds the files directly
    monkeypatch.setenv(checkpoint.ENV, str(flat))
    assert checkpoint.find_checkpoint(pinned()) == flat
    by_run = fill(flat / RUN)
    assert checkpoint.find_checkpoint(pinned()) == by_run
    local = fill(folders / "models" / RUN)
    assert checkpoint.find_checkpoint(pinned()) == local


def test_other_weights_are_refused(folders):
    fill(folders / "models" / RUN, weights=b"other")
    with pytest.raises(ValueError, match="model.safetensors: not the file"):
        checkpoint.find_checkpoint(pinned())


def test_an_unpinned_file_is_refused(folders):
    """Codex on #189: an extra adapter or tokenizer file would change the loaded model."""
    (fill(folders / "models" / RUN) / "adapter_config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="does not pin: .'adapter_config.json'"):
        checkpoint.find_checkpoint(pinned())


def test_the_model_card_may_be_in_the_folder(folders):
    """Review of #189: make_model_card.py writes README.md next to the weights."""
    folder = fill(folders / "models" / RUN)
    for name in checkpoint.IGNORED:
        (folder / name).write_bytes(b"x")
    assert checkpoint.find_checkpoint(pinned()) == folder


def test_a_missing_file_or_an_empty_pin_is_refused(folders):
    (fill(folders / "models" / RUN) / "config.json").unlink()
    with pytest.raises(ValueError, match="no checkpoint"):
        checkpoint.find_checkpoint(pinned())
    with pytest.raises(ValueError, match="pins no checkpoint files"):
        checkpoint.find_checkpoint({"run_id": RUN, "files": {}})


def test_only_the_weights_of_the_detection_config_change(tmp_path):
    cfg = load_detection_config("m1")
    new = checkpoint.with_checkpoint(cfg, tmp_path)
    assert (new["nli"].pop("model_id"), new["nli"].pop("revision")) == (str(tmp_path), None)
    old = {k: v for k, v in cfg["nli"].items() if k not in ("model_id", "revision")}
    assert new["nli"] == old
    assert {k: v for k, v in new.items() if k != "nli"} == {
        k: v for k, v in cfg.items() if k != "nli"
    }
    assert cfg == load_detection_config("m1")  # the caller's config is untouched


def test_the_committed_config_is_the_selected_aligner():
    path = checkpoint.REPO_ROOT / "results" / "m1" / "aligner_selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    chosen = selection["candidates"][selection["selected"]]
    c3 = load_detection_config("c3_muril")["c3"]
    assert (c3["name"], c3["run_id"]) == (selection["selected"], chosen["run_id"])
    assert c3["files"] == chosen["checkpoint_files"]
    assert checkpoint.checkpoint_id(c3) == {
        "model_id": chosen["run_id"],
        "revision": chosen["checkpoint_files"]["model.safetensors"],
    }
