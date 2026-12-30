"""scripts/run_pilot_eval.py runs with the M0 and the M1 detection config (no models)."""

import importlib.util
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from indichallu.data.schema import Record, Split, read_jsonl
from indichallu.detection.aggregate import Thresholds
from indichallu.runs import start_run

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rpe", ROOT / "scripts" / "run_pilot_eval.py")
rpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpe)

TEXT = "योजना के लाभ राज्य सरकार देती है।"


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


def answer(split: Split) -> Record:
    return Record.model_validate(
        {
            "id": f"hi-{split.value}",
            "lang": "hi",
            "split": split,
            "source": "injected",
            "question": "कौन?",
            "retrieved": [
                {"passage_id": "p", "text": TEXT, "score": 0.9, "rank": 1, "is_gold": True}
            ],
            "answer": TEXT,
            "labels": {"response": "faithful", "spans": []},
        }
    )


@pytest.mark.parametrize("detection", ["m0", "m1"])
def test_the_pilot_runs_with_either_link_rule(tmp_path, monkeypatch, detection):
    """Review of #187: m1 links by word overlap, so the script must give it the IDF table."""
    data = SimpleNamespace(
        lang="hi", passages=[SimpleNamespace(passage_id="t", text=TEXT)], questions=[]
    )
    model = SimpleNamespace(model_id="m", revision="r")
    retriever = SimpleNamespace(retrieve=lambda *_, **__: [])
    for name, value in {
        "load_pinned_dataset": lambda: SimpleNamespace(repo="r", revision="v"),
        "verified_local_path": lambda *_: None,
        "load_indicqa": lambda *_: data,
        "split_dataset": lambda _: SimpleNamespace(of_passage=lambda _: Split.TRAIN),
        "load_embedder_config": lambda _: model,
        "Embedder": lambda *_, **__: None,
        "Retriever": SimpleNamespace(build=lambda *_: retriever),
        "retrieval_metrics": lambda *_, **__: {},
        "build_pilot": lambda *_, **__: ([answer(Split.VAL), answer(Split.TEST)], {}),
        "load_nli": lambda _: EntailAll(),
        "tune_thresholds": lambda *_, **__: (Thresholds(), [{"span_f1": None}]),
        "start_run": partial(start_run, results_root=tmp_path / "runs"),
        "SUMMARY": tmp_path / "pilot.json",
    }.items():
        monkeypatch.setattr(rpe, name, value)
    assert rpe.main(["--detection", detection]) == 0
    (run,) = (tmp_path / "runs").iterdir()
    for system in ("ours", "b1_sentence_nli"):
        (r,) = read_jsonl(run / f"{system}.test.jsonl")
        assert (r.claims[0].passage_scores[0].overlap is None) == (detection == "m0")
    summary = tmp_path / "pilot.json"
    if detection == "m0":
        assert json.loads(summary.read_text("utf-8"))["run_id"] == run.name
    else:  # the M0 results in the README come from this file (review of #187)
        assert not summary.exists() and (run / "summary.json").exists()
