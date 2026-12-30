"""D-033: the typed-check scope ablation re-runs only the typed verifiers."""

import contextlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from indichallu.data.schema import Record
from indichallu.detection.aggregate import Thresholds
from indichallu.detection.detector import Detector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ats", ROOT / "scripts" / "ablate_typed_scope.py")
ats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ats)


class EntailFirst:
    """Entails windows that start with the claim's first word, a little less elsewhere."""

    def predict(self, pairs):
        return np.array(
            [
                [0.9, 0.05, 0.05] if p.split()[:1] == h.split()[:1] else [0.6, 0.3, 0.1]
                for p, h in pairs
            ]
        )


def rec(answer, passages):
    return Record.model_validate(
        {
            "id": "hi-q000001-f",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कितने?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": t,
                    "score": 0.9,
                    "rank": i + 1,
                    "is_gold": i == 1,
                }
                for i, t in enumerate(passages)
            ],
            "answer": answer,
            "labels": {"response": "faithful", "spans": []},
        }
    )


def test_wider_scopes_find_a_value_outside_the_matched_window():
    # the claim's best window is in passage 0, which has another number; the value is in passage 1
    r = rec("गाँव में 120 लोग हैं", ["गाँव में 90 लोग हैं।", "उस बस्ती में 120 लोग रहते हैं।"])
    det = Detector(EntailFirst(), "hi", Thresholds(0.5, 0.5), typed=("numeric", "temporal"))
    stored = det.detect(r)
    assert stored.claims[0].typed_checks.numeric == "mismatch"  # window: a false alarm
    th = Thresholds(0.5, 0.5)
    assert ats.rescope(stored, "window", th) is stored
    assert ats.rescope(stored, "passage", th).claims[0].typed_checks.numeric == "mismatch"
    wide = ats.rescope(stored, "all", th)
    assert wide.claims[0].typed_checks.numeric == "match" and not wide.claims[0].typed_spans
    assert ats.faithful_flags([stored]) == 1 and ats.faithful_flags([wide]) == 0


def test_choice_follows_cv_f1_and_ties_go_to_the_narrower_scope():
    def res(f1):
        return {"cross_validated": {"response": {"pooled": {"f1": f1}}}}

    assert ats.choose({"window": res(0.8), "passage": res(0.85), "all": res(0.84)}) == "passage"
    assert ats.choose({"window": res(0.8), "passage": res(0.8), "all": res(0.8)}) == "window"


def test_the_ablation_keeps_the_source_runs_contradiction_threshold(monkeypatch, tmp_path):
    """D-083: the threshold is fixed per NLI model, so it is not searched again here."""
    th = {"entail": 0.6, "contradict": 0.35, "overlap": 0.0}
    summary = {
        "run_id": "r",
        "dataset": {"lang": "hi"},
        "protocol": {"threshold_objective": "macro_response_f1"},
        "detection_val": {"ours_c2": {"in_sample": {"thresholds": th}}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), "utf-8")
    (tmp_path / "config.yaml").write_text("seed: 13\n", "utf-8")
    (tmp_path / "ours_c2.val.in_sample.jsonl").write_text("", "utf-8")

    class Reached(Exception):
        pass

    def evaluate(records, objective, k, **kwargs):
        raise Reached(kwargs)

    monkeypatch.setattr(ats, "start_run", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(ats, "evaluate", evaluate)
    with pytest.raises(Reached) as seen:
        ats.main(["--run", str(tmp_path), "--system", "ours_c2"])
    assert seen.value.args[0] == {"contradict": 0.35}
