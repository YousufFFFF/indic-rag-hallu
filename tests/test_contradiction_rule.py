"""scripts/contradiction_rule.py: which contradiction a CONTRADICTED verdict reads (D-083)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from indichallu.data.schema import PassageScores, Record, RetrievedPassage
from indichallu.detection.align import Aligner

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("cr", ROOT / "scripts" / "contradiction_rule.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)

A, B = "योजना 2015 में शुरू हुई।", "इसे केंद्र सरकार चलाती है।"


def record(n, split="val", spans=(), passage="राज्य सरकार योजना चलाती है।"):
    return Record.model_validate(
        {
            "id": f"hi-rt{n}",
            "lang": "hi",
            "split": split,
            "source": "translated",
            "question": "कब?",
            "retrieved": [
                {
                    "passage_id": f"rt{n}-p1",
                    "text": passage,
                    "score": None,
                    "rank": 1,
                    "is_gold": True,
                }
            ],
            "answer": f"{A} {B}",
            "labels": {
                "response": "hallucinated" if spans else "faithful",
                "spans": [
                    {"start": s, "end": e, "type": None, "relation": rel} for s, e, rel in spans
                ],
            },
        }
    )


def test_a_claim_is_labelled_by_the_spans_it_overlaps():
    b = len(A) + 1
    records = [
        record(1, spans=[(0, 5, "conflict"), (b, b + 4, "baseless")]),
        record(2),  # faithful: no marked claim
        record(3, spans=[(0, 5, "conflict")], passage="साझा अनुच्छेद।"),
        record(4, split="train", passage="साझा अनुच्छेद।"),  # 3 shares its passage with train
    ]
    out = cr.labelled_claims(records, "hi")
    assert [(c["id"], c["relation"]) for c in out] == [
        ("hi-rt1", "conflict"),
        ("hi-rt1", "baseless"),
    ]
    assert out[0]["question"] == "rt1"


def test_the_draw_keeps_every_conflict_and_is_seeded():
    claims = [{"id": f"hi-{i}", "start": 0, "relation": "baseless"} for i in range(30)]
    claims.append({"id": "hi-x", "start": 0, "relation": "conflict"})
    one = cr.draw(claims, 10, 13)
    assert len(one) == 11 and one[0]["id"] == "hi-x"
    assert one == cr.draw(claims[::-1], 10, 13) and one != cr.draw(claims, 10, 14)


def test_each_rule_reads_its_own_contradiction():
    def cell(pid, entail, contradict, highest, overlap):
        return PassageScores(
            passage_id=pid,
            entail=entail,
            neutral=1 - entail - contradict,
            contradict=contradict,
            max_contradict=highest,
            overlap=overlap,
        )

    row = [cell("off", 0.2, 0.1, 0.95, 0.1), cell("gold", 0.1, 0.05, 0.8, 0.9)]
    assert cr.candidate_scores(row) == {"entailing": 0.1, "linked": 0.8, "any": 0.95}


def test_passages_with_equal_overlap_are_told_apart_by_entailment():
    def cell(pid, entail, contradict, highest):
        return PassageScores(
            passage_id=pid,
            entail=entail,
            neutral=1 - entail - contradict,
            contradict=contradict,
            max_contradict=highest,
            overlap=0.5,
        )

    row = [cell("b", 0.1, 0.8, 0.9), cell("a", 0.2, 0.1, 0.15)]  # CodeRabbit's case on #191
    assert cr.candidate_scores(row) == {"entailing": 0.8, "linked": 0.15, "any": 0.9}


class ByWindow:
    """An unrelated window entails slightly more than the one that contradicts the claim."""

    def predict(self, pairs):
        return np.array(
            [[0.0, 0.02, 0.98] if "2015" in p else [0.01, 0.98, 0.01] for p, _ in pairs]
        )


def test_the_aligner_keeps_the_highest_contradiction_of_a_passage():
    p = RetrievedPassage(passage_id="p", text=f"{A} {B}", score=0.5, rank=1, is_gold=True)
    ((s,),) = Aligner(ByWindow(), "hi", 1, max_contradict=True).score(["योजना 2016 में"], [p])
    assert (s.contradict, s.max_contradict) == (pytest.approx(0.01), pytest.approx(0.98))
    ((old,),) = Aligner(ByWindow(), "hi", 1).score(["योजना 2016 में"], [p])
    assert old.max_contradict is None and old.contradict == s.contradict


@pytest.mark.parametrize(
    "linked, both, diff, chosen",
    [
        ([-0.01, 0.1], [-0.02, 0.1], [-0.1, 0.1], "entailing"),
        ([0.01, 0.1], [-0.02, 0.1], [-0.1, 0.1], "linked"),
        ([-0.01, 0.1], [0.02, 0.1], [-0.1, 0.1], "any"),
        ([0.01, 0.1], [0.02, 0.1], [-0.1, 0.1], "linked"),  # not told apart
        ([0.01, 0.1], [0.02, 0.1], [0.01, 0.1], "any"),
        ([0.01, 0.1], [0.02, 0.1], [-0.1, -0.01], "linked"),
    ],
)
def test_the_decision_rule(linked, both, diff, chosen):
    against = {"linked-entailing": linked, "any-entailing": both, "any-linked": diff}
    means = {"entailing": 0.5, "linked": 0.6, "any": 0.6 + sum(diff) / 2}
    assert cr.choose_rule(means, against)[0] == chosen


def rows(better: str):
    """Claims in two languages of eight questions; only ``better`` separates the relations."""
    out = []
    for lang in ("hi", "ta"):
        for q in range(8):
            for rel, high in (("conflict", 0.9), ("baseless", 0.2)):
                scores = {r: (0.4 + 0.01 * ((q * 7) % 5)) for r in cr.RULES}
                scores[better] = high
                out.append(
                    {
                        "id": f"{lang}-{q}",
                        "question": f"rt{q}",
                        "start": int(rel == "baseless"),
                        "end": 9,
                        "relation": rel,
                        "lang": lang,
                        "scores": scores,
                        "entail": 0.1,
                    }
                )
    return out


def test_a_fast_auroc_and_the_plain_one_agree():
    claims = rows("linked")
    cfg = {"seed": 1, "bootstrap": {"resamples": 3}}
    assert cr.macro_auroc(claims, "linked") == 1.0
    assert cr.macro_auroc(claims, "any") == 0.5
    draws = cr.bootstrap({"x": claims}, cfg)["draws"]
    assert draws["x", "linked"] == [1.0] * 3


def test_the_threshold_is_chosen_before_rounding():
    """Two balanced accuracies that are equal to 4 decimals are not a tie (CodeRabbit on #191)."""

    def claims(lang, rel, n, high):
        return [
            {"lang": lang, "relation": rel, "scores": {"any": 0.3 if i < high else 0.1}}
            for i in range(n)
        ]

    data = claims("hi", "conflict", 29, 15) + claims("hi", "baseless", 60, 31)
    for lang in ("bn", "mr", "ta", "te", "kn", "ml", "gu", "pa"):
        data += claims(lang, "conflict", 1, 0) + claims(lang, "baseless", 1, 0)
    assert cr.threshold(data, "any", [0.2, 0.4])[0] == 0.2


def test_float_noise_does_not_break_a_tie():
    """Both thresholds have balanced accuracy 0.6, one of them as 0.6000000000000001; the higher
    threshold still wins (Claude's case on #191)."""

    def claims(rel, scores):
        return [{"lang": "hi", "relation": rel, "scores": {"any": s}} for s in scores]

    data = claims("conflict", [0.5] * 5 + [0.3] + [0.1] * 4)
    data += claims("baseless", [0.5] * 3 + [0.3] + [0.1] * 6)
    best, table = cr.threshold(data, "any", [0.2, 0.4])
    assert [t["balanced_accuracy"] for t in table] == [pytest.approx(0.6)] * 2
    assert best == 0.4


@pytest.fixture
def runs(tmp_path):
    cfg = cr.load_config()
    cfg = {**cfg, "languages": ["hi", "ta"], "bootstrap": {"resamples": 50, "confidence": 0.95}}

    def write(aligner, claims, **meta):
        d = tmp_path / aligner
        d.mkdir(exist_ok=True)
        (d / "config.yaml").write_text(yaml.safe_dump({**cfg, "aligner": aligner}), "utf-8")
        info = {"status": "completed", "git": {"dirty": False, "commit": "c"}, "models": {}}
        (d / "meta.json").write_text(json.dumps({**info, **meta}), "utf-8")
        (d / "claims.jsonl").write_text("\n".join(json.dumps(c) for c in claims) + "\n", "utf-8")
        return d

    return cfg, write


def test_the_result_applies_the_rule_and_tunes_a_threshold_per_aligner(runs):
    cfg, write = runs
    folders = [write(a, rows("linked")) for a in cfg["aligners"]]
    out = cr.result(cfg, folders)
    assert out["chosen"] == "linked"
    assert out["claims"] == {lang: {"baseless": 8, "conflict": 8} for lang in ("hi", "ta")}
    for name in cfg["aligners"]:  # every threshold in (0.2, 0.9] separates them: the highest
        assert out["thresholds"][name]["linked"]["chosen"] == 0.9


def test_the_configs_hold_the_committed_outcome():
    out = json.loads((ROOT / "results/m1/contradiction_rule.json").read_text("utf-8"))
    assert out["config"] == cr.load_config()
    assert (
        out["chosen"]
        == cr.choose_rule(
            {r: v["value"] for r, v in out["macro_auroc"]["mean_over_aligners"].items()},
            out["differences_ci"],
        )[0]
    )
    chosen = {n: t[out["chosen"]]["chosen"] for n, t in out["thresholds"].items()}
    configs = {
        n: yaml.safe_load((ROOT / f"configs/detection/{n}.yaml").read_text("utf-8"))
        for n in ("m1", "m1_entity", "c3_muril")
    }
    assert configs["c3_muril"]["c3"]["contradict"] == chosen["c3_muril"]
    for name in ("m1", "m1_entity"):
        assert configs[name]["thresholds"]["contradict"] == chosen["off_the_shelf"]


def test_the_result_refuses_unfit_runs(runs):
    cfg, write = runs
    a, b = (write(x, rows("linked")) for x in cfg["aligners"])
    with pytest.raises(SystemExit, match="one run per aligner"):
        cr.result(cfg, [a])
    with pytest.raises(SystemExit, match="other settings"):
        cr.result({**cfg, "seed": 14}, [a, b])
    b = write(cfg["aligners"][1], rows("linked")[1:])
    with pytest.raises(SystemExit, match="same claims"):
        cr.result(cfg, [a, b])
    b = write(cfg["aligners"][1], rows("linked"), git={"dirty": False, "commit": "other"})
    with pytest.raises(SystemExit, match="same code"):
        cr.result(cfg, [a, b])
    b = write(cfg["aligners"][1], rows("linked"), status="failed")
    with pytest.raises(SystemExit, match="finished run"):
        cr.result(cfg, [a, b])
