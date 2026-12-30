"""D-081: a claim links to the passage that shares the most of its words; nothing else moves."""

import numpy as np
import pytest

from indichallu.data.schema import PassageScores, Record, Verdict
from indichallu.detection.aggregate import Thresholds, decide
from indichallu.detection.detector import Detector
from indichallu.detection.overlap import IdfTable
from indichallu.detection.tune import redecide
from indichallu.eval.detection import response_prediction
from indichallu.viz import render_claims

LAMPS = "भूटान सरकार ने 1000 मक्खन के दीपक भेंट किए।"
STATUES = "गांधी की प्रतिमाएँ कई देशों में हैं।"
CLAIM = "भूटान सरकार ने 500 मक्खन के दीपक भेंट किए।"
IDF = IdfTable.from_texts([LAMPS, STATUES, "यह एक और वाक्य है।"])
TH = Thresholds(0.5, 0.5)


class ByPassage:
    """Entailment 0.9 (or contradiction) from the statues, 0.1 from the lamps."""

    def __init__(self, contradict=False):
        self.contradict = contradict

    def predict(self, pairs):
        rows = []
        for premise, _ in pairs:
            top = 0.9 if "गांधी" in premise else 0.1
            rows.append([0.0, 1 - top, top] if self.contradict else [top, 1 - top, 0.0])
        return np.array(rows)


def record():
    texts = [("lamps", LAMPS), ("statues", STATUES)]
    return Record.model_validate(
        {
            "id": "hi-1",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "किसने?",
            "retrieved": [
                {"passage_id": i, "text": t, "score": 0.5, "rank": n, "is_gold": False}
                for n, (i, t) in enumerate(texts, 1)
            ],
            "answer": CLAIM,
        }
    )


@pytest.mark.parametrize("contradict", [False, True])
def test_only_the_link_moves(contradict):
    nli = Detector(ByPassage(contradict), "hi", TH).detect(record())
    new = Detector(ByPassage(contradict), "hi", TH, overlap_idf=IDF, link="overlap").detect(
        record()
    )
    (a,), (b,) = nli.claims, new.claims
    assert a.verdict is (Verdict.CONTRADICTED if contradict else Verdict.SUPPORTED)
    assert (a.best_passage_id, b.best_passage_id) == ("statues", "lamps")
    assert (b.verdict, b.scores, b.type) == (a.verdict, a.scores, a.type)
    assert response_prediction(new) == response_prediction(nli)  # AUROC reads the scores


def test_the_guard_alone_does_not_change_the_link():
    out = Detector(ByPassage(), "hi", TH, overlap_idf=IDF).detect(record())
    assert out.claims[0].best_passage_id == "statues"
    assert all(s.overlap is None for s in out.claims[0].passage_scores)


def test_deciding_again_keeps_the_link_rule():
    out = Detector(ByPassage(), "hi", TH, overlap_idf=IDF, link="overlap").detect(record())
    strict = redecide(out, Thresholds(0.95, 0.5)).claims[0]
    assert strict.verdict is Verdict.UNSUPPORTED and strict.best_passage_id == "lamps"


def test_auroc_does_not_depend_on_the_contradiction_threshold():
    """The verdict moves between two passages; the hallucination score stays (D-083)."""

    class TwoPassages:
        def predict(self, pairs):
            hit, other = [0.05, 0.05, 0.9], [0.4, 0.5, 0.1]
            return np.array([hit if "गांधी" in p else other for p, _ in pairs])

    out = Detector(TwoPassages(), "hi", TH, overlap_idf=IDF, link="overlap").detect(record())
    strict = redecide(out, Thresholds(0.5, 0.95))
    assert out.claims[0].verdict is Verdict.CONTRADICTED
    assert strict.claims[0].verdict is Verdict.UNSUPPORTED
    assert out.claims[0].scores != strict.claims[0].scores
    assert response_prediction(out) == response_prediction(strict) == (True, pytest.approx(0.6))


def cell(pid, entail, contradict, overlap):
    return PassageScores(
        passage_id=pid,
        entail=entail,
        neutral=1 - entail - contradict,
        contradict=contradict,
        overlap=overlap,
    )


def test_ties_go_to_the_score_the_verdict_reads_then_to_the_first_passage():
    rows = [cell("a", 0.3, 0.6, 0.5), cell("b", 0.4, 0.5, 0.5), cell("c", 0.2, 0.7, 0.1)]
    supported = decide("x", 0, 1, rows, Thresholds(0.3, 0.5))
    contradicted = decide("x", 0, 1, rows, Thresholds(0.9, 0.5))
    assert (supported.verdict, supported.best_passage_id) == (Verdict.SUPPORTED, "b")
    assert (contradicted.verdict, contradicted.best_passage_id) == (Verdict.CONTRADICTED, "a")
    same = [cell("a", 0.6, 0.1, 0.5), cell("b", 0.6, 0.1, 0.5)]
    assert decide("x", 0, 1, same, TH).best_passage_id == "a"


def test_overlap_is_needed_for_every_passage_or_none():
    with pytest.raises(ValueError, match="every passage or for none"):
        decide("x", 0, 1, [cell("a", 0.6, 0.1, 0.5), cell("b", 0.6, 0.1, None)], TH)


def test_the_overlap_link_needs_an_idf_table_and_a_known_name():
    with pytest.raises(ValueError, match="IDF table"):
        Detector(ByPassage(), "hi", TH, link="overlap")
    with pytest.raises(ValueError, match="link must be one of"):
        Detector(ByPassage(), "hi", TH, link="words")


def test_the_page_names_the_passage_that_decided():
    """The claim links to [1], but 0.90 is the entailment of [2]."""
    out = Detector(ByPassage(), "hi", TH, overlap_idf=IDF, link="overlap").detect(record())
    assert render_claims(out)[0][3:5] == ["[1]", "entail 0.90 from [2]"]
    old = Detector(ByPassage(), "hi", TH).detect(record())
    assert render_claims(old)[0][3:5] == ["[2]", "entail 0.90"]
    against = Detector(ByPassage(True), "hi", TH, overlap_idf=IDF, link="overlap").detect(record())
    assert render_claims(against)[0][3:5] == ["[1]", "contradict 0.90 from [2]"]
