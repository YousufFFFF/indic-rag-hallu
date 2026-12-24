"""scripts/evidence_links.py: the blind check of which passage a claim links to (D-081)."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from indichallu.data.schema import Record
from indichallu.detection.overlap import IdfTable

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("evl", ROOT / "scripts" / "evidence_links.py")
evl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evl)

LAMPS = "भूटान सरकार ने 1000 मक्खन के दीपक भेंट किए।"
STATUES = "गांधी की प्रतिमाएँ कई देशों में हैं।"
CLAIM = "भूटान सरकार ने 500 मक्खन के दीपक भेंट किए।"


def record(n=0, verdict="CONTRADICTED", best="statues"):
    """A claim about the lamps whose NLI link is the unrelated passage, as in the demo."""
    field = "contradict" if verdict == "CONTRADICTED" else "entail"
    rows = []
    for pid in ("lamps", "statues"):
        top = 0.6 if pid == best else 0.2
        rows.append({"passage_id": pid, "entail": 0.0, "neutral": 1 - top, "contradict": 0.0})
        rows[-1][field] = top
    return Record.model_validate(
        {
            "id": f"hi-{n}",
            "lang": "hi",
            "split": "val",
            "source": "natural",
            "question": f"प्रश्न {n}?",
            "retrieved": [
                {"passage_id": "lamps", "text": LAMPS, "score": 0.7, "rank": 1, "is_gold": True},
                {
                    "passage_id": "statues",
                    "text": STATUES,
                    "score": 0.6,
                    "rank": 2,
                    "is_gold": False,
                },
            ],
            "answer": CLAIM,
            "generator": {
                "model": "m",
                "revision": "r",
                "decoding": {"temperature": 0, "max_new_tokens": 9},
            },
            "claims": [
                {
                    "text": CLAIM,
                    "start": 0,
                    "end": len(CLAIM),
                    "verdict": verdict,
                    "best_passage_id": best,
                    "passage_scores": rows,
                }
            ],
        }
    )


@pytest.fixture
def idf():
    return IdfTable.from_texts([LAMPS, STATUES, "यह एक और वाक्य है।"])


def test_overlap_link_finds_the_passage_with_the_claims_words(idf):
    r = record()
    assert evl.overlap_link(r, r.claims[0], idf) == "lamps"
    differ, counts = evl.candidates([r, record(1, best="lamps")], idf, ["CONTRADICTED"])
    assert counts == {"CONTRADICTED": {"claims": 2, "differ": 1}}
    assert [(d[2], d[3]) for d in differ] == [("statues", "lamps")]


def test_equal_overlap_goes_to_the_nli_score(idf):
    r = record()
    for p in r.retrieved:
        p.text = LAMPS
    assert evl.overlap_link(r, r.claims[0], idf) == "statues"


def test_draw_takes_one_claim_per_question_and_rare_verdicts_first(idf):
    records = [record(n) for n in range(6)] + [record(n, "SUPPORTED") for n in range(20)]
    differ, _ = evl.candidates(records, idf, ["CONTRADICTED", "SUPPORTED"])
    cfg = {"seed": 1, "items": 10, "max_contradicted": 4}
    chosen = evl.draw(differ, cfg)
    assert len(chosen) == 10 == len({x[0].question for x in chosen})
    assert sum(x[1].verdict.value == "CONTRADICTED" for x in chosen) == 4
    assert [x[0].id for x in chosen] == [x[0].id for x in evl.draw(differ[::-1], cfg)]


def test_the_page_is_blind_and_the_key_matches(idf):
    records = [record(n) for n in range(12)]
    differ, _ = evl.candidates(records, idf, ["CONTRADICTED"])
    chosen = evl.draw(differ, {"seed": 1, "items": 12, "max_contradicted": 12})
    items, key = evl.build_items(chosen, "private")
    assert {k["A"]["rule"] for k in key} == {"nli", "overlap"}  # sides are shuffled
    for it, k in zip(items, key, strict=True):
        assert it[next(s for s in "AB" if k[s]["rule"] == "overlap")] == LAMPS
        assert it["before"] + it["claim"] + it["after"] == CLAIM
        assert set(it) == {"n", "question", "before", "claim", "after", "A", "B"}
    items[0]["question"] = "</script><script>alert(1)</script>"
    html = evl.page(items, "x")
    data = re.search(r'type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(data)["items"] == items  # the text cannot close the block
    for word in ("CONTRADICTED", "statues", "gold", "overlap", '"nli"'):
        assert word not in html


def test_result_applies_the_fixed_rule(tmp_path):
    side = {"A": {"rule": "overlap"}, "B": {"rule": "nli"}}
    items = [{"n": n, "verdict": "SUPPORTED", **side} for n in range(1, 13)]
    key = {"digest": "d", "run_id": "r", "git_commit": "c", "answers_scored": 9, "claims": {}}
    key |= {"planned_items": 40, "decision": {"max_p": 0.05}}
    (tmp_path / "key.json").write_text(json.dumps({**key, "items": items}), "utf-8")
    cfg = {"lang": "hi", "decision": {"max_p": 0.05}}

    def run(choices, digest="d"):
        got = {"digest": digest, "answers": {str(n): c for n, c in enumerate(choices, 1)}}
        (tmp_path / "a.json").write_text(json.dumps(got), "utf-8")
        return evl.result(cfg, tmp_path / "a.json", tmp_path / "key.json", tmp_path / "out.json")

    clear = run(["A"] * 9 + ["B", "both", "neither"])
    assert clear["counts"]["all"] == {
        "nli_only": 1, "overlap_only": 9, "both": 1, "neither": 1
    }  # fmt: skip
    assert clear["chosen"] == "overlap" and clear["sign_test_p"] < 0.05
    assert run(["A"] * 7 + ["B"] * 5)["chosen"] == "nli"  # ahead, but not clearly
    assert run(["B"] * 12)["chosen"] == "nli"
    with pytest.raises(SystemExit, match="not answered"):
        run(["A"] * 11)
    with pytest.raises(SystemExit, match="unknown answers"):
        run(["C"] * 12)
    with pytest.raises(SystemExit, match="another sheet"):
        run(["A"] * 12, digest="other")
    assert (clear["planned_items"], clear["judged"]) == (40, 12)  # a short sheet shows
    cfg["decision"] = {"max_p": 0.1}
    with pytest.raises(SystemExit, match="rule changed"):
        run(["A"] * 12)


def test_the_sheet_keeps_its_random_sides_in_the_key(tmp_path, monkeypatch, idf):
    run = tmp_path / "run"
    run.mkdir()
    meta = {"status": "completed", "run_id": "r", "git": {"dirty": False, "commit": "c"}}
    (run / "meta.json").write_text(json.dumps(meta), "utf-8")
    lines = [evl.record_to_json(record(n)) for n in range(12)]
    (run / "records.jsonl").write_text("\n".join(lines) + "\n", "utf-8")
    monkeypatch.setattr(evl, "train_idf", lambda lang: idf)
    cfg = evl.load_config()
    a, b = (evl.sheet(cfg, run, tmp_path / x) for x in "ab")
    assert a["side_seed"] != b["side_seed"] and a["decision"] == cfg["decision"]
    assert a["side_seed"] not in (tmp_path / "a" / "evidence-links-hi.html").read_text("utf-8")
    with pytest.raises(SystemExit, match="exists"):
        evl.sheet(cfg, run, tmp_path / "a")


def test_too_few_answers_are_refused(tmp_path):
    folder = tmp_path / "1-t56-gen-hi-val-x"
    folder.mkdir()
    meta = {"status": "completed", "name": "t56-gen-hi-val"}
    (folder / "meta.json").write_text(json.dumps(meta), "utf-8")
    lines = [evl.record_to_json(record(n)) for n in range(3)]
    (folder / "records.jsonl").write_text("\n".join(lines) + "\n", "utf-8")
    records, _ = evl.natural_answers(tmp_path, "hi", ["gen"], 3, 1)
    assert {r.id for r in records} == {"hi-0-gen", "hi-1-gen", "hi-2-gen"}
    with pytest.raises(SystemExit, match="3 distinct answers, 4 needed"):
        evl.natural_answers(tmp_path, "hi", ["gen"], 4, 1)
    with pytest.raises(SystemExit, match="one hi val run of each"):  # a generator is missing
        evl.natural_answers(tmp_path, "hi", ["gen", "other"], 3, 1)


def test_committed_config_is_d081():
    cfg = evl.load_config()
    assert (cfg["items"], cfg["max_contradicted"], cfg["decision"]["max_p"]) == (40, 15, 0.05)
    assert cfg["verdicts"] == ["CONTRADICTED", "SUPPORTED"] and cfg["lang"] == "hi"
