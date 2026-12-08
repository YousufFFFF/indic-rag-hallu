"""scripts/compare_generator_runs.py: the gold-answer test and the summary (D-037)."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_generator_runs.py"


def load_script():
    spec = importlib.util.spec_from_file_location("compare_generator_runs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gold_text_matching_ignores_digit_script_spacing_and_the_danda():
    m = load_script()
    assert m.contains_gold("गुप्त साम्राज्य का पतन 550 ई. में हुआ था।", "५५० ई")  # Indic vs ASCII
    assert m.contains_gold("  वीर   राजेंद्र थे।", "वीर राजेंद्र")
    assert not m.contains_gold("अकबर", "अली बर्दाकोग्लू")
    assert not m.contains_gold("कोई उत्तर", None)  # an unanswerable question has no gold text


def row(answer, gold, answerable, shown, seconds):
    return {"answer": answer, "gold": gold, "answerable": answerable,
            "gold_shown": shown, "seconds": seconds}  # fmt: skip


def test_summary_counts_hits_and_refusals_in_the_right_groups():
    m = load_script()
    refusal = "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"
    rows = [
        row("लखनऊ", "लखनऊ", True, True, 10.0),  # answerable, shown, correct
        row(refusal, "लखनऊ", True, True, 30.0),  # answerable, shown, wrongly refused
        row("कोई नाम", "धुबरी", True, False, 20.0),  # answerable but evidence not shown
        row(refusal, None, False, False, 40.0),  # unanswerable, correctly refused
        row("अटल बिहारी वाजपेयी", None, False, True, None),  # unanswerable, guessed; no timing
    ]
    s = m.summarise(rows)
    assert s["n"] == 5
    assert s["answerable"] == {"n": 3, "contain_gold": 1, "refused": 1}
    assert s["answerable_gold_shown"] == {"n": 2, "contain_gold": 1, "refused": 1}
    assert s["unanswerable"] == {"n": 2, "refused": 1}
    assert s["seconds"] == {"n": 4, "median": 25.0, "total": 100.0, "min": 10.0, "max": 40.0}
