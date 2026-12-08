"""Compare generator runs on the same questions (D-037).

    python scripts/compare_generator_runs.py \\
        phi4mini-demo:demo_phi4mini qwen-same20:m0

Each argument is ``<run name>:<generator config>``: a run folder under ``results/runs/``
(made by ``scripts/generate_answers.py --name <run name>``) and the generator config it used.
For every run it reports, from the run's ``records.jsonl`` and IndicQA's gold answers:

* answerable questions: how many answers contain the gold answer text, and how many refuse
  (also among the questions whose gold passage the generator was shown);
* unanswerable questions (the passages do not answer them): how many refuse;
* answer length, and the seconds each generation took (read from the generation cache, so
  cached answers keep the time they cost when first generated).

"Contains the gold answer" is a strict string test after NFC, whitespace and Indic-digit
normalisation: a correct paraphrase counts as a miss, so it undercounts every model. It is a
rough signal, not accuracy. Writes ``results/demo_generator/comparison.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from pathlib import Path

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import RetrievedPassage
from indichallu.detection.refusal import refusal_sentences
from indichallu.generation.generate import Generator, cache_key, load_generator_config
from indichallu.generation.prompts import build_prompt
from indichallu.retrieval.embed import REPO_ROOT
from indichallu.text.normalize import normalize

OUT = REPO_ROOT / "results" / "demo_generator" / "comparison.json"


def norm(text: str | None) -> str:
    """NFC, ASCII digits, collapsed whitespace, no trailing danda or full stop."""
    flat = normalize(text or "", "hi", ascii_digits=True).text
    return re.sub(r"\s+", " ", flat).strip(" ।.")


def contains_gold(answer: str, gold: str | None) -> bool:
    return bool(gold) and norm(gold) in norm(answer)


def is_refusal(answer: str) -> bool:
    return bool(refusal_sentences(answer, "hi"))


def summarise(rows: list[dict]) -> dict:
    """``rows``: one dict per question with answer, gold, answerable, gold_shown, seconds."""
    answerable = [r for r in rows if r["answerable"]]
    shown = [r for r in answerable if r["gold_shown"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    secs = [r["seconds"] for r in rows if r["seconds"] is not None]

    def hits(rs):
        return sum(contains_gold(r["answer"], r["gold"]) for r in rs)

    def refusals(rs):
        return sum(is_refusal(r["answer"]) for r in rs)

    return {
        "n": len(rows),
        "answerable": {"n": len(answerable), "contain_gold": hits(answerable),
                       "refused": refusals(answerable)},
        "answerable_gold_shown": {"n": len(shown), "contain_gold": hits(shown),
                                  "refused": refusals(shown)},
        "unanswerable": {"n": len(unanswerable), "refused": refusals(unanswerable)},
        "median_answer_chars": statistics.median(len(r["answer"]) for r in rows),
        "seconds": {"n": len(secs), "median": statistics.median(secs) if secs else None,
                    "total": sum(secs) if secs else None,
                    "min": min(secs) if secs else None, "max": max(secs) if secs else None},
    }  # fmt: skip


def load_rows(run_name: str, config: str, gold: dict) -> tuple[str, list[dict]]:
    run = sorted(glob.glob(str(REPO_ROOT / "results" / "runs" / f"*{run_name}*")))[-1]
    cfg = load_generator_config(config)
    generator = Generator(cfg)  # only its cache is read: no request is made

    rows = []
    for line in Path(run, "records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        evidence = [RetrievedPassage.model_validate(p) for p in r["retrieved"]]
        prompt = build_prompt(cfg.prompt_template, r["question"], evidence)
        hit = generator.cache.get(cache_key(cfg.identity(), prompt))
        rows.append(
            {
                "id": r["id"],
                "answer": r["answer"],
                "gold": gold.get(r["id"]),
                "answerable": r["answerable"],
                "gold_shown": any(p["is_gold"] for p in r["retrieved"]),
                "seconds": hit["generation"].get("seconds") if hit else None,
            }
        )
    return Path(run).name, rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="<run name>:<generator config>, one per run")
    args = p.parse_args(argv)
    ds = load_indicqa(verified_local_path(load_pinned_dataset(), "hi"), "hi")
    gold = {q.qa_id: q.answer_text for q in ds.questions}
    result = {}
    for spec in args.runs:
        name, _, config = spec.partition(":")
        if not config:
            p.error(f"{spec!r}: expected <run name>:<generator config>")
        run_dir, rows = load_rows(name, config, gold)
        result[config] = {"run": run_dir, **summarise(rows)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for config, s in result.items():
        a, g, u, t = s["answerable"], s["answerable_gold_shown"], s["unanswerable"], s["seconds"]
        print(f"{config}  ({s['run']})")
        print(f"  answerable {a['n']}: gold text {a['contain_gold']}, refused {a['refused']}")
        print(
            f"  gold passage shown {g['n']}: gold text {g['contain_gold']}, refused {g['refused']}"
        )
        print(f"  unanswerable {u['n']}: refused {u['refused']}")
        print(f"  median answer {s['median_answer_chars']:.0f} chars; seconds per question:")
        line = ", ".join(f"{k} {t[k]:.0f}" for k in ("median", "total", "min", "max"))
        print(f"  {line}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
