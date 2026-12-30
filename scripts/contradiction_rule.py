"""Which contradiction should a CONTRADICTED verdict read? (DECISIONS D-083)

A passage gets the NLI scores of its most entailing window (D-027), so a contradiction in
another window of the same passage is lost. Three candidates are compared on claims of the
translated RAGTruth **val** answers, whose spans people marked as contradicting the passages
(``conflict``) or as not in them (``baseless``):

* ``entailing``: the highest contradiction among the passages' most entailing windows (now);
* ``linked``: the highest contradiction in any window of the passage the claim links to (D-081);
* ``any``: the highest contradiction in any window of any passage.

    python scripts/contradiction_rule.py score --aligner c3_muril      # one run per aligner
    python scripts/contradiction_rule.py result RUN_DIR RUN_DIR        # results/m1/...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import PassageScores, Record, Split, Verdict, read_jsonl
from indichallu.data.split import split_dataset
from indichallu.detection.aggregate import link
from indichallu.detection.align import Aligner
from indichallu.detection.decompose import decompose
from indichallu.detection.overlap import IdfTable, evidence_overlap
from indichallu.detection.refusal import inside, refusal_sentences

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "eval" / "contradiction.yaml"
RAGTRUTH = REPO_ROOT / "data" / "processed" / "ragtruth"
OUT = REPO_ROOT / "results" / "m1" / "contradiction_rule.json"
RULES = ("entailing", "linked", "any")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --- the claims --------------------------------------------------------------------------


def source_question(record: Record) -> str:
    """The RAGTruth question an answer belongs to (``rt14300-p1`` -> ``rt14300``): the same in
    every language and for every model that answered it."""
    return record.retrieved[0].passage_id.rsplit("-p", 1)[0]


def labelled_claims(records: Sequence[Record], lang: str) -> list[dict]:
    """The detector's claims of the val answers that overlap a marked span. A claim with a
    ``conflict`` span is a conflict, whatever else it holds; one with only ``baseless`` spans
    is baseless. Answers with a passage that a train answer has too are left out: the C3
    aligner was trained on those (as in :mod:`data.synth.aligner_pairs`)."""
    train = {p.text for r in records if r.split is Split.TRAIN for p in r.retrieved}
    out = []
    for r in records:
        if r.split is not Split.VAL or not r.labels.spans:
            continue
        if any(p.text.strip() and p.text in train for p in r.retrieved):
            continue
        refusals = refusal_sentences(r.answer, lang)
        for c in decompose(r.answer, lang):
            if inside(c, refusals):
                continue
            spans = [s for s in r.labels.spans if s.start < c.end and c.start < s.end]
            relations = {s.relation for s in spans}
            if not relations or None in relations:
                continue
            out.append(
                {
                    "id": r.id,
                    "question": source_question(r),
                    "start": c.start,
                    "end": c.end,
                    "relation": "conflict" if "conflict" in relations else "baseless",
                }
            )
    return out


def draw(claims: Sequence[dict], baseless: int, seed: int) -> list[dict]:
    """Every conflict claim and a seeded draw of ``baseless`` others."""

    def key(c: dict) -> str:
        return hashlib.sha256(f"{seed}-{c['id']}-{c['start']}".encode()).hexdigest()

    rest = sorted((c for c in claims if c["relation"] == "baseless"), key=key)
    return [c for c in claims if c["relation"] == "conflict"] + rest[:baseless]


def candidate_scores(row: Sequence[PassageScores]) -> dict[str, float]:
    """The contradiction each rule reads for one claim, from its row of the score matrix. The
    linked passage is needed before there is a verdict, so passages with the same word overlap
    are told apart by entailment, as for a claim that is not CONTRADICTED (D-083)."""
    deciding = max(row, key=lambda s: s.entail)
    linked = link(row, deciding, Verdict.UNSUPPORTED)
    return {
        "entailing": max(s.contradict for s in row),
        "linked": next(s.max_contradict for s in row if s.passage_id == linked),
        "any": max(s.max_contradict for s in row),
    }


def score(cfg: dict, aligner: str, results_root: Path) -> Path:
    from indichallu.detection.checkpoint import checkpoint_id, find_checkpoint, with_checkpoint
    from indichallu.detection.detector import load_detection_config, load_nli
    from indichallu.runs import start_run

    if aligner not in cfg["aligners"]:
        raise SystemExit(f"--aligner must be one of {cfg['aligners']}")
    det = load_detection_config(cfg["detection"])
    model = {"model_id": det["nli"]["model_id"], "revision": det["nli"]["revision"]}
    if aligner != "off_the_shelf":
        c3 = load_detection_config(aligner)["c3"]
        det, model = with_checkpoint(det, find_checkpoint(c3)), checkpoint_id(c3)
    shared = {k: v for k, v in det["nli"].items() if k not in ("model_id", "revision", "licence")}
    detector = {"nli": shared, "normalize": det["normalize"], "link": det["link"]}
    config = {**cfg, "aligner": aligner, "detector": detector}
    name = f"contradiction-{aligner}".replace("_", "-")
    with start_run(config, name=name, results_root=results_root, require_clean=True) as run:
        run.add_model("aligner", model["model_id"], revision=model["revision"])
        nli = load_nli(det)
        dataset = load_pinned_dataset()
        with run.path("claims.jsonl").open("w", encoding="utf-8") as f:
            for lang in cfg["languages"]:
                records = list(read_jsonl(RAGTRUTH / f"{lang}.jsonl"))
                by_id = {r.id: r for r in records}
                ds = load_indicqa(verified_local_path(dataset, lang), lang)
                idf = IdfTable.from_train(ds, split_dataset(ds))
                n = det["nli"]
                scorer = Aligner(
                    nli,
                    lang,
                    n["window_sentences"],
                    det["normalize"]["ascii_digits"],
                    n["window_stride"],
                    max_contradict=True,
                )
                claims = labelled_claims(records, lang)
                for c in draw(claims, cfg["baseless_per_language"], cfg["seed"]):
                    r = by_id[c["id"]]
                    text = r.answer[c["start"] : c["end"]]
                    row = [
                        s.model_copy(
                            update={"overlap": evidence_overlap(text, [p.text], idf).score}
                        )
                        for s, p in zip(
                            scorer.score([text], r.retrieved)[0], r.retrieved, strict=True
                        )
                    ]
                    line = {
                        **c,
                        "lang": lang,
                        "scores": candidate_scores(row),
                        "entail": max(s.entail for s in row),
                    }
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
                print(lang, dict(Counter(c["relation"] for c in claims)), flush=True)
        return run.dir


# --- the result --------------------------------------------------------------------------


def auroc(conflict: np.ndarray, baseless: np.ndarray) -> float:
    """P(a conflict claim scores above a baseless one), ties counted half.

    >>> auroc(np.array([0.9, 0.5]), np.array([0.5, 0.1]))
    0.875
    """
    d = conflict[:, None] - baseless[None, :]
    return float((d > 0).mean() + (d == 0).mean() / 2)


def macro_auroc(claims: Sequence[dict], rule: str) -> float | None:
    """Mean over the languages of the AUROC; None when a language lacks one of the classes."""
    values = []
    for lang in sorted({c["lang"] for c in claims}):
        by = {
            rel: np.array(
                [
                    c["scores"][rule]
                    for c in claims
                    if c["lang"] == lang and c["relation"] == rel
                    for _ in range(c.get("weight", 1))
                ]
            )
            for rel in ("conflict", "baseless")
        }
        if not all(len(v) for v in by.values()):
            return None
        values.append(auroc(by["conflict"], by["baseless"]))
    return float(np.mean(values))


def interval(values: Sequence[float], confidence: float) -> list[float]:
    """Unrounded: the decision reads it. :func:`rounded` is for the file."""
    tail = (1 - confidence) / 2
    return [float(np.quantile(values, q)) for q in (tail, 1 - tail)]


def rounded(x):
    """``x`` with every float in it to 4 decimals."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 4) if isinstance(x, float) else x


def bootstrap(runs: dict[str, list[dict]], cfg: dict) -> dict:
    """Per resample of the source questions, each aligner's macro AUROC under each rule. A
    question's claims stay together across languages, models and aligners, so translations of
    one answer never count as independent. A resample that leaves a language without one of the
    classes is drawn again."""
    questions = sorted({c["question"] for claims in runs.values() for c in claims})
    langs = sorted({c["lang"] for claims in runs.values() for c in claims})
    index = {q: i for i, q in enumerate(questions)}
    cells = {}
    for name, claims in runs.items():
        for lang in langs:
            for rule in RULES:
                part = {
                    rel: [c for c in claims if c["lang"] == lang and c["relation"] == rel]
                    for rel in ("conflict", "baseless")
                }
                a, b = (np.array([c["scores"][rule] for c in part[r]]) for r in part)
                win = np.sign(a[:, None] - b[None, :]) / 2 + 0.5
                ia, ib = (np.array([index[c["question"]] for c in part[r]]) for r in part)
                cells[name, lang, rule] = (win, ia, ib)
    rng = random.Random(cfg["seed"])
    out = {(n, r): [] for n in runs for r in RULES}
    redrawn = 0
    while len(out[next(iter(out))]) < cfg["bootstrap"]["resamples"]:
        weight = np.bincount(
            rng.choices(range(len(questions)), k=len(questions)), minlength=len(questions)
        ).astype(float)
        if any(not weight[ia].sum() or not weight[ib].sum() for _, ia, ib in cells.values()):
            redrawn += 1
            if redrawn > 20 * cfg["bootstrap"]["resamples"]:
                raise SystemExit("too few questions with both kinds of claim to resample")
            continue
        for name in runs:
            for rule in RULES:
                values = []
                for lang in langs:
                    win, ia, ib = cells[name, lang, rule]
                    wa, wb = weight[ia], weight[ib]
                    values.append(wa @ win @ wb / (wa.sum() * wb.sum()))
                out[name, rule].append(float(np.mean(values)))
    return {"draws": out, "redrawn": redrawn, "questions": len(questions)}


def choose_rule(means: dict[str, float], against: dict[str, list[float]]) -> tuple[str, str]:
    """D-083's rule. ``means``: each rule's macro AUROC, averaged over the aligners;
    ``against``: 95% intervals of the differences ``linked-entailing``, ``any-entailing`` and
    ``any-linked``."""
    better = [r for r in ("linked", "any") if against[f"{r}-entailing"][0] > 0]
    if not better:
        return "entailing", "no candidate is reliably better than the current rule"
    if len(better) == 1:
        return better[0], "the only candidate reliably better than the current rule"
    low, high = against["any-linked"]
    if low <= 0 <= high:
        return "linked", "both are better and not told apart: the passage the reader is shown"
    return max(better, key=means.get), "both are better; the higher macro AUROC"


def threshold(claims: Sequence[dict], rule: str, grid: Sequence[float]) -> tuple[float, list]:
    """The contradiction threshold with the highest balanced accuracy (conflict against
    baseless), averaged over the languages; ties go to the higher threshold."""
    langs = sorted({c["lang"] for c in claims})
    table = []
    for t in grid:
        per_lang = []
        for lang in langs:
            hit = {
                rel: np.mean(
                    [
                        c["scores"][rule] >= t
                        for c in claims
                        if c["lang"] == lang and c["relation"] == rel
                    ]
                )
                for rel in ("conflict", "baseless")
            }
            per_lang.append((hit["conflict"], hit["baseless"]))
        recall, false = (float(np.mean(x)) for x in zip(*per_lang, strict=True))
        table.append(
            {
                "threshold": t,
                "conflict_contradicted": recall,
                "baseless_contradicted": false,
                "balanced_accuracy": (recall + 1 - false) / 2,
            }
        )
    # 12 decimals: float noise must not break a tie, and no real difference is that small
    best = max(table, key=lambda x: (round(x["balanced_accuracy"], 12), x["threshold"]))
    return best["threshold"], table


def result(cfg: dict, folders: Sequence[Path]) -> dict:
    """The outcome, from one finished run per aligner made with the committed settings."""
    runs, sources, settings = {}, {}, []
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        used = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        aligner = used.pop("aligner")
        settings.append((meta["git"]["commit"], used.pop("detector", None)))
        if used != cfg:
            raise SystemExit(f"{folder.name} was made with other settings than {CONFIG.name}")
        if meta["status"] != "completed" or meta["git"]["dirty"]:
            raise SystemExit(f"{folder.name} is not a finished run on a clean commit")
        lines = (folder / "claims.jsonl").read_text(encoding="utf-8").splitlines()
        runs[aligner] = [json.loads(x) for x in lines]
        sources[aligner] = {
            "run_id": folder.name,
            "git_commit": meta["git"]["commit"],
            "models": meta["models"],
        }
    if sorted(runs) != sorted(cfg["aligners"]) or len(folders) != len(runs):
        raise SystemExit(f"one run per aligner is needed: {cfg['aligners']}")
    if any(s != settings[0] for s in settings):  # windows, normalisation, claims, link
        raise SystemExit("the runs were not made with the same code and detector settings")
    keys = [[(c["id"], c["start"], c["relation"]) for c in claims] for claims in runs.values()]
    if any(k != keys[0] for k in keys):
        raise SystemExit("the runs did not score the same claims")

    boot = bootstrap(runs, cfg)
    draws, conf = boot["draws"], cfg["bootstrap"]["confidence"]
    mean_draws = {r: np.mean([draws[n, r] for n in runs], axis=0) for r in RULES}
    point = {n: {r: macro_auroc(claims, r) for r in RULES} for n, claims in runs.items()}
    means = {r: float(np.mean([point[n][r] for n in runs])) for r in RULES}
    pairs = (("linked", "entailing"), ("any", "entailing"), ("any", "linked"))
    against = {f"{a}-{b}": interval(mean_draws[a] - mean_draws[b], conf) for a, b in pairs}
    chosen, why = choose_rule(means, against)
    out = {
        "label": "translated RAGTruth val: claims marked as conflict or baseless (D-083)",
        "config": cfg,
        "runs": sources,
        "claims": {
            lang: dict(sorted(Counter(c["relation"] for c in x if c["lang"] == lang).items()))
            for x in [next(iter(runs.values()))]
            for lang in cfg["languages"]
        },
        "source_questions": boot["questions"],
        "resamples_redrawn": boot["redrawn"],
        "macro_auroc": {
            "mean_over_aligners": {
                r: {"value": means[r], "ci": interval(mean_draws[r], conf)} for r in RULES
            },
            **{
                n: {r: {"value": point[n][r], "ci": interval(draws[n, r], conf)} for r in RULES}
                for n in runs
            },
        },
        "differences_ci": against,
        "chosen": chosen,
        "why": why,
        "thresholds": {},
    }
    for n, claims in runs.items():
        out["thresholds"][n] = {}
        for rule in dict.fromkeys(("entailing", chosen)):
            t, table = threshold(claims, rule, cfg["thresholds"])
            out["thresholds"][n][rule] = {"chosen": t, "grid": table}
    return rounded(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score the claims with one aligner (GPU or CPU)")
    s.add_argument("--aligner", required=True)
    r = sub.add_parser("result", help="apply the rule of D-083 to one run per aligner")
    r.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args(argv)
    cfg = load_config()
    if args.command == "score":
        print(score(cfg, args.aligner, REPO_ROOT / "results" / "runs"))
        return 0
    out = result(cfg, args.runs)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("macro_auroc", "differences_ci", "chosen", "why")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
