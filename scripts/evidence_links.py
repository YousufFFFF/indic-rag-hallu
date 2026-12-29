"""Which passage should a claim link to? A blind check on natural val answers (D-081).

    python scripts/evidence_links.py score                        # detector on stored answers
    python scripts/evidence_links.py sheet --run results/runs/<id>
    python scripts/evidence_links.py result --answers <downloaded answers>.json

Outcome: the detector now links by word overlap (``link`` in m1.yaml); this script stays as the
record of the check. Before, it linked a claim to the passage with the highest entailment (or,
when it is CONTRADICTED, the highest contradiction). On the val pilot that link often misses
the passage the claim came from. The other rule links to the passage that shares the most of the
claim's words (:func:`indichallu.detection.overlap.evidence_overlap`, one passage at a time; ties go
to the NLI score the current rule uses). The pilot cannot judge it: its answers are copied or
edited from the gold passage. So a person judges it on answers the generators wrote.

``sheet`` takes claims for which the two rules choose different passages, at most one per
question, and writes an HTML page that works offline: the claim in its answer and the two
passages as A and B, in random order. The page names no rule, verdict, score, generator or
gold passage. The key goes to a separate file, which the person must not open.

``result`` applies the decision rule of ``configs/annotation/evidence_links.yaml`` and writes
counts only (no text) to ``results/m1/evidence_links_hi.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import sys
from collections import Counter
from math import comb
from pathlib import Path

import yaml

from indichallu.data.download import REPO_ROOT, load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Claim, Record, Split, Verdict, read_jsonl, record_to_json
from indichallu.data.split import split_dataset
from indichallu.detection.overlap import IdfTable, evidence_overlap

CONFIG = REPO_ROOT / "configs" / "annotation" / "evidence_links.yaml"
OUT_DIR = REPO_ROOT / "data" / "annotations"  # gitignored
CHOICES = ("A", "B", "both", "neither")
RULES = ("nli", "overlap")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def order(seed: int, key: str) -> str:
    """A seeded order that does not depend on how many other items there are."""
    return hashlib.sha256(f"{seed}-{key}".encode()).hexdigest()


# --- score -------------------------------------------------------------------------------


def natural_answers(
    runs: Path, lang: str, generators: list[str], n: int, seed: int
) -> tuple[list[Record], list[str]]:
    """``n`` distinct (question, answer) records of the language's T56 val runs, and the run
    folders they come from. Ids get the generator's name, since the runs share questions."""
    folders = sorted(p for p in runs.glob(f"*-t56-*-{lang}-val-*") if p.is_dir())
    if not folders:
        raise SystemExit(f"no T56 {lang} val run under {runs}")
    found: dict[tuple[str, str], Record] = {}
    seen = []
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed":
            raise SystemExit(f"{folder.name}: run status {meta['status']!r}, not completed")
        generator = meta["name"].removeprefix("t56-").removesuffix(f"-{lang}-val")
        seen.append(generator)
        for r in read_jsonl(folder / "records.jsonl"):
            if r.lang != lang or r.split is not Split.VAL:
                raise SystemExit(f"{folder.name}: {r.id} is not a {lang} val record")
            copy = r.model_copy(update={"id": f"{r.id}-{generator}"})
            found.setdefault((r.question, r.answer), copy)
    if sorted(seen) != sorted(generators):
        raise SystemExit(f"need one {lang} val run of each of {generators}, found {seen}")
    if len(found) < n:
        raise SystemExit(f"{len(found)} distinct answers, {n} needed")
    records = sorted(found.values(), key=lambda r: order(seed, r.id))
    return records[:n], [f.name for f in folders]


def score(cfg: dict, runs: Path, results_root: Path) -> Path:
    from indichallu.detection.aggregate import Thresholds
    from indichallu.detection.detector import Detector, load_detection_config
    from indichallu.eval.protocol import load_protocol
    from indichallu.runs import start_run

    lang = cfg["lang"]
    records, folders = natural_answers(runs, lang, cfg["generators"], cfg["answers"], cfg["seed"])
    summary = REPO_ROOT / "results" / "m1" / f"val_{lang}.json"
    val = json.loads(summary.read_text(encoding="utf-8"))["detection_val"]["ours_c2"]
    thresholds = val["in_sample"]["thresholds"]
    # the check compares the NLI link with the overlap link, so the detector links by NLI
    det_cfg = {**load_detection_config(cfg["detection"]), "link": "nli"}
    config = {**cfg, "thresholds": thresholds, "sources": folders, "detector": det_cfg}
    with start_run(
        config, name=f"evidence-links-{lang}", results_root=results_root, require_clean=True
    ) as run:
        run.add_model("aligner", det_cfg["nli"]["model_id"], revision=det_cfg["nli"]["revision"])
        detector = Detector.from_config(
            det_cfg,
            lang,
            thresholds=Thresholds(**thresholds),
            refusals=load_protocol(cfg["protocol"]).refusals,
        )
        with run.path("records.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(records, 1):
                f.write(record_to_json(detector.detect(r)) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"{i}/{len(records)}", flush=True)
        return run.dir


# --- sheet -------------------------------------------------------------------------------


def train_idf(lang: str) -> IdfTable:
    ds = load_indicqa(verified_local_path(load_pinned_dataset(), lang), lang)
    return IdfTable.from_train(ds, split_dataset(ds))


def overlap_link(record: Record, claim: Claim, idf: IdfTable) -> str:
    """The passage that shares the most of the claim's words. Ties go to the NLI score the
    current rule reads for this verdict, then to the better retrieval rank."""
    field = "contradict" if claim.verdict is Verdict.CONTRADICTED else "entail"
    nli = {s.passage_id: getattr(s, field) for s in claim.passage_scores}
    best = max(
        (p for p in record.retrieved if p.passage_id in nli),
        key=lambda p: (
            evidence_overlap(claim.text, [p.text], idf).score,
            nli[p.passage_id],
            -p.rank,
        ),
    )
    return best.passage_id


def candidates(records: list[Record], idf: IdfTable, verdicts: list[str]) -> tuple[list, dict]:
    """(record, claim, nli link, overlap link) where the rules differ, and the counts."""
    differ, counts = [], {v: Counter(claims=0, differ=0) for v in verdicts}
    for r in records:
        for c in r.claims:
            if c.verdict.value not in counts:
                continue
            link = overlap_link(r, c, idf)
            counts[c.verdict.value]["claims"] += 1
            if link != c.best_passage_id:
                counts[c.verdict.value]["differ"] += 1
                differ.append((r, c, c.best_passage_id, link))
    return differ, {v: dict(n) for v, n in counts.items()}


def draw(differ: list, cfg: dict) -> list:
    """Up to ``items`` claims in seeded order, one per question, CONTRADICTED ones first."""

    def rank(x) -> str:
        return order(cfg["seed"], f"{x[0].id}-{x[1].start}")

    chosen, questions = [], set()

    def take(verdict: str, limit: int) -> None:
        for x in sorted((d for d in differ if d[1].verdict.value == verdict), key=rank):
            if len(chosen) >= limit:
                return
            if x[0].question not in questions:
                questions.add(x[0].question)
                chosen.append(x)

    take("CONTRADICTED", min(cfg["items"], cfg["max_contradicted"]))
    take("SUPPORTED", cfg["items"])
    return sorted(chosen, key=lambda x: rank(x)[::-1])  # verdicts mixed


def build_items(chosen: list, side_seed: str) -> tuple[list[dict], list[dict]]:
    """What the person sees, and the key. ``side_seed`` sets which rule is A: it is random and
    kept in the key only, since the config's seed is public and would give the sides away."""
    rng = random.Random(side_seed)
    items, key = [], []
    for n, (r, c, nli, overlap) in enumerate(chosen, 1):
        text = {p.passage_id: p.text for p in r.retrieved}
        links = [("nli", nli), ("overlap", overlap)]
        rng.shuffle(links)
        items.append(
            {
                "n": n,
                "question": r.question,
                "before": r.answer[: c.start],
                "claim": r.answer[c.start : c.end],
                "after": r.answer[c.end :],
                "A": text[links[0][1]],
                "B": text[links[1][1]],
            }
        )
        key.append(
            {
                "n": n,
                "id": r.id,
                "start": c.start,
                "end": c.end,
                "verdict": c.verdict.value,
                "A": {"rule": links[0][0], "passage_id": links[0][1]},
                "B": {"rule": links[1][0], "passage_id": links[1][1]},
            }
        )
    return items, key


def digest(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()[:16]


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Which passage is the evidence?</title>
<style>
body{font:17px/1.6 system-ui,'Nirmala UI',sans-serif;max-width:1150px;margin:0 auto;
padding:20px 20px 90px;color:#1b1d22;background:#f6f7f9}
.item{background:#fff;border:1px solid #d9dce2;border-radius:8px;padding:18px;margin:18px 0}
.item.done{border-color:#2f8f5b}
mark{background:#ffe08a;padding:2px 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.two div{border:1px solid #d9dce2;border-radius:6px;padding:10px 14px;max-height:380px;
overflow:auto;white-space:pre-wrap}
.ans{white-space:pre-wrap}
label{display:inline-block;margin:12px 20px 0 0;cursor:pointer}
#bar{position:fixed;left:0;right:0;bottom:0;background:#1b1d22;color:#fff;padding:12px 24px}
button{font:inherit;padding:6px 16px;margin-left:20px}
@media(max-width:760px){.two{grid-template-columns:1fr}}
</style>
<h1>Which passage is the evidence?</h1>
<p>For each item, read the <mark>marked</mark> part of the answer. Which passage would you open to
check it: the one that says the same thing, <b>or that says something different about the same
fact</b>? Judge only what the passages say, not whether the claim is true.</p>
<p><b>Both</b>: they serve equally well. <b>Neither</b>: no passage talks about this fact.
Your choices are kept in this browser. At the end, press <b>Download</b>.</p>
<div id="items"></div>
<div id="bar"><span id="count"></span><span id="warn"></span>
<button id="save">Download</button></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),K='evidence-links-'+D.digest;
let got={};try{got=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;
return e};
const NAMES={A:'Passage A',B:'Passage B',both:'Both',neither:'Neither'};
function count(){const n=Object.keys(got).length;
document.getElementById('count').textContent=n+' of '+D.items.length+' done'}
for(const it of D.items){const box=el('section','item'+(got[it.n]?' done':''));
box.append(el('h3','',it.n+'. '+it.question));
const a=el('p','ans');a.append('Answer: '+it.before,el('mark','',it.claim),it.after);box.append(a);
const two=el('div','two');for(const s of ['A','B']){const d=el('div');
d.append(el('b','','Passage '+s+'\\n'),it[s]);two.append(d)}box.append(two);
for(const c of Object.keys(NAMES)){const l=el('label'),r=el('input');r.type='radio';r.name='q'+it.n;
r.checked=got[it.n]===c;r.onchange=()=>{got[it.n]=c;box.classList.add('done');count();
try{localStorage.setItem(K,JSON.stringify(got))}catch(e){
document.getElementById('warn').textContent=' Not saved in this browser: keep the page open.'}};
l.append(r,' '+NAMES[c]);box.append(l)}
document.getElementById('items').append(box)}
count();
document.getElementById('save').onclick=()=>{const left=D.items.length-Object.keys(got).length;
if(left&&!confirm(left+' not answered yet. Download anyway?'))return;
const a=document.createElement('a');a.download=D.name+'.answers.json';
a.href=URL.createObjectURL(new Blob([JSON.stringify({digest:D.digest,answers:got},null,1)],
{type:'application/json'}));a.click()};
</script></html>
"""


def page(items: list[dict], name: str) -> str:
    data = json.dumps({"name": name, "digest": digest(items), "items": items}, ensure_ascii=False)
    # inside <script> only "<" can end the block or open a comment
    return PAGE.replace("__DATA__", data.replace("<", "\\u003c"))


def sheet(cfg: dict, run_dir: Path, out_dir: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if meta["status"] != "completed" or meta["git"]["dirty"]:
        raise SystemExit(f"{run_dir}: needs a completed run from a clean tree")
    name = f"evidence-links-{cfg['lang']}"
    targets = [out_dir / f"{name}.html", out_dir / f"{name}-key.json"]
    for t in targets:
        if t.exists():
            raise SystemExit(f"{t} exists; somebody may be answering it")
    records = list(read_jsonl(run_dir / "records.jsonl"))
    differ, counts = candidates(records, train_idf(cfg["lang"]), cfg["verdicts"])
    side_seed = secrets.token_hex(16)
    items, key = build_items(draw(differ, cfg), side_seed)
    if not items:
        raise SystemExit("the two rules never differ: nothing to judge")
    out = {
        "digest": digest(items),
        "side_seed": side_seed,
        "planned_items": cfg["items"],
        "decision": cfg["decision"],
        "run_id": meta["run_id"],
        "git_commit": meta["git"]["commit"],
        "answers_scored": len(records),
        "claims": counts,
        "items": key,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(page(items, name), encoding="utf-8")
    targets[1].write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(items)} items -> {targets[0]}\nkey -> {targets[1]} (not for the person judging)")
    print(json.dumps(counts))
    return out


# --- result ------------------------------------------------------------------------------


def sign_test(a: int, b: int) -> float:
    """Exact two-sided sign test of ``a`` against ``b`` wins.

    >>> sign_test(5, 5)
    1.0
    >>> round(sign_test(9, 1), 4)
    0.0215
    """
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def tally(key: list[dict], answers: dict[str, str]) -> dict:
    """How often only the current rule's link, only the overlap rule's, both or neither is
    right, over all claims and per verdict."""
    unknown = sorted(set(answers.values()) - set(CHOICES))
    if unknown:
        raise SystemExit(f"unknown answers: {unknown}")
    missing = [k["n"] for k in key if str(k["n"]) not in answers]
    if missing:
        raise SystemExit(f"not answered: {missing}")
    fields = ("nli_only", "overlap_only", "both", "neither")
    out = {"all": Counter()}
    for k in key:
        choice = answers[str(k["n"])]
        field = f"{k[choice]['rule']}_only" if choice in ("A", "B") else choice
        out["all"][field] += 1
        out.setdefault(k["verdict"], Counter())[field] += 1
    return {name: {f: c[f] for f in fields} for name, c in out.items()}


def result(cfg: dict, answers_path: Path, key_path: Path, out: Path) -> dict:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    got = json.loads(answers_path.read_text(encoding="utf-8"))
    if got["digest"] != key["digest"]:
        raise SystemExit("the answers belong to another sheet")
    if cfg["decision"] != key["decision"]:
        raise SystemExit("the decision rule changed after the sheet was made")
    max_p = key["decision"]["max_p"]
    counts = tally(key["items"], got["answers"])
    nli, overlap = counts["all"]["nli_only"], counts["all"]["overlap_only"]
    p = sign_test(nli, overlap)
    res = {
        "task": "evidence links on natural answers (D-081)",
        "lang": cfg["lang"],
        "split": "val",
        **{k: key[k] for k in ("run_id", "git_commit", "answers_scored", "claims")},
        "planned_items": key["planned_items"],
        "judged": len(key["items"]),
        "counts": counts,
        "sign_test_p": p,
        "max_p": max_p,
        "chosen": "overlap" if overlap > nli and p < max_p else "nli",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=CONFIG)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, default=REPO_ROOT / "results" / "runs")
    s = sub.add_parser("sheet")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, default=OUT_DIR)
    s = sub.add_parser("result")
    s.add_argument("--answers", type=Path, required=True)
    s.add_argument("--key", type=Path)
    s.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    name = f"evidence-links-{cfg['lang']}"
    if args.command == "score":
        print("run ->", score(cfg, args.runs, args.runs))
    elif args.command == "sheet":
        sheet(cfg, args.run, args.out_dir)
    else:
        out = args.out or REPO_ROOT / "results" / "m1" / f"evidence_links_{cfg['lang']}.json"
        result(cfg, args.answers, args.key or OUT_DIR / f"{name}-key.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
