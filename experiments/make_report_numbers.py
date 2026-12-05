r"""Write report/numbers.tex: every reported number as a LaTeX macro.

    python experiments/make_report_numbers.py

In the report, \res{lite:oracle_imports:ast_trained:r0.10:gold_fn_recall}
prints that mean in percent, with :lo and :hi for the interval ends, and
\dif{lite:oracle_imports:ast_trained:ast_bm25:r0.10} prints a paired
difference (also with :lo, :hi, :p). \stat{...} holds counts and timings.
A key that does not exist prints "??" so a missing result is visible.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from astprune.data.repos import PROJECT_ROOT

SUMMARY = PROJECT_ROOT / "results" / "summary"
OUT = PROJECT_ROOT / "report" / "numbers.tex"
lines: list[str] = []


def put(prefix: str, key: str, value) -> None:
    lines.append(f"\\expandafter\\def\\csname {prefix}:{key}\\endcsname{{{value}}}")


def pct(text: str, signed: bool = False) -> str:
    value = float(text) * 100
    return f"{value:+.1f}" if signed else f"{value:.1f}"


def summaries() -> None:
    for path in sorted(SUMMARY.glob("*.csv")):
        paired = path.stem.endswith("_paired")
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if paired:
                    if r["metric"] != "gold_fn_recall" or r["diff"] == "":
                        continue
                    key = f"{r['split']}:{r['setting']}:{r['a']}:{r['b']}:{r['budget']}"
                    put("d", key, pct(r["diff"], signed=True))
                    put("d", key + ":lo", pct(r["lo"], signed=True))
                    put("d", key + ":hi", pct(r["hi"], signed=True))
                    put("d", key + ":p", "$<$0.001" if float(r["p"]) < 0.001 else f"{float(r['p']):.3f}")
                    put("d", key + ":n", r["n"])
                elif r["mean"] != "":
                    key = f"{r['split']}:{r['setting']}:{r['method']}:{r['budget']}:{r['metric']}"
                    if r["metric"].endswith("_ms_per_file"):
                        put("n", key, f"{float(r['mean']):.1f}")
                    else:
                        put("n", key, pct(r["mean"]))
                        if r["lo"] != "":
                            put("n", key + ":lo", pct(r["lo"]))
                            put("n", key + ":hi", pct(r["hi"]))
                    put("n", key + ":n", r["n"])


def stats() -> None:
    for split in ("lite", "verified", "dev", "train", "gym"):
        path = PROJECT_ROOT / "results" / "data" / f"{split}_stats.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        for k in ("instances_total", "instances_ok", "instances_with_gold_function", "gold_functions_total",
                  "instances_without_gold_lines", "instances_with_realigned_hunks"):
            if k in d:
                put("s", f"{split}:{k}", f"{d[k]:,}")
        put("s", f"{split}:gold_per_issue", f"{d['gold_functions_per_instance_mean']:.2f}")
        put("s", f"{split}:nodes_per_file", f"{d.get('nodes_per_gold_file_mean', 0):.0f}")
        put("s", f"{split}:repos", len(d["repos"]))
        for k, v in d.get("bm25_file_recall", {}).items():
            put("s", f"{split}:{k}", f"{v * 100:.1f}")
        for k, v in d.get("status_counts", {}).items():
            put("s", f"{split}:{k.replace('skipped:', 'skip_')}", f"{v:,}")
    path = PROJECT_ROOT / "data" / "processed" / "train_examples" / "meta.json"
    if path.exists():
        d = json.loads(path.read_text())
        for k in ("examples", "node_texts", "repos", "dropped_duplicate"):
            put("s", f"examples:{k}", f"{d[k]:,}")
    for path in sorted((PROJECT_ROOT / "results" / "training").glob("*.json")):
        d = json.loads(path.read_text())
        run = path.stem
        put("s", f"train:{run}:minutes", f"{d['train_minutes']:.0f}")
        put("s", f"train:{run}:examples", f"{d['examples_used']:,}")
        put("s", f"train:{run}:steps", f"{d['total_batches']:,}")
        put("s", f"train:{run}:best_step", f"{d['best']['step']:,}")
        put("s", f"train:{run}:params_m", f"{d['parameters'] / 1e6:.0f}")
        for h in (d["dev_history"][0], d["best"]):
            tag = "zero" if h["step"] == 0 else "best"
            for k, v in h.items():
                if k.startswith("recall_r"):
                    put("s", f"train:{run}:{tag}:{k.split('_r')[1]}", f"{v * 100:.1f}")
    for path in sorted((PROJECT_ROOT / "results" / "scaling").glob("*.json")):
        d = json.loads(path.read_text())
        for method, points in d["methods"].items():
            for p in points:
                key = f"scaling:{path.stem}:{method}:{p['k']}"
                put("s", key + ":ms", f"{p['ms_per_issue']:.0f}")
                put("s", key + ":ms_file", f"{p['ms_per_file']:.1f}")
                put("s", key + ":s_file", f"{p['ms_per_file'] / 1000:.1f}")
                put("s", key + ":score_ms", f"{p['score_ms']:.0f}")
                put("s", key + ":select_ms", f"{p['select_ms']:.0f}")
                if p["gold_fn_recall"] is not None:
                    put("s", key + ":recall", f"{p['gold_fn_recall'] * 100:.1f}")
        put("s", f"scaling:{path.stem}:issues", d["timing_issues"])
    path = PROJECT_ROOT / "results" / "error_analysis" / "categories.json"
    if path.exists():
        d = json.loads(path.read_text())
        for method, counts in d["counts"].items():
            total = sum(counts.values())
            put("s", f"errors:{method}:total", total)
            for i, c in enumerate(d["categories"]):
                put("s", f"errors:{method}:{i}", counts[c])
                put("s", f"errors:{method}:{i}:pct", f"{100 * counts[c] / max(total, 1):.0f}")
    for path in sorted((PROJECT_ROOT / "results" / "error_analysis").glob("categories_r*.json")):
        d = json.loads(path.read_text())
        tag = path.stem.split("_", 1)[1]  # e.g. r0.10
        for method, counts in d["counts"].items():
            put("s", f"errors:{tag}:{method}:total", sum(counts.values()))
            for i, c in enumerate(d["categories"]):
                put("s", f"errors:{tag}:{method}:{i}", counts[c])
    for path in sorted((PROJECT_ROOT / "results" / "downstream").glob("*/summary.json")):
        d = json.loads(path.read_text())
        tag = path.parent.name
        for cond, s in d["conditions"].items():
            put("s", f"down:{tag}:{cond}:n", s["n"])
            put("s", f"down:{tag}:{cond}:prompt", f"{s['mean_prompt_tokens']:,.0f}")
            for m in ("has_edit", "search_found", "edits_gold_function", "has_undefined_symbol"):
                put("s", f"down:{tag}:{cond}:{m}", f"{s[m]['mean'] * 100:.1f}")
                put("s", f"down:{tag}:{cond}:{m}:lo", f"{s[m]['lo'] * 100:.1f}")
                put("s", f"down:{tag}:{cond}:{m}:hi", f"{s[m]['hi'] * 100:.1f}")
        for p in d.get("paired", []):
            key = f"down:{tag}:diff:{p['b']}:{p['metric']}"
            put("s", key, f"{p['diff'] * 100:+.1f}")
            put("s", f"{key}:lo", f"{p['lo'] * 100:+.1f}")
            put("s", f"{key}:hi", f"{p['hi'] * 100:+.1f}")
        rows = [json.loads(line) for line in (path.parent / "rows.jsonl").open()]
        fits = {r["instance_id"] for r in rows if r["condition"] == "full"}
        for cond in d["conditions"]:
            xs = [r["prompt_tokens"] for r in rows if r["condition"] == cond and r["instance_id"] in fits]
            if xs:
                put("s", f"down:{tag}:{cond}:prompt_where_full_fits", f"{sum(xs) / len(xs):,.0f}")
    for name, tag in (("demo_reliability.json", "demo"), ("demo_reliability_gpu.json", "demo_gpu")):
        path = PROJECT_ROOT / "results" / name
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        put("s", f"{tag}:runs", d["runs"])
        put("s", f"{tag}:ok", d["succeeded"])
        for k in ("server_ready_seconds", "first_call_seconds", "repeat_call_seconds"):
            for q, v in d.get(k, {}).items():
                put("s", f"{tag}:{k}:{q}", f"{v:.2f}")


def seeds() -> None:
    """Mean and spread of gold-function recall over the main run and the extra seeds."""
    import statistics

    methods = ["ast_trained", "ast_trained@seed1", "ast_trained@seed2"]
    for path in sorted(SUMMARY.glob("*_oracle_imports.csv")):
        vals: dict[str, dict[str, float]] = {}
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if r["method"] in methods and r["metric"] == "gold_fn_recall" and r["mean"] != "":
                    vals.setdefault(r["budget"], {})[r["method"]] = float(r["mean"]) * 100
        split = path.stem.split("_")[0]
        for budget, v in vals.items():
            if len(v) == len(methods):
                xs = list(v.values())
                put("s", f"seeds:{split}:{budget}:mean", f"{statistics.mean(xs):.1f}")
                put("s", f"seeds:{split}:{budget}:sd", f"{statistics.stdev(xs):.1f}")
                put("s", f"seeds:{split}:{budget}:min", f"{min(xs):.1f}")
                put("s", f"seeds:{split}:{budget}:max", f"{max(xs):.1f}")


CASES = ["django__django-15388", "sympy__sympy-13146", "django__django-15851"]
EXTRAS_JSON = PROJECT_ROOT / "results" / "summary" / "report_extras.json"


def extras() -> None:
    """Numbers derived from per-issue files, used by the report and the slides.

    Also written to results/summary/report_extras.json so slides/build_slides.py
    reads the same values instead of recomputing them.
    """
    out: dict[str, object] = {}

    def keep(key: str, value) -> None:
        out[key] = value
        put("s", key, value)

    # Too-large losses: how highly the ranker had placed the function it could not fit.
    err = PROJECT_ROOT / "results" / "error_analysis"
    for path in sorted(err.glob("lite_oracle_imports_r*_ast_trained.jsonl")):
        tag = path.stem.split("_")[3]  # r0.10 or r0.25
        rows = [json.loads(line) for line in path.open()]
        big = [r for r in rows if r["category"].startswith("function too large")]
        keep(f"errors:{tag}:ast_trained:too_large_n", len(big))
        keep(f"errors:{tag}:ast_trained:too_large_top2", sum(r["rank"] <= 2 for r in big))
    # The three case studies in docs/error_analysis.md.
    for path in sorted(err.glob("lite_oracle_imports_r*_*.jsonl")):
        parts = path.stem.split("_")
        tag, method = parts[3], "_".join(parts[4:])
        for line in path.open():
            r = json.loads(line)
            if r["instance_id"] in CASES:
                key = f"case:{r['instance_id']}:{method}:{tag}"
                keep(f"{key}:rank", r["rank"])
                keep(f"{key}:of", r["n_candidates"])
                keep(f"{key}:fn_tokens", f"{r['function_tokens']:,}")
                keep(f"{key}:budget_tokens", f"{r['budget_tokens']:,}")
    # Downstream: every condition on the issues where whole files fit, so the full-file row is paired.
    for path in sorted((PROJECT_ROOT / "results" / "downstream").glob("*/rows.jsonl")):
        tag = path.parent.name
        rows = [json.loads(line) for line in path.open()]
        fits = {r["instance_id"] for r in rows if r["condition"] == "full"}
        keep(f"down:{tag}:full_fits_n", len(fits))
        for cond in sorted({r["condition"] for r in rows}):
            xs = [r for r in rows if r["condition"] == cond and r["instance_id"] in fits]
            if xs:
                keep(f"down:{tag}:{cond}:edits_gold_where_full_fits",
                     f"{100 * sum(r['edits_gold_function'] for r in xs) / len(xs):.1f}")
    # Speed with nothing reused across issues: perplexity ranking on the gold files (its cache key
    # includes the issue, and gold-only is the first setting it ran) against our cold-cache timing.
    ppl = None
    with (SUMMARY / "lite_oracle.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "ast_ppl" and r["budget"] == "r0.25" and r["metric"] == "prep_ms_per_file":
                ppl = float(r["mean"])
    scaling = PROJECT_ROOT / "results" / "scaling" / "lite.json"
    if ppl and scaling.exists():
        cold = [p["ms_per_file"] for p in json.loads(scaling.read_text())["methods"]["ast_trained"]]
        keep("speed:ppl_gold_only_ms_file", f"{ppl:,.0f}")
        keep("speed:ours_cold_ms_file_min", f"{min(cold):.1f}")
        keep("speed:ours_cold_ms_file_max", f"{max(cold):.1f}")
        keep("speed:cold_ratio_lo", f"{ppl / max(cold):.0f}")
        keep("speed:cold_ratio_hi", f"{ppl / min(cold):.0f}")
    # Downstream prompt sizes on the issues where whole files fit (already in numbers.tex via stats()).
    for path in sorted((PROJECT_ROOT / "results" / "downstream").glob("*/rows.jsonl")):
        tag = path.parent.name
        rows = [json.loads(line) for line in path.open()]
        fits = {r["instance_id"] for r in rows if r["condition"] == "full"}
        for cond in sorted({r["condition"] for r in rows}):
            xs = [r["prompt_tokens"] for r in rows if r["condition"] == cond and r["instance_id"] in fits]
            if xs:
                out[f"down:{tag}:{cond}:prompt_where_full_fits"] = f"{sum(xs) / len(xs):,.0f}"
    # SweRankEmbed-Small against our ranker on gold-line recall, split by whether the issue has a
    # gold function at all. Issues whose fix only touches module-level code or class attributes
    # have no function positive, which our training never saw.
    for setting in ("oracle", "oracle_imports", "bm25_5", "bm25_10", "bm25_20"):
        runs = PROJECT_ROOT / "results" / "runs" / "lite" / setting
        if not (runs / "ast_swerank.jsonl").exists():
            continue
        ours = {(r["instance_id"], r["budget"]): r for r in map(json.loads, (runs / "ast_trained.jsonl").open())}
        theirs = {(r["instance_id"], r["budget"]): r for r in map(json.loads, (runs / "ast_swerank.jsonl").open())}
        for budget in ("r0.10", "r0.25", "r0.50"):
            groups: dict[str, list[float]] = {"nogold": [], "gold": []}
            for key, a in ours.items():
                b = theirs.get(key)
                if key[1] != budget or b is None or a.get("gold_line_recall") is None:
                    continue
                if b.get("gold_line_recall") is None:
                    continue
                group = "gold" if a["n_gold_functions"] > 0 else "nogold"
                groups[group].append(a["gold_line_recall"] - b["gold_line_recall"])
            total = sum(len(d) for d in groups.values())
            if total:
                gap = 100 * sum(sum(d) for d in groups.values()) / total
                keep(f"swerank:linegap:{setting}:{budget}:all:diff", f"{gap:+.1f}")
                keep(f"swerank:linegap:{setting}:{budget}:all:abs", f"{abs(gap):.1f}")
            for group, diffs in groups.items():
                if diffs:
                    key = f"swerank:linegap:{setting}:{budget}:{group}"
                    keep(f"{key}:n", len(diffs))
                    keep(f"{key}:diff", f"{100 * sum(diffs) / len(diffs):+.1f}")
                    # This group's part of the overall mean gap, in points.
                    keep(f"{key}:share", f"{100 * sum(diffs) / total:+.1f}")
                    keep(f"{key}:share_abs", f"{abs(100 * sum(diffs) / total):.1f}")
    EXTRAS_JSON.write_text(json.dumps(out, indent=1) + "\n")


PREREGISTERED = ("H1_granularity", "H2_training", "external")  # named in experiments/config.yaml before the runs


def report_only() -> None:
    """A few counts the report quotes that no summary file holds as one number.

    prereg:<split>:<setting>:* summarises the named comparisons on gold-function
    recall at the relative budgets: how many there are, how many have an interval
    above zero, and the largest p-value. external:* counts the issues each sampled
    third-party run covered.
    """
    for path in sorted(SUMMARY.glob("*_paired.csv")):
        with path.open() as fh:
            rows = [r for r in csv.DictReader(fh) if r["family"] in PREREGISTERED and r["metric"] == "gold_fn_recall"
                    and r["budget"].startswith("r") and r["diff"] != ""]
        if not rows:
            continue
        key = f"prereg:{rows[0]['split']}:{rows[0]['setting']}"
        worst = max(float(r["p"]) for r in rows)
        put("s", f"{key}:comparisons", len(rows))
        put("s", f"{key}:above_zero", sum(float(r["lo"]) > 0 for r in rows))
        put("s", f"{key}:max_p", "$<$0.001" if worst < 0.001 else f"{worst:.3f}")
    runs = PROJECT_ROOT / "results" / "runs"
    # Gold-function recall pooled over all gold functions, next to the per-issue mean the tables give.
    for split in ("lite", "verified"):
        for method in ("ast_trained", "ast_bm25"):
            path = runs / split / "oracle_imports" / f"{method}.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.open()]
            for budget in ("r0.10", "r0.25"):
                xs = [r for r in rows if r["budget"] == budget and r["n_gold_functions"] > 0]
                kept = sum(round(r["gold_fn_recall"] * r["n_gold_functions"]) for r in xs)
                total = sum(r["n_gold_functions"] for r in xs)
                put("s", f"pooled:{split}:oracle_imports:{method}:{budget}", f"{100 * kept / total:.1f}")
                put("s", f"pooled:{split}:oracle_imports:{method}:{budget}:kept", f"{kept:,}")
                put("s", f"pooled:{split}:oracle_imports:{method}:{budget}:total", f"{total:,}")
    for path in sorted(runs.glob("*/*/longcodezip*.jsonl")):
        split, setting = path.parent.parent.name, path.parent.name
        rows = [json.loads(line) for line in path.open()]
        key = f"external:{split}:{setting}:{path.stem}"
        put("s", f"{key}:issues", len({r['instance_id'] for r in rows}))
        put("s", f"{key}:with_gold", len({r['instance_id'] for r in rows if r["n_gold_functions"] > 0}))


def main() -> None:
    summaries()
    stats()
    seeds()
    extras()
    report_only()
    header = [
        "% Generated by experiments/make_report_numbers.py. Do not edit.",
        r"\newcommand{\res}[1]{\ifcsname n:#1\endcsname\csname n:#1\endcsname\else\textbf{??}\fi}",
        r"\newcommand{\dif}[1]{\ifcsname d:#1\endcsname\csname d:#1\endcsname\else\textbf{??}\fi}",
        r"\newcommand{\stat}[1]{\ifcsname s:#1\endcsname\csname s:#1\endcsname\else\textbf{??}\fi}",
    ]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(header + lines) + "\n")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)} with {len(lines)} values")


if __name__ == "__main__":
    sys.exit(main())
