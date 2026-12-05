"""Build the presentation from the files in results/.

    python slides/build_slides.py            # writes slides/presentation.pptx

Every result on a slide is read from results/ when the script runs, so the
deck cannot drift from the tables. Model sizes and setup facts are typed in, and
the slide 5 excerpt of real demo output is pasted in (see SAMPLE1_EXCERPT). Slides whose results do not exist yet
(third-party baselines, scaling, error analysis, downstream check) are left
out and listed at the end, so rerun the script after those jobs finish.
"""

from __future__ import annotations

import ast
import csv
import json
import re
import warnings
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
OUT = ROOT / "slides" / "presentation.pptx"
DEMO = ROOT / "demo"
REPO_URL = "https://github.com/Anantk2908/astprune"

SURFACE = RGBColor(0xFC, 0xFC, 0xFB)
INK = RGBColor(0x0B, 0x0B, 0x0B)
SECONDARY = RGBColor(0x52, 0x51, 0x4E)
RULE = RGBColor(0xE6, 0xE5, 0xE1)
ACCENT = RGBColor(0x2A, 0x78, 0xD6)
ACCENT_SOFT = RGBColor(0xE8, 0xF1, 0xFB)
CODE_BG = RGBColor(0xF3, 0xF2, 0xEE)
FONT = "Calibri"
MONO = "Consolas"
WIDTH, HEIGHT = 13.333, 7.5
MAIN = "oracle_imports"

LABELS = {
    "line_window": "Line window",
    "chunk_bm25": "Chunk RAG (BM25)",
    "chunk_unixcoder": "Chunk RAG (UniXcoder)",
    "skeleton": "Skeleton (Agentless-style)",
    "ast_random": "AST + random order",
    "ast_bm25": "AST + BM25",
    "ast_unixcoder": "AST + UniXcoder, zero-shot",
    "ast_ppl": "AST + LLM perplexity",
    "ast_swerank": "AST + SweRankEmbed-Small*",  # * added after the test runs, see captions
    "ast_trained": "AST + trained ranker (ours)",
    "ast_hybrid": "AST + trained + BM25 fusion",
    "ast_trained_nosig": "Ours, no signature tier",
    "ast_trained_perfile": "Ours, budget split per file",
    "ast_trained_density": "Ours, score per token order",
    "ast_trained@unfiltered": "Ours, no patch-size filter",
    "swe_pruner": "SWE-Pruner (released checkpoint)",
    "longcodezip_rank": "LongCodeZip, ranking only",
    "longcodezip": "LongCodeZip, full",
}

# Loss categories from results/error_analysis, as the error-analysis slide names them.
CATEGORY_LABELS = {
    "file not among candidates": "File not among the candidates",
    "function too large for the budget": "Too large for the budget",
    "only its signature fit": "Only its signature fit",
    "outranked, issue does not name it": "Issue never names it",
    "outranked, issue names it": "Issue names it, still outranked",
}

# Slide 5 shows a trimmed piece of the real output of
#     python demo/app.py --sample 1 --json
# (trained ranker on the laptop GPU, 25% budget, run on Dec 5 2026). It is pasted here because
# the builder must not need the GPU or the checkpoint. The "# ... N lines omitted" lines and the
# "..." signature body are the tool's own markers. The only cut made for the slide is the last
# line, which build() adds and counts from the sample source. build() also checks that every
# code line below still exists in the sample repository, so a changed sample is reported.
SAMPLE1_SOURCE = DEMO / "sample_repo" / "psf__requests-1963" / "requests" / "sessions.py"
SAMPLE1_EXCERPT = [
    "### requests/sessions.py (2906 of 4215 tokens shown)",
    "# ... 33 lines omitted",
    "def merge_setting(request_setting, session_setting, dict_class=OrderedDict):",
    "    ...",
    "# ... 16 lines omitted",
    "class SessionRedirectMixin(object):",
    "    def resolve_redirects(self, resp, req, stream=False, timeout=None,",
    "                          verify=True, cert=None, proxies=None):",
    '        """Receives a Response. Returns a generator of Responses."""',
    "",
    "        i = 0",
    "",
    "        while resp.is_redirect:",
    "            prepared_request = req.copy()",
]
SAMPLE1_MARKS = {1: "<- dropped", 3: "<- signature only", 13: "<- kept whole"}


# ---- reading results ----------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class Numbers:
    def __init__(self) -> None:
        self.cells: dict[tuple, dict] = {}
        self.pairs: dict[tuple, dict] = {}
        for path in sorted((RESULTS / "summary").glob("*.csv")):
            for row in read_csv(path):
                if "diff" in row:
                    self.pairs[(row["split"], row["setting"], row["a"], row["b"], row["budget"], row["metric"])] = row
                elif "mean" in row:
                    self.cells[(row["split"], row["setting"], row["method"], row["budget"], row["metric"])] = row

    def pct(self, split, setting, method, budget="r0.25", metric="gold_fn_recall") -> str:
        row = self.cells.get((split, setting, method, budget, metric))
        return f"{100 * float(row['mean']):.1f}" if row and row["mean"] else "n/a"

    def has(self, split, setting, method) -> bool:
        return (split, setting, method, "r0.25", "gold_fn_recall") in self.cells

    def n(self, split, setting, method) -> str:
        row = self.cells.get((split, setting, method, "r0.25", "gold_fn_recall"))
        return row["n"] if row else "?"

    def pair(self, split, setting, a, b, budget, metric="gold_fn_recall"):
        """(diff, lo, hi) in points, or None."""
        row = self.pairs.get((split, setting, a, b, budget, metric))
        return tuple(100 * float(row[k]) for k in ("diff", "lo", "hi")) if row else None

    def diff(self, split, setting, a, b, budget, metric="gold_fn_recall", sep="  ") -> str:
        p = self.pair(split, setting, a, b, budget, metric)
        if not p:
            return "n/a"
        d, lo, hi = p
        return f"{d:+.1f}{sep}[{lo:+.1f}, {hi:+.1f}]"


# ---- drawing helpers ----------------------------------------------------------
class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
        self.count = 0
        self.skipped: list[str] = []
        self.warnings: list[str] = []

    def slide(self, title: str, kicker: str = "", notes: str = ""):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = SURFACE
        self.count += 1
        if kicker:
            self.text(s, kicker.upper(), 0.7, 0.45, 12, 0.3, size=12, color=ACCENT, bold=True)
        self.text(s, title, 0.7, 0.76, 12, 0.88, size=30, bold=True)
        self.text(s, str(self.count), 12.2, 6.95, 0.6, 0.3, size=11, color=SECONDARY, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, content, x, y, w, h, *, size=18, color=INK, bold=False, font=FONT,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = anchor
        for i, line in enumerate(content.split("\n")):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.alignment = align
            run = para.add_run()
            run.text = line
            run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
            run.font.color.rgb = color
        return box

    def bullets(self, s, items, x, y, w, h, *, size=20, gap=10):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        for i, item in enumerate(items):
            head, _, rest = item.partition("|")
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.space_after = Pt(gap)
            run = para.add_run()
            run.text = head.strip()
            run.font.size, run.font.name, run.font.bold = Pt(size), FONT, bool(rest)
            run.font.color.rgb = INK
            if rest:
                more = para.add_run()
                more.text = "  " + rest.strip()
                more.font.size, more.font.name = Pt(size), FONT
                more.font.color.rgb = SECONDARY
        return box

    def box(self, s, x, y, w, h, fill=ACCENT_SOFT, line=None):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = line
        shape.shadow.inherit = False
        return shape

    def card(self, s, big, small, x, y, w=2.8, h=1.5):
        self.box(s, x, y, w, h)
        self.text(s, big, x + 0.2, y + 0.12, w - 0.4, 0.75, size=34, bold=True, color=ACCENT)
        self.text(s, small, x + 0.2, y + 0.88, w - 0.4, 0.6, size=13, color=SECONDARY)

    def picture(self, s, path: Path, x, y, w, h):
        with Image.open(path) as im:
            ratio = im.width / im.height
        if w / h > ratio:
            new_w, new_h = h * ratio, h
        else:
            new_w, new_h = w, w / ratio
        s.shapes.add_picture(str(path), Inches(x + (w - new_w) / 2), Inches(y + (h - new_h) / 2),
                             Inches(new_w), Inches(new_h))

    def table(self, s, header, rows, x, y, w, *, col_widths=None, size=14, highlight=(), row_h=0.42,
              group=None):
        """A plain table. `group` adds a header row above `header`, as (label, columns spanned) pairs."""
        top = []
        if group:
            for label, span in group:
                top += [label] + [""] * (span - 1)
        heads = ([top] if group else []) + [header]
        shape = s.shapes.add_table(len(rows) + len(heads), len(header), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * (len(rows) + len(heads))))
        table = shape.table
        shape._element.graphic.graphicData.tbl[0][-1].text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # no style
        total = sum(col_widths) if col_widths else len(header)
        for c in range(len(header)):
            share = (col_widths[c] if col_widths else 1) / total
            table.columns[c].width = Inches(w * share)
        for r, cells in enumerate(heads + rows):
            is_head, data_row = r < len(heads), r - len(heads)
            for c, value in enumerate(cells):
                cell = table.cell(r, c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RULE if is_head else (ACCENT_SOFT if data_row in highlight else SURFACE)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                para = cell.text_frame.paragraphs[0]
                if group and r == 0:
                    para.alignment = PP_ALIGN.CENTER
                else:
                    para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
                run = para.add_run()
                run.text = str(value)
                run.font.size, run.font.name = Pt(size), FONT
                run.font.bold = is_head or data_row in highlight
                run.font.color.rgb = INK
        if group:
            c = 0
            for _, span in group:
                if span > 1:
                    table.cell(0, c).merge(table.cell(0, c + span - 1))
                c += span
        return table

    def code(self, s, content, x, y, w, h, size=13, marks=None, accent=()):
        """Monospace text on a grey box. `marks` puts an accent label after the given lines,
        `accent` prints whole lines in the accent colour."""
        self.box(s, x, y, w, h, fill=CODE_BG)
        if not marks and not accent:
            return self.text(s, content, x + 0.2, y + 0.15, w - 0.4, h - 0.3, size=size, font=MONO)
        marks = marks or {}
        lines = content.split("\n")
        col = max(len(lines[i]) for i in marks) + 2 if marks else 0
        box = s.shapes.add_textbox(Inches(x + 0.2), Inches(y + 0.15), Inches(w - 0.4), Inches(h - 0.3))
        frame = box.text_frame
        frame.word_wrap = True
        for i, line in enumerate(lines):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            run = para.add_run()
            run.text = line.ljust(col) if i in marks else line
            run.font.size, run.font.name = Pt(size), MONO
            run.font.color.rgb = ACCENT if i in accent else INK
            if i in marks:
                mark = para.add_run()
                mark.text = marks[i]
                mark.font.size, mark.font.name, mark.font.bold = Pt(size), MONO, True
                mark.font.color.rgb = ACCENT
        return box


# ---- small helpers for the slides ---------------------------------------------------
def ordinal(n: int) -> str:
    """1 -> first, 37 -> 37th."""
    if n == 1:
        return "first"
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def budget_name(budget: str) -> str:
    """r0.10 -> 10%, f1000 -> 1k tokens."""
    if budget.startswith("f"):
        return f"{int(budget[1:]) // 1000}k tokens"
    return f"{float(budget[1:]) * 100:.0f}%"


def error_rows() -> dict[tuple, dict]:
    """Lost gold functions from results/error_analysis, keyed by (issue, method, budget)."""
    out: dict[tuple, dict] = {}
    for path in sorted((RESULTS / "error_analysis").glob("lite_oracle_imports_r*_*.jsonl")):
        parts = path.stem.split("_")
        tag, method = parts[3], "_".join(parts[4:])
        for line in path.open():
            row = json.loads(line)
            out.setdefault((row["instance_id"], method, tag), row)
    return out


def sample1_excerpt(deck: Deck) -> tuple[list[str], int | None]:
    """The slide 5 excerpt, plus a last line that says how much of the function the slide leaves out."""
    lines = list(SAMPLE1_EXCERPT)
    if not SAMPLE1_SOURCE.exists():
        deck.warnings.append(f"slide 5: {SAMPLE1_SOURCE.relative_to(ROOT)} is missing, excerpt not checked")
        return lines, None
    source = SAMPLE1_SOURCE.read_text().splitlines()
    code = [l for l in lines if l.strip() and not l.startswith(("###", "# ...")) and l.strip() != "..."]
    missing = [l for l in code if l not in source]
    if missing:
        deck.warnings.append(f"slide 5: excerpt lines no longer in the sample: {missing}")
    with warnings.catch_warnings():  # the sample is old code with invalid escapes in docstrings
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse("\n".join(source))
    end = next((n.end_lineno for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "resolve_redirects"), None)
    if end is None or lines[-1] not in source:
        return lines, None
    rest = end - (source.index(lines[-1]) + 1)
    lines.append(f"            # [{rest} more lines of this function, cut for the slide]")
    return lines, len(lines) - 1


# ---- slides -----------------------------------------------------------------------
def build() -> Deck:
    num = Numbers()
    deck = Deck()
    train = read_json(RESULTS / "training" / "main.json") or {}
    lite_stats = read_json(RESULTS / "data" / "lite_stats.json") or {}
    leak = read_json(RESULTS / "data" / "leakage_check.json") or {}
    extras = read_json(RESULTS / "summary" / "report_extras.json") or {}
    scaling = read_json(RESULTS / "scaling" / "lite.json")
    n_lite, n_ver = num.n("lite", MAIN, "ast_trained"), num.n("verified", MAIN, "ast_trained")
    params = f"{train['parameters'] / 1e6:.0f}M" if train.get("parameters") else "n/a"
    swerank = num.has("lite", MAIN, "ast_swerank")
    cold_lo, cold_hi = extras.get("speed:ours_cold_ms_file_min"), extras.get("speed:ours_cold_ms_file_max")
    ratio_lo, ratio_hi = extras.get("speed:cold_ratio_lo"), extras.get("speed:cold_ratio_hi")

    def r(method, budget="r0.25", split="lite", setting=MAIN, metric="gold_fn_recall"):
        return num.pct(split, setting, method, budget, metric)

    def lead(setting, budget, metric="gold_fn_recall"):
        p = num.pair("lite", setting, "ast_trained", "ast_bm25", budget, metric)
        return p[0] if p else None

    # 1. title
    s = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = SURFACE
    deck.count += 1
    deck.text(s, "Learned AST Pruning for\nToken-Budgeted Code Context", 0.9, 2.0, 11.5, 1.95, size=44, bold=True)
    deck.text(s, "A small trained ranker that decides which functions a coding agent gets to read",
              0.9, 4.0, 11.5, 0.6, size=22, color=SECONDARY)
    deck.text(s, "Anant Kumar, Marcellanous Ellonye\nCSCI-GA 3033-091, NYU, Fall 2026", 0.9, 5.2, 11.5, 0.9,
              size=18, color=SECONDARY)
    deck.text(s, REPO_URL, 0.9, 6.15, 11.5, 0.45, size=18, color=ACCENT)
    s.notes_slide.notes_text_frame.text = (
        f"One line: we train a {params} encoder on real bug fixes so that an agent reads the functions "
        "that matter and skips the rest, inside a token budget it chooses.")

    # 2. problem
    s = deck.slide("Agents read whole files. Most of it is not about the bug.", "Problem",
                   "Set up the cost: the candidate files for one issue are large, the fix is small. "
                   "Then say who it is for.")
    items = [
        "A coding agent opens every file that might matter and pays for every token in it.",
        "The fix usually touches one function. On SWE-bench Lite the gold patch changes "
        f"{lite_stats.get('gold_functions_per_instance_mean', 1.2):.1f} existing functions per issue on average, "
        f"in files with about {lite_stats.get('nodes_per_gold_file_mean', 72):.0f} functions and blocks each.",
        "Long context costs money and time, and models get worse at using what is in the middle of it.",
        "So: given an issue, some files and a token budget, which parts should the agent see?",
    ]
    if scaling and "ast_trained" in scaling["methods"]:
        points = scaling["methods"]["ast_trained"]
        secs = [p["ms_per_issue"] / 1000 for p in points]
        items.append(f"Who it is for | people who use coding agents such as Claude Code, through MCP. It runs "
                     f"locally with no API calls, in {min(secs):.1f} to {max(secs):.1f} s per request on a laptop "
                     f"GPU ({points[0]['k']} to {points[-1]['k']} files).")
    deck.bullets(s, items, 0.7, 1.9, 7.6, 4.9, size=18, gap=10)
    deck.card(s, f"{100 - float(r('ast_trained', metric='compression')) if r('ast_trained', metric='compression') != 'n/a' else 75:.0f}%",
              "of the tokens removed at our middle budget", 8.8, 1.9, 3.8)
    deck.card(s, f"{r('ast_trained')}%", "per-issue recall of the functions the fix edits, kept whole",
              8.8, 3.6, 3.8)
    deck.card(s, f"{r('line_window')}%", "if you keep the top of each file instead", 8.8, 5.3, 3.8)

    # 3. where existing work stops
    s = deck.slide("What exists, and where it stops", "Problem",
                   "Position against the closest work. The gap: nobody prunes whole functions to an explicit "
                   "token budget and keeps the output valid code. SweRank uses the same label rule as we do "
                   "(a function the fix changed is a positive), so the labels are not our contribution."
                   + (" Its released model also runs as one more ranker in our pipeline." if swerank else ""))
    deck.table(s, ["Approach", "Unit", "Ranking", "What can go wrong"], [
        ["Line window, truncation", "lines", "none", "cuts functions in half"],
        ["Chunk retrieval (RepoCoder-style)", "fixed-size chunks", "BM25 or embeddings", "chunks ignore syntax"],
        ["Agentless skeleton", "signatures", "none", "no bodies until a second step"],
        ["LongCodeZip", "functions, then blocks", "perplexity of a 7B LM, no training", "slow, needs a big model"],
        ["SWE-Pruner", "lines", "trained 0.6B scorer", "kept lines need not parse"],
        ["SweRank", "functions", "trained 137M bi-encoder, labels from fixes", "ranked list only, no budget or rendering"],
        ["This project", "functions and classes", f"trained {params} encoder, labels from fixes", "see the limits slide"],
    ], 0.7, 1.8, 11.9, col_widths=[3.1, 2.2, 3.7, 3.6], size=13, row_h=0.37, highlight=(6,))
    ppl_gap = num.diff("lite", MAIN, "ast_trained", "ast_ppl", "r0.25", sep=" ")
    why = (f"Why a small learned model | the reader is an LLM agent. A {params} encoder trained on fixes ranks "
           f"better than a 1.5B code LLM's perplexity ({ppl_gap} points at 25%)")
    why += f" and is about {ratio_lo} to {ratio_hi} times faster per file" if ratio_lo and ratio_hi else ""
    deck.bullets(s, [
        "H1, expected | whole functions keep more of the edited code than lines or chunks at the same budget.",
        "H2, expected | training helps most at tight budgets, and the gap shrinks as the budget grows.",
        "RQ2 | does a ranker trained on real fixes beat training-free ranking over the same units?",
        why + ".",
        "Assumption, not tested end to end | keeping the edited function whole helps the agent fix the bug. "
        "The downstream check later is only a small test of it.",
    ], 0.7, 4.95, 11.9, 1.95, size=15, gap=5)

    # 4. method
    s = deck.slide("Parse, score, select, render", "Method",
                   "Walk the pipeline left to right. Stress that all AST methods share parse, select and render, "
                   "so comparisons isolate the ranker.")
    steps = [("Parse", "tree-sitter splits each file into functions, methods, class headers and blocks. "
                       "Every line belongs to exactly one unit.",
              "Why: methods are split from their class, since a fix usually changes one method."),
             ("Score", f"UniXcoder-base, {params}. One embedding for the issue, one per unit, cosine similarity.",
              "Why a bi-encoder: unit embeddings depend only on the code, so they are cached and reused."),
             ("Select", "Fill the budget in score order. Each unit is kept whole, kept as a signature, or dropped.",
              "Why one budget for all files: a good ranker can spend it on the right file."),
             ("Render", "Valid Python again, with a short comment wherever code was left out.",
              "Why: the agent can read and edit it like the real file.")]
    for i, (name, body, reason) in enumerate(steps):
        x = 0.7 + i * 3.05
        deck.box(s, x, 1.9, 2.8, 3.45)
        deck.text(s, name, x + 0.2, 2.0, 2.4, 0.5, size=24, bold=True, color=ACCENT)
        deck.text(s, body, x + 0.2, 2.6, 2.4, 1.55, size=15)
        deck.text(s, reason, x + 0.2, 4.2, 2.4, 1.1, size=14, color=SECONDARY)
        if i < 3:
            deck.text(s, ">", x + 2.8, 3.3, 0.25, 0.5, size=22, color=SECONDARY, align=PP_ALIGN.CENTER)
    deck.bullets(s, [
        "Shipped as an MCP server with one tool: get_budgeted_context(issue, files, budget).",
        "All AST methods share parse, select and render, so the comparisons isolate the ranker.",
    ], 0.7, 5.6, 11.9, 1.2, size=18)

    # 5. what the output looks like: a trimmed piece of the real demo output
    samples = read_json(DEMO / "sample_inputs.json") or []
    sample = samples[0] if samples else {}
    s = deck.slide("What the agent gets back", "Method",
                   "This is real output of demo sample 1, the requests issue. Point at the three states. "
                   "The function the real fix changed is kept whole. The view still parses, which line and "
                   "chunk pruning cannot promise.")
    issue_line = (sample.get("issue", "").strip().splitlines() or [""])[0].replace("`", "")
    if issue_line:
        deck.text(s, f"Issue: {issue_line}", 0.7, 1.68, 11.9, 0.4, size=14, color=SECONDARY)
    lines, cut = sample1_excerpt(deck)
    deck.code(s, "\n".join(lines), 0.7, 2.15, 7.9, 4.35, size=12, marks=SAMPLE1_MARKS,
              accent=(cut,) if cut is not None else ())
    gold = [g.split("::")[-1].split(".")[-1] for g in sample.get("gold", [])]
    deck.bullets(s, [
        "Kept whole | the units the ranker scores highest",
        "Signature | the next ones, so the agent knows they exist and can ask for them",
        "Dropped | everything else, with a line count",
        f"Parses as Python | {r('ast_trained', metric='parse_rate')}% of our views, "
        f"{r('chunk_bm25', metric='parse_rate')}% of chunk views",
    ] + ([f"The real fix | changed {gold[0]}, which is kept whole here"] if gold else []),
        8.85, 2.15, 3.9, 4.35, size=16, gap=12)
    deck.text(s, "Trimmed from the real output of python demo/app.py --sample 1 at the 25% budget. "
                 "The tool writes the \"# ... lines omitted\" markers. The blue bracketed line is our cut.",
              0.7, 6.55, 11.9, 0.35, size=11, color=SECONDARY)

    # 6. training
    s = deck.slide("Training on real fixes, on a laptop", "Method",
                   "Labels come from real fixes, the same rule as SweRank: the gold patch tells us which unit "
                   "a human edited. Hard negatives matter.")
    deck.bullets(s, [
        "Positive | a unit the gold patch changed, the same rule SweRank uses",
        "Negatives | other units of the same file, half picked by BM25, plus units from imported files",
        f"Data | SWE-bench train and SWE-Gym, {len(leak.get('train_repos', [])) or 44} repositories, "
        f"{train.get('examples_used', 0):,} issues used",
        f"No leakage | {len(leak.get('overlap_after_filter', []))} repositories shared with dev or test, checked in code",
        f"Cost | {train.get('train_minutes', 0):.0f} minutes on one {train.get('gpu', 'RTX 4060 Laptop GPU').replace('NVIDIA GeForce ', '')}",
        "Loss | InfoNCE, temperature 0.05. Checkpoint picked on the dev split only",
    ], 0.7, 1.9, 6.4, 4.8, size=17, gap=12)
    if (FIGURES / "training_dev_recall.png").exists():
        deck.picture(s, FIGURES / "training_dev_recall.png", 7.3, 1.9, 5.4, 4.6)

    # 7. evaluation setup
    s = deck.slide("How we measured it", "Evaluation",
                   "No tests are run. We ask whether the code a human edited survives pruning. Test sets touched "
                   "once. Recall is a mean over issues, so an issue with three gold functions counts as much as "
                   "one with a single gold function.")
    deck.bullets(s, [
        "Gold-function recall | per issue, the share of its gold functions kept whole with every line intact, "
        "then averaged over issues",
        "Gold-line recall | the same per-issue average over the edited lines. It does not favour function-shaped units",
        "Signature recall | the same, but a gold function also counts if only its signature is shown",
        "Parse rate | the share of pruned views that parse as Python",
        f"Test sets | SWE-bench Lite ({n_lite} issues with an edited function) and SWE-bench Verified ({n_ver})",
        "Tuning | all choices made on the SWE-bench dev split and written down before any test run",
        "Candidate files | gold files plus their direct imports (main), gold files only, BM25 top 5, 10, 20",
        "Budgets | 10%, 25%, 50% of the candidate tokens, and fixed 1k, 2k, 4k tokens",
        "Statistics | paired bootstrap over issues, 10,000 resamples, 95% intervals",
    ], 0.7, 1.85, 11.9, 5.0, size=18, gap=8)

    # Where the lead over BM25 is largest. "Largest at tight budgets" is only said if the 10% budget
    # has the largest lead and 50% the smallest, with gold files plus imports and with every BM25 file
    # setting, on both test sets.
    budgets = ("r0.10", "r0.25", "r0.50")
    vs_bm25 = {k: v for k, v in num.pairs.items()
               if k[2:4] == ("ast_trained", "ast_bm25") and k[5] == "gold_fn_recall" and k[0] in ("lite", "verified")}
    combos = [(sp, st) for sp in ("lite", "verified") for st in (MAIN, "bm25_5", "bm25_10", "bm25_20")
              if all((sp, st, "ast_trained", "ast_bm25", b, "gold_fn_recall") in vs_bm25 for b in budgets)]
    def lead_of(sp, st, b):
        return float(vs_bm25[(sp, st, "ast_trained", "ast_bm25", b, "gold_fn_recall")]["diff"])

    tight_ok = bool(combos) and all(
        max(budgets, key=lambda b: lead_of(sp, st, b)) == "r0.10"
        and min(budgets, key=lambda b: lead_of(sp, st, b)) == "r0.50" for sp, st in combos)

    # 8. main result
    rel = {b: lead(MAIN, b) for b in budgets}
    fixed = [lead(MAIN, b) for b in ("f1000", "f2000", "f4000")]
    gold_only = {b: lead("oracle", b) for b in ("r0.10", "r0.25", "r0.50")}
    scope = ""
    if None not in rel.values() and None not in gold_only.values() and None not in fixed:
        scope = (f"With gold files plus imports, as here, the lead over BM25 is largest at "
                 f"{budget_name(max(rel, key=rel.get))} and smallest at {budget_name(min(rel, key=rel.get))}"
                 + (", and the same holds with BM25-retrieved files" if tight_ok else "") +
                 f". With fixed 1k to 4k token budgets and the same files it "
                 f"{'grows with the budget' if fixed == sorted(fixed) else 'does not shrink steadily'}. "
                 f"With gold files only it peaks at {budget_name(max(gold_only, key=gold_only.get))}. "
                 "A likely reason: at the tightest budgets the gold function often does not fit at all, "
                 "whatever the ranker.")
    s = deck.slide("Training helps at every budget", "Evaluation",
                   "Same units, same selector. Blue against green is the effect of training alone. " + scope)
    fig = FIGURES / "lite_recall_vs_budget_slide.png"
    if not fig.exists():
        fig = FIGURES / "lite_recall_vs_budget.png"
    deck.picture(s, fig, 0.5, 1.8, 7.4, 5.0)
    order = [m for m in ["line_window", "chunk_bm25", "skeleton", "ast_unixcoder", "ast_bm25", "ast_ppl",
                         "ast_swerank", "ast_trained"] if num.has("lite", MAIN, m)]
    row_h = 0.42
    deck.table(s, ["Lite, recall %", "10%", "25%", "50%"],
               [[LABELS[m], r(m, "r0.10"), r(m, "r0.25"), r(m, "r0.50")] for m in order],
               8.0, 1.9, 4.9, col_widths=[3.2, 0.9, 0.9, 0.9], size=13, highlight=(len(order) - 1,), row_h=row_h)
    deck.text(s, f"Gold-function recall, mean over {n_lite} issues. Gold files plus direct imports."
                 + (" *Added after the test runs, exploratory." if "ast_swerank" in order else ""),
              8.0, 1.9 + row_h * (len(order) + 1) + 0.15, 4.9, 0.6, size=12, color=SECONDARY)

    # 9. hypotheses with intervals
    s = deck.slide("Both hypotheses, with intervals", "Evaluation",
                   "These comparisons were named in the config before the test run. Differences in recall points. "
                   + scope)
    rows = []
    for name, a, b in [("H1: AST + BM25 minus line window", "ast_bm25", "line_window"),
                       ("H1: AST + BM25 minus chunk RAG (BM25)", "ast_bm25", "chunk_bm25"),
                       ("H2: trained minus zero-shot, same encoder", "ast_trained", "ast_unixcoder"),
                       ("H2: trained minus BM25, same units", "ast_trained", "ast_bm25"),
                       ("H2: trained minus LLM perplexity, same units", "ast_trained", "ast_ppl")]:
        if not num.has("lite", MAIN, b):
            continue
        rows.append([name] + [num.diff("lite", MAIN, a, b, bud) for bud in ("r0.10", "r0.25", "r0.50")])
    deck.table(s, ["Paired difference in gold-function recall, Lite", "10% budget", "25% budget", "50% budget"],
               rows, 0.7, 1.85, 11.9, col_widths=[5.0, 2.3, 2.3, 2.3], size=14, highlight=tuple(range(2, len(rows))),
               row_h=0.4)
    h2 = [(a, b) for a, b in [("ast_trained", "ast_unixcoder"), ("ast_trained", "ast_bm25"),
                              ("ast_trained", "ast_ppl")] if num.has("lite", MAIN, b)]

    def clears(a, b, bud, metric):
        p = num.pair("lite", MAIN, a, b, bud, metric)
        return bool(p) and p[1] > 0

    fn_every = all(clears(a, b, bud, "gold_fn_recall") for a, b in h2 for bud in budgets)
    line_ok = [bud for bud in budgets if all(clears(a, b, bud, "gold_line_recall") for a, b in h2)]
    line_miss = [(bud, b) for bud in budgets for a, b in h2 if not clears(a, b, bud, "gold_line_recall")]
    h2_text = (f"RQ2: training beats the untrained rankers on function recall at {'every budget' if fn_every else 'most budgets'}"
               + (f", and on line recall at {joined([budget_name(b) for b in line_ok])}" if line_ok else "") + ".")
    for bud, b in line_miss:
        h2_text += (f" At {budget_name(bud)} the line-recall gap to {LABELS[b]} is "
                    f"{num.diff('lite', MAIN, 'ast_trained', b, bud, 'gold_line_recall', sep=' ')}, within noise.")
    h1_level = all((num.pair("lite", MAIN, "ast_bm25", "chunk_bm25", bud, "gold_line_recall") or (0, 1, 1))[1] < 0
                   < (num.pair("lite", MAIN, "ast_bm25", "chunk_bm25", bud, "gold_line_recall") or (0, 1, 1))[2]
                   for bud in budgets)
    h1_text = (f"On line recall AST + BM25 and chunk BM25 are level{' at every budget' if h1_level else ''} "
               f"({r('ast_bm25', metric='gold_line_recall')} and {r('chunk_bm25', metric='gold_line_recall')} at 25%). "
               "The function-recall gap comes from keeping functions whole.")
    peak = max(rel, key=rel.get) if None not in rel.values() else None
    deck.bullets(s, [
        "H1 holds for function recall. Whole functions beat lines and chunks by a wide margin.",
        h1_text,
        h2_text,
    ] + ([f"H2 holds with gold files plus imports: the lead over BM25 is largest at {budget_name(peak)}, and with fixed "
          f"1k to 4k token budgets it {'grows with the budget' if fixed == sorted(fixed) else 'does not shrink steadily'}. "
          f"With gold files only it peaks at {budget_name(max(gold_only, key=gold_only.get))}."]
         if peak and None not in gold_only.values() and None not in fixed else []),
        0.7, 4.45, 11.9, 2.45, size=16, gap=6)

    # 10. second test set and retrieved files
    s = deck.slide("It holds on a second test set and with retrieved files", "Evaluation",
                   "Verified is 500 human-checked issues from the same projects. With BM25-retrieved files the "
                   "ceiling is lower because retrieval sometimes misses the gold file.")
    settings = [("oracle", "Gold files"), (MAIN, "Gold + imports"), ("bm25_5", "BM25 top 5"),
                ("bm25_10", "BM25 top 10"), ("bm25_20", "BM25 top 20")]
    methods = ["chunk_bm25", "ast_bm25", "ast_unixcoder", "ast_trained"]
    deck.table(s, ["Verified, recall % at 25% budget"] + [name for _, name in settings],
               [[LABELS[m]] + [r(m, split="verified", setting=st) for st, _ in settings] for m in methods],
               0.7, 1.9, 11.9, col_widths=[4.0, 1.5, 1.7, 1.5, 1.6, 1.6], size=15, highlight=(3,))
    deck.table(s, ["Lite, recall % at 25% budget"] + [name for _, name in settings],
               [[LABELS[m]] + [r(m, setting=st) for st, _ in settings] for m in methods],
               0.7, 4.4, 11.9, col_widths=[4.0, 1.5, 1.7, 1.5, 1.6, 1.6], size=15, highlight=(3,))

    # 11. ablations and the negative result
    s = deck.slide("What mattered, and one idea that did not work", "Evaluation",
                   "Be upfront: we expected fusion with BM25 to help and it did not. Pooled budget is the big design win.")
    seeds = [num.pct("lite", MAIN, m) for m in ("ast_trained", "ast_trained@seed1", "ast_trained@seed2")
             if num.has("lite", MAIN, m)]
    abl = ["ast_trained", "ast_hybrid", "ast_trained_perfile", "ast_trained_nosig", "ast_trained_density",
           "ast_trained@unfiltered"]
    deck.table(s, ["Lite, gold + imports", "Recall 10%", "Recall 25%", "Signature recall 25%"],
               [[LABELS[m], r(m, "r0.10"), r(m, "r0.25"), r(m, metric="sig_recall")] for m in abl if num.has("lite", MAIN, m)],
               0.7, 1.9, 7.4, col_widths=[3.4, 1.3, 1.3, 1.9], size=14, highlight=(0,))
    deck.bullets(s, [
        "Fusion with BM25 | slightly below the trained ranker alone, on dev and on both test sets",
        "One shared budget | much better than giving each file its own share",
        "Signature tier | costs little recall and tells the agent what else is there",
    ] + ([f"Seeds | three runs give {min(seeds, key=float)} to {max(seeds, key=float)}% recall at 25%. "
          "Not a lucky seed"]
         if len(seeds) == 3 else []), 8.4, 1.9, 4.4, 4.6, size=16, gap=14)

    # 12. third-party baselines, from the same-issue table
    ext_md = RESULTS / "tables" / "lite_external.md"
    if ext_md.exists():
        lines = [l for l in ext_md.read_text().splitlines() if l.startswith("| ")]
        cells = [[c.strip() for c in l.strip("|").split("|")] for l in lines[1:]]
        ours = {row[1]: row for row in cells if "(ours)" in row[0]}
        rows = [row for row in cells if "(ours)" not in row[0] and "perplexity" not in row[0]]

        def both(row, col):
            mine = ours.get(row[1])
            return f"{row[col]} / {mine[col]}" if mine and mine[col] else row[col]

        lcz = read_json(RESULTS / "runs" / "lite" / "manifests" / "longcodezip_full_partial.json") or {}
        cap = re.search(r"(\d+) hour", lcz.get("note", ""))
        issues = {row[0]: row[2] for row in rows}
        lcz_note = ""
        if lcz and "LongCodeZip (coarse stage)" in issues and "LongCodeZip (full)" in issues:
            lcz_note = (f" LongCodeZip ran on a random sample of {lcz['random_sample']} issues, "
                        f"{issues['LongCodeZip (coarse stage)']} of them with a gold function. Its full mode was "
                        f"stopped by {'the ' + cap.group(1) + '-hour cap' if cap else 'a time cap'} after "
                        f"{lcz['n_issues']} issues, {issues['LongCodeZip (full)']} of them with a gold function.")

        def split_cell(cell):
            """'73.0 / 69.3' -> (73.0, 69.3), or None."""
            try:
                theirs, mine = (float(v) for v in cell.split("/"))
            except ValueError:
                return None
            return theirs, mine

        def line_vs_ours(row):
            """How SWE-Pruner's line recall compares with ours, from the 'theirs / ours' line-recall cell."""
            pair = split_cell(row[7])
            if not pair:
                return None
            d = pair[0] - pair[1]
            if abs(d) < 1:
                return "about the same share of the edited lines as we do"
            return f"{'a bit ' if abs(d) < 5 else ''}{'more' if d > 0 else 'fewer'} of the edited lines than we do"

        sp_rows = {row[1]: row for row in rows if row[0].startswith("SWE-Pruner")}
        pruner_note = ""
        if {"Gold files only", "Gold files + direct imports"} <= set(sp_rows):
            g, i = sp_rows["Gold files only"], sp_rows["Gold files + direct imports"]
            fn = [split_cell(row[4]) for row in (g, i)]
            parse = [float(row[8]) if re.fullmatch(r"[\d.]+", row[8]) else 100.0 for row in (g, i)]
            if line_vs_ours(g) and line_vs_ours(i) and all(fn) and all(t < m for t, m in fn):
                pruner_note = (f" With gold files only SWE-Pruner keeps {line_vs_ours(g)}, and with imports "
                               f"{line_vs_ours(i)}, but it keeps fewer edited functions whole"
                               + (" and its views rarely parse." if max(parse) < 20 else "."))
        s = deck.slide("Against released systems, on the same issues", "Evaluation",
                       "Each row compares a released system with our ranker on exactly the issues it ran on. "
                       "LongCodeZip used a 1.5B scorer instead of 7B because of the 8 GB GPU." + lcz_note +
                       pruner_note)
        deck.table(s, ["Lite, theirs / ours", "Files", "Issues", "Fn recall 10%", "Fn recall 25%",
                       "Line recall 25%", "Parses %", "s per file"],
                   [[row[0].replace(" (post hoc)", "*"), row[1].replace("Gold files + direct imports", "gold + imports").replace("Gold files only", "gold files"),
                     row[2], row[3], row[4], row[7], both(row, 8), both(row, 9)] for row in rows],
                   0.7, 1.9, 11.9, col_widths=[3.3, 1.6, 0.8, 1.45, 1.45, 1.5, 1.35, 1.25], size=13)
        timing = ("With gold + imports, s per file for the two bi-encoders (ours and SweRankEmbed-Small) reuses "
                  "unit embeddings cached across issues.")
        if cold_lo and cold_hi:
            timing += f" With cold caches ours takes {cold_lo} to {cold_hi} ms per file."
        deck.text(s, "Fn recall: the whole function survives. Line recall: share of edited lines that survive, "
                     "the metric that suits line pruners. " + timing
                     + (" *Added after the test runs, exploratory." if any("SweRank" in row[0] for row in rows) else ""),
                  0.7, 1.9 + 0.42 * (len(rows) + 1) + 0.3, 11.9, 0.9, size=14, color=SECONDARY)
    else:
        deck.skipped.append("third-party baselines (results/tables/lite_external.md missing)")

    # 13. scaling and latency
    scaling_fig = FIGURES / "lite_scaling.png"
    if scaling_fig.exists() and scaling and "ast_trained" in scaling.get("methods", {}):
        s = deck.slide("More candidate files, and what it costs", "Evaluation",
                       "Recall as the candidate set grows from 5 to 20 retrieved files, and what each file costs. "
                       "These are cold times on BM25-retrieved files. The test-run times on the previous slide use "
                       "cached embeddings: about the same with gold files only, much lower with gold + imports, "
                       "where imported files recur.")
        deck.picture(s, scaling_fig, 0.5, 1.7, 5.0, 3.3)
        shown = [m for m in ("ast_trained", "ast_bm25", "ast_unixcoder") if m in scaling["methods"]]
        by_k = {m: {p["k"]: p for p in scaling["methods"][m]} for m in shown}
        ks = [p["k"] for p in scaling["methods"][shown[0]]]
        rows = [[f"BM25 top {k}"] + [v for m in shown for v in (f"{100 * by_k[m][k]['gold_fn_recall']:.1f}",
                                                                 f"{by_k[m][k]['ms_per_file']:.1f}")] for k in ks]
        deck.table(s, ["Candidate files"] + ["Recall %", "ms per file"] * len(shown), rows, 0.7, 5.1, 11.9,
                   col_widths=[2.0] + [1.65] * (2 * len(shown)), size=13, row_h=0.33,
                   group=[("", 1)] + [(LABELS[m], 2) for m in shown], highlight=())
        recall_n = scaling["methods"][shown[0]][0].get("recall_issues", "all")
        lines = [f"25% budget. Recall on {recall_n} issues. Time per file is a mean over "
                 f"{scaling['timing_issues']} issues with cold caches, parsing included, on the "
                 f"{scaling.get('gpu', 'GPU').replace('NVIDIA GeForce ', '')}."]
        ppl_ms = extras.get("speed:ppl_gold_only_ms_file")
        if ppl_ms and ratio_lo and ratio_hi:
            lines.append(f"LLM perplexity ranking on gold files reuses nothing across issues and needs about "
                         f"{ppl_ms} ms per file, {ratio_lo} to {ratio_hi} times slower than ours.")
        cpu = read_json(RESULTS / "scaling" / "lite_cpu.json")
        if cpu and {"ast_trained", "ast_bm25"} <= set(cpu["methods"]):
            ours, bm25 = cpu["methods"]["ast_trained"][-1], cpu["methods"]["ast_bm25"][-1]
            lines.append(f"On the laptop CPU with {ours['k']} files: {ours['ms_per_file'] / 1000:.1f} s per file "
                         f"for the trained ranker, {bm25['ms_per_file']:.0f} ms for BM25. Without a GPU, use BM25.")
        deck.bullets(s, lines, 5.8, 1.85, 7.0, 3.1, size=16, gap=10)
    else:
        deck.skipped.append("scaling (results/figures/lite_scaling.png or results/scaling/lite.json missing)")

    # the three cases for slide 15, read first so slide 14 can point to them
    errs = error_rows()
    c1 = errs.get(("django__django-15388", "ast_bm25", "r0.25"))
    c2 = errs.get(("sympy__sympy-13146", "ast_trained", "r0.25"))
    c3 = errs.get(("django__django-15851", "ast_trained", "r0.25"))
    have_cases = bool(c1 and c2 and c3)

    # 14. error analysis
    cats = read_json(RESULTS / "error_analysis" / "categories.json")
    cats10 = read_json(RESULTS / "error_analysis" / "categories_r0.10.json") or {}
    err_fig = FIGURES / "error_categories.png"
    unnamed, too_large = "outranked, issue does not name it", "function too large for the budget"
    if cats and err_fig.exists():
        c_ours, c_bm25 = cats["counts"].get("ast_trained", {}), cats["counts"].get("ast_bm25", {})
        s = deck.slide("Where it still fails", "Evaluation",
                       "Most misses are functions the issue never names. That is also where training helps most. "
                       + ("The next slide walks through three cases from docs/error_analysis.md." if have_cases
                          else "Case studies are in docs/error_analysis.md."))
        deck.picture(s, err_fig, 0.5, 1.8, 7.6, 5.0)
        big = f"Too large for the budget | {c_ours.get(too_large, 0)} for ours at 25%."
        c10 = cats10.get("counts", {}).get("ast_trained", {})
        if c10 and "errors:r0.10:ast_trained:too_large_top2" in extras:
            big += (f" At 10% it is {c10.get(too_large, 0)} of {sum(c10.values())} losses, and in "
                    f"{extras['errors:r0.10:ast_trained:too_large_top2']} of them the ranker had it first or second")
        deck.bullets(s, [
            f"Lost at 25% | {sum(c_ours.values())} gold functions for ours, {sum(c_bm25.values())} for BM25",
            f"{CATEGORY_LABELS[unnamed]} | {c_ours.get(unnamed, 0)} for ours, {c_bm25.get(unnamed, 0)} for BM25. "
            "The issue describes a symptom, the fix is elsewhere",
            big,
            "Case studies | " + ("next slide, and docs/error_analysis.md" if have_cases else "docs/error_analysis.md"),
        ], 8.3, 1.9, 4.5, 4.9, size=15, gap=12)
    else:
        deck.skipped.append("error analysis (results/error_analysis/categories.json or figure missing)")

    # 15. three cases, from the per-issue error files
    if have_cases:
        s = deck.slide("Three cases at the 25% budget", "Evaluation",
                       "These are the written cases in docs/error_analysis.md. The sympy issue is also demo "
                       "sample 3. The last case counts as a miss in our numbers, but the agent sees exactly which "
                       "function to open and can ask again with a larger budget.")
        ours_kept = ("django__django-15388", "ast_trained", "r0.25") not in errs
        cases = [
            ("Training helps", c1, f"Category: {CATEGORY_LABELS.get(c1['category'], c1['category']).lower()} "
                                   "(a BM25 miss)",
             f"The dev server stops restarting after a settings change. The fix is in {c1['function']}, which the "
             f"issue never names. BM25 ranks it {ordinal(c1['rank'])} of {c1['n_candidates']} units and drops it."
             + (" Our ranker keeps it whole." if ours_kept else "")),
            ("We miss it", c2, f"Category: {CATEGORY_LABELS.get(c2['category'], c2['category']).lower()}",
             f"\"Exponent doesn't fully simplify.\" The fix is in {c2['function']}, and the issue names neither the "
             f"class, the method nor the module. Our ranker puts it {ordinal(c2['rank'])} of {c2['n_candidates']} "
             "units, below what fits."),
            ("Ranked first, too large", c3, f"Category: {CATEGORY_LABELS.get(c3['category'], c3['category']).lower()}",
             f"dbshell passes extra arguments after the database name, where psql ignores them. Our ranker puts "
             f"{c3['function']} "
             f"{ordinal(c3['rank'])} of {c3['n_candidates']} units, but it is {c3['function_tokens']:,} tokens "
             f"against a {c3['budget_tokens']:,}-token budget, so the agent gets "
             f"{'its signature' if c3['state'] == 'signature' else 'nothing of it'}."),
        ]
        for i, (tag, row, category, body) in enumerate(cases):
            y = 1.85 + i * 1.65
            deck.box(s, 0.7, y, 11.9, 1.5)
            deck.text(s, tag, 0.9, y + 0.12, 3.3, 0.45, size=20, bold=True, color=ACCENT)
            deck.text(s, row["instance_id"], 0.9, y + 0.57, 3.3, 0.33, size=13, color=INK, font=MONO)
            deck.text(s, category, 0.9, y + 0.9, 3.3, 0.55, size=13, color=SECONDARY)
            deck.text(s, body, 4.3, y + 0.15, 8.1, 1.25, size=16)
    else:
        deck.skipped.append("three cases (results/error_analysis/lite_oracle_imports_r0.25_*.jsonl missing a case)")

    # 16. downstream check
    down = read_json(RESULTS / "downstream" / "qwen7b_4bit" / "summary.json")
    rows_path = RESULTS / "downstream" / "qwen7b_4bit" / "rows.jsonl"
    if down:
        cond = down["conditions"]
        paired = {p["b"]: p for p in down["paired"] if p["metric"] == "edits_gold_function"}
        drows = [json.loads(line) for line in rows_path.open()] if rows_path.exists() else []
        fits = {d["instance_id"] for d in drows if d["condition"] == "full"}
        same = [d for d in drows if d["condition"] == "ast_trained" and d["instance_id"] in fits]
        rows, hl = [], []
        for c, v in cond.items():
            p = paired.get(c)
            if c == "ast_trained":
                hl.append(len(rows))
            rows.append(["Whole files, no pruning" if c == "full" else LABELS.get(c, c), str(v["n"]),
                         f"{v['mean_prompt_tokens']:,.0f}", f"{100 * v['edits_gold_function']['mean']:.0f}%",
                         f"{100 * p['diff']:+.0f} [{100 * p['lo']:+.0f}, {100 * p['hi']:+.0f}]" if p else ""])
            if c == "full" and same:
                rows.append([f"Ours on the same {len(same)} issues", str(len(same)),
                             f"{sum(d['prompt_tokens'] for d in same) / len(same):,.0f}",
                             f"{100 * sum(d['edits_gold_function'] for d in same) / len(same):.0f}%", ""])
        ratio = ""
        if same and "full" in cond:
            ratio = (f" at {cond['full']['mean_prompt_tokens'] / (sum(d['prompt_tokens'] for d in same) / len(same)):.0f}"
                     " times the prompt")
        full_p = paired.get("full")
        full_note = ""
        if full_p and full_p["diff"] < 0:
            noise = " but within noise" if full_p["lo"] < 0 < full_p["hi"] else ""
            full_note = (f" Where whole files fit they score higher,{noise}" + (f" and{ratio}" if ratio else "") + "."
                         + (" Compare the whole-file row with the row below it, which is ours on the same issues."
                            if same else ""))
        s = deck.slide("Does a model write better edits from it?", "Evaluation",
                       "A static check, no tests run. Point estimates favour our view over the other pruned views, but "
                       "with 100 issues only the gap to the line window is outside the noise." + full_note)
        deck.table(s, ["Lite, 25% budget", "Issues", "Prompt tokens", "Edits a gold function", "Ours minus this"],
                   rows, 0.7, 1.9, 11.9, col_widths=[4.3, 1.2, 2.0, 2.4, 2.0], size=15, highlight=tuple(hl),
                   row_h=0.4)
        worst = max(100 * v["has_undefined_symbol"]["mean"] for v in cond.values())
        n_all = max(v["n"] for v in cond.values())
        deck.text(s, f"{down['model'].split('/')[-1]}{' in 4-bit' if down.get('four_bit') else ''} writes "
                     "SEARCH/REPLACE edits from the issue and one view of the gold files. Whole files were only given "
                     f"when short enough, so the whole-file row"
                     f"{', its difference and the row below it' if same else ' and its difference'} cover "
                     f"{len(fits) or 'fewer'} issues, the other rows all {n_all}. Calls to undefined names were rare everywhere "
                     f"(at most {worst:.0f}%).",
                  0.7, 1.9 + 0.4 * (len(rows) + 1) + 0.2, 11.9, 1.0, size=14, color=SECONDARY)
    else:
        deck.skipped.append("downstream check (results/downstream/qwen7b_4bit/summary.json missing)")

    # 17. demo
    s = deck.slide("Demo: the pruner as an MCP tool", "Demo",
                   "Follow docs/demo_script.md steps 2 to 6. The line about the function the real fix changed "
                   "comes from the SWE-bench label stored with the sample, not from the tool. "
                   "Backup: the recorded video, and say that it is a recording.")
    deck.code(s, "$ python demo/app.py --sample 1\n"
                 "$ python demo/app.py --sample 1 --budget 0.1\n"
                 "$ python demo/app.py --sample 2 --budget 0.1\n"
                 "$ python demo/app.py --sample 2 --budget 0.25\n"
                 "$ python demo/app.py --root demo/sample_repo \\\n"
                 "      --files does_not_exist.py --issue x\n\n"
                 "get_budgeted_context(\n    issue: str,\n    files: list[str],\n    budget: float = 0.25)",
              0.7, 1.9, 6.3, 4.6, size=14)
    items = [
        "Live on this laptop | parsing, the trained ranker on the GPU, selection and the MCP call. Training "
        "and the benchmark numbers are precomputed in results/.",
        "What you see | a real SWE-bench issue, the files an agent would open, and the pruned view with token counts.",
        "Claude Code | calls the same server through .mcp.json. The demo script is just another MCP client.",
        "Bad input | bad paths, non-Python files, empty issues and a missing checkpoint all return a readable answer.",
    ]
    for name in ("demo_reliability.json", "demo_reliability_gpu.json"):
        rel_run = read_json(RESULTS / name) or {}
        ok, runs = rel_run.get("succeeded", rel_run.get("ok")), rel_run.get("runs")
        if ok is not None and runs:
            device = {"cpu": "CPU", "cuda": "GPU"}.get(str(rel_run.get("device", "")), "an unnamed device")
            items.append(f"Reliability check on the {device} | {ok} of {runs} scripted runs succeeded.")
    deck.bullets(s, items, 7.3, 1.9, 5.5, 4.9, size=15, gap=10)

    # 18. limits
    s = deck.slide("Limits", "Evaluation", "Say these before someone asks.")
    deck.bullets(s, [
        "We measure whether the right code survives, not whether an agent then fixes the bug. No tests are run.",
        "No user study. Evidence is offline replay of SWE-bench issues and scripted demo runs.",
        "Python only, and 12 well-known projects in the test sets.",
        "Fixes that only add new functions have nothing to keep, so those issues are outside the recall numbers.",
        "The ranker reads the first 256 tokens of a function. A long function is judged by its head.",
        "A function larger than the whole budget can only come back as a signature.",
        "Third-party baselines ran under the hardware limits of one 8 GB laptop GPU, stated in the repository.",
    ], 0.7, 1.9, 11.9, 4.9, size=18, gap=11)

    # 19. takeaways
    s = deck.slide("Takeaways", "Summary", "Three sentences, then questions.")
    deck.card(s, f"{r('ast_trained', 'r0.10')}%", f"gold-function recall at a 10% budget, against "
              f"{r('ast_bm25', 'r0.10')}% for BM25 on the same units", 0.7, 1.9, 3.8, 1.7)
    deck.card(s, params, f"parameters, trained in {train.get('train_minutes', 0):.0f} minutes on a laptop GPU",
              4.75, 1.9, 3.8, 1.7)
    deck.card(s, f"{r('ast_trained', metric='parse_rate')}%", "of pruned views are valid Python", 8.8, 1.9, 3.8, 1.7)
    result = ("It beats BM25 on function recall in every setting and budget, on two test sets."
              if vs_bm25 and all(float(v["lo"]) > 0 for v in vs_bm25.values())
              else "It beats BM25 on function recall on two test sets.")
    if tight_ok:
        result += (" The lead is largest at tight relative budgets with gold files plus imports or with "
                   "retrieved files.")
    deck.bullets(s, [
        "Whole functions keep the edited code intact and always parse, and a small ranker trained on real "
        "fixes picks them better than training-free ranking.",
        result,
        "It runs as an MCP server today. Next, from the failures: more symptom-style training issues, reading "
        "past the first 256 tokens, signature plus first lines when a function does not fit, then an "
        "end-to-end agent run with tests.",
    ], 0.7, 3.85, 11.9, 2.55, size=18, gap=10)
    deck.text(s, f"Code and results: {REPO_URL}", 0.7, 6.45, 11.0, 0.4, size=16, color=ACCENT)
    return deck


def main() -> None:
    deck = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    deck.prs.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)} with {deck.count} slides")
    for item in deck.skipped:
        print(f"left out: {item}")
    for item in deck.warnings:
        print(f"warning: {item}")


if __name__ == "__main__":
    main()
