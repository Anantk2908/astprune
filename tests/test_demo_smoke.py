"""Runs the demo script the way a presenter would, on the bundled samples, with BM25 ranking."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "demo" / "sample_inputs.json"

pytestmark = pytest.mark.skipif(not SAMPLES.exists(), reason="demo samples have not been exported yet")


def run_demo(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "demo" / "app.py"), "--scorer", "bm25", *args],
                          capture_output=True, text=True, timeout=180, cwd=ROOT)


def test_list_shows_the_samples():
    proc = run_demo("--list")
    assert proc.returncode == 0
    for sample in json.loads(SAMPLES.read_text()):
        assert sample["id"] in proc.stdout


def test_every_sample_runs_and_stays_in_budget():
    for i, sample in enumerate(json.loads(SAMPLES.read_text()), start=1):
        proc = run_demo("--sample", str(i), "--budget", "0.25", "--json")
        assert proc.returncode == 0, proc.stderr[-500:]
        data = json.loads(proc.stdout[proc.stdout.index("{"):])
        assert 0 < data["kept_tokens"] <= data["budget_tokens"] < data["original_tokens"]
        assert len(data["files"]) == len(sample["files"])


def test_bad_inputs_end_with_a_message_not_a_traceback():
    missing = run_demo("--root", str(ROOT / "demo"), "--files", "no_such_file.py", "--issue", "anything")
    assert missing.returncode == 2 and "none of the files could be read" in " ".join(missing.stdout.split())
    assert "Traceback" not in missing.stdout + missing.stderr
    # The server's stderr reaches ours, but the SDK's timestamped log block for a refused call does not.
    server_log = " ".join(missing.stderr.split())
    assert "astprune: ready" in server_log and "get_budgeted_context' failed" not in server_log
    bad_budget = run_demo("--sample", "1", "--budget", "-3")
    assert bad_budget.returncode == 2 and "budget must be above 0" in " ".join(bad_budget.stdout.split())
    out_of_range = run_demo("--sample", "99")
    assert out_of_range.returncode != 0 and "--sample must be between" in out_of_range.stderr + out_of_range.stdout

    no_issue_file = run_demo("--root", str(ROOT / "demo"), "--files", "app.py", "--issue-file", "no_such_issue.txt")
    assert no_issue_file.returncode != 0
    assert "Could not read --issue-file no_such_issue.txt" in no_issue_file.stderr
    assert "Traceback" not in no_issue_file.stdout + no_issue_file.stderr

    # --issue without --files used to be ignored, and sample 1 ran with its own issue instead.
    for flags in (["--issue", "crash when x is None"], ["--issue-file", "issue.txt"], ["--root", "."]):
        no_files = run_demo(*flags)
        assert no_files.returncode != 0, flags
        assert "need --files" in no_files.stderr, flags
        assert "Traceback" not in no_files.stdout + no_files.stderr
        assert "tokens if the agent reads the files whole" not in no_files.stdout


def test_reliability_check_writes_where_it_is_told(tmp_path):
    default_out = ROOT / "results" / "demo_reliability.json"
    before = default_out.read_bytes() if default_out.exists() else None
    out = tmp_path / "reliability.json"
    proc = subprocess.run([sys.executable, str(ROOT / "experiments" / "demo_reliability.py"),
                           "--runs", "1", "--scorer", "bm25", "--out", str(out)],
                          capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-500:]
    data = json.loads(out.read_text())
    assert data["runs"] == 1 and data["succeeded"] == 1 and data["ranking"] == "bm25"
    assert (default_out.read_bytes() if default_out.exists() else None) == before


def test_tokenizer_file_is_cached_in_the_project_unless_set():
    # tiktoken's default cache is in /tmp, which WSL empties on boot. Then the demo would need the network.
    code = "import os, astprune.tokens; print(os.environ['TIKTOKEN_CACHE_DIR'])"
    env = {k: v for k, v in os.environ.items() if k not in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR")}
    run = lambda: subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                 check=True, cwd=ROOT).stdout.strip()
    assert run() == str(ROOT / ".cache" / "tiktoken")
    env["TIKTOKEN_CACHE_DIR"] = "/somewhere/else"
    assert run() == "/somewhere/else"
