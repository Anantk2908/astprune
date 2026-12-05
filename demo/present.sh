#!/usr/bin/env bash
# Runs the live demo from docs/demo_script.md, one step at a time.
#
#   demo/present.sh check              before the slot: GPU, checkpoint, tokenizer, warm run
#   demo/present.sh                    the demo, steps 1 to 6, Enter between steps
#   demo/present.sh --bm25             same, with BM25 ranking (no GPU needed, about 2 s a step)
#   demo/present.sh --step 4           start from step 4 (to pick up after a problem)
#   demo/present.sh --no-pause         run straight through (for testing)
#
# Step 1 (what to say first) and step 5 (Claude Code) are not commands. The script
# prints the cue for step 1 and copies the step 5 prompt to the clipboard.

set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

MODE=run
BM25=0
START=1
PAUSE=1
while [ $# -gt 0 ]; do
  case "$1" in
    check) MODE=check ;;
    --bm25) BM25=1 ;;
    --step) START="${2:-1}"; shift ;;
    --no-pause) PAUSE=0 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (try --help)"; exit 2 ;;
  esac
  shift
done

if [ -t 1 ]; then
  BOLD=$'\e[1m'; DIM=$'\e[2m'; BLUE=$'\e[34m'; GREEN=$'\e[32m'; RED=$'\e[31m'; YELLOW=$'\e[33m'; OFF=$'\e[0m'
else
  BOLD=; DIM=; BLUE=; GREEN=; RED=; YELLOW=; OFF=
fi

banner() {  # banner "Step 2 of 6" "Scripted run"
  echo
  echo "${BLUE}${BOLD}== $1: $2 ==${OFF}"
}

say() {  # cue lines for the presenter, dimmed
  for line in "$@"; do echo "${DIM}  say: ${line}${OFF}"; done
}

wait_key() {  # returns the key pressed (lower case), or "" for Enter
  [ "$PAUSE" = 1 ] || { REPLY=""; return; }
  read -r -p "${DIM}$1${OFF} " REPLY < /dev/tty
  REPLY="$(echo "$REPLY" | tr 'A-Z' 'a-z')"
}

FAILED=0

# run "<args for demo/app.py>" [expect_error]
run() {
  local args="$1" expect_error="${2:-0}" scorer=""
  [ "$BM25" = 1 ] && scorer=" --scorer bm25"
  while true; do
    echo "${BOLD}\$ python demo/app.py ${args}${scorer}${OFF}"
    local code expected=0
    if [ "$expect_error" = 1 ]; then
      # The bad-input step should fail, but only with the "file not found" answer.
      # Its output is captured to check that, so keep rich's colours and width.
      # Streamed through tee so the audience sees it live; rich is told it is on a
      # terminal only when this script is.
      local log force=""
      log="$(mktemp)"
      [ -t 1 ] && force="FORCE_COLOR=1 COLUMNS=$(tput cols 2>/dev/null || echo 120)"
      eval "$force \"$PY\" demo/app.py ${args}${scorer}" 2>&1 | tee "$log"
      code=${PIPESTATUS[0]}
      [ "$code" = 2 ] && grep -q "file not found" "$log" && expected=1
      rm -f "$log"
    else
      eval "\"$PY\" demo/app.py ${args}${scorer}"
      code=$?
    fi
    if { [ "$expect_error" = 0 ] && [ "$code" = 0 ]; } || [ "$expected" = 1 ]; then
      [ "$expect_error" = 1 ] && echo "${GREEN}(that error message is the expected answer to a bad request)${OFF}"
      return 0
    fi
    echo "${RED}That command failed (exit ${code}).${OFF}"
    if [ "$PAUSE" = 0 ]; then FAILED=1; return 1; fi
    wait_key "[r] retry  [b] retry with BM25  [s] skip  [q] quit:"
    case "$REPLY" in
      b) scorer=" --scorer bm25" ;;
      s) return 1 ;;
      q) exit 1 ;;
      *) ;;
    esac
  done
}

next() {
  wait_key "Enter: next step  [r] run it again  [q] quit:"
  case "$REPLY" in
    q) exit 0 ;;
    r) return 1 ;;
  esac
  return 0
}

copy_to_clipboard() {  # succeeds only if a clipboard tool really took the text
  if command -v clip.exe >/dev/null 2>&1; then clip.exe 2>/dev/null; return; fi
  if command -v wl-copy >/dev/null 2>&1; then wl-copy 2>/dev/null; return; fi
  if command -v xclip >/dev/null 2>&1; then xclip -selection clipboard 2>/dev/null; return; fi
  if command -v pbcopy >/dev/null 2>&1; then pbcopy 2>/dev/null; return; fi
  cat > /dev/null; return 1
}

agent_prompt() {  # the fenced block of demo/agent_prompt.md
  awk '/^```/{n++; next} n==1' demo/agent_prompt.md
}

# ---------------------------------------------------------------- check mode
if [ "$MODE" = check ]; then
  problems=0
  banner "Check" "before the slot"
  if "$PY" -c "import astprune" 2>/dev/null; then
    echo "${GREEN}ok${OFF}    python environment ($PY)"
  else
    echo "${RED}fail${OFF}  astprune is not importable. Run: pip install -r requirements.txt && pip install -e ."
    exit 1
  fi
  gpu="$("$PY" -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")' 2>/dev/null)"
  if [ -n "$gpu" ]; then echo "${GREEN}ok${OFF}    GPU: $gpu"
  else echo "${YELLOW}warn${OFF}  no GPU visible. Use: demo/present.sh --bm25 (and ASTPRUNE_SCORER=bm25 in .mcp.json)"; problems=1; fi
  if [ -f checkpoints/ranker/best/model.safetensors ]; then echo "${GREEN}ok${OFF}    trained checkpoint in checkpoints/ranker/best/"
  else echo "${YELLOW}warn${OFF}  no trained checkpoint. The server will use BM25 and say so. See README, 'The trained checkpoint'."; problems=1; fi
  if ls .cache/tiktoken/* >/dev/null 2>&1; then echo "${GREEN}ok${OFF}    tokenizer file cached in .cache/tiktoken"
  else echo "${DIM}info${OFF}  tokenizer not cached yet, the warm run below fetches it (needs the network once)"; fi
  echo "${DIM}...   warm run (python demo/app.py --sample 1), takes about 10 s${OFF}"
  scorer=""; [ "$BM25" = 1 ] && scorer="--scorer bm25"
  out="$("$PY" demo/app.py --sample 1 --show-lines 0 $scorer 2>&1)"; code=$?
  if [ "$code" != 0 ]; then
    echo "${RED}fail${OFF}  the warm run failed (exit $code). Last lines:"; echo "$out" | tail -5
    if echo "$out" | grep -q "openaipublic"; then echo "      The tokenizer download failed. Get on a network and run the check again."; fi
    exit 1
  fi
  ranking="$(echo "$out" | grep -o 'ranking: [a-z0-9]* on [a-z]*' | head -1)"
  echo "${GREEN}ok${OFF}    warm run worked (${ranking:-ranking line not found})"
  case "$ranking" in *"on cuda"*) ;; *) [ "$BM25" = 1 ] || { echo "${YELLOW}warn${OFF}  not on the GPU. Each step will be slow; use --bm25."; problems=1; } ;; esac
  if echo "$out" | grep -q -- "-> kept in full"; then echo "${GREEN}ok${OFF}    the function the fix changed was kept in full"
  else echo "${YELLOW}warn${OFF}  the function the fix changed was not kept in full on sample 1"; problems=1; fi
  n="$("$PY" -c 'import json; print(len(json.load(open("demo/sample_inputs.json"))))' 2>/dev/null)"
  if "$PY" demo/app.py --list >/dev/null 2>&1; then echo "${GREEN}ok${OFF}    ${n} demo samples (python demo/app.py --list)"
  else echo "${RED}fail${OFF}  python demo/app.py --list failed"; problems=1; fi
  cols="$(tput cols 2>/dev/null || echo 0)"
  if [ "$cols" -lt 140 ] 2>/dev/null; then echo "${YELLOW}warn${OFF}  terminal is ${cols} columns wide. Widen it to about 140 so function names are not cut off."; fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "${DIM}info${OFF}  GPU memory in use: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
  fi
  echo
  if [ "$problems" = 0 ]; then echo "${GREEN}${BOLD}READY.${OFF} Start Claude Code in this folder in a second terminal, then run: demo/present.sh"
  else echo "${YELLOW}${BOLD}READY WITH WARNINGS.${OFF} See above. demo/present.sh --bm25 works without a GPU or checkpoint."; fi
  exit 0
fi

# ---------------------------------------------------------------- the demo
[ "$BM25" = 1 ] && echo "${YELLOW}BM25 mode: every step uses --scorer bm25.${OFF}"

step=$START
while [ "$step" -le 6 ]; do
  case "$step" in
    1)
      banner "Step 1 of 6" "who it is for (20 s)"
      say "A coding agent opens a 2,000-line file to fix one function, and pays for all of it." \
          "Our tool gives it the functions that matter for this issue, within a token budget." \
          "Everything next runs live on this laptop. Training and the benchmark numbers are in results/."
      next || continue
      ;;
    2)
      banner "Step 2 of 6" "scripted run (60 s)"
      say "Point at: tokens before and after, the 'kept in full' column, and the line about the real fix." \
          "That line is the SWE-bench label stored with the sample. The tool never sees it."
      run "--sample 1"
      next || continue
      ;;
    3)
      banner "Step 3 of 6" "tighter budget (40 s)"
      say "Same issue, a tenth of the tokens. The function the fix changed is still there in full."
      run "--sample 1 --budget 0.1"
      next || continue
      ;;
    4)
      banner "Step 4 of 6" "a case where it falls short (40 s)"
      say "The function is about 700 tokens and the whole budget about 450, so only its signature fits." \
          "At 10% this is about one miss in five (11 of 56). In 10 of those 11 the ranker had it first or second."
      run "--sample 2 --budget 0.1"
      wait_key "Enter: run the recovery (same issue at 25%)  [s] skip it:"
      if [ "$REPLY" != s ]; then
        say "The agent's way out: ask again with a larger budget. Now it is kept in full."
        run "--sample 2 --budget 0.25"
      fi
      next || continue
      ;;
    5)
      banner "Step 5 of 6" "live agent in Claude Code (60 s)"
      if agent_prompt | copy_to_clipboard; then
        echo "${GREEN}The prompt is on the clipboard.${OFF} Paste it into Claude Code (second terminal):"
      else
        echo "Paste this into Claude Code (second terminal):"
      fi
      echo; agent_prompt | sed 's/^/    /'; echo
      say "The agent calls get_budgeted_context instead of reading the files. Point at the tool call and the token counts."
      [ "$BM25" = 1 ] && echo "${YELLOW}BM25 mode: set ASTPRUNE_SCORER to bm25 in .mcp.json before starting Claude Code.${OFF}"
      next || continue
      ;;
    6)
      banner "Step 6 of 6" "bad input (20 s)"
      say "A file that does not exist. The server answers with a clear error instead of crashing."
      run "--root demo/sample_repo --files does_not_exist.py --issue \"x\"" 1
      say "The reliability check sends a bad request mid-session and the same server keeps answering: 20 of 20 runs."
      ;;
  esac
  step=$((step + 1))
done

echo
if [ "$FAILED" = 1 ]; then echo "${RED}${BOLD}Done, but at least one step failed.${OFF}"; exit 1; fi
echo "${GREEN}${BOLD}Done.${OFF}"
