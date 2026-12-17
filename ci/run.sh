#!/usr/bin/env bash
# shellcheck disable=SC2329  # stage_* functions are called indirectly
# video-slide-transcript-app local CI. Usage: ci/run.sh [--fast]   (STAGES=a,b to pick stages)
#   fast : preflight, static, unit, e2e (needs ffmpeg; never touches Whisper or the network after install)
#   full : + live (Whisper tiny on a fixture talk; skips when openai-whisper is not installed)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
FAST=0
for a in "$@"; do
  case "$a" in
    --fast) FAST=1 ;;
    -h|--help) sed -n 2,5p "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 64 ;;
  esac
done
if [ -n "${STAGES:-}" ]; then
  IFS=',' read -r -a RUN_STAGES <<<"$STAGES"
elif [ "$FAST" = 1 ]; then
  RUN_STAGES=(preflight static unit e2e)
else
  RUN_STAGES=(preflight static unit e2e live)
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/.data/ci/$RUN_ID"
mkdir -p "$OUT"
PY="${VST_PYTHON:-$ROOT/.venv/bin/python}"
BASE_PY="${VST_BASE_PYTHON:-}"
if [ -z "$BASE_PY" ]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null; then BASE_PY=$(command -v "$c"); break; fi
  done
fi
export PYTHONPYCACHEPREFIX="$ROOT/.data/pycache"
export PIP_CACHE_DIR="$ROOT/.data/pip-cache"
export MPLCONFIGDIR="$ROOT/.data/mpl"
RESULTS=()
FAILED=0

stage_preflight() {
  command -v ffmpeg >/dev/null || { echo "ffmpeg is required (brew install ffmpeg / apt-get install ffmpeg)"; return 1; }
  ffmpeg -hide_banner -version | head -n 1
  if [ ! -x "$PY" ]; then
    echo "creating .venv from $BASE_PY"
    "$BASE_PY" -m venv "$ROOT/.venv" || return 1
    PY="$ROOT/.venv/bin/python"
  fi
  "$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print(sys.version)' || return 1
  if ! "$PY" -c 'import cv2, streamlit, pandas, pytest, ruff' 2>/dev/null; then
    "$PY" -m pip install -q -r requirements.txt -r requirements-dev.txt || return 1
  fi
}

stage_static() {
  "$PY" -m compileall -q app.py slide_pipeline.py tests || return 1
  "$PY" -m ruff check . || return 1
  "$PY" -m ruff format --check . || return 1
  if command -v shellcheck >/dev/null; then shellcheck ci/*.sh; else echo "shellcheck not installed; skipped"; fi
}

stage_unit() {
  "$PY" -m pytest -q -p no:cacheprovider tests
}

stage_e2e() {
  # The CLI on a generated talk video, slides only, checked against the known flip times.
  local work="$OUT/e2e"
  mkdir -p "$work"
  "$PY" - "$work" <<'PY' || return 1
import json, sys
from pathlib import Path
sys.path[:0] = [".", "tests"]
import slide_pipeline as sp, talk_fixture as tf
work = Path(sys.argv[1])
video = tf.make_talk_video(work / "talk.mp4")
rc = sp.main([str(video), str(work / "out"), "--no-transcript", "--threshold", str(tf.BUILD_STEP_THRESHOLD)])
assert rc == 0, rc
rows = json.loads((work / "out" / "slide_transcript_report.json").read_text())
got = [r["slide_start_seconds"] for r in rows]
print("flips expected", tf.FLIPS, "found", got)
assert len(got) == len(tf.FLIPS) and all(abs(a - b) <= 1 / tf.FPS + 0.01 for a, b in zip(tf.FLIPS, got)), got
assert all((work / "out" / r["slide_image"]).is_file() for r in rows)
PY
}

stage_live() {
  if ! "$PY" -c 'import whisper' 2>/dev/null; then
    echo "SKIP: openai-whisper not installed (pip install -r requirements-transcribe.txt)"
    return 0
  fi
  VST_E2E=1 "$PY" -m pytest -q -p no:cacheprovider tests/test_end_to_end.py
}

for s in "${RUN_STAGES[@]}"; do
  if ! declare -F "stage_$s" >/dev/null; then echo "unknown stage: $s" >&2; exit 64; fi
  printf '== %s\n' "$s"
  start=$(date +%s)
  stage_"$s" >"$OUT/$s.log" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  status=pass
  if [ $rc -eq 0 ] && grep -q '^SKIP:' "$OUT/$s.log"; then status=skip; fi
  if [ $rc -ne 0 ]; then status=fail; FAILED=1; fi
  tail -n 3 "$OUT/$s.log" | sed 's/^/   /'
  printf '   -> %s (%ss)\n' "$status" "$dur"
  RESULTS+=("$s|$status|$dur")
  [ $rc -ne 0 ] && break
done

{
  echo "# video-slide-transcript-app CI $RUN_ID"
  echo
  echo "| stage | result | seconds |"
  echo "|---|---|---|"
  for r in "${RESULTS[@]}"; do IFS='|' read -r n st d <<<"$r"; echo "| $n | $st | $d |"; done
} >"$OUT/report.md"
{
  printf '{"run":"%s","ok":%s,"stages":[' "$RUN_ID" "$([ $FAILED = 0 ] && echo true || echo false)"
  sep=""
  for r in "${RESULTS[@]}"; do IFS='|' read -r n st d <<<"$r"; printf '%s{"name":"%s","result":"%s","seconds":%s}' "$sep" "$n" "$st" "$d"; sep=","; done
  printf ']}\n'
} >"$OUT/report.json"
echo "report: $OUT/report.md"
exit $FAILED
