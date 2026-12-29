#!/usr/bin/env bash
# Plan S3 verification with Docker: start the RTSP bench, run the pipeline headless, stop and
# start MediaMTX while it runs, then check that SOURCE_LOST and SOURCE_RECOVERED were logged.
# Uses the fake detector so no model file is needed. Run from the repository root.
set -euo pipefail

COMPOSE=(docker compose -f docker/compose.yaml)
OUT=${OUT:-runs/compose-smoke}
DURATION=${DURATION:-30}
rm -rf "$OUT" && mkdir -p "$OUT"

cleanup() { "${COMPOSE[@]}" down --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT

"${COMPOSE[@]}" up -d
echo "waiting for the test stream..."
for _ in $(seq 1 60); do
  if uv run python -c "import cv2,sys; c=cv2.VideoCapture('rtsp://localhost:8554/test', cv2.CAP_FFMPEG); sys.exit(0 if c.isOpened() else 1)" 2>/dev/null; then
    break
  fi
  sleep 1
done

uv run edgevision run --headless --quiet \
  --source rtsp://localhost:8554/test \
  --set detector.kind=fake --set detector.fake_latency_ms=20 \
  --set source.read_timeout_s=2 --set source.open_timeout_s=2 \
  --set "telemetry.events_jsonl=$OUT/events.jsonl" \
  --summary-jsonl "$OUT/summary.jsonl" \
  --duration "$DURATION" > "$OUT/run.log" 2>&1 &
RUN_PID=$!

sleep 8
echo "stopping mediamtx"; "${COMPOSE[@]}" stop mediamtx
sleep 4
echo "starting mediamtx"; "${COMPOSE[@]}" start mediamtx
wait "$RUN_PID"

cat "$OUT/run.log"
uv run python - "$OUT/events.jsonl" <<'PY'
import json, sys
kinds = [json.loads(line)["kind"] for line in open(sys.argv[1], encoding="utf-8")]
print("events:", kinds)
lost, rec = kinds.index("source_lost"), kinds.index("source_recovered")
assert lost < rec, "SOURCE_LOST must come before SOURCE_RECOVERED"
print("OK: the pipeline lost and recovered the RTSP source")
PY
