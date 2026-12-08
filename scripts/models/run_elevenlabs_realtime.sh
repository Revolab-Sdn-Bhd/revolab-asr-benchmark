#!/usr/bin/env bash
# Benchmark: ElevenLabs scribe_v2_realtime (streaming, WebSocket; MODEL_ID=scribe_v3_live for v3)
# Requires: ELEVENLABS_API_KEY in .env + pip install -r requirements/elevenlabs.txt
# Usage: bash scripts/models/run_elevenlabs_realtime.sh [max_samples] [public|private]
# Env: BATCH_SIZE (concurrent streams, default 8; 16 hits the rate limit),
#      ELEVENLABS_RT_SPEED (1.0 = real time)
set -euo pipefail

# Always run from the repo root, wherever this script was invoked from.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MAX_SAMPLES="${1:-}"
BENCHMARK="${2:-public}"
MAX_SAMPLES_ARG="${MAX_SAMPLES:+--max-samples ${MAX_SAMPLES}}"

if [[ "${BENCHMARK}" == "private" ]]; then
    DATASET="Revolab/ASR-Benchmark-Private"
    OUTPUT_DIR="results/private"
else
    DATASET="Revolab/ASR-Benchmark-Public"
    OUTPUT_DIR="results/public"
fi

# A capped run is a smoke test — keep it out of the published manifests.
if [[ -n "${MAX_SAMPLES}" ]]; then
    OUTPUT_DIR="results/smoke"
fi

python run_eval.py \
    --model-type elevenlabs-realtime \
    --model-id "${MODEL_ID:-scribe_v2_realtime}" \
    --dataset "${DATASET}" \
    --splits train \
    --text-column text \
    --normalized-text-column normalized_text \
    --metadata-columns category \
    --language ms \
    --output-dir "${OUTPUT_DIR}" \
    --no-streaming \
    --batch-size "${BATCH_SIZE:-8}" \
    ${MAX_SAMPLES_ARG}
