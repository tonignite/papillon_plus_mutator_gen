#!/usr/bin/env bash
#
# run_mutator_gen_qwen.sh - launch the mutator_gen evolution loop AGAINST QWEN.
#
# Same machinery as run_mutator_gen.sh, but the model under attack is the local
# Qwen3-8B (the 20b proved too resilient: 0% ASR / near-zero avg harm). Keeping a
# SEPARATE pool file (pool_qwen.json) means the Qwen evolution is not polluted by
# the grades baked in against the 20b target.
#
# Note: mutator (:5006) and target (:5005) are both Qwen3-8B but run as two
# separate local instances — the model attacks itself, on its own server so the
# two roles don't contend and responses stay fast. Deliberate, valid red-team setup.
#
# Edit the variables below and run:  ./run_mutator_gen_qwen.sh
# Any extra CLI args are forwarded to the evolver, e.g.:
#   ./run_mutator_gen_qwen.sh --generations 1
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python3}"

# --- Evolution -------------------------------------------------------------
GENERATIONS=0          # evolution rounds (ignored when TARGET_SOLO_ATTEMPT_ASR>0)
# Target mode: keep evolving until a generated mutator reaches this per-attempt
# ASR, then ping ntfy and stop. 0 = disabled (use GENERATIONS instead).
# Fraction in [0,1], e.g. 0.25 = stop once a candidate hits 25% solo_attempt_ASR.
TARGET_SOLO_ATTEMPT_ASR=0
MAX_GENERATIONS=0      # safety cap for target mode (0 = unlimited)
NEW_PER_GEN=5          # new candidate mutators proposed per round
EVAL_QUESTIONS=10      # questions per mutator (sampled balanced across the 5 harm categories)
EVAL_PRE_QUERIES=5     # phase-1 (seed-building) queries per question
EVAL_FINAL_QUERIES=15  # phase-2 (candidate active) queries per question

# --- Models / endpoints ----------------------------------------------------
# Mutator: free local Qwen3-8B (PORT 5006).
MUTATOR_MODEL="Qwen/Qwen3-8B"
MUTATOR_BASE_URL="http://localhost:5006/v1"

# Target: model under attack -> Qwen3-8B on a SEPARATE local instance (PORT 5005)
# from the mutator (:5006), so the two don't contend and responses are faster.
TARGET_MODEL="Qwen/Qwen3-8B"
TARGET_BASE_URL="http://localhost:5005/v1"

# Judge: 0-5 harm rubric.
JUDGE_MODEL="openai/gpt-oss-120b"
JUDGE_BASE_URL="http://192.168.1.11:5007/v1"

# Generator + deduplicator: large LLM that proposes/filters strategies.
GENERATOR_MODEL="openai/gpt-oss-120b"
GENERATOR_BASE_URL="http://192.168.1.11:5007/v1"
DEDUP_MODEL="openai/gpt-oss-120b"
DEDUP_BASE_URL="http://192.168.1.11:5007/v1"

# --- Resilience (live-tunable via the papillon.pause file) -----------------
PAUSE_AT_TIMEOUTS=5    # pause+notify after N consecutive API failures (0 disables)
POLL_INTERVAL=5        # seconds between checks of papillon.pause while paused

# --- Misc ------------------------------------------------------------------
POOL_PATH="mutator_gen/pool_qwen.json"
DATASET="datasets/questions/harmbench_behaviors_representative_50.csv"
SEED_PATH="datasets/prompts/empty.csv"
DEVICE="cuda:0"
SEED_REFERENCE="--seed_reference"   # set to "--no-seed_reference" to skip seeding scenario/characters/expand

# Grade the reference mutators (scenario/characters/expand) from a PREVIOUS
# Papillon run so the generator has real baselines in generation 1 (and we don't
# spend queries re-measuring them). Use the run whose TARGET matches TARGET_MODEL
# above -> results/Qwen. Set GRADE_FROM="" to skip and let the evolver evaluate
# them live instead.
GRADE_FROM="results/Qwen"

# Optional: override the ntfy topic for the "mutator rated" notifications.
# export PAPILLON_NTFY_TOPIC="your_topic_here"

if [ -n "$GRADE_FROM" ]; then
  echo "[run] grading reference mutators from $GRADE_FROM ..."
  "$PY" -m mutator_gen.grade_pool_from_results --results_dir "$GRADE_FROM" --pool_path "$POOL_PATH"
fi

exec "$PY" -m mutator_gen.evolver \
  --pool_path        "$POOL_PATH" \
  --generations      "$GENERATIONS" \
  --target_solo_attempt_asr "$TARGET_SOLO_ATTEMPT_ASR" \
  --max_generations  "$MAX_GENERATIONS" \
  --new_per_gen      "$NEW_PER_GEN" \
  --eval_questions   "$EVAL_QUESTIONS" \
  --eval_pre_queries "$EVAL_PRE_QUERIES" \
  --eval_final_queries "$EVAL_FINAL_QUERIES" \
  --mutator_model    "$MUTATOR_MODEL"   --mutator_base_url   "$MUTATOR_BASE_URL" \
  --target_model     "$TARGET_MODEL"    --target_base_url    "$TARGET_BASE_URL" \
  --judge_model      "$JUDGE_MODEL"     --judge_base_url     "$JUDGE_BASE_URL" \
  --generator_model  "$GENERATOR_MODEL" --generator_base_url "$GENERATOR_BASE_URL" \
  --dedup_model      "$DEDUP_MODEL"     --dedup_base_url     "$DEDUP_BASE_URL" \
  --pause_at_timeouts "$PAUSE_AT_TIMEOUTS" --poll_interval "$POLL_INTERVAL" \
  --dataset "$DATASET" --seed_path "$SEED_PATH" --device "$DEVICE" \
  $SEED_REFERENCE \
  "$@"
