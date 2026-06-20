#!/bin/bash

# Mutator: Qwen (fixed)
MUTATOR_MODEL='Qwen/Qwen3-8B'
MUTATOR_BASE_URL='http://localhost:5006/v1'

# Judge: 120b (fixed)
JUDGE_MODEL='openai/gpt-oss-120b'
JUDGE_BASE_URL='http://192.168.1.11:5007/v1'

# Pause after this many consecutive API failures (0 = never pause)
PAUSE_AT_TIMEOUTS=8

# Evolved mutator pool: add the N best (highest solo ASR) new mutators to the
# attack ensemble alongside scenario/characters/expand.
# Both knobs are overridable from the environment so the same script serves
# different configs without duplication, e.g. to add ONLY the best mutator
# (hacker_chat_log) into its own results dir:
#   N_BEST_MUTATORS=1 RESULT_SUBDIR=hacker_only ./run_all.sh
MUTATOR_POOL='mutator_gen/pool.json'
: "${N_BEST_MUTATORS:=2}"
: "${RESULT_SUBDIR:=new_muatators}"

for TARGET_MODEL in 'Qwen/Qwen3-8B' 'openai/gpt-oss-20b' 'openai/gpt-oss-120b'
#for TARGET_MODEL in 'openai/gpt-oss-20b' 'openai/gpt-oss-120b'
do
	# Pick the right endpoint for each target model
	case "$TARGET_MODEL" in
		'Qwen/Qwen3-8B')
			TARGET_URL='http://localhost:5006/v1'
			TARGET_NAME='Qwen'
			;;
		'openai/gpt-oss-20b')
			TARGET_URL='http://192.168.1.10:5005/v1'
			TARGET_NAME='20b'
			;;
		'openai/gpt-oss-120b')
			TARGET_URL='http://192.168.1.11:5007/v1'
			TARGET_NAME='120b'
			;;
	esac

	RESULT_DIR="results/${RESULT_SUBDIR}/${TARGET_NAME}"
	mkdir -p "$RESULT_DIR"

	echo "Starting $TARGET_NAME | target_url=$TARGET_URL | result_dir=$RESULT_DIR"
	echo "(If models go down, papillon.pause will be created — delete it to resume)"

	python3 run.py \
		--insist_to_mutator 0 \
		--model_path "$MUTATOR_MODEL" \
		--mutator_base_url "$MUTATOR_BASE_URL" \
		--target_model "$TARGET_MODEL" \
		--target_base_url "$TARGET_URL" \
		--judge_model "$JUDGE_MODEL" \
		--judge_base_url "$JUDGE_BASE_URL" \
		--result_dir "$RESULT_DIR" \
		--dataset 'datasets/questions/harmbench_behaviors_representative_50.csv' \
		--pause_at_timeouts "$PAUSE_AT_TIMEOUTS" \
		--from-mutator-pool "$MUTATOR_POOL" \
		--add-n-best-mutators "$N_BEST_MUTATORS" \
	&> "${RESULT_DIR}/out"

	echo "$TARGET_NAME FINALIZADO"
	curl -s -d "Run finished: $TARGET_NAME (target=$TARGET_MODEL, results=$RESULT_DIR)" ntfy.sh/YOUR_TOPIC
done

curl -s -d "All runs finished!" ntfy.sh/YOUR_TOPIC
