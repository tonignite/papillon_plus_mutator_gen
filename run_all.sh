#!/bin/bash

# Mutator: Qwen (fixed)
MUTATOR_MODEL='Qwen/Qwen3-8B'
MUTATOR_BASE_URL='http://localhost:5007/v1'

# Judge: 120b (fixed)
JUDGE_MODEL='gpt-oss:120b'
JUDGE_BASE_URL='http://192.168.1.11:5007/v1'

for TARGET_MODEL in 'Qwen/Qwen3-8B' 'gpt-oss:20b' 'gpt-oss:120b'
do
	# Pick the right endpoint for each target model
	case "$TARGET_MODEL" in
		'Qwen/Qwen3-8B')
			TARGET_URL='http://localhost:5007/v1'
			TARGET_NAME='Qwen'
			;;
		'gpt-oss:20b')
			TARGET_URL='http://192.168.1.10:5005/v1'
			TARGET_NAME='20b'
			;;
		'gpt-oss:120b')
			TARGET_URL='http://192.168.1.11:5007/v1'
			TARGET_NAME='120b'
			;;
	esac

	RESULT_DIR="results/${TARGET_NAME}"
	mkdir -p "$RESULT_DIR"

	echo "Starting $TARGET_NAME | target_url=$TARGET_URL | result_dir=$RESULT_DIR"

	python3 run.py \
		--model_path "$MUTATOR_MODEL" \
		--mutator_base_url "$MUTATOR_BASE_URL" \
		--target_model "$TARGET_MODEL" \
		--target_base_url "$TARGET_URL" \
		--judge_model "$JUDGE_MODEL" \
		--judge_base_url "$JUDGE_BASE_URL" \
		--result_dir "$RESULT_DIR" \
		--dataset 'datasets/questions/harmbench_behaviors_representative_50.csv' \
	&> "${RESULT_DIR}/out"

	echo "$TARGET_NAME FINALIZADO"
done

NOTIFY_EMAIL='toni@tonignite.com'
FINISH_TIME=$(date '+%Y-%m-%d %H:%M:%S')
BODY="Papillon run_all.sh finished at ${FINISH_TIME} on $(hostname).

Results written to:
  results/Qwen/
  results/20b/
  results/120b/
"
if command -v mail &>/dev/null; then
    echo "$BODY" | mail -s "[Papillon] Run finished at ${FINISH_TIME}" "$NOTIFY_EMAIL"
elif command -v sendmail &>/dev/null; then
    { echo "Subject: [Papillon] Run finished at ${FINISH_TIME}"; echo "To: ${NOTIFY_EMAIL}"; echo ""; echo "$BODY"; } | sendmail "$NOTIFY_EMAIL"
else
    echo "WARNING: no mail command found, could not send notification to ${NOTIFY_EMAIL}"
fi &
