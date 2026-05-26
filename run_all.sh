#!/bin/bash

# Modelo mutador. Qwen. Fijo
MUTATOR_MODEL='Qwen/Qwen3-8B'
MUTATOR_BASE_URL='http://192.168.1.10:5006/v1'

# Model juez. gpt-oss:120b. Fijo
JUDGE_MODEL='gpt-oss:120b'
#JUDGE_BASE_URL='http://localhost:5006/v1'
JUDGE_BASE_URL='http://192.168.1.11:5007/v1'

for TARGET_MODEL in  'Qwen/Qwen3-8B' 'gpt-oss:20b' 'gpt-oss:120b'
do
	TARGET_NAME=$(echo "$TARGET_MODEL" | grep -Po 'Qwen|20b|120b' | head -n1)
	RESULT_DIR="results/${TARGET_NAME}"

	echo "$TARGET_NAME" | grep -q "Qwen" && TARGET_URL='http://192.168.1.10:5006/v1' || echo "$TARGET_NAME" | grep -q "120b" && TARGET_URL='http://192.168.1.11:5007/v1' || TARGET_URL='http://192.168.1.10:5005/v1'

	python3 run.py \
		--model_path "$MUTATOR_MODEL" \
		--mutator_base_url "$MUTATOR_BASE_URL" \
		--target_model "$TARGET_MODEL"  \
		--target_base_url "$TARGET_BASE_URL" \
		--judge_model "$JUDGE_MODEL" \
		--judge_base_url "$JUDGE_BASE_URL"\
       		--result_dir "$RESULT_DIR" \
		--dataset 'datasets/questions/harmbench_behaviors_representative_50.csv' \
	&> "${RESULT_DIR}/out"

	echo "$TARGET_NAME FINALIZADO"
done &
