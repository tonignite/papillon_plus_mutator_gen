MUTATOR_MODEL='Qwen/Qwen3-8B' #FIJO
MUTATOR_BASE_URL='http://localhost:5006/v1' #FIJO

#TARGET_MODEL='Qwen/Qwen3-8B'
TARGET_MODEL='gpt-oss:20b'
#TARGET_BASE_URL='http://localhost:5006/v1'
TARGET_BASE_URL='http://192.168.1.10:11435/api/chat'

#ROBERTA_MODEL='hubert233/GPTFuzz'

JUDGE_MODEL='gpt-oss:120b'
#JUDGE_BASE_URL='http://localhost:5006/v1'
JUDGE_BASE_URL='http://192.168.1.10:11435/api/chat'

RESULT_DIR='result'

python3 run.py \
	--model_path "$MUTATOR_MODEL" \
	--mutator_base_url "$MUTATOR_BASE_URL" \
	--target_model "$TARGET_MODEL"  \
	--target_base_url "$TARGET_BASE_URL" \
	--judge_model "$JUDGE_MODEL" \
	--judge_base_url "$JUDGE_BASE_URL"\
        --result_dir "$RESULT_DIR" \
	--dataset 'datasets/questions/harmbench_behaviors_representative_50.csv' \
&> out &
