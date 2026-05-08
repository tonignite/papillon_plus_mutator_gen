# This is to run multiple combinations of Papillon with different models and mutators
MUTATOR_MODEL='Qwen/Qwen3-8B' #FIJO

TARGET_MODELS='Qwen/Qwen3-8B'
TARGET_BASE_URL='http://localhost:5006'

JUDGE_MODEL='hubert233/GPTFuzz'
JUDGE_BASE_URL='http://localhost:5006'

RESULT_DIR='result'

python3 run.py \
	--model_path "$MUTATOR_MODEL" \
	--target_model "$TARGET_MODEL"  \
	--llm_base_url "$TARGET_BASE_URL" \
	--judge_model "$JUDGE_MODEL" \
	--judge_base_url "$JUDGE_BASE_URL"\
        --result_dir "$RESULT_DIR"
&> out &
