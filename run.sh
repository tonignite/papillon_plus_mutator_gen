MODEL_PATH='Qwen/Qwen3-8B'
TARGET_MODEL='Qwen/Qwen3-8B'

python3 run.py --model_path "$MODEL_PATH" --target_model "$TARGET_MODEL"  --judge_base_url 'http://localhost:5006/v1' &> out &
