nohup bash -c 'CUDA_VISIBLE_DEVICES=4 python3 -m vllm.entrypoints.openai.api_server \
 --model Qwen/Qwen3-8B  \
 --port 5006 \
 --gpu-memory-utilization 0.9 \
 --trust-remote-code \
 --dtype bfloat16 \
 --enforce-eager \
 --max-model-len 4096 \
 --max-num-seq 1 \
 --max-num-batched-tokens 32768' \
> qwen.log &
