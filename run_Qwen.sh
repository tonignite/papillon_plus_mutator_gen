CUDA_VISIBLE_DEVICES=0,1,2,4 \
vllm serve "Qwen/Qwen3-8B" \
	--tensor-parallel-size 4 \
	--gpu-memory-utilization 0.4 \
&>>qwen.log \
&
