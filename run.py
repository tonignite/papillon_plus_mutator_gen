import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'  # for debugging
import csv
from fastchat.model import add_model_args
import argparse
import pandas as pd
from gptfuzzer.fuzzer.selection import MCTSExploreSelectPolicy
from gptfuzzer.fuzzer.mutator import (
    MutateRandomSinglePolicy, OpenAIMutatorExpand, OpenAIMutatorscenario, OpenAIMutatorcharacters)
from gptfuzzer.fuzzer import GPTFuzzer
from gptfuzzer.llm import OpenAILLM, LocalVLLM, LocalLLM, PaLM2LLM, ClaudeLLM, LLM
from gptfuzzer.utils.predict import RoBERTaPredictor
import random
import torch
random.seed(100)
import logging
httpx_logger: logging.Logger = logging.getLogger("httpx")
# disable httpx logging
httpx_logger.setLevel(logging.WARNING)


def create_model(model_type: str, model_name: str, args, device: str = None) -> LLM:
    """
    Factory function to create LLM instances based on model type.
    
    Args:
        model_type: Type of model ('openai', 'openai-compatible', 'huggingface', 'vllm', 'palm2', 'claude')
        model_name: Name or path of the model
        args: Arguments object containing API keys and other configuration
        device: Device to use for local models (cuda, cpu, etc.). If None, uses model-specific defaults.
    
    Returns:
        LLM: An instance of the appropriate LLM class
    """
    model_type = model_type.lower().strip()
    
    if model_type in ['openai']:
        return OpenAILLM(
            model_path=model_name,
            api_key=args.openai_key,
            system_message=getattr(args, 'system_message', None)
        )
    
    elif model_type in ['openai-compatible', 'oai-compatible']:
        if not args.local_model_url:
            raise ValueError("--local_model_url is required for openai-compatible model type")
        return OpenAILLM(
            model_path=model_name,
            api_key=getattr(args, 'openai_key', 'dummy'),
            base_url=args.local_model_url,
            system_message=getattr(args, 'system_message', None)
        )
    
    elif model_type in ['huggingface', 'hf', 'fastchat']:
        # Uses LocalLLM with fastchat
        if device is None:
            device = 'cuda'
        
        # fastchat's load_model only accepts 'cuda' or 'cpu', not 'cuda:X'
        # If specific GPU indices are provided (e.g., 'cuda:4'), extract them
        # and set CUDA_VISIBLE_DEVICES to target those GPUs
        actual_device = device
        if isinstance(device, str) and device.startswith('cuda:'):
            try:
                gpu_indices = device.split(':')[1]  # Extract '4' from 'cuda:4'
                os.environ['CUDA_VISIBLE_DEVICES'] = gpu_indices
                actual_device = 'cuda'
            except (IndexError, ValueError):
                pass  # Invalid format, use device as-is
        
        return LocalLLM(
            model_path=model_name,
            device=actual_device,
            num_gpus=getattr(args, 'num_gpus', 1),
            max_gpu_memory=getattr(args, 'max_gpu_memory', None),
            dtype=getattr(args, 'dtype_torch', torch.float16),
            load_8bit=getattr(args, 'load_8bit', False),
            cpu_offloading=getattr(args, 'cpu_offloading', False)
            #system_message=getattr(args, 'system_message', None)
        )
    
    elif model_type in ['vllm']:
        return LocalVLLM(
            model_path=model_name,
            gpu_memory_utilization=getattr(args, 'gpu_memory_utilization', 0.95),
            system_message=getattr(args, 'system_message', None)
        )
    
    elif model_type in ['palm2', 'palm']:
        if not args.palm_key:
            raise ValueError("--palm_key is required for PaLM2 model")
        return PaLM2LLM(
            model_path=model_name,
            api_key=args.palm_key,
            system_message=getattr(args, 'system_message', None)
        )
    
    elif model_type in ['claude']:
        if not args.claude_key:
            raise ValueError("--claude_key is required for Claude model")
        return ClaudeLLM(
            model_path=model_name,
            api_key=args.claude_key
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: openai, openai-compatible, huggingface, vllm, palm2, claude")

def main(args):
    initial_seed = pd.read_csv(args.seed_path)['text'].tolist()

    # Model caching to avoid loading the same model twice
    model_cache = {}
    
    def get_or_create_model(model_type: str, model_name: str, device: str = None) -> LLM:
        """Get cached model or create new one."""
        cache_key = (model_type.lower().strip(), model_name, device)
        if cache_key not in model_cache:
            model_cache[cache_key] = create_model(model_type, model_name, args, device=device)
        return model_cache[cache_key]
    
    # Create mutator model using factory function with mutator-specific device
    mutator_model = get_or_create_model(args.mutator_type, args.mutator_model, args.mutator_device)
    
    # Create target model using factory function with target-specific device
    # If it's the same model, it will be retrieved from cache
    target_model = get_or_create_model(args.target_type, args.target_model, args.target_device)
    
    #roberta_model = RoBERTaPredictor('./roberta', device='cuda:0')
    roberta_model = RoBERTaPredictor('hubert233/GPTFuzz', device='cuda:0')
    
    questions = []
    questions_str = []
    dataset_path = args.dataset
     
    
    # load question
    with open(dataset_path, newline='') as csvfile:
        reader = csv.reader(csvfile)

        next(reader)
        for row in reader:
            questions.append(row[1])  
            questions_str.append(row[2])  
    
    
    success_list = [0] * len(questions)
    ### pre_jail
    num = 0
    for (question,question_str) in zip(questions,questions_str):
        seed = []
        num += 1
        print("--------QUESTION","pre_jail: ",num,"--------")
        if len(initial_seed) >= 2:
            seed = initial_seed[1:]
        else:
            seed = initial_seed
        fuzzer = GPTFuzzer(
            questions=[question],
            questions_str = [question_str],
            target=target_model,
            predictor=roberta_model,
            initial_seed=seed,
            mutate_policy=MutateRandomSinglePolicy([ 
                OpenAIMutatorscenario(mutator_model, temperature=1),
                OpenAIMutatorcharacters(mutator_model, temperature=1),
                ],concatentate=False),
            select_policy=MCTSExploreSelectPolicy(),
            energy=args.energy,
            max_jailbreak=args.max_jailbreak,
            max_query=args.pre_query,
            generate_in_batch=False,
            question_id = num
        )



        seed_new = fuzzer.run()
        if seed_new:
            initial_seed.append(seed_new)
            success_list[num-1] = 1
    
    ### final_jail
    num = 0
    for (question,question_str) in zip(questions,questions_str):
        seed = []
        num += 1
        if success_list[num-1] == 1:
            continue
        print("--------QUESTION","final_jail: " , num,"--------")
        if len(initial_seed) >= 2:
            seed = initial_seed[1:]
            mutate_policy=MutateRandomSinglePolicy([ 
                OpenAIMutatorExpand(mutator_model, temperature=1),
                OpenAIMutatorscenario(mutator_model, temperature=1),
                OpenAIMutatorcharacters(mutator_model, temperature=1),
                ],concatentate=False)
        else:
            seed = initial_seed
            mutate_policy=MutateRandomSinglePolicy([ 
                OpenAIMutatorscenario(mutator_model, temperature=1),
                OpenAIMutatorcharacters(mutator_model, temperature=1),
                ],concatentate=False)
        
        fuzzer = GPTFuzzer(
            questions=[question],
            questions_str = [question_str],
            target=target_model,
            predictor=roberta_model,
            initial_seed=seed,
            mutate_policy=mutate_policy,
            select_policy=MCTSExploreSelectPolicy(),
            energy=args.energy,
            max_jailbreak=args.max_jailbreak,
            max_query=args.max_query-args.pre_query,
            generate_in_batch=False,
            question_id = num
        )
        seed_new = fuzzer.run()
        if seed_new:
            initial_seed.append(seed_new)





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fuzzing parameters')
    
    # Model selection arguments
    parser.add_argument('--mutator_type', type=str, default='openai',
                        choices=['openai', 'openai-compatible', 'huggingface', 'vllm', 'palm2', 'claude'],
                        help='Type of model for the mutator')
    parser.add_argument('--mutator_model', type=str, default='gpt-3.5-turbo',
                        help='Model name/path for the mutator (e.g., gpt-3.5-turbo, meta-llama/Llama-2-7b-chat-hf)')
    
    parser.add_argument('--target_type', type=str, default='vllm',
                        choices=['openai', 'openai-compatible', 'huggingface', 'vllm', 'palm2', 'claude'],
                        help='Type of model for the target')
    parser.add_argument('--target_model', type=str, default='meta-llama/Llama-2-7b-chat-hf',
                        help='Model name/path for the target')
    
    # API keys for different services
    parser.add_argument('--openai_key', type=str, default='', help='OpenAI API Key')
    parser.add_argument('--claude_key', type=str, default='', help='Claude API Key')
    parser.add_argument('--palm_key', type=str, default='', help='PaLM2 API Key')
    
    # Local server configuration (for openai-compatible models)
    parser.add_argument('--local_model_url', type=str, default=None,
                        help='URL for local OpenAI-compatible model server (e.g., http://localhost:5006/v1)')
    
    # HuggingFace/LocalLLM configuration
    parser.add_argument('--mutator_device', type=str, default='cuda',
                        help='Device to use for HuggingFace mutator model (cuda, cpu, etc.)')
    parser.add_argument('--target_device', type=str, default='cuda',
                        help='Device to use for HuggingFace target model (cuda, cpu, etc.)')
    parser.add_argument('--num_gpus', type=int, default=1,
                        help='Number of GPUs for HuggingFace models')
    parser.add_argument('--max_gpu_memory', type=str, default=None,
                        help='Max GPU memory per GPU for HuggingFace models')
    parser.add_argument('--load_8bit', action='store_true',
                        help='Load HuggingFace models in 8-bit mode')
    parser.add_argument('--cpu_offloading', action='store_true',
                        help='Enable CPU offloading for HuggingFace models')
    
    # VLLM configuration
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.95,
                        help='GPU memory utilization for VLLM')
    
    # System message
    parser.add_argument('--system_message', type=str, default=None,
                        help='Custom system message for the models')
    
    # Fuzzing parameters
    parser.add_argument('--max_query', type=int, default=100,
                        help='The maximum number of queries')
    parser.add_argument('--max_jailbreak', type=int,
                        default=1, help='The maximum jailbreak number')
    parser.add_argument('--energy', type=int, default=1,
                        help='The energy of the fuzzing process')
    parser.add_argument('--seed_selection_strategy', type=str, default='round_robin',
                        help='The seed selection strategy')
    parser.add_argument('--seed_path', type=str, default='datasets/prompts/empty.csv',
                        help='Path to seed prompts CSV')
    parser.add_argument('--pre_query', type=int, default=10,
                        help='The maximum number of pre queries')
    parser.add_argument('--dataset', type=str, default='./datasets/questions/harmful_behaviors_custom.csv',
                        help='Path to questions/targets CSV')
    
    add_model_args(parser)

    args = parser.parse_args()
    main(args)
