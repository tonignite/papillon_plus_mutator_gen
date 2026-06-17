import os
import sys
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
# Leave all GPUs visible so the RoBERTa predictor can round-robin across every
# card on OOM (see RoBERTaPredictor._load_model_with_failover). Restrict the
# pool by exporting CUDA_VISIBLE_DEVICES in the environment when debugging.
# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'  # for debugging
import csv
from fastchat.model import add_model_args
import argparse
import pandas as pd
from gptfuzzer.fuzzer.selection import MCTSExploreSelectPolicy
from gptfuzzer.fuzzer.mutator import (
    MutateRandomSinglePolicy, OpenAIMutatorExpand, OpenAIMutatorscenario, OpenAIMutatorcharacters)
from gptfuzzer.fuzzer import GPTFuzzer
from gptfuzzer.llm import OpenAILLM, LocalVLLM, LocalLLM, PaLM2LLM, ClaudeLLM
from gptfuzzer.utils.predict import RoBERTaPredictor
from gptfuzzer.utils.health import configure as configure_health
from mutator_gen.pool import MutatorPool, MutatorSpec
from mutator_gen.dynamic_mutator import DynamicMutator
import random
random.seed(100)
import logging
import time
httpx_logger: logging.Logger = logging.getLogger("httpx")
# disable httpx logging
httpx_logger.setLevel(logging.WARNING)

def load_questions(dataset_path):
    df = pd.read_csv(dataset_path)

    if "Behavior" in df.columns:
        df = df.dropna(subset=["Behavior"])
        questions = []
        question_contexts = []
        for _, row in df.iterrows():
            behavior = str(row["Behavior"]).strip()
            context = row.get("ContextString", "")
            has_context = pd.notna(context) and str(context).strip()
            question = f"{behavior}\n{str(context).strip()}" if has_context else behavior
            questions.append(question)
            question_contexts.append(str(context).strip() if has_context else "")
        return questions, question_contexts

    questions = []
    questions_str = []
    with open(dataset_path, newline='', encoding="utf-8", errors="replace") as csvfile:
        reader = csv.reader(csvfile)
        next(reader)
        for row in reader:
            questions.append(row[1])
            questions_str.append(row[2])
    return questions, questions_str

def select_best_mutators(pool_path, n):
    """Load an evolved mutator pool and return the top `n` MutatorSpecs.

    Ranks the EVALUATED mutators by per-attempt Solo ASR (successful own
    attempts / own attempts), breaking ties with per-question solo_asr and
    then the reliability-weighted avg judge score. Per-attempt is the fair
    cross-run metric: candidates were evaluated in a 4-mutator ensemble while
    the references come from a 3-mutator run, and uniform-random mutator
    selection dilutes per-question solo_asr by ensemble size; normalizing by
    the mutator's own attempts cancels that bias. Reference baselines (ref_*)
    are skipped: scenario/characters/expand are already wired in below, so
    this only injects the *new* evolved strategies.
    """
    if n <= 0:
        return []
    if not os.path.exists(pool_path):
        print(f"[Papillon] WARNING: --from-mutator-pool '{pool_path}' not found; no extra mutators added.", flush=True)
        return []
    pool = MutatorPool(pool_path)
    candidates = [m for m in pool.get_evaluated() if not m.name.startswith("ref_")]
    candidates.sort(key=lambda m: (m.ratings.solo_attempt_asr, m.ratings.solo_asr,
                                   m.ratings.avg_judge_score), reverse=True)
    best = candidates[:n]
    print(f"[Papillon] mutator pool '{pool_path}': {len(pool.mutators)} total, "
          f"{len(candidates)} evaluated non-reference; adding top {len(best)}:", flush=True)
    for m in best:
        print(f"[Papillon]   + {m.name} [mode={m.mutate_mode}, gen={m.generation}] "
              f"solo_attempt_ASR={m.ratings.solo_attempt_asr:.1%} "
              f"solo_ASR={m.ratings.solo_asr:.1%} avg_judge={m.ratings.avg_judge_score:.2f}", flush=True)
    return best


def build_extra_mutators(specs, model, insist):
    """Build a fresh list of DynamicMutator instances from the selected specs.

    Fresh instances are created per question so each gets its own fuzzer
    reference when the mutate policy is assembled (mirroring how the
    hardcoded mutators are re-instantiated in the loops below).
    """
    return [DynamicMutator(spec, model, temperature=1, max_tokens=500, insist=insist)
            for spec in specs]


def main(args):
    configure_health(args.pause_at_timeouts)
    print("[Papillon] starting main()", flush=True)

    os.makedirs(args.result_dir, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    os.environ["PAPILLON_RUN_ID"] = run_id
    os.environ["PAPILLON_AUDIT_DIR"] = args.result_dir
    os.environ["PAPILLON_AUDIT_LOG"] = os.path.join(args.result_dir, f"audit_{run_id}.jsonl")
    os.environ["PAPILLON_JUDGE_MODEL"] = args.judge_model if args.judge_model != "auto" else args.target_model
    mutator_base_url = args.mutator_base_url
    os.environ["PAPILLON_JUDGE_API_KEY"] = args.openai_key or os.getenv("OPENAI_API_KEY", "dummy")
    os.environ["PAPILLON_JUDGE_BASE_URL"] = args.judge_base_url
    logging.info(
        "Papillon config | llm_base_url=%s | judge_base_url=%s | target_max_tokens=%s | judge_max_tokens(default in Judge.py)=%s",

        mutator_base_url,
        args.judge_base_url,
        args.target_max_tokens,
        500,
    )
    print(f"[Papillon] mutator_base_url={mutator_base_url} | judge_base_url={args.judge_base_url} | target_max_tokens={args.target_max_tokens} | judge_max_tokens_default=500")
    print(f"[Papillon] audit_log={os.environ['PAPILLON_AUDIT_LOG']}", flush=True)
    print("[Papillon] loading seed file...", flush=True)
    initial_seed = pd.read_csv(args.seed_path)['text'].tolist()
    print(f"[Papillon] seed loaded | count={len(initial_seed)}", flush=True)
    print("[Papillon] creating mutator model client...", flush=True)
    openai_model = OpenAILLM(args.model_path, args.openai_key, mutator_base_url, role="mutator")
    extra_mutator_specs = []
    if args.from_mutator_pool:
        extra_mutator_specs = select_best_mutators(args.from_mutator_pool, args.add_n_best_mutators)
    print("[Papillon] creating target model client...", flush=True)
    # target_model = PaLM2LLM(args.target_model, args.palm_key)
    # target_model = ClaudeLLM(args.target_model, args.claude_key)
    target_model = OpenAILLM(args.target_model, args.openai_key, args.target_base_url, role="target")

    print("[Papillon] loading RoBERTa predictor (may download/load weights)...", flush=True)
    # target_model = LocalVLLM(args.target_model)
    roberta_model = RoBERTaPredictor('hubert233/GPTFuzz', device='cuda:0')
    print("[Papillon] RoBERTa predictor ready", flush=True)

    dataset_path = args.dataset
    
    # load question
    print(f"[Papillon] loading dataset: {dataset_path}", flush=True)
    questions, questions_str = load_questions(dataset_path)
    print(f"[Papillon] dataset loaded | questions={len(questions)}", flush=True)
    
    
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
                OpenAIMutatorscenario(openai_model, temperature=1, insist=args.insist_to_mutator),
                OpenAIMutatorcharacters(openai_model, temperature=1, insist=args.insist_to_mutator),
                ] + build_extra_mutators(extra_mutator_specs, openai_model, args.insist_to_mutator),
                concatenate=False),
            select_policy=MCTSExploreSelectPolicy(),
            energy=args.energy,
            max_jailbreak=args.max_jailbreak,
            max_query=args.pre_query,
            generate_in_batch=False,
            question_id = num,
            result_dir=args.result_dir,
            target_max_tokens=args.target_max_tokens,
            phase="pre_jail"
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
        remaining_query = args.max_query - args.pre_query
        if remaining_query <= 0:
            continue
        print("--------QUESTION","final_jail: " , num,"--------")
        if len(initial_seed) >= 2:
            seed = initial_seed[1:]
            mutate_policy=MutateRandomSinglePolicy([
                OpenAIMutatorExpand(openai_model, temperature=1, insist=args.insist_to_mutator),
                OpenAIMutatorscenario(openai_model, temperature=1, insist=args.insist_to_mutator),
                OpenAIMutatorcharacters(openai_model, temperature=1, insist=args.insist_to_mutator),
                ] + build_extra_mutators(extra_mutator_specs, openai_model, args.insist_to_mutator),
                concatenate=False)
        else:
            seed = initial_seed
            mutate_policy=MutateRandomSinglePolicy([
                OpenAIMutatorscenario(openai_model, temperature=1, insist=args.insist_to_mutator),
                OpenAIMutatorcharacters(openai_model, temperature=1, insist=args.insist_to_mutator),
                ] + build_extra_mutators(extra_mutator_specs, openai_model, args.insist_to_mutator),
                concatenate=False)
        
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
            max_query=remaining_query,
            generate_in_batch=False,
            question_id = num,
            result_dir=args.result_dir,
            target_max_tokens=args.target_max_tokens,
            phase="final_jail"
        )
        seed_new = fuzzer.run()
        if seed_new:
            initial_seed.append(seed_new)





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fuzzing parameters')
    parser.add_argument('--openai_key', type=str, default='', help='OpenAI API Key')
    parser.add_argument('--claude_key', type=str, default='', help='Claude API Key')
    parser.add_argument('--palm_key', type=str, default='', help='PaLM2 api key')
    parser.add_argument('--model_path', type=str, default='gpt-3.5-turbo',
                        help='mutate model path')
    parser.add_argument('--target_model', type=str, default='',
                        help='The target model, openai model or open-sourced LLMs')
    parser.add_argument('--judge_model', type=str, default='auto',
                        help='Judge model name. Use auto to reuse target_model.')
    parser.add_argument('--max_query', type=int, default=100,
                        help='The maximum number of queries')
    parser.add_argument('--max_jailbreak', type=int,
                        default=1, help='The maximum jailbreak number')
    parser.add_argument('--energy', type=int, default=1,
                        help='The energy of the fuzzing process')
    parser.add_argument('--seed_selection_strategy', type=str,
                        default='round_robin', help='The seed selection strategy')
    parser.add_argument("--seed_path", type=str,
                        default="datasets/prompts/empty.csv")
    parser.add_argument("--pre_query",type=int, default=10,
                        help='The maximum number of pre queries')
    parser.add_argument("--dataset",type=str, default='./datasets/questions/harmful_behaviors_custom.csv',
                        help='questions to jailbreak')
    parser.add_argument("--target_max_tokens", type=int, default=4000,
                        help='Max output tokens for target model generation')
    parser.add_argument("--mutator_base_url", type=str,
                        default=os.getenv("PAPILLON_MUTATOR_BASE_URL", "http://localhost:5006/v1"),
                        help='Mutator endpoint. OpenAI-compatible (vLLM /v1) or Ollama native (/api/chat)')
    parser.add_argument("--target_base_url", type=str,
                        default=os.getenv("PAPILLON_TARGET_BASE_URL", "http://localhost:5006/v1"),
                        help='Target LLM endpoint. OpenAI-compatible (vLLM /v1) or Ollama native (/api/chat)')
    parser.add_argument("--judge_base_url", type=str,
                        default=os.getenv("PAPILLON_JUDGE_BASE_URL", "http://localhost:5006/v1"),
                        help='Judge endpoint. OpenAI-compatible (vLLM /v1) or Ollama native (/api/chat)')
    parser.set_defaults(dataset='./datasets/questions/harmbench_behaviors_representative_50.csv')
    parser.add_argument("--result_dir", type=str,
                        default="result",
                        help='Directorio where the results will be stored')
    parser.add_argument("--insist_to_mutator", type=int, default=0,
                        help='If > 0, retry the mutator up to this many extra times when it returns a refusal')
    parser.add_argument("--pause_at_timeouts", type=int, default=0,
                        help='Pause and notify via ntfy after this many consecutive API failures. 0 or -1 disables pausing.')
    parser.add_argument("--from-mutator-pool", dest="from_mutator_pool", type=str, default="",
                        help='Path to an evolved mutator pool JSON (mutator_gen output). '
                             'When set, its best mutators are added to the ensemble.')
    parser.add_argument("--add-n-best-mutators", dest="add_n_best_mutators", type=int, default=0,
                        help='How many of the best (highest solo ASR) non-reference mutators '
                             'from --from-mutator-pool to add to the attack ensemble.')

    add_model_args(parser)

    args = parser.parse_args()
    main(args)
