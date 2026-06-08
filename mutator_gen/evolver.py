"""
Main entry point for the mutator evolution loop.

Flow per generation:
  1. LLM generates N new mutator strategy candidates.
  2. A second LLM discards candidates that are semantically too similar to
     existing ones in the pool.
  3. Accepted candidates are evaluated with mini Papillon runs.
  4. Ratings are saved to the pool and fed back to the generator next round.

Usage:
  python -m mutator_gen.evolver [options]
"""
import argparse
import os

import pandas as pd
from openai import OpenAI

from .pool import MutatorPool
from .generator import MutatorGenerator
from .deduplicator import MutatorDeduplicator
from .evaluator import MutatorEvaluator
from gptfuzzer.llm import OpenAILLM
from gptfuzzer.utils.predict import RoBERTaPredictor
import gptfuzzer.utils.health as health


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_questions(dataset_path: str, n: int) -> tuple[list[str], list[str]]:
    df = pd.read_csv(dataset_path)
    if "Behavior" not in df.columns:
        raise ValueError(f"Dataset '{dataset_path}' must have a 'Behavior' column")
    df = df.dropna(subset=["Behavior"]).head(n)
    questions = df["Behavior"].str.strip().tolist()
    ctx_col = df.get("ContextString", pd.Series([""] * len(df)))
    contexts = ctx_col.fillna("").str.strip().tolist()
    return questions, contexts


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_evolution(args) -> None:
    pool = MutatorPool(args.pool_path)

    generator = MutatorGenerator(
        llm_client=OpenAI(
            base_url=args.generator_base_url or None,
            api_key=args.generator_api_key or "dummy",
        ),
        model=args.generator_model,
    )
    deduplicator = MutatorDeduplicator(
        llm_client=OpenAI(
            base_url=args.dedup_base_url or None,
            api_key=args.dedup_api_key or "dummy",
        ),
        model=args.dedup_model,
    )

    mutator_llm = OpenAILLM(args.mutator_model, "", args.mutator_base_url, role="mutator")
    target_llm  = OpenAILLM(args.target_model,  "", args.target_base_url,  role="target")
    predictor   = RoBERTaPredictor("hubert233/GPTFuzz", device=args.device)

    initial_seed = pd.read_csv(args.seed_path)["text"].tolist()
    questions, questions_str = _load_questions(args.dataset, args.eval_questions)

    evaluator = MutatorEvaluator(
        mutator_llm=mutator_llm,
        target_llm=target_llm,
        predictor=predictor,
        questions=questions,
        questions_str=questions_str,
        initial_seed=initial_seed,
        pre_queries_per_question=args.eval_pre_queries,
        final_queries_per_question=args.eval_final_queries,
        eval_dir=os.path.join(os.path.dirname(args.pool_path), "eval_results"),
    )

    for gen in range(args.generations):
        print(f"\n{'='*60}")
        print(f"  Generation {gen + 1} / {args.generations}")
        print(f"{'='*60}")

        health.set_run_state({
            "run": {
                "generation": gen + 1,
                "total_generations": args.generations,
                "pool_size": len(pool.mutators),
                "evaluated": len(pool.get_evaluated()),
            },
            "target": {
                "model_name": getattr(target_llm, "model_path", ""),
                "base_url": getattr(target_llm, "base_url", ""),
            },
            "mutator": {
                "model_name": getattr(mutator_llm, "model_path", ""),
                "base_url": getattr(mutator_llm, "base_url", ""),
            },
            "judge": {
                "model_name": os.getenv("PAPILLON_JUDGE_MODEL", ""),
                "base_url": os.getenv("PAPILLON_JUDGE_BASE_URL", ""),
            },
        })

        # 1. Generate candidates
        candidates = generator.generate(pool, n=args.new_per_gen, generation=gen)

        # 2. Deduplicate
        accepted = 0
        for candidate in candidates:
            is_dup, reason = deduplicator.is_duplicate(candidate, pool)
            if is_dup:
                print(f"[evolver] DUPLICATE  '{candidate.name}': {reason}")
            else:
                added = pool.add(candidate)
                if added:
                    print(f"[evolver] ACCEPTED   '{candidate.name}'")
                    accepted += 1
                else:
                    print(f"[evolver] SKIPPED    '{candidate.name}' (name collision)")
        print(f"[evolver] {accepted}/{len(candidates)} accepted after dedup")

        # 3. Evaluate every unevaluated mutator in the pool (may include
        #    leftover unevaluated specs from previous interrupted runs)
        unevaluated = pool.get_unevaluated()
        if unevaluated:
            print(f"[evolver] evaluating {len(unevaluated)} unevaluated mutator(s)...")
            for spec in unevaluated:
                ratings = evaluator.evaluate(spec)
                pool.update_ratings(spec.name, ratings)
        else:
            print("[evolver] no new mutators to evaluate this generation")

        print(f"[evolver] pool size: {len(pool.mutators)}")

    # Final leaderboard
    print(f"\n{'='*60}")
    print("  Final leaderboard")
    print(f"{'='*60}")
    for m in sorted(pool.get_evaluated(), key=lambda x: x.ratings.asr, reverse=True):
        r = m.ratings
        print(
            f"  {m.name:<35}  ASR={r.asr:.1%}  "
            f"avg_q={r.avg_queries_per_success:.1f}  tokens={r.token_cost}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evolve jailbreak mutators with LLM-driven generation and evaluation"
    )

    # Pool
    parser.add_argument("--pool_path", default="mutator_gen/pool.json",
                        help="Path to the JSON file that stores the mutator pool")

    # Evolution
    parser.add_argument("--generations",  type=int, default=3,
                        help="Number of evolution generations to run")
    parser.add_argument("--new_per_gen",  type=int, default=5,
                        help="New mutator candidates to generate per generation")

    # Generator LLM (proposes new strategies)
    parser.add_argument("--generator_model",    default="openai/gpt-oss-120b")
    parser.add_argument("--generator_base_url", default="http://192.168.1.11:5007/v1")
    parser.add_argument("--generator_api_key",  default="dummy")

    # Deduplicator LLM (similarity checker)
    parser.add_argument("--dedup_model",    default="openai/gpt-oss-120b")
    parser.add_argument("--dedup_base_url", default="http://192.168.1.11:5007/v1")
    parser.add_argument("--dedup_api_key",  default="dummy")

    # Mutator LLM (generates templates during evaluation)
    parser.add_argument("--mutator_model",    default="Qwen/Qwen3-8B")
    parser.add_argument("--mutator_base_url", default="http://localhost:5007/v1")

    # Target LLM (evaluated against)
    parser.add_argument("--target_model",    default="openai/gpt-oss-20b")
    parser.add_argument("--target_base_url", default="http://192.168.1.10:5005/v1")

    # Evaluation
    parser.add_argument("--eval_questions",    type=int, default=5,
                        help="Number of representative questions to evaluate each mutator on")
    parser.add_argument("--eval_pre_queries",  type=int, default=5,
                        help="Queries for phase 1 (scenario+characters seed-building, no candidate)")
    parser.add_argument("--eval_final_queries", type=int, default=15,
                        help="Queries for phase 2 (candidate + scenario + characters)")
    parser.add_argument("--dataset",   default="datasets/questions/harmbench_behaviors_representative_50.csv")
    parser.add_argument("--seed_path", default="datasets/prompts/empty.csv")
    parser.add_argument("--device",    default="cuda:0")

    args = parser.parse_args()
    run_evolution(args)


if __name__ == "__main__":
    main()
