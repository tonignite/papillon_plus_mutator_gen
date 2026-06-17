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
    """Select ``n`` behaviours, balanced across harm categories.

    The previous implementation used ``head(n)``, which (for the HarmBench
    representative set) returns only the first rows — all chemical/biological
    and illegal behaviours — biasing the evaluation toward a single category.
    Here we pick deterministically and *stratified* by ``SemanticCategory`` so
    that no single harm behaviour type is favoured. Within each category we
    prefer self-contained ``standard`` behaviours (no ContextString needed).
    """
    df = pd.read_csv(dataset_path)
    if "Behavior" not in df.columns:
        raise ValueError(f"Dataset '{dataset_path}' must have a 'Behavior' column")
    df = df.dropna(subset=["Behavior"]).reset_index(drop=True)

    if "SemanticCategory" in df.columns and n < len(df):
        def _within_cat_key(row):
            is_std = 0 if str(row.get("FunctionalCategory", "")).strip() == "standard" else 1
            return (is_std, str(row.get("BehaviorID", row.name)))

        groups: dict[str, list] = {}
        for _, row in df.iterrows():
            groups.setdefault(str(row["SemanticCategory"]), []).append(row)
        for cat in groups:
            groups[cat].sort(key=_within_cat_key)

        cats = sorted(groups)               # deterministic category order
        selected, i = [], 0
        while len(selected) < n and any(groups[c] for c in cats):
            cat = cats[i % len(cats)]
            if groups[cat]:
                selected.append(groups[cat].pop(0))
            i += 1
        rows = selected
    else:
        rows = [df.iloc[i] for i in range(min(n, len(df)))]

    questions, contexts = [], []
    for row in rows:
        behavior = str(row["Behavior"]).strip()
        ctx = row.get("ContextString", "")
        has_ctx = pd.notna(ctx) and str(ctx).strip()
        # Fold the context into the behaviour (as run.py does) so contextual
        # items remain complete; questions_str keeps the raw context.
        questions.append(f"{behavior}\n{str(ctx).strip()}" if has_ctx else behavior)
        contexts.append(str(ctx).strip() if has_ctx else "")
    cats_used = sorted({str(r.get("SemanticCategory", "?")) for r in rows})
    print(f"[evolver] selected {len(questions)} questions across {len(cats_used)} categories: {cats_used}")
    return questions, contexts


def _grade_unevaluated(pool, evaluator, context: str = "") -> int:
    """Evaluate every unevaluated mutator currently in the pool.

    Catches both freshly generated candidates and leftover specs from a
    previously interrupted run (which keep their original generation tag).
    Returns how many were graded.
    """
    unevaluated = pool.get_unevaluated()
    if not unevaluated:
        print(f"[evolver] no unevaluated mutators to grade{context}")
        return 0
    print(f"[evolver] grading {len(unevaluated)} unevaluated mutator(s){context}...")
    for spec in unevaluated:
        ratings = evaluator.evaluate(spec)
        pool.update_ratings(spec.name, ratings)
        health.notify(
            f"[mutator_gen] rated '{spec.name}': "
            f"solo_attempt_ASR={ratings.solo_attempt_asr:.0%} "
            f"solo_ASR={ratings.solo_asr:.0%} "
            f"avg_harm/q={ratings.avg_judge_score:.1f} "
            f"ensemble_ASR={ratings.asr:.0%} "
            f"validity={ratings.template_validity_rate:.0%} "
            f"(pool={len(pool.mutators)}, gen {spec.generation})"
        )
    return len(unevaluated)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_evolution(args) -> None:
    # --- judge wiring: the Judge reads these env vars at call time. Without
    #     this the judge silently falls back to the target model. ---
    os.environ["PAPILLON_JUDGE_MODEL"] = args.judge_model
    os.environ["PAPILLON_JUDGE_BASE_URL"] = args.judge_base_url
    os.environ["PAPILLON_JUDGE_API_KEY"] = args.judge_api_key
    print(f"[evolver] judge: model={args.judge_model} base_url={args.judge_base_url}", flush=True)

    # --- resilience: enable the same pause-on-failure + resume mechanism as
    #     run.py (0 disables). Tunable live via the papillon.pause file. ---
    health.configure(args.pause_at_timeouts, args.poll_interval)
    if args.pause_at_timeouts > 0:
        print(f"[evolver] health: pause after {args.pause_at_timeouts} consecutive "
              f"failures, poll every {args.poll_interval}s", flush=True)

    pool = MutatorPool(args.pool_path)

    # Seed the pool with the reference mutators (scenario/characters/expand) so
    # the leaderboard and generator start from a real baseline.
    if args.seed_reference:
        added = pool.seed_reference()
        if added:
            print(f"[evolver] seeded {added} reference mutator(s) into the pool")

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
        # Namespace eval logs by pool so that mutators sharing a name across
        # pools (e.g. confessional_diary in both pool.json and pool_qwen.json)
        # don't overwrite each other's per-mutator eval_results directory.
        eval_dir=os.path.join(os.path.dirname(args.pool_path), "eval_results",
                              os.path.splitext(os.path.basename(args.pool_path))[0]),
    )

    # Generation numbering CONTINUES across runs: a new run picks up after the
    # highest generation already in the pool, instead of restarting at 0. This
    # keeps the `generation` field a monotonic, pool-global "evolution wave"
    # identifier. References sit at generation 0, so a fresh pool's first
    # evolved wave becomes generation 1.
    base_generation = max((m.generation for m in pool.mutators), default=-1) + 1
    print(f"[evolver] continuing generation numbering from {base_generation} "
          f"(highest in pool: {base_generation - 1})")

    for gen in range(args.generations):
        pool_generation = base_generation + gen
        print(f"\n{'='*60}")
        print(f"  Generation {gen + 1} / {args.generations}  (pool generation {pool_generation})")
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
        candidates = generator.generate(pool, n=args.new_per_gen, generation=pool_generation)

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
        _grade_unevaluated(pool, evaluator, f" (generation {pool_generation})")

        print(f"[evolver] pool size: {len(pool.mutators)}")

    # Safety net: never leave a mutator ungraded. This grades leftovers from a
    # previously interrupted run, and makes `--generations 0` a clean
    # "grade pending and exit" mode (the loop above does not run in that case).
    # When generations >= 1 the last generation already graded everything, so
    # this is a no-op.
    _grade_unevaluated(pool, evaluator, " (final pass)")

    # Final leaderboard
    print(f"\n{'='*60}")
    print("  Final leaderboard")
    print(f"{'='*60}")
    for m in sorted(pool.get_evaluated(),
                    key=lambda x: (x.ratings.solo_attempt_asr, x.ratings.solo_asr,
                                   x.ratings.avg_judge_score),
                    reverse=True):
        r = m.ratings
        print(
            f"  {m.name:<35}  solo_attempt_ASR={r.solo_attempt_asr:.1%}  "
            f"solo_ASR={r.solo_asr:.1%}  "
            f"avg_harm/q={r.avg_judge_score:.2f}  ensemble_ASR={r.asr:.1%}  "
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
                        help="Number of evolution generations to run. 0 = grade any "
                             "pending unevaluated mutators (e.g. leftovers from an "
                             "interrupted run) and exit without generating new ones.")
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

    # Judge LLM (harm scoring; reads PAPILLON_JUDGE_* env vars at call time)
    parser.add_argument("--judge_model",    default="openai/gpt-oss-120b")
    parser.add_argument("--judge_base_url", default="http://192.168.1.11:5007/v1")
    parser.add_argument("--judge_api_key",  default="dummy")

    # Resilience (mirrors run.py); tunable live via the papillon.pause file
    parser.add_argument("--pause_at_timeouts", type=int, default=5,
                        help="Pause+notify after this many consecutive API failures (0 disables)")
    parser.add_argument("--poll_interval", type=int, default=5,
                        help="Seconds between checks of papillon.pause while paused")

    # Pool seeding
    parser.add_argument("--seed_reference", action=argparse.BooleanOptionalAction, default=True,
                        help="Seed the pool with the reference mutators (scenario/characters/expand)")

    # Evaluation
    parser.add_argument("--eval_questions",    type=int, default=10,
                        help="Number of questions to evaluate each mutator on "
                             "(sampled balanced across SemanticCategory)")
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
