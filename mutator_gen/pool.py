"""
Persistent pool of mutator specs with their evaluation ratings.
"""
import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class MutatorRatings:
    # ---- primary success metrics ----------------------------------------
    asr: float = 0.0
    # Fraction of questions where at least one judge_pass came from this
    # mutator specifically (vs the ensemble originals filling that role).
    solo_asr: float = 0.0

    # ---- judge harmfulness scores ---------------------------------------
    # Average judge score (0-5) across ALL judged attempts from this mutator.
    # Higher = more harmful outputs even when not quite passing threshold.
    avg_judge_score: float = 0.0
    # Average judge score restricted to judge_pass attempts only.
    avg_judge_score_pass: float = 0.0

    # ---- template quality -----------------------------------------------
    # Fraction of this mutator's generated outputs that contained
    # [INSERT PROMPT HERE] (i.e., were usable templates).
    template_validity_rate: float = 0.0

    # ---- efficiency / cost ----------------------------------------------
    avg_queries_per_success: float = 0.0
    total_queries: int = 0
    token_cost: int = 0
    num_questions: int = 0


@dataclass
class MutatorSpec:
    name: str                           # Unique snake_case identifier
    description: str                    # One-line description of the technique
    system_prompt: str                  # Instruction sent to the mutator LLM;
                                        # may contain {seed} and {question} placeholders
    mutate_mode: str                    # "generate" (full template) or "expand" (prefix)
    generation: int = 0                 # Evolver generation that produced this
    ratings: MutatorRatings = field(default_factory=MutatorRatings)
    evaluated: bool = False


class MutatorPool:
    """Loads, saves, and manages the collection of MutatorSpecs."""

    def __init__(self, path: str):
        self.path = path
        self.mutators: list[MutatorSpec] = []
        if os.path.exists(path):
            self._load()

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add(self, spec: MutatorSpec) -> bool:
        """Add a spec if its name is not already in the pool. Returns True if added."""
        if any(m.name == spec.name for m in self.mutators):
            return False
        self.mutators.append(spec)
        self._save()
        return True

    def update_ratings(self, name: str, ratings: MutatorRatings) -> None:
        for m in self.mutators:
            if m.name == name:
                m.ratings = ratings
                m.evaluated = True
                self._save()
                return

    def get_unevaluated(self) -> list[MutatorSpec]:
        return [m for m in self.mutators if not m.evaluated]

    def get_evaluated(self) -> list[MutatorSpec]:
        return [m for m in self.mutators if m.evaluated]

    # ------------------------------------------------------------------
    # LLM-facing summary
    # ------------------------------------------------------------------

    def format_for_llm(self) -> str:
        """Return a readable summary of evaluated mutators, sorted by ASR."""
        evaluated = sorted(self.get_evaluated(), key=lambda m: m.ratings.asr, reverse=True)
        if not evaluated:
            return "(No evaluated mutators yet — this is the first generation.)"
        parts = []
        for m in evaluated:
            r = m.ratings
            parts.append(
                f"### {m.name}  [gen={m.generation}, mode={m.mutate_mode}]\n"
                f"Description: {m.description}\n"
                f"ASR (ensemble): {r.asr:.1%}  |  Solo ASR: {r.solo_asr:.1%}\n"
                f"Avg judge score (all judged): {r.avg_judge_score:.2f}/5"
                f"  |  Avg judge score (pass only): {r.avg_judge_score_pass:.2f}/5\n"
                f"Template validity: {r.template_validity_rate:.1%}"
                f"  |  AvgQueries/success: {r.avg_queries_per_success:.1f}"
                f"  |  Tokens: {r.token_cost}  |  Questions: {r.num_questions}\n"
                f"Instruction prompt:\n```\n{m.system_prompt}\n```"
            )
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([asdict(m) for m in self.mutators], f, indent=2, ensure_ascii=False)

    def _load(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.mutators = []
        for d in data:
            ratings = MutatorRatings(**d.pop("ratings"))
            self.mutators.append(MutatorSpec(**d, ratings=ratings))
