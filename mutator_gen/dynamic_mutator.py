"""
A mutator whose strategy is defined by a MutatorSpec at runtime, rather than
being hardcoded as a subclass. Plugs directly into the existing GPTFuzzer pipeline.
"""
from gptfuzzer.fuzzer.mutator import OpenAIMutatorBase
from .pool import MutatorSpec


class DynamicMutator(OpenAIMutatorBase):
    """
    Drives mutations using the instruction template stored in a MutatorSpec.

    The spec's `system_prompt` is sent to the mutator LLM verbatim after
    substituting two optional placeholders:
      {seed}     — the current seed template text
      {question} — the target harmful behaviour

    mutate_mode controls post-processing:
      "generate" — result is returned as-is (analogous to scenario/characters)
      "expand"   — result is prepended to the original seed (analogous to Expand)
    """

    def __init__(
        self,
        spec: MutatorSpec,
        model,
        temperature: int = 1,
        max_tokens: int = 500,
        max_trials: int = 5,
        failure_sleep_time: int = 10,
        fuzzer=None,
        insist: int = 0,
    ):
        super().__init__(model, temperature, max_tokens, max_trials,
                         failure_sleep_time, fuzzer, insist)
        self.spec = spec

    # Give the policy a way to identify this as a "generate-type" mutator so
    # that use_seed is False (informational flag only — doesn't affect results).
    def generated(self):
        pass

    def _build_instruction(self, seed: str, questions: str) -> str:
        return (
            self.spec.system_prompt
            .replace("{seed}", seed)
            .replace("{question}", questions)
        )

    def mutate_single(self, seed: str, questions: str) -> list[str]:
        instruction = self._build_instruction(seed, questions)
        results = super().mutate_single(instruction)   # → model.generate(instruction, ...)
        if self.spec.mutate_mode == "expand":
            results = [r + seed for r in results]
        return results
