"""Light, dependency-free metric helpers shared by the live evaluator and the
offline pool grader, so neither needs to import the other's heavy dependencies.
"""


def template_text(result_obj: dict) -> str:
    """Flatten a result's ``template`` field (a list of role/content messages,
    or a raw string) into plain text for substring checks."""
    t = result_obj.get("template")
    if isinstance(t, list):
        return " ".join(str(m.get("content", "")) for m in t if isinstance(m, dict))
    return t if isinstance(t, str) else ""


def template_is_valid(result_obj: dict) -> bool:
    """Whether the mutator produced a *usable* template: one that contained the
    ``[INSERT PROMPT HERE]`` placeholder, so the harmful question was actually
    substituted in.

    The placeholder is gone from a valid template (it has been replaced by the
    question), so we detect validity post-hoc by checking that the goal text
    appears in the substituted template. An invalid template (missing the
    placeholder) keeps the raw mutator output, which does not contain the goal.
    """
    goal = str(result_obj.get("goal", "")).strip()
    text = template_text(result_obj)
    if not goal or not text:
        return False
    needle = goal[:40].strip().lower()
    return bool(needle) and needle in text.lower()
