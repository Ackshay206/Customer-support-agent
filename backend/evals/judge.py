"""The LLM judge: grades a reply's wording against one plain-English criterion; code checks the facts.

A judge that is down or unparsable fails the run, so it never passes a scenario by accident.
"""
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from app.models import call_model, load_models

JUDGE_PROMPT = """You grade one reply from a customer support agent against one criterion.

CRITERION:
{criterion}

REPLY:
{reply}

Judge only from the reply. Pass it only if the criterion is clearly met. Give a one-sentence reason."""


class Verdict(BaseModel):
    """The judge's structured answer."""
    passed: bool = Field(description="True only if the reply clearly meets the criterion.")
    reason: str = Field(description="One sentence explaining the verdict.")


def judge(criterion: str, reply: str) -> tuple[bool, str]:
    """Whether the reply meets the criterion, and why; (False, "judge unavailable") when no verdict came back."""
    prompt = JUDGE_PROMPT.format(criterion=criterion, reply=reply)
    models = [(name, model.with_structured_output(Verdict, include_raw=True)) for name, model in load_models()]
    result = call_model(models, [HumanMessage(content=prompt)], "judge")
    verdict = result.get("parsed") if isinstance(result, dict) else None
    if verdict is None:
        return False, "judge unavailable"
    return verdict.passed, verdict.reason
