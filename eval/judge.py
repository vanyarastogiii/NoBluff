"""LLM-as-judge for answers that can't be checked by exact facts (e.g. Stack Overflow questions).

A judge is itself a model that can be wrong, so `python -m eval.judge_agreement`
lets you grade a sample by hand and reports how often you and the judge agree.
Put that number in your README next to the judged accuracy.
"""
from __future__ import annotations

JUDGE_PROMPT = """You grade answers to scikit-learn questions.
You get a question, a reference answer written by an expert (for example the accepted Stack Overflow answer), optionally its key point, and a candidate answer.
The candidate is CORRECT if it gives the same solution or key facts as the reference and contains nothing that contradicts it. Extra correct detail is fine. Ignore citation markers like [1]. If the candidate refuses or says it doesn't know, it is INCORRECT.
Reply with exactly one word: CORRECT or INCORRECT."""


def judge(llm, question: str, reference: str, candidate: str, key_point: str = "") -> bool:
    ref = " ".join(reference.split()[:500])
    msg = f"Question:\n{question}\n\nReference answer:\n{ref}\n\n"
    if key_point:
        msg += f"Key point of the reference: {key_point}\n\n"
    msg += f"Candidate answer:\n{candidate}"
    verdict = llm.chat([{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": msg}], max_tokens=5)
    return verdict.strip().upper().startswith("CORRECT")
