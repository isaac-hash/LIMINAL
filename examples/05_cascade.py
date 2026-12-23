"""Pattern 4, cascade/router: a cheap LLM and LIMINAL answer; if they agree, done; if not, pay a frontier model."""
import json

from _common import CHEAP, FRONTIER, liminal, llm

question = "Where was Michael Jordan the basketball player born?"
documents = ["Michael Jordan, NBA star, was born on 17 February 1963 in Brooklyn, New York.",
             "Some fan pages claim Michael Jordan was born in Wilmington, North Carolina.",
             "Michael B. Jordan the actor was born in Santa Ana, California.",
             "Jordan grew up in Wilmington but was born in Brooklyn."]


def ask(model: str) -> str:
    prompt = f"Question: {question}\n\n" + "\n".join(f"Document {i+1}: {d}" for i, d in enumerate(documents))
    prompt += "\n\nAnswer with the place only."
    return llm.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                       max_tokens=2000).choices[0].message.content.strip()


cheap = ask(CHEAP)
lim = liminal.chat.completions.create(model="liminal/documents", messages=[{"role": "user", "content": json.dumps(
    {"question": question, "documents": documents})}]).model_extra["liminal"]["answers"]
# The rule we benchmarked: agree only if LIMINAL gives the same SET of answers as the cheap model. LIMINAL can
# return several answers when the documents support different ones; then the question goes to the frontier model.
same = lambda a, b: a.lower() in b.lower() or b.lower() in a.lower()  # noqa: E731
agree = len(lim) == 1 and same(lim[0], cheap)
answer = cheap if agree else ask(FRONTIER)
print(f"cheap: {cheap!r}  LIMINAL: {lim}  -> {'agree, answered cheaply' if agree else 'disagree, escalated'}: {answer!r}")
