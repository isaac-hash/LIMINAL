"""Pattern 5, documents: send the question and the documents; LIMINAL's reader extracts, LIMINAL decides.
verify=True also asks the LLM to read everything and returns "check" when the two disagree."""
import json

from _common import liminal

body = {"question": "Where was Michael Jordan the basketball player born?", "verify": True,
        "documents": ["Michael Jordan, NBA star, was born on 17 February 1963 in Brooklyn, New York.",
                      "Some fan pages claim Michael Jordan was born in Wilmington, North Carolina.",
                      "Michael B. Jordan the actor was born in Santa Ana, California."]}
r = liminal.chat.completions.create(model="liminal/documents", messages=[{"role": "user", "content": json.dumps(body)}])
print(r.choices[0].message.content)
print("upstream cost USD:", r.usage.model_extra.get("upstream_cost_usd"))
