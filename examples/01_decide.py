"""Pattern 1, decide: several sources disagree about one figure; LIMINAL picks the one to believe."""
from _common import decide

result = decide({"claims": [
    {"quantity": "lagos_micro_enterprises", "value": 3224324, "source": "NBS/SMEDAN MSME survey", "source_type": "official"},
    {"quantity": "lagos_micro_enterprises", "value": 3200000, "source": "BusinessDay", "source_type": "news"},
    {"quantity": "lagos_micro_enterprises", "value": 11000000, "source": "a blog post", "source_type": "blog"},
]})
d = result["decisions"][0]
print(f"believe {d['value']:,.0f}  confidence {d['confidence']:.2f}  label {d['trust']}")
for c in d["candidates"]:
    print(f"  candidate {c['value']:>12,.0f}  p={c['probability']:.2f}  sources={[s.get('source') for s in c['supported_by']]}")
