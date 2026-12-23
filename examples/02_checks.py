"""Worked example with checks: an invoice's line items must add up to its total, and a market size must equal
customers x share x spend. A check is a constraint LIMINAL uses to decide which conflicting figures fit together."""
from _common import decide

# A. Three-way match: the invoice and the delivery note disagree about two line items; the PO total settles it.
result = decide({
    "quantities": [{"id": "cement_ngn", "label": "cement line"}, {"id": "rods_ngn", "label": "iron rods line"}],
    "claims": [
        {"quantity": "cement_ngn", "value": 1250000, "source": "supplier invoice INV-88", "source_type": "invoice"},
        {"quantity": "cement_ngn", "value": 1520000, "source": "delivery note DN-41 (handwritten)", "source_type": "company"},
        {"quantity": "rods_ngn", "value": 2300000, "source": "supplier invoice INV-88", "source_type": "invoice"},
        {"quantity": "rods_ngn", "value": 2030000, "source": "delivery note DN-41 (handwritten)", "source_type": "company"},
    ],
    "checks": [{"kind": "sum", "quantities": ["cement_ngn", "rods_ngn"], "value": 3550000,
                "source": "purchase order PO-12 total", "source_type": "filing"}],
})
for d in result["decisions"]:
    print(f"{d['quantity']}: {d['value']:,.0f} ({d['trust']}, {d['confidence']:.2f}); other candidates "
          f"{[c['value'] for c in d['candidates'] if c['value'] != d['value']]}")

# B. Market size: two customer counts disagree; a published market total (product check) picks the consistent one.
# `scale` multiplies the product before comparing (here: the total is in naira, inputs are count x share x naira).
result = decide({
    "claims": [
        {"quantity": "customers", "value": 3329156, "source": "SMEDAN/NBS", "source_type": "news"},
        {"quantity": "customers", "value": 11000000, "source": "industry blog", "source_type": "news"},
        {"quantity": "share", "value": 0.5, "source": "survey", "source_type": "survey"},
        {"quantity": "spend_ngn", "value": 300000, "source": "price scan", "source_type": "marketplace"},
    ],
    "checks": [{"kind": "product", "quantities": ["customers", "share", "spend_ngn"], "value": 499000000000,
                "tolerance": 0.02, "source": "published market report", "source_type": "research"}],
})
cust = next(d for d in result["decisions"] if d["quantity"] == "customers")
print(f"customers: {cust['value']:,.0f} ({cust['trust']}, {cust['confidence']:.2f})")
