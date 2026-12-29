"""Dev probe: can grayson-1 separate BAF fraud at all, given the TRUE values? Plain state vs state + field meanings
(from the BAF datasheet), and the question worded for account-opening fraud. Dev sample only."""
import json, os, sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fraud_state_test as F
MEANING = {
 "income": "annual income of the applicant, as a quantile (0.1 lowest - 0.9 highest)",
 "name_email_similarity": "similarity between the email address and the applicant's name (0-1, higher = more similar)",
 "prev_address_months_count": "months at the previous registered address (-1 = missing)",
 "current_address_months_count": "months at the current registered address (-1 = missing)",
 "customer_age": "applicant's age, in decades",
 "days_since_request": "days between the application and now",
 "intended_balcon_amount": "initial amount transferred into the new account",
 "payment_type": "credit payment plan type (anonymised)",
 "zip_count_4w": "number of applications from the same postcode in the last 4 weeks",
 "velocity_6h": "average applications per hour in the last 6 hours", "velocity_24h": "average applications per hour in the last 24 hours",
 "velocity_4w": "average applications per hour in the last 4 weeks",
 "bank_branch_count_8w": "applications at the selected bank branch in the last 8 weeks",
 "date_of_birth_distinct_emails_4w": "distinct emails used by applicants with the same date of birth in the last 4 weeks",
 "employment_status": "employment status (anonymised category)", "credit_risk_score": "internal credit risk score (higher = riskier)",
 "email_is_free": "1 if the email is from a free provider", "housing_status": "residential status (anonymised category)",
 "phone_home_valid": "1 if the home phone number is valid", "phone_mobile_valid": "1 if the mobile number is valid",
 "bank_months_count": "age of a previous account at this bank in months (-1 = none)", "has_other_cards": "1 if the applicant has other cards with the bank",
 "proposed_credit_limit": "credit limit proposed for the applicant", "foreign_request": "1 if the request came from a different country than the bank's",
 "source": "online source of the application: INTERNET or TELEAPP", "session_length_in_minutes": "length of the user session on the bank's website",
 "device_os": "operating system of the device used", "keep_alive_session": "1 if the user kept the session logged in",
 "device_distinct_emails_8w": "distinct emails used from the same device in the last 8 weeks",
 "device_fraud_count": "number of fraudulent applications from the same device"}
Q = {"fraud": {"type": "noul", "instructions": "This is an online bank account opening application. Is it an attempt to open an account fraudulently (identity theft or a synthetic identity)?"}}
key = F.env_key(); rows = F.sample("dev", 75, 225)
def ask(state):
    body = json.dumps({"model": "grayson-1", "state": state, "questions": Q}, sort_keys=True)
    f = F.CACHE / f"p_{hashlib.sha1(body.encode()).hexdigest()[:20]}.json"
    if f.exists(): return json.loads(f.read_text())["p"]
    old = F.QUESTION; F.QUESTION = Q
    try:
        v = F.grayson(state, key)    # caches under its own name too
    finally:
        F.QUESTION = old
    f.write_text(json.dumps(v)); return v["p"]
arms = {"plain": lambda r: {k: v for k, v in r.items() if k not in ("fraud_bool", "month")},
        "with_meanings": lambda r: {"application": {k: v for k, v in r.items() if k not in ("fraud_bool", "month")},
                                    "field_meanings": MEANING}}
t0 = time.time(); res = {}
with ThreadPoolExecutor(24) as pool:
    futs = {pool.submit(ask, fn(r)): (arm, i) for arm, fn in arms.items() for i, r in enumerate(rows)}
    for fu in as_completed(futs):
        res[futs[fu]] = fu.result()
        if time.time() - t0 > 160: print(f"[pause] {len(res)}/{len(futs)}"); os._exit(0)
y = [int(r["fraud_bool"]) for r in rows]
for arm in arms:
    pos = [res[(arm, i)] for i in range(len(rows)) if y[i]]; neg = [res[(arm, i)] for i in range(len(rows)) if not y[i]]
    print(arm, "AUC", round(F.auc(pos, neg), 3), "recall@5%FPR", round(F.recall_at_fpr(pos, neg), 3),
          "mean p fraud/genuine", round(sum(pos)/len(pos), 3), round(sum(neg)/len(neg), 3))
