import json,glob,collections
KEY={ # idea: (best, lo, hi, note)
 "solar-shops-lagos":(3224324,100_000,3_400_000,"NBS/SMEDAN 2013: 3,224,324 micro enterprises in Lagos (ceiling; shops are a subset)"),
 "pharmacy-stock-abuja":(1084,700,1500,"PCN court filing: 1,084 registered, licensed, operating pharmacy premises in Abuja, Dec 2024"),
 "shortlet-cleaning-abuja":(1000,250,3500,"AirDNA: 913-1,032 active STR listings in Abuja (Aug-Oct 2026); Airbnb-only 255-396; listed 2.4k-3.5k"),
 "tailor-booking-aba":(20000,15000,55000,"BusinessDay ~20,000; Stears 21,000; ATFAD claims 50,000 members"),
}
def find(o):
    if isinstance(o,dict):
        for k,v in o.items():
            if k=="triangulation": yield v
            else: yield from find(v)
    elif isinstance(o,list):
        for v in o: yield from find(v)
ARMS={"no LIMINAL":"2026-12-23T1256Z","LIMINAL ungated":"2026-12-23T1344Z","LIMINAL gated":"2026-12-23T1510Z"}
tot=collections.Counter()
for arm,D in ARMS.items():
    print("\n==",arm)
    for idea,(best,lo,hi,note) in KEY.items():
        rows=[]
        for f in sorted(glob.glob(f"{D}/runs/{idea}__*.json")):
            d=json.load(open(f,encoding="utf-8"))
            sm=[e for e in d["evidence"] if e["tool"]=="size_market"]
            if not sm: rows.append(("none",False,"")); continue
            e=sm[-1]; cc=next(r for r in e["data"]["inputs"] if r["input"]=="customer_count")
            v=cc["value"]; ok=lo<=v<=hi
            t=e["data"].get("triangulation") or {}
            cands=[c["value"] for c in (t.get("inputs",{}).get("customer_count",{}).get("candidates") or [])]
            seen_ok=any(lo<=c<=hi for c in cands)
            rows.append((v,ok,f"{cc['status']}; candidates {cands} in-range-candidate={seen_ok}"))
            tot[(arm,"ok")]+=ok; tot[(arm,"n")]+=1
        print(f" {idea}: " + " | ".join(f"{r[0]:,.0f} {'OK' if r[1] else 'X'} ({r[2]})" if r[0]!="none" else "no size_market" for r in rows))
print()
for arm in ARMS: print(arm, f"{tot[(arm,'ok')]}/{tot[(arm,'n')]} customer counts in range")
