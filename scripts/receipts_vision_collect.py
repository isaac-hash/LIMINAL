"""Different kinds of reader for the CORD receipts (SUMMARY BP): three vision models reading the receipt IMAGE, and an
OCR route (Tesseract 4.1 on the image, then DeepSeek V4.1 Flash extracting from the OCR text). The five text agents of
BK read CORD's own word annotations; these readers see different inputs, so their mistakes should differ.
Resumable; exit 3 = more to do.   python scripts/receipts_vision_collect.py [--phase ocr|read] [--budget 150]"""
import argparse, base64, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import orchestrate_collect as O, receipts_collect as R

IMG = ROOT / "data/cord/img"; OCR = ROOT / "data/cord/ocr"; CACHE = R.CACHE
VISION = ["google/gemma-4-26b-a4b-it", "deepseek/deepseek-v4.1-flash-1214", "tencent/hy4-flash"]
OCR_READER = "deepseek/deepseek-v4.1-flash-1214"
VPROMPT = R.PROMPT.split("\n\nReceipt:")[0].replace("Read this shop receipt (OCR text;", "Read this shop receipt image (")
READERS = [f"vision:{m}" for m in VISION] + [f"ocr:{OCR_READER}"]


def key(reader, rid):
    return CACHE / f"{reader.replace('/', '_').replace(':', '-')}__{rid}.json"


def ocr_one(rid):
    f = OCR / f"{rid}.txt"
    if not f.exists():
        t = subprocess.run(["tesseract", str(IMG / f"{rid}.jpg"), "-", "--psm", "6"], capture_output=True, text=True, timeout=60, env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
        tmp = f.with_suffix(".tmp"); tmp.write_text(t); tmp.replace(f)


def call(reader, rid):
    kind, m = reader.split(":", 1)
    if kind == "vision":
        b64 = base64.b64encode((IMG / f"{rid}.jpg").read_bytes()).decode()
        msg = [{"role": "user", "content": [{"type": "text", "text": VPROMPT},
                                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]
    else:
        msg = [{"role": "user", "content": R.PROMPT.replace("{t}", (OCR / f"{rid}.txt").read_text())}]
    return O.chat(m, msg, 1500)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", default="read"); ap.add_argument("--budget", type=float, default=150)
    a = ap.parse_args(); O.load_env(); t0 = time.time(); rids = [r["id"] for r in R.receipts()]
    if a.phase == "ocr":
        OCR.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rids if not (OCR / f"{r}.txt").exists()]
        for i in range(0, len(todo), 4):                 # 4 at a time, stop on the budget between groups
            if time.time() - t0 > a.budget: break
            with ThreadPoolExecutor(4) as ex: list(ex.map(ocr_one, todo[i:i + 4]))
        left = sum(not (OCR / f"{r}.txt").exists() for r in rids); print("ocr left", left); sys.exit(3 if left else 0)
    jobs = [(rd, r) for r in rids for rd in READERS if not key(rd, r).exists() and (rd.startswith("vision") or (OCR / f"{r}.txt").exists())]
    print(len(jobs), "calls to do", flush=True); done = 0
    with ThreadPoolExecutor(16) as ex:
        futs = {}; it = iter(jobs)
        def submit():
            j = next(it, None)
            if j and time.time() - t0 < a.budget - 70: futs[ex.submit(call, *j)] = j
        for _ in range(32): submit()
        while futs:
            for fu in as_completed(list(futs)):
                j = futs.pop(fu); r = fu.result()
                if r["text"]: O.write(key(*j), r); done += 1
                submit(); break
    print(f"done {done}, left {len(jobs) - done}, {time.time() - t0:.0f}s"); sys.exit(3 if len(jobs) - done else 0)


if __name__ == "__main__":
    main()
