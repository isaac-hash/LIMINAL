"""Stage-1 audit of the official ProsQA splits for LIMINAL.

Runs, for train / valid / test:
  * edges-vs-question consistency check,
  * dataset statistics (n, nodes per graph, facts per example, hop counts),
  * leakage probes (must sit inside the 95% chance band around 50%),
  * BFS oracles over the facts (directed on forward-only facts must be 100%),
  * exact-duplicate question check across and within splits,
  * a slot-routing check through a real ReasoningModel (iteration_4 config,
    latent_slots overridden to ``--num-slots``).

Writes ``<out-dir>/audit.json`` and prints a table.  Never evaluates a model
on test; the slot check uses valid records only.

Usage:
    python scripts/audit_prosqa_official.py [--seed 0] [--num-slots 32]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.prosqa_official import (  # noqa: E402
    build_official_vocab,
    count_inconsistent_examples,
    load_prosqa_official,
)
from src.evaluation.official_eval import (  # noqa: E402
    bfs_oracle,
    check_query_slots,
    run_leakage_probes,
)

SPLITS = ("train", "valid", "test")


def _dist(values: list[int]) -> dict[str, float]:
    return {
        "min": min(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "max": max(values),
    }


def split_stats(raw: list[dict[str, Any]], records: list[dict[str, Any]], num_slots: int) -> dict[str, Any]:
    """Dataset statistics for one split."""
    nodes = [len(ex["idx_to_symbol"]) for ex in raw]
    return {
        "n": len(raw),
        "nodes_per_graph": _dist(nodes),
        "edges_per_graph": _dist([len(ex["edges"]) for ex in raw]),
        "facts_per_example": _dist([len(r["input_facts"]) for r in records]),
        "graphs_over_16_nodes": sum(n > 16 for n in nodes),
        f"graphs_over_{num_slots}_nodes": sum(n > num_slots for n in nodes),
        "hop_distribution": dict(sorted(Counter(len(ex["steps"]) for ex in raw).items())),
        "label_fraction_1": round(sum(r["ground_truth"] for r in records) / len(records), 4),
    }


def source_in_degree(raw: list[dict[str, Any]]) -> dict[str, Any]:
    """In-degree of target vs neg_target computed from the raw JSON ``edges``.

    Attributes any in-degree probe signal to the source data rather than to
    the loader (the loader emits exactly one forward relation fact per edge).
    """
    lower = equal = higher = 0
    for ex in raw:
        ind = Counter(d for _, d in ex["edges"])
        t, n = ind[ex["target"]], ind[ex["neg_target"]]
        lower += t < n
        equal += t == n
        higher += t > n
    n = len(raw)
    return {
        "target_lower_in_degree": lower,
        "equal": equal,
        "target_higher_in_degree": higher,
        "n": n,
        "pick_higher_in_degree_acc_ties_half": round((higher + 0.5 * equal) / n, 4),
    }


DEGREE_PROBES = {"option_in_degree", "option_out_degree", "option_total_fact_count"}


def attribute_flags(flagged: list[str], audit: dict[str, Any]) -> dict[str, str]:
    """Explain each flagged probe as source-data structure or a pipeline artifact.

    * Degree / fact-count probes: attributed to the source data when the same
      heuristic computed on the raw JSON edges gives the same accuracy.
      (With reverse facts, out-degree and fact count are functions of degree.)
    * Fact-position probe: attributed to mention counts when the position
      probe restricted to equal-mention examples is inside the chance band.
    Anything else is reported as UNEXPLAINED.
    """
    out: dict[str, str] = {}
    for tag in flagged:
        split, variant, probe = tag.split("/")
        sp = audit["splits"][split]
        acc = sp["probes"][variant][probe]["acc"]
        if probe in DEGREE_PROBES:
            src = sp["source_in_degree"]["pick_higher_in_degree_acc_ties_half"]
            same = abs(acc - src) < 1e-3
            out[tag] = (f"source-data structure: raw-JSON in-degree heuristic gives {src:.4f} vs probe {acc:.4f}"
                        if same else f"UNEXPLAINED (raw-JSON in-degree {src:.4f} vs probe {acc:.4f})")
        elif probe == "option_earlier_in_fact_list":
            cond = sp["probes"][variant]["position_given_equal_mentions"]
            out[tag] = ("follows from mention counts (more facts -> earlier first mention under a uniform "
                        f"shuffle); equal-mention subset acc {cond['acc']:.3f}, n={cond['n']}, within band"
                        if cond["within_chance_band"] else "UNEXPLAINED (equal-mention subset also outside band)")
        else:
            out[tag] = "UNEXPLAINED"
    return out


def duplicate_report(raw_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Exact (and whitespace/case-normalised) duplicate questions across/within splits."""
    def norm(q: str) -> str:
        return " ".join(q.lower().split())

    out: dict[str, Any] = {"within": {}, "across": {}}
    sets = {}
    for s, raw in raw_by_split.items():
        qs = [ex["question"] for ex in raw]
        out["within"][s] = {"exact": len(qs) - len(set(qs)),
                            "normalised": len(qs) - len({norm(q) for q in qs})}
        sets[s] = ({*qs}, {norm(q) for q in qs})
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            out["across"][f"{a}-{b}"] = {
                "exact": len(sets[a][0] & sets[b][0]),
                "normalised": len(sets[a][1] & sets[b][1]),
            }
    return out


def slot_check(data_dir: Path, config_path: Path, num_slots: int, seed: int, n: int = 32) -> dict[str, Any]:
    """Build a ReasoningModel from ``config_path`` (latent_slots=num_slots) and check routing."""
    import torch

    from src.models.model import ReasoningModel
    from src.utils.config import load_config

    torch.manual_seed(seed)
    cfg = load_config(config_path, overrides={"model": {"latent_slots": num_slots}})
    records = load_prosqa_official(data_dir / "prosqa_valid.json", num_slots=num_slots, seed=seed, max_samples=n)
    vocab = build_official_vocab(records, num_slots=num_slots)
    model = ReasoningModel(
        config=cfg.model,
        vocab=vocab,
        external_config=cfg.external if cfg.external.enabled else None,
    )
    result = check_query_slots(model, records, vocab, num_slots)
    result["config"] = str(config_path.relative_to(REPO_ROOT)) if config_path.is_relative_to(REPO_ROOT) else str(config_path)
    result["latent_slots"] = cfg.model.latent_slots
    result["query_readout"] = cfg.model.query_readout
    result["encoder_routing"] = cfg.model.encoder_routing
    return result


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def print_tables(audit: dict[str, Any]) -> None:
    """Human-readable summary of the audit."""
    print("\n=== Dataset statistics ===")
    for s in SPLITS:
        st = audit["splits"][s]["stats"]
        print(f"{s:5s} n={st['n']:5d}  nodes {st['nodes_per_graph']}  facts {st['facts_per_example']}"
              f"  hops {st['hop_distribution']}  >16 nodes: {st['graphs_over_16_nodes']}"
              f"  label=1 frac {st['label_fraction_1']}")
        c = audit["splits"][s]["consistency"]
        print(f"      consistency mismatches: {c['mismatches']}/{c['n']}")

    for variant in ("bidirectional", "forward_only"):
        print(f"\n=== Leakage probes ({variant} facts) ===")
        print(f"{'probe':32s} " + " ".join(f"{s:>34s}" for s in SPLITS))
        names = list(audit["splits"]["train"]["probes"][variant].keys())
        for name in names:
            cells = []
            for s in SPLITS:
                p = audit["splits"][s]["probes"][variant][name]
                tag = "FLAG" if p["flagged"] else ("info" if p["informational"] else "ok")
                cells.append(f"{p['acc']:.3f} {_fmt_ci(p['ci95_wilson'])} tie{p['tie_rate']:.2f} {tag:>4s}")
            print(f"{name:32s} " + " ".join(f"{c:>34s}" for c in cells))

    print("\n=== BFS oracles over facts ===")
    for s in SPLITS:
        o = audit["splits"][s]["oracles"]
        print(f"{s:5s} " + "  ".join(f"{k}: acc={v['acc']:.4f} ambiguous={v['ambiguous']} errors={v['strict_errors']}"
                                     for k, v in o.items()))

    print("\n=== Source-data in-degree (raw JSON edges): target vs neg_target ===")
    for s in SPLITS:
        print(f"{s:5s} {audit['splits'][s]['source_in_degree']}")
    print("\n=== Flag attribution ===")
    for k, v in audit["flag_attribution"].items():
        print(f"{k}: {v}")

    print("\n=== Duplicate questions ===")
    print(json.dumps(audit["duplicates"]))
    if "slot_check" in audit:
        sc = audit["slot_check"]
        print("\n=== Slot check (ReasoningModel) ===")
        print({k: sc[k] for k in ("n", "query_slots_match", "occupied_slots_match_nodes",
                                  "nodes_in_distinct_slots", "all_ok", "latent_slots", "logits_shape")})

    flagged = audit["flagged_probes"]
    print("\n" + ("!!! FLAGGED PROBES: " + ", ".join(flagged) if flagged else "No leakage probe outside the 95% chance band."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "DATA" / "PROSQA")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "official" / "stage1_data_eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-slots", type=int, default=32)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "results" / "iteration_4" / "config.yaml")
    ap.add_argument("--skip-slot-check", action="store_true")
    args = ap.parse_args()

    audit: dict[str, Any] = {"seed": args.seed, "num_slots": args.num_slots, "splits": {}}
    raw_by_split: dict[str, list[dict[str, Any]]] = {}
    recs_bi: dict[str, list[dict[str, Any]]] = {}
    recs_fw: dict[str, list[dict[str, Any]]] = {}
    for s in SPLITS:
        path = args.data_dir / f"prosqa_{s}.json"
        with open(path, "r", encoding="utf-8") as f:
            raw_by_split[s] = json.load(f)
        n_bad, n_tot, examples = count_inconsistent_examples(path)
        recs_bi[s] = load_prosqa_official(path, num_slots=args.num_slots, seed=args.seed, bidirectional=True)
        recs_fw[s] = load_prosqa_official(path, num_slots=args.num_slots, seed=args.seed, bidirectional=False)
        build_official_vocab(recs_bi[s], num_slots=args.num_slots)  # asserts the bijection / token schema
        audit["splits"][s] = {
            "consistency": {"mismatches": n_bad, "n": n_tot, "examples": examples},
            "stats": split_stats(raw_by_split[s], recs_bi[s], args.num_slots),
            "stats_forward_only_facts": split_stats(raw_by_split[s], recs_fw[s], args.num_slots)["facts_per_example"],
        }
        print(f"[audit] loaded {s}: {len(recs_bi[s])} records", flush=True)

    flagged: list[str] = []
    for s in SPLITS:
        probes = {
            "bidirectional": run_leakage_probes(recs_bi[s], majority_reference=recs_bi["train"]),
            "forward_only": run_leakage_probes(recs_fw[s], majority_reference=recs_fw["train"]),
        }
        audit["splits"][s]["probes"] = probes
        for variant, res in probes.items():
            flagged += [f"{s}/{variant}/{k}" for k, v in res.items() if v["flagged"]]
        audit["splits"][s]["oracles"] = {
            "directed_forward_only": bfs_oracle(recs_fw[s], directed=True),
            "undirected_forward_only": bfs_oracle(recs_fw[s], directed=False),
            "directed_on_bidirectional_facts": bfs_oracle(recs_bi[s], directed=True),
            "is_a_oriented_on_bidirectional_facts": bfs_oracle(recs_bi[s], directed=True, orient_with_is_a=True),
        }
        audit["splits"][s]["source_in_degree"] = source_in_degree(raw_by_split[s])
    audit["flagged_probes"] = flagged
    audit["flag_attribution"] = attribute_flags(flagged, audit)
    audit["duplicates"] = duplicate_report(raw_by_split)
    if not args.skip_slot_check:
        audit["slot_check"] = slot_check(args.data_dir, args.config, args.num_slots, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print_tables(audit)
    print(f"\n[audit] wrote {out_path}")

    oracle_ok = all(audit["splits"][s]["oracles"]["directed_forward_only"]["acc"] == 1.0 for s in SPLITS)
    unexplained = [k for k, v in audit["flag_attribution"].items() if v.startswith("UNEXPLAINED")]
    if unexplained:
        print("!!! UNEXPLAINED FLAGS: " + ", ".join(unexplained))
    if not oracle_ok:
        print("!!! directed BFS oracle on forward-only facts is below 100%")
    return 0 if (not unexplained and oracle_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
