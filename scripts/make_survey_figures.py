"""Figures for the expert-evaluation survey (docs/survey/figures/). Every number comes from committed result files,
except Figure 6, which runs the frozen Stage 4e model on one official VALID question (never test).

Usage: python scripts/make_survey_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
R = REPO / "results" / "official"
OUT = REPO / "docs" / "survey" / "figures"

# dataviz reference palette (light mode), categorical slots in fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"
INK, INK2, GRID, SURF, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a3a29c"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
})


def title(fig, n: int, text: str, sub: str | None = None) -> None:
    fig.suptitle(f"Figure {n}. {text}", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.905, sub, ha="left", fontsize=9.5, color=INK2)


def foot(fig, text: str) -> None:
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8.5, color=INK2)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


def load(rel: str) -> list[dict]:
    return json.loads((R / rel).read_text())["results"]


def cell(rows, run_key: str, hops: int, steps) -> list[float]:
    return [r["acc"] for r in rows if run_key in r["run"] and r["hops"] == hops and str(r["steps"]) == str(steps)]


# ---------------------------------------------------------------- Figure 1: architecture
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_axis_off()
    ax.grid(False)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)

    def box(x, y, w, h, text, fill="#e8f1fc", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=INK, wrap=True)

    def arrow(x0, y0, x1, y1, text=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, text, ha="center", fontsize=8.5, color=INK2)

    ax.text(0.1, 4.75, "Stage 4e core (one graph, given facts)", fontsize=10.5, fontweight="bold", color=INK)
    box(0.1, 3.3, 1.9, 1.1, "Parsed facts\n'every A is a B'\n+ question")
    box(2.5, 3.3, 1.9, 1.1, "Encoder\none slot per entity\n(32 x 64-dim)")
    box(4.9, 3.3, 2.3, 1.1, "Message passing x T\nsame weights every step\nmax over neighbours, GRU")
    box(7.7, 3.3, 1.5, 1.1, "Readout\nroot, option A,\noption B")
    box(9.6, 3.3, 1.2, 1.1, "Answer\nA or B", fill="#e3f4ec", edge=AQUA)
    arrow(2.0, 3.85, 2.5, 3.85)
    arrow(4.4, 3.85, 4.9, 3.85)
    arrow(7.2, 3.85, 7.7, 3.85)
    arrow(9.2, 3.85, 9.6, 3.85)
    ax.annotate("", xy=(5.4, 4.4), xytext=(6.7, 4.4),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, connectionstyle="arc3,rad=0.6"))
    ax.text(6.05, 4.78, "repeat T times", ha="center", fontsize=8.5, color=INK2)
    box(4.9, 2.0, 2.3, 0.55, "edges taken from the facts", fill="#f4f3ef", edge=MUTED)
    arrow(6.05, 2.55, 6.05, 3.3)
    box(2.5, 2.0, 1.9, 0.55, "reach probe (training)", fill="#f4f3ef", edge=MUTED)

    ax.text(0.1, 1.45, "Stage 7 adds (graph split into pages)", fontsize=10.5, fontweight="bold", color=INK)
    box(0.1, 0.2, 2.4, 0.95, "Page t facts\n(one page fits in the slots)", fill="#fdf0ea", edge=ORANGE)
    box(3.0, 0.2, 2.4, 0.95, "Core above,\nlearned halting:\nstop when done", fill="#fdf0ea", edge=ORANGE)
    box(5.9, 0.2, 2.4, 0.95, "Learned write gate:\nstore at most 4 records\n(key, payload)", fill="#fdf0ea", edge=ORANGE)
    box(8.8, 0.2, 2.0, 0.95, "Key-addressed store\nread back on\nlater pages", fill="#fdf0ea", edge=ORANGE)
    arrow(2.5, 0.68, 3.0, 0.68)
    arrow(5.4, 0.68, 5.9, 0.68)
    arrow(8.3, 0.68, 8.8, 0.68)
    ax.annotate("", xy=(4.2, 1.15), xytext=(9.8, 1.15),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2, connectionstyle="arc3,rad=0.25"))
    ax.text(7.0, 1.55, "next page reads its entities' records", ha="center", fontsize=8.5, color=INK2)
    title(fig, 1, "LIMINAL architecture", "Stage 4e: about 70,000 parameters. Stage 7: about 76,000. Inputs are parsed facts, not text.")
    save(fig, "fig1_architecture.png")


# ---------------------------------------------------------------- Figure 2: official test
def fig_official() -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.42, right=0.95, top=0.80, bottom=0.2)
    rows = [  # label, value, kind
        ("LIMINAL 4e (3 seeds: 500/500 each)", 1.000, "this"),
        ("GIN-max baseline (3 seeds: 500/500 each)", 1.000, "base"),
        ("Breadth-first search over the facts", 1.000, "base"),
        ("Transformer without edges (3 seeds)", 0.672, "base"),
        ("Coconut, GPT-2, reads text (published)", 0.970, "pub"),
    ]
    y = np.arange(len(rows))[::-1]
    col = {"this": BLUE, "base": MUTED, "pub": ORANGE}
    for yi, (lab, v, k) in zip(y, rows):
        ax.barh(yi, v, height=0.56, color=col[k], hatch="//" if k == "pub" else None, edgecolor=SURF, lw=0)
        ax.text(v + 0.01, yi, f"{v:.0%}" if k != "pub" else "97.0% ± 0.3", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(0.51, 4.45, "chance", ha="left", fontsize=8.5, color=INK2)
    ax.set_xlabel("Accuracy on the official ProsQA test (500 questions)")
    title(fig, 2, "Accuracy on official ProsQA", "LIMINAL, GIN-max and search read the same parsed facts. Coconut reads the text; its number is from its paper, not run here.")
    foot(fig, "Sources: results/official/stage4_harder (4e), stage5_baselines (GIN-max B5, transformer B7: 0.668-0.676); Hao et al. (2024), Table 1.")
    save(fig, "fig2_official_test.png")


# ---------------------------------------------------------------- Figure 3: depth
def fig_depth() -> None:
    e4 = json.loads((R / "stage4_harder/stage4e_reach_stress_results.json").read_text())
    s5 = load("stage5_baselines/stage5_ood_results.json")
    hops = [8, 14, 24, 32, 48]
    series = [("LIMINAL 4e (with reach probe)", e4, "reach_seed", BLUE, "o"),
              ("GIN-max with the same probe (B5)", s5, "_B5_", ORANGE, "s"),
              ("GIN-max, answers only (B4)", s5, "_B4_", MUTED, "^")]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.80, bottom=0.24)
    xs = np.arange(len(hops))
    for k, (lab, rows, key, c, m) in enumerate(series):
        per = [cell(rows, key, h, h) for h in hops]
        x = xs + (k - 1) * 0.22
        ax.plot(x, [np.mean(a) for a in per], color=c, lw=2, label=f"{lab}: mean")
        for xi, a in zip(x, per):
            ax.scatter([xi] * len(a), a, color=c, marker=m, s=42, edgecolor=SURF, lw=1.5, zorder=3)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(len(hops) - 0.6, 0.51, "chance", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax.set_xticks(xs, [f"{h}\n({n} nodes)" for h, n in zip(hops, [32, 32, 64, 96, 128])])
    ax.set_ylim(0.0, 1.06)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Proof length in hops (graph size). Official ProsQA questions have 3-6 hops.")
    ax.set_ylabel("Accuracy (dots = seeds; line = mean)")
    ax.legend(loc="lower left", fontsize=9.5)
    title(fig, 3, "Longer proofs than seen in training, with exactly enough steps",
          "Steps T = number of hops. With twice as many steps, all three reach 100% on every seed (not shown).")
    foot(fig, "Sources: stage4_harder/stage4e_reach_stress_results.json; stage5_baselines/stage5_ood_results.json (group S).\n"
              "Synthetic graphs, 300 questions per point.")
    save(fig, "fig3_depth.png")


# ---------------------------------------------------------------- Figure 4: accuracy vs steps (compute)
def fig_steps() -> None:
    rows = load("stage4_harder/stage4e_reach_ood_results.json") + json.loads(
        (R / "stage4_harder/stage4e_reach_stress_results.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.80, bottom=0.2)
    for (h, c, m) in [(8, AQUA, "o"), (14, BLUE, "s"), (24, VIOLET, "D")]:
        steps = sorted({int(r["steps"]) for r in rows if r["hops"] == h and "reach_seed" in r["run"]})
        mean, lo, hi = [], [], []
        for t in steps:
            a = [r["acc"] for r in rows if r["hops"] == h and int(r["steps"]) == t and "reach_seed" in r["run"]]
            mean.append(np.mean(a))
            lo.append(np.mean(a) - min(a))
            hi.append(max(a) - np.mean(a))
        ax.errorbar(steps, mean, yerr=[lo, hi], color=c, marker=m, ms=7, lw=2, capsize=3, label=f"{h}-hop questions")
        ax.axvline(h, color=c, lw=0.8, ls="--", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 12, 16, 24, 32, 48, 72, 128], ["8", "12", "16", "24", "32", "48", "72", "128"])
    ax.minorticks_off()
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(0.3, 1.05)
    ax.set_xlabel("Message-passing steps T at inference (log scale). Dashed line: T = proof length.")
    ax.set_ylabel("Accuracy (mean of 3 seeds)")
    ax.legend(loc="lower right", fontsize=9.5)
    title(fig, 4, "Accuracy against compute (reasoning steps)",
          "LIMINAL 4e: chance until T reaches the proof length, exact from then on, and still exact at T = 128.")
    foot(fig, "Sources: results/official/stage4_harder/stage4e_reach_ood_results.json and stage4e_reach_stress_results.json; 300 questions per point.")
    save(fig, "fig4_accuracy_vs_steps.png")


# ---------------------------------------------------------------- Figure 5: Stage 7 test
def fig_stage7() -> None:
    cells = ["Standard\n(2-4 pages)", "8 pages", "16 pages", "32-page\nchain", "Depth 12\n(4 pages)"]
    fam = [  # from stage7_workspace/SUMMARY.md, 7D.4 test table (3 seeds, mean)
        ("LIMINAL + store", [0.999, 0.981, 0.939, 0.997, 0.970], BLUE),
        ("GIN-max + store", [0.999, 0.980, 0.940, 0.996, 0.841], ORANGE),
        ("Carry last page only", [0.966, 0.781, 0.583, 0.988, 0.923], AQUA),
        ("No store", [0.685, 0.574, 0.538, 0.514, 0.638], MUTED),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.2)
    x = np.arange(len(cells))
    w = 0.2
    for k, (lab, v, c) in enumerate(fam):
        ax.bar(x + (k - 1.5) * w, v, width=w * 0.92, color=c, label=lab, edgecolor=SURF, lw=0)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(x, cells)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test accuracy (mean of 3 seeds)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    title(fig, 5, "Reasoning over a graph split into pages (Stage 7, test)",
          "LIMINAL and GIN-max tie except at depth 12 (0.970 vs 0.841; GIN seeds 0.66-0.96). The depth lead is mostly from learned halting.")
    foot(fig, "Source: results/official/stage7_workspace/SUMMARY.md (7D test table, 7E). One graph with all facts and no store scores 1.000 on every cell.")
    save(fig, "fig5_stage7_store.png")


# ---------------------------------------------------------------- Figure 6: reachability heatmap (frozen model, valid)
def fig_heatmap() -> None:
    import torch
    from scripts.train_official import make_loader, reverse_relation_facts
    from src.data.prosqa_official import load_prosqa_official
    from src.models.frozen import load_frozen

    T = 8
    model, vocab, _ = load_frozen("liminal-4e-reach-s1", reasoning_steps=T)
    recs = reverse_relation_facts(load_prosqa_official(REPO / "DATA/PROSQA/prosqa_valid.json", num_slots=32, seed=0,
                                                       bidirectional=False))
    best = None
    with torch.no_grad():
        for b in make_loader(recs, vocab, 64, False):
            logits, info = model(b["facts"], b["fact_mask"])
            root, o0, o1 = model._query_slots(b["facts"], b["fact_mask"])
            tgt, node = model.reach_targets(info["E_0"], root, T)
            p = torch.sigmoid(model.reach_head(torch.stack(info["V_steps"])).squeeze(-1))   # [T, B, N]
            for i in range(len(root)):
                first = torch.where(tgt[:, i].any(0), tgt[:, i].argmax(0).float(), torch.tensor(99.0))
                d_opts = [float(first[o0[i]]), float(first[o1[i]])]
                depth = min(d_opts)
                if 3 <= depth < 99 and (best is None or depth > best[0]):
                    best = (depth, p[:, i].numpy(), first.numpy(), node[i].numpy(), int(root[i]), int(o0[i]), int(o1[i]),
                            int(logits[i].argmax()), int(b["label"][i]))
            if best and best[0] >= 5:
                break
    depth, prob, first, node, r, a, c, pred, lab = best
    slots = [s for s in range(len(node)) if node[s]]
    order = sorted(slots, key=lambda s: (first[s] if s != r else -1, s))
    names = []
    for s in order:
        tag = "root" if s == r else ("option A" if s == a else ("option B" if s == c else ""))
        hop = "not reached" if first[s] >= 99 and s != r else ("start" if s == r else f"{int(first[s]) + 1} hop{'s' if first[s] else ''}")
        names.append(f"{tag + ': ' if tag else ''}{hop}")
    data = np.concatenate([np.where(np.arange(len(node)) == r, 1.0, 0.0)[order][:, None], prob[:, order].T], 1)
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(order) + 1.9))
    fig.subplots_adjust(left=0.24, right=0.9, top=1 - 1.1 / (0.28 * len(order) + 1.9), bottom=0.6 / (0.28 * len(order) + 1.9))
    im = ax.imshow(data, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"]), vmin=0, vmax=1)
    ax.grid(False)
    ax.set_yticks(range(len(order)), names, fontsize=8)
    ax.set_xticks(range(T + 1), ["0"] + [str(t) for t in range(1, T + 1)])
    ax.set_xlabel("Reasoning step")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("probe: reached from root", fontsize=9)
    ans = "A" if lab == 0 else "B"
    title(fig, 6, "What the model holds at each step (one validation question)",
          f"Rows: entities, by hops from the root. Correct answer: option {ans}; model answer: option {'A' if pred == 0 else 'B'}.")
    print(f"fig6: depth {depth + 1:.0f} hops, {len(order)} entities, pred {pred}, label {lab}")
    save(fig, "fig6_reach_heatmap.png")


# ---------------------------------------------------------------- Figure 7: store tests
def fig_store_tests() -> None:
    tests = [("Intact store", 1.000), ("Store emptied before reading", 0.507), ("Store of another episode", 0.508),
             ("Right keys, other episode's contents", 0.527), ("Record order shuffled", 1.000),
             ("Key-swap of the record the answer needs", 0.000)]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.38, right=0.95, top=0.80, bottom=0.18)
    y = np.arange(len(tests))[::-1]
    for yi, (lab, v) in zip(y, tests):
        ax.barh(yi, v, height=0.56, color=BLUE if v > 0.9 else (MUTED if v > 0.2 else ORANGE), edgecolor=SURF, lw=0)
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [t[0] for t in tests])
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy on questions that need an earlier page (validation)")
    title(fig, 7, "Does the model really use its store?",
          "Damaging the store drops accuracy to chance; swapping one record's key flips every answer (0%).")
    foot(fig, "Source: results/official/stage7_workspace/SUMMARY.md, 7A workspace tests (LIMINAL, valid; K = 8 pages gives the same pattern).")
    save(fig, "fig7_store_tests.png")


# ---------------------------------------------------------------- Figure 8: radar (accuracy profile)
def fig_radar() -> None:
    s5 = load("stage5_baselines/stage5_ood_results.json")
    e4 = load("stage4_harder/stage4e_reach_ood_results.json")
    st = json.loads((R / "stage4_harder/stage4e_reach_stress_results.json").read_text())
    m = lambda a: float(np.mean(a))  # noqa: E731

    def c(rows, key, g, h, nodes, steps):
        return m([r["acc"] for r in rows if key in r["run"] and r.get("group", g) == g and r["hops"] == h
                  and r["nodes"] == nodes and str(r["steps"]) == str(steps)])
    axes = ["Official ProsQA\ntest", "Bigger graphs\n(128 nodes)", "Longer proofs\n(24 hops)", "Longer proofs\n(48 hops)",
            "Paged:\n16 pages", "Paged:\ndepth 12"]
    data = [  # 3-seed means; sources in the footnote
        ("LIMINAL", [1.0, c(e4, "reach_seed", "C", 6, 128, 8), c(st, "reach_seed", "S", 24, 64, 24),
                     c(st, "reach_seed", "S", 48, 128, 48), 0.939, 0.970], BLUE, "o", "-"),
        ("GIN-max (same probe)", [1.0, c(s5, "_B5_", "C", 6, 128, 8), c(s5, "_B5_", "S", 24, 64, 24),
                                  c(s5, "_B5_", "S", 48, 128, 48), 0.940, 0.841], ORANGE, "s", "-"),
        ("Transformer baselines*", [0.672, c(s5, "_B7_", "C", 6, 128, "fixed"), c(s5, "_B7_", "E", 24, 64, "fixed"),
                                    c(s5, "_B7_", "S", 48, 128, "fixed"), 0.644, 0.502], MUTED, "^", "--"),
    ]
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    fig = plt.figure(figsize=(9, 8.2))
    ax = fig.add_axes([0.16, 0.21, 0.56, 0.58], polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["50%", "60%", "70%", "80%", "90%", "100%"], fontsize=8.5, color=INK2)
    ax.set_rlabel_position(90 / len(axes))
    ax.set_xticks(ang, axes, fontsize=10, color=INK)
    ax.tick_params(axis="x", pad=30)
    ax.spines["polar"].set_color(GRID)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(th, [0.5] * 200, color=INK2, lw=1, ls=":")
    for lab, v, col, mk, ls in data:
        print("fig8", lab, [round(x, 3) for x in v])
        vv = v + v[:1]
        aa = ang + ang[:1]
        ax.plot(aa, vv, color=col, lw=2, ls=ls, marker=mk, ms=6, label=lab)
        ax.fill(aa, vv, color=col, alpha=0.08)
    fig.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=9.5)
    fig.text(0.79, 0.52, "dotted ring:\nchance (50%)", fontsize=8.5, color=INK2)
    title(fig, 8, "Accuracy profile across the tests (mean of 3 seeds)",
          "Radius starts at 40% so differences are visible. Longer proofs: steps = hops.")
    foot(fig, "* Official, bigger graphs, longer proofs: transformer without edges (Stage 5, B7). Paged: transformer with an edge mask\n"
              "  and the probe (Stage 7). Coconut is not shown: only its official-test number exists (97.0%, reads text).\n"
              "Sources: stage4_harder (4e grid, stress), stage5_baselines (B5, B7), stage7_workspace/SUMMARY.md 7D test table.")
    save(fig, "fig8_radar.png")


# ---------------------------------------------------------------- Figure 9: worked example (optional explainer)
def fig_explainer() -> None:
    pos = {"Tom": (0.0, 1.0), "wumpus": (1.3, 1.6), "lempus": (1.3, 0.4), "yumpus": (2.6, 1.6), "zorpus": (3.9, 1.6),
           "gorpus": (2.6, 0.4), "bompus": (3.9, 0.4)}
    edges = [("Tom", "wumpus"), ("Tom", "lempus"), ("wumpus", "yumpus"), ("yumpus", "zorpus"), ("gorpus", "bompus")]
    reached = [{"Tom"}, {"Tom", "wumpus", "lempus"}, {"Tom", "wumpus", "lempus", "yumpus"},
               {"Tom", "wumpus", "lempus", "yumpus", "zorpus"}]
    fig = plt.figure(figsize=(12, 6.6))
    fig.text(0.01, 0.875, 'Question: "Tom is a wumpus. Every wumpus is a yumpus. Every yumpus is a zorpus. Tom is a lempus. '
             'Every gorpus is a bompus.\nIs Tom a zorpus or a bompus?"', fontsize=10, color=INK, va="top", style="italic")
    for k in range(4):
        ax = fig.add_axes([0.01 + k * 0.248, 0.22, 0.235, 0.5])
        ax.set_axis_off()
        ax.grid(False)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.45, 2.0)
        for a, b in edges:
            (x0, y0), (x1, y1) = pos[a], pos[b]
            hot = a in reached[k] and k > 0 and (b in reached[k])
            ax.annotate("", xy=(x1 - 0.2 * np.sign(x1 - x0), y1 - 0.13 * np.sign(y1 - y0)), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE if hot else MUTED, lw=2.2 if hot else 1.1))
        for n, (x, y) in pos.items():
            on = n in reached[k]
            opt = n in ("zorpus", "bompus")
            ax.scatter([x], [y], s=900, color=BLUE if on else SURF, edgecolor=ORANGE if opt else (BLUE if on else MUTED),
                       lw=2.4 if opt else 1.5, zorder=3)
            tag = {"zorpus": "\n(option A)", "bompus": "\n(option B)", "Tom": "\n(root)"}.get(n, "")
            ax.text(x, y - 0.3, n + tag, ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_title(f"Step {k}" if k else "Step 0 (start)", fontsize=11, color=INK, loc="left")
    notes = ["Each concept gets its own slot (circle).\nFacts become arrows between slots.",
             "Every step, each slot listens to the slots\npointing at it and keeps the strongest signal.",
             "The same rule runs again: the 'reached'\nsignal moves one hop per step.",
             "Readout: zorpus is reached from Tom,\nbompus is not, so the answer is zorpus."]
    for k, t in enumerate(notes):
        fig.text(0.02 + k * 0.248, 0.19, t, fontsize=9.5, color=INK2, va="top")
    title(fig, 9, "How LIMINAL reasons, step by step (simplified example)",
          "Filled circle = the model's internal state marks the concept as reached from Tom. No text is generated in between.")
    foot(fig, "Illustration of the mechanism (Stage 4e). The real model uses 64-number vectors per slot; Figure 6 shows its measured state on a real question.")
    save(fig, "fig9_explainer.png")


if __name__ == "__main__":
    fig_radar()
    fig_explainer()
    fig_architecture()
    fig_official()
    fig_depth()
    fig_steps()
    fig_stage7()
    fig_store_tests()
    fig_heatmap()
