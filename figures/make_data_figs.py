#!/usr/bin/env python3
"""Data figures of the rewritten manuscript (Figs. 5 and 6): fig_rq1.pdf and fig_rq3rq4.pdf.

usage: python3 make_data_figs.py      (needs matplotlib)
No number is typed into this file. Every plotted value is read from ../../figs/data/*.json (written by
../../figs/extract_data.py from the primary result files; their "source" fields name the files) and from
data_e6c.json beside this file (reset and persistent series of seeds 31-33, rule paper-e6, read ec20f05d).
Labels follow rewrite/02-notation.md.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
D = lambda n: json.load(open(os.path.join(H, "..", "..", "figs", "data", n)))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False})
INK, GREY, BLUE, ORANGE = "#222222", "#9a9a9a", "#2b6ca3", "#c8641e"

# ------------------------------------------------------------------ Fig. 5 (RQ1): held-out families
b = D("bench.json")
CK = "77000000"
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.15, 1.6]})
bars = [("PPO", b["baselines"]["ppo"]["ckpts"][CK]), ("rec.\nPPO", b["baselines"]["rppo"]["ckpts"][CK]),
        ("our RL$^2$", b["baselines"]["rl2"]["ckpts"][CK]), ("our RL$^2$\nno act.", b["baselines"]["rl2na"]["ckpts"][CK])]
T9, T = 2.262, None
for i, (name, c) in enumerate(bars):
    n = len(c["seeds"])
    ax.bar(i, c["mean"], yerr=T9 * c["se"] if n == 10 else c["se"], color=GREY, width=0.62, error_kw={"lw": 0.8, "capsize": 2})
    ax.scatter([i + (k - (n - 1) / 2) * 0.045 for k in range(n)], c["seeds"], s=3, color=INK, zorder=3, linewidths=0)
ag = [("agent, no\nfail. mem.", b["v4"]["e1_nofm/ten/fresh"], "#8fb4d4"), ("agent,\nfail. mem.", b["v4"]["e1_fm/ten/fresh"], BLUE)]
for i, (name, c, col) in enumerate(ag):
    x = 4.4 + 1.2 * i
    r = c["raisings"]; n = len(r)
    ax.bar(x, c["mean"], yerr=T9 * c["se"], color=col, width=0.62, error_kw={"lw": 0.8, "capsize": 2})
    ax.scatter([x + (k - (n - 1) / 2) * 0.045 for k in range(n)], r, s=3, color=INK, zorder=3, linewidths=0)
ax.set_xticks([0, 1, 2, 3, 4.4, 5.6])
ax.set_xticklabels([n for n, _ in bars] + [n for n, _, _ in ag], fontsize=5.8)
ax.set_ylabel("held-out efficiency (mean of 10 families)", fontsize=7)
ax.set_ylim(0, 0.62)
ax.set_title("(a) mean, 95% interval ($t_9$)", fontsize=7.5, loc="left")
F = b["families"]
w = 0.14
series = [("PPO", b["baselines"]["ppo"]["ckpts"][CK]["fam"], "#d2d2d2"), ("recurrent PPO", b["baselines"]["rppo"]["ckpts"][CK]["fam"], "#b0b0b0"),
          ("our RL$^2$", b["baselines"]["rl2"]["ckpts"][CK]["fam"], "#858585"), ("our RL$^2$, no action input", b["baselines"]["rl2na"]["ckpts"][CK]["fam"], "#555555")]
for j, (name, fam, col) in enumerate(series):
    ax2.bar([i + (j - 2.5) * w for i in range(len(F))], [fam[f] for f in F], width=w, color=col, label=name)
for j, (lab, key, col) in enumerate((("agent, without failure memory", "e1_nofm/ten/fresh", "#8fb4d4"), ("agent, with failure memory", "e1_fm/ten/fresh", BLUE))):
    E1F = b["v4"][key]["fam"]
    xs = [i + (j + 1.5) * w for i in range(len(F))]
    ax2.bar(xs, [sum(E1F[f]) / len(E1F[f]) for f in F], width=w, color=col, label=lab)
    for x, f in zip(xs, F):
        ax2.scatter([x] * len(E1F[f]), E1F[f], s=1.5, color=INK, zorder=3, linewidths=0)
ax2.set_xticks(range(len(F)))
ax2.set_xticklabels(F, rotation=40, ha="right", fontsize=6.5)
ax2.set_ylim(0, 1.18)
ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.legend(fontsize=5.4, ncol=3, loc="upper center", handlelength=1.2, columnspacing=0.8)
ax2.set_title("(b) by family (points: meta-training runs)", fontsize=7.5, loc="left")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(H, "fig_rq1.pdf"))
plt.close(fig)

# ------------------------------------------------------------------ Fig. 6 (RQ3, RQ4)
s = D("fights_stack.json")
e6 = json.load(open(os.path.join(H, "data_e6c.json")))["seeds"]
im = D("images.json")["reads"]
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.05]})
X = list(range(1, 9))
def series_of(bot):
    res, per = [], []
    res += list(s[f"stack_{bot}_tsW"]["seeds"].values())
    per += list(s[f"stack_{bot}_stackW"]["seeds"].values()) + list(s[f"sn_{bot}_stackW"]["seeds"].values())
    if bot == "ERHEA_PI":
        res += [v for k, v in e6.items() if k.startswith("tsW")]
        per += [v for k, v in e6.items() if k.startswith("stackW")]
    return res, per
for ax, bot, title in ((axs[0], "ERHEA_PI", "(a) ERHEA_PI"), (axs[1], "TeraThunder", "(b) TeraThunder")):
    res, per = series_of(bot)
    for k, fs in enumerate(res):
        ax.plot(X, [f["won"] for f in fs], "--", color=ORANGE, lw=0.7, marker="o", ms=1.6,
                label=f"reset library ({len(res)} seeds)" if k == 0 else None)
    for k, fs in enumerate(per):
        ax.plot(X, [f["won"] for f in fs], "-", color=BLUE, lw=0.8, marker="o", ms=1.6,
                label=f"persistent library ({len(per)} seeds)" if k == 0 else None)
    ax.set_title(title, fontsize=7.5, loc="left")
    ax.set_xlabel("match (100 rounds each)")
    ax.set_ylim(-3, 103)
    ax.set_xticks(X)
    ax.legend(fontsize=5.6, loc="lower right" if bot == "ERHEA_PI" else "upper left", handlelength=1.8)
axs[0].set_ylabel("rounds won of 100")
ax = axs[2]
cells = [(5, 1), (5, 5), (20, 1), (20, 5)]
w = 0.26
for j, (lab, key, field, col) in enumerate((("raw pixels", "taught", "pixel_nearest", "#c9c9c9"), ("untrained encoder", "born", "right", ORANGE),
                                            ("trained encoder", "taught", "right", BLUE))):
    ys = [im[f"eval/read.txt:{key}_{wy}_{sh}"][field] for wy, sh in cells]
    es = [im[f"eval/read.txt:{key}_{wy}_{sh}"]["se" if field == "right" else "pixel_nearest_se"] for wy, sh in cells]
    ax.bar([i + (j - 1) * w for i in range(4)], ys, yerr=es, width=w, color=col, label=lab, error_kw={"lw": 0.6, "capsize": 1.5})
for i, (wy, sh) in enumerate(cells):
    ax.plot([i - 0.42, i + 0.42], [1.0 / wy] * 2, ":", color=INK, lw=0.7)
ax.set_xticks(range(4))
ax.set_xticklabels([f"{wy}-way\n{sh}-shot" for wy, sh in cells], fontsize=6.3)
ax.set_ylim(0, 1.18)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("accuracy (1,000 problems)")
ax.legend(fontsize=5.4, ncol=3, loc="upper center", handlelength=1.0, columnspacing=0.6)
ax.set_title("(c) few-shot, first test access", fontsize=7.5, loc="left")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(H, "fig_rq3rq4.pdf"))
plt.close(fig)
print("wrote fig_rq1.pdf fig_rq3rq4.pdf")
