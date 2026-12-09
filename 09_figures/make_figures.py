"""Figures from 06_ai/results.json (simulation): accuracy and beam loss vs prediction horizon."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.plotstyle import ACCENT, DARK, GREY, style  # noqa: E402

R = json.load(open(ROOT / "06_ai/results.json"))
H = ["100ms", "200ms", "300ms", "500ms"]
M = [("last_beam", "Last reported beam", GREY, "--"), ("geometric", "Geometric (position)", DARK, ":"),
     ("ai_top1", "AI top-1", ACCENT, "-"), ("ai_top3", "AI top-3 (3 beams measured)", ACCENT, "--")]


def mean(sc, h, m, k):
    return float(np.mean([s[h][m][k] for s in R["test"][sc]]))


style()
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
x = [100, 200, 300, 500]
for m, lab, c, ls in M:
    ax[0].plot(x, [100 * mean("free", h, m, "acc") for h in H], color=c, ls=ls, marker="o", lw=2, label=lab)
    ax[1].plot(x, [mean("free", h, m, "mean_loss_db") for h in H], color=c, ls=ls, marker="o", lw=2, label=lab)
ax[0].set_ylabel("Best beam chosen (%)"); ax[1].set_ylabel("Mean beamforming loss (dB)")
for a in ax[:2]:
    a.set_xlabel("Prediction horizon (ms)"); a.set_xticks(x)
ax[0].set_title("Free-flow traffic, held-out RSUs"); ax[1].set_title("Loss vs the best beam")
ax[0].legend(fontsize=9)
sc = ["free", "trucks25", "congested"]
w = 0.2
for i, (m, lab, c, ls) in enumerate(M):
    ax[2].bar(np.arange(3) + (i - 1.5) * w, [100 * mean(s, "300ms", m, "acc") for s in sc], w,
              color=c, alpha=0.55 if ls != "-" else 1.0, label=lab, zorder=3)
ax[2].set_xticks(range(3), ["Free flow", "25 % trucks", "Congested"]); ax[2].set_ylabel("Best beam chosen (%)")
ax[2].set_title("300 ms ahead, by traffic scenario"); ax[2].grid(axis="x", visible=False)
fig.text(0.01, -0.03, "Simulation: Sionna RT 28 GHz channels on I-5 San Diego (OSM buildings), SUMO traffic. Mean of 3 seeds; "
         "test RSUs are on the southern 40 % of the corridor, never seen in training.", fontsize=9, color="#4B5563")
fig.savefig(ROOT / "09_figures/beam_prediction.png", dpi=160); fig.savefig(ROOT / "09_figures/beam_prediction.svg")
print("ok")
