"""Figure 3 of PLAN.md: how the random walk and NUTS scale with the number of nuisances N.

Reads the run JSONs written by ``scan.py run`` (only runs that count are used):

- top row: ESS per second of sampling for the five headline quantities, per sampler;
- middle row: the ratio NUTS / random walk with its 95 % interval, against the verdict bands
  (above 2: NUTS faster; below 0.5: random walk faster; between: comparable);
- bottom row: the physics against N (P(upper octant), and the medians with their 68 % widths of
  sin²θ23, δCP and Δm²32), and the smallest-ESS rate with the warmup time included.

The intervals follow PLAN.md: per sampler, the mean log rate over its seeds, with
SE² = mean(per-run SE²) / n_seeds + ((L₁ − L₂) / 2)² for two seeds.

    python fig_scan.py --runs DIR [--followup DIR] --out fig3_scan.png

``--followup``: the runs of the exploratory follow-up (posterior covariance for both samplers),
drawn with open markers next to the pre-registered ones.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator  # noqa: E402

BLUE, ORANGE, INK, MUTED, BAND = "#2f6db5", "#d9822b", "#222222", "#777777", "#ececec"
COL = dict(rw=BLUE, nuts=ORANGE)
LAB = dict(rw="random walk + hop", nuts="NUTS + hop")
HEADLINE = (("min", "smallest ESS (any parameter)"), ("octant", "octant indicator"), ("deltacp", "δCP"),
            ("dm32", "Δm²32"), ("median", "median parameter"))
TRUE_S2, TRUE_D, TRUE_DM32 = 0.53, 215.0, 2.451     # NuFIT 4.0 Δm²32 = Δm²31 − Δm²21, in 10⁻³ eV²


def load_runs(d):
    runs = {}
    for f in glob.glob(os.path.join(d, "run_k*_*_s*.json")):
        r = json.load(open(f))
        runs.setdefault(r["k"], {}).setdefault(r["sampler"], []).append(r)
    return runs


def pooled(rs, q):
    """Mean log rate over the counted runs and its SE (PLAN.md)."""
    rs = [r for r in rs if r["counts"]]
    if not rs:
        return None
    L = np.array([math.log(r["rate"][q]) for r in rs])
    se2 = np.array([r["rate_log_se"][q] ** 2 for r in rs])
    s2 = se2.mean() / len(rs) + (((L[0] - L[1]) / 2) ** 2 if len(rs) == 2 else 0.0)
    return float(L.mean()), float(math.sqrt(s2))


def pooled_incl_warmup(rs):
    rs = [r for r in rs if r["counts"]]
    if not rs:
        return None
    v = [r["headline_ess"]["min"] / (r["wall_sample_s"] + r["wall_warmup_s"]) for r in rs]
    return float(np.mean(v)), float(np.min(v)), float(np.max(v))


def agree(rs, q):
    rs = [r for r in rs if r["counts"]]
    if not rs:
        return None
    return float(np.mean([r["agree"][q]["value"] for r in rs]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--followup")
    ap.add_argument("--out", default="fig3_scan.png")
    a = ap.parse_args()
    sets = [("pre-registered", load_runs(a.runs), "o", "-", 0.0)]
    if a.followup:
        sets.append(("follow-up: posterior covariance", load_runs(a.followup), "s", "--", 0.06))
    ks = sorted(sets[0][1])
    Ns = {k: sets[0][1][k][next(iter(sets[0][1][k]))][0]["n_nuisance"] for k in ks}

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(3, 5, figsize=(14, 8.6), constrained_layout=True)

    def xaxis(ax, label=True):
        ax.set_xscale("log")
        ax.set_xlim(7, 260)
        ax.xaxis.set_major_locator(FixedLocator([Ns[k] for k in ks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(Ns[k]) for k in ks])
        if label:
            ax.set_xlabel("nuisance parameters N")

    def shift(x, dx):
        return x * math.exp(dx)

    # ---- rows 0 and 1: rates and ratios
    for c, (q, title) in enumerate(HEADLINE):
        ax, axr = axs[0, c], axs[1, c]
        axr.axhspan(0.5, 2.0, color=BAND, lw=0)
        axr.axhline(1.0, color=MUTED, lw=0.6)
        for name, runs, mk, ls, dx in sets:
            for smp in ("rw", "nuts"):
                pts = [(Ns[k], pooled(runs.get(k, {}).get(smp, []), q)) for k in ks if runs.get(k)]
                if all(p is None for _, p in pts):
                    continue
                x = np.array([shift(n, dx + (0.02 if smp == "nuts" else -0.02)) for n, _ in pts])
                L = np.array([p[0] if p else np.nan for _, p in pts])        # NaN breaks the line at a gap
                S = np.array([p[1] if p else np.nan for _, p in pts])
                y = np.exp(L)
                ax.errorbar(x, y, yerr=[y - np.exp(L - 1.96 * S), np.exp(L + 1.96 * S) - y], fmt=mk, ls=ls,
                            color=COL[smp], mfc=COL[smp] if dx == 0 else "white", ms=4.5, lw=1.2, capsize=0,
                            label=f"{LAB[smp]}" + ("" if dx == 0 else " (follow-up)"))
            xs, rs_, lo_, hi_, miss = [], [], [], [], []
            for k in ks:
                pr, pn = (pooled(runs.get(k, {}).get(s, []), q) for s in ("rw", "nuts"))
                if not runs.get(k):
                    continue
                xs.append(shift(Ns[k], dx))
                if pr is None or pn is None:
                    miss.append(Ns[k])
                    rs_.append(np.nan), lo_.append(np.nan), hi_.append(np.nan)
                    continue
                d, s = pn[0] - pr[0], math.sqrt(pn[1] ** 2 + pr[1] ** 2)
                rs_.append(math.exp(d))
                lo_.append(math.exp(d - 1.96 * s))
                hi_.append(math.exp(d + 1.96 * s))
            if xs:
                rs_, lo_, hi_ = map(np.array, (rs_, lo_, hi_))
                axr.errorbar(xs, rs_, yerr=[rs_ - lo_, hi_ - rs_], fmt=mk, ls=ls, color=INK,
                             mfc=INK if dx == 0 else "white", ms=4.5, lw=1.1, capsize=0, label=name)
            for n in miss:
                axr.plot(shift(n, dx), 0.06, "x", color=ORANGE, ms=6, mew=1.4)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9, color=INK)
        xaxis(ax, label=False)
        axr.set_yscale("log")
        axr.set_ylim(0.04, 12)
        xaxis(axr)
        if c == 0:
            ax.set_ylabel("ESS per second of sampling")
            axr.set_ylabel("NUTS / random walk")
            ax.legend(frameon=False, fontsize=7, loc="lower left")
            axr.text(8, 2.3, "NUTS faster above 2", fontsize=7, color=MUTED)
            axr.text(30, 0.36, "random walk faster below 0.5", fontsize=7, color=MUTED)
            axr.text(8, 0.15, "× pre-registered NUTS runs not\n   counted (divergences ≥ 1 %)", fontsize=7, color=ORANGE, va="center")
        if c == 1 and len(sets) > 1:
            axr.legend(frameon=False, fontsize=7, loc="upper left")

    # ---- row 2: physics vs N, and the min rate including warmup
    specs = [("P(upper octant)", None, "P(upper octant)", None),
             ("sin2theta23 median", "sin2theta23 68% width", "sin²θ23\nmedian ± half the 68 % width", TRUE_S2),
             ("deltacp median", "deltacp 68% width", "δCP (degrees)\nmedian ± half the 68 % width", TRUE_D),
             ("dm32 median", "dm32 68% width", "Δm²32 (10⁻³ eV²)\nmedian ± half the 68 % width", TRUE_DM32)]
    runs0 = sets[0][1]
    for c, (qm, qw, title, tv) in enumerate(specs):
        ax = axs[2, c]
        for smp in ("rw", "nuts"):
            xs, ys, ws = [], [], []
            for k in ks:
                m = agree(runs0.get(k, {}).get(smp, []), qm)
                if m is None:
                    continue
                w = agree(runs0[k][smp], qw) if qw else None
                if qm.startswith("deltacp"):
                    m, w = math.degrees(m % (2 * math.pi)), math.degrees(w)
                if qm.startswith("dm32"):
                    m, w = m * 1e3, w * 1e3
                xs.append(shift(Ns[k], 0.03 if smp == "nuts" else -0.03))
                ys.append(m)
                ws.append(w if w is not None else 0.0)
            ys, ws = np.array(ys), np.array(ws)
            ax.errorbar(xs, ys, yerr=ws / 2 if qw else None, fmt="o", color=COL[smp], ms=4.5, lw=1.2, capsize=0,
                        label=LAB[smp])
        if tv is not None:
            ax.axhline(tv, color=INK, lw=0.8, ls="--")
        if qm == "P(upper octant)":
            ax.set_ylim(0.5, 1.0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(title, fontsize=9, color=INK)
        xaxis(ax)
        if c == 0:
            ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax = axs[2, 4]
    for name, runs, mk, ls, dx in sets:
        for smp in ("rw", "nuts"):
            pts = [(Ns[k], pooled_incl_warmup(runs.get(k, {}).get(smp, [])) or (np.nan,) * 3) for k in ks if runs.get(k)]
            if all(np.isnan(p[0]) for _, p in pts):
                continue
            x = [shift(n, dx + (0.02 if smp == "nuts" else -0.02)) for n, _ in pts]
            y = np.array([p[0] for _, p in pts])                      # NaN breaks the line at a gap
            ax.errorbar(x, y, yerr=[y - np.array([p[1] for _, p in pts]), np.array([p[2] for _, p in pts]) - y],
                        fmt=mk, ls=ls, color=COL[smp], mfc=COL[smp] if dx == 0 else "white", ms=4.5, lw=1.2,
                        capsize=0)
    ax.set_yscale("log")
    ax.set_title("smallest ESS per second\nwarmup included", fontsize=9, color=INK)
    xaxis(ax)
    fig.suptitle("Random walk and NUTS, both with the octant hop, on the DUNE GLoBES posterior (one V100, 16 chains; "
                 "true sin²θ23 = 0.53, δCP = 215°)", fontsize=10, color=INK)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
