"""Figure 1 (checks 1a–1c of PLAN.md): BANANA against GLoBES 3 on DUNE's public configuration.

    python fig_checks.py --checks DIR --globes DIR --out fig1_checks.png

``--checks``: the folder with check_1b.json and check_1c.json; ``--globes``: the GLoBES reference
outputs (rates.json, sensitivity.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

import bananafit as bf  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#2f6db5", "#d9822b", "#222222", "#777777"
RULES = (("nue_app", "νe appearance (FHC)"), ("nuebar_app", "ν̄e appearance (RHC)"),
         ("numu_dis", "νμ disappearance (FHC)"), ("numubar_dis", "ν̄μ disappearance (RHC)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--globes", required=True)
    ap.add_argument("--out", default="fig1_checks.png")
    a = ap.parse_args()
    rates = json.load(open(Path(a.globes) / "rates.json"))
    sens_g = json.load(open(Path(a.globes) / "sensitivity.json"))["variants"]
    c1b = json.load(open(Path(a.checks) / "check_1b.json"))
    c1c = json.load(open(Path(a.checks) / "check_1c.json"))["variants"]

    an = M.build(0, priors="flat", density=False)
    ps = an.parameter_set
    fm = bf.build_forward_model(an.samples, ps)
    edges = np.asarray(rates["reco_bin_edges"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[2.2, 1, 2.4])

    # ---- 1a: spectra at δCP = −π/2 (top) and the ratio for all four δCP points (middle)
    pt0 = rates["points"][0]
    for c, (rule, title) in enumerate(RULES):
        ax = fig.add_subplot(gs[0, c])
        axr = fig.add_subplot(gs[1, c], sharex=ax)
        for pt in rates["points"]:
            p = pt["params"]
            vec = jnp.asarray([p.get(n, 1.0) for n in ps.names])
            mu = np.asarray(fm.expected_by_sample(vec)[rule][0])
            g = np.asarray(pt["rules"]["#" + rule]["total_true"])
            wb = rates["rules_def"][[r["name"] for r in rates["rules_def"]].index("#" + rule)]["window_bins"]
            sl = slice(wb[0], wb[1] + 1)
            gw, e = g[sl], edges[wb[0]:wb[1] + 2]
            if pt is pt0:
                ax.stairs(gw, e, color=MUTED, lw=2.2, label="GLoBES 3.2.18")
                ax.plot(0.5 * (e[1:] + e[:-1]), mu, ".", color=BLUE, ms=3.5, label="BANANA")
            axr.plot(0.5 * (e[1:] + e[:-1]), mu / gw - 1, ".", ms=2.5, label=f"δCP = {pt['deltacp_label']}")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlim(0.5, 10)
        ax.set_ylabel("events per bin" if c == 0 else "")
        axr.set_xlabel("reconstructed energy (GeV)")
        axr.set_ylabel("BANANA / GLoBES − 1" if c == 0 else "")
        axr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        if c == 0:
            ax.legend(frameon=False, fontsize=8)
        if c == 3:
            axr.legend(frameon=False, fontsize=7, ncol=2)

    # ---- 1b: χ² at the 200 points (bottom left)
    ax = fig.add_subplot(gs[2, 0])
    rows = c1b["rows"]
    gl = json.load(open(Path(a.globes) / "chi2_points.json"))["points"]
    gv = np.array([x["chi2_sys_on"] for x in gl])
    bv = np.array([r["banana"] for r in rows])
    mv = np.array([r["mango"] for r in rows])
    ax.semilogx(gv, (bv - gv) / gv, ".", color=BLUE, ms=4, label="BANANA vs GLoBES")
    ax.semilogx(gv, (bv - mv) / mv, ".", color=ORANGE, ms=4, label="BANANA vs MANGO")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("χ² at the point (GLoBES, normalizations profiled)")
    ax.set_ylabel("relative difference")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_title(f"χ² at 200 points (max {c1b['summary']['max_rel_banana_vs_globes']:.0e})",
                 fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8)

    # ---- 1c: sensitivities (bottom, three panels)
    x = np.array(c1c["A"]["deltacp_true"]) / np.pi
    for col, kind, title in ((1, "cpv", "CP violation"), (2, "mo", "mass ordering")):
        ax = fig.add_subplot(gs[2, col])
        for v, ls, lab in (("A", "-", "θ12, Δm²21 fixed"), ("B", "--", "θ12, Δm²21 with priors")):
            ax.plot(x, sens_g[v][f"sqrt_dchi2_{kind}"], ls, color=MUTED, lw=2.2, label=f"GLoBES, {lab}")
            ax.plot(x, c1c[v][f"sqrt_dchi2_{kind}"], "o" if v == "A" else "s", mfc="none", color=BLUE, ms=3.5,
                    mew=0.9, label=f"BANANA, {lab}")
        ax.set_xlabel("true δCP / π")
        ax.set_ylabel("√Δχ²")
        ax.set_title(f"{title} sensitivity", fontsize=9, color=INK)
        if col == 1:
            ax.legend(frameon=False, fontsize=7, loc="lower center")
    ax = fig.add_subplot(gs[2, 3])
    for v, mk in (("A", "o"), ("B", "s")):
        for kind, colr in (("cpv", BLUE), ("mo", ORANGE)):
            d = np.array(c1c[v][f"sqrt_dchi2_{kind}"]) - np.array(sens_g[v][f"sqrt_dchi2_{kind}"])
            ax.plot(x, d, mk, mfc="none", color=colr, ms=3.5, mew=0.9,
                    label=f"{'CP violation' if kind == 'cpv' else 'mass ordering'}, variant {v}")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("true δCP / π")
    ax.set_ylabel("√Δχ²: BANANA − GLoBES")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_title("BANANA − GLoBES (tolerance: 0.05)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("BANANA against GLoBES 3 on DUNE's public TDR configuration (624 kt·MW·yr, true normal ordering)",
                 fontsize=11, color=INK)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
