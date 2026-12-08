"""Figure 2 of PLAN.md: what the full posterior gives that MAP + Laplace does not (N = 105, k = 6).

Uses the scan's outputs: the chains of the counted runs at ``--k`` (all samplers and seeds pooled) and
the prep's MAP and Hessian. The Laplace approximation is a Gaussian in the sampler's coordinates at the
MAP; it is drawn by sampling that Gaussian and mapping the draws to physical units.

    python fig_posterior.py --runs DIR --k 6 --out fig2_posterior.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#2f6db5", "#d9822b", "#222222", "#777777"


def hpd_levels(h, fracs=(0.95, 0.68)):
    s = np.sort(h.ravel())[::-1]
    c = np.cumsum(s) / s.sum()
    return [s[np.searchsorted(c, f)] for f in fracs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default="fig2_posterior.png")
    ap.add_argument("--all-runs", action="store_true", help="also use runs that do not count (for testing)")
    a = ap.parse_args()
    an = M.build(a.k)
    ps = an.parameter_set
    names = list(ps.names)
    truth = M.truth(an)
    pos = []
    for f in sorted(os.listdir(a.runs)):
        if f.startswith(f"run_k{a.k}_") and f.endswith(".json"):
            r = json.load(open(os.path.join(a.runs, f)))
            if r["counts"] or a.all_runs:
                pos.append(np.load(os.path.join(a.runs, f.replace(".json", "_chains.npz")))["positions"])
    if not pos:
        sys.exit("no counted runs at k=%d in %s" % (a.k, a.runs))
    z = np.concatenate([p.reshape(-1, p.shape[-1]) for p in pos]).astype(np.float64)
    con = jax.jit(jax.vmap(ps.constrain))
    post = np.concatenate([np.asarray(con(jnp.asarray(z[i:i + 200_000]))) for i in range(0, len(z), 200_000)])
    P = np.load(os.path.join(a.runs, f"prep_k{a.k}.npz"))
    prec = -0.5 * (P["hess"] + P["hess"].T)
    w, V = np.linalg.eigh(prec)
    cov = (V / np.maximum(w, 0.1)) @ V.T
    rng = np.random.default_rng(0)
    zl = rng.multivariate_normal(P["z_map"], cov, size=200_000)
    lap = np.asarray(con(jnp.asarray(zl)))

    def quantities(x):
        s2 = np.sin(x[:, names.index("theta23")]) ** 2
        d = np.degrees(np.mod(x[:, names.index("deltacp")], 2 * np.pi))      # degrees in [0, 360)
        dm32 = x[:, names.index("dm31")] - x[:, names.index("dm21")]
        return s2, d, dm32

    s2p, dp, mp = quantities(post)
    s2l, dl, ml = quantities(lap)
    t_s2 = math.sin(truth["theta23"]) ** 2
    t_d = math.degrees(truth["deltacp"] % (2 * math.pi))
    t_m = truth["dm31"] - truth["dm21"]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    bx, by = np.linspace(0.35, 0.68, 80), np.linspace(0.0, 360.0, 121)
    for (xs, ys), col, lab in (((s2p, dp), BLUE, "posterior (MCMC)"), ((s2l, dl), ORANGE, "MAP + Laplace")):
        h, _, _ = np.histogram2d(xs, ys, bins=[bx, by])
        h = gaussian_filter(h, 1.2, mode=["nearest", "wrap"])
        lv = hpd_levels(h)
        cx, cy = 0.5 * (bx[1:] + bx[:-1]), 0.5 * (by[1:] + by[:-1])
        if col == BLUE:
            ax.contourf(cx, cy, h.T, levels=[lv[0], lv[1], h.max()], colors=["#c7d9ef", "#8fb3e0"])
        ax.contour(cx, cy, h.T, levels=lv, colors=[col], linewidths=[1.0, 1.6])
        ax.plot([], [], color=col, lw=1.6, label=lab)
    ax.plot(t_s2, t_d, "*", color=INK, ms=10, label="truth")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("sin²θ23")
    ax.set_ylabel("δCP (degrees)")
    ylo, yhi = np.quantile(np.concatenate([dp, dl]), [0.001, 0.999])
    ax.set_ylim(max(0.0, ylo - 15), min(360.0, yhi + 15))
    ax.set_xlim(0.38, 0.66)
    ax.set_title("68 % and 95 % regions", fontsize=9, color=INK)
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8, loc="upper right")

    pu_p, pu_l = float(np.mean(s2p > 0.5)), float(np.mean(s2l > 0.5))
    axt = fig.add_subplot(gs[0, 1])
    axt.barh([1, 0], [pu_p, pu_l], color=[BLUE, ORANGE], height=0.6)
    axt.set_yticks([1, 0], ["posterior", "Laplace"])
    axt.set_xlim(0, 1)
    for yy, v in ((1, pu_p), (0, pu_l)):
        axt.text(min(v + 0.02, 0.8), yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
    axt.set_title("P(upper octant)", fontsize=9, color=INK)
    for gpos, (xp, xl, tv, lab, rng_) in zip(
            [gs[1, 1], gs[:, 2], gs[:, 3]],
            [(s2p, s2l, t_s2, "sin²θ23", (0.35, 0.68)), (dp, dl, t_d, "δCP (degrees)", None),
             (mp * 1e3, ml * 1e3, t_m * 1e3, "Δm²32 (10⁻³ eV²)", None)]):
        axh = fig.add_subplot(gpos)
        bins = np.linspace(*(rng_ or (np.quantile(xp, 0.0005), np.quantile(xp, 0.9995))), 70)
        axh.hist(xp, bins=bins, density=True, histtype="stepfilled", color="#c7d9ef", ec=BLUE, lw=1.2)
        axh.hist(xl, bins=bins, density=True, histtype="step", color=ORANGE, lw=1.4)
        axh.axvline(tv, color=INK, lw=1, ls="--")
        axh.set_xlabel(lab)
        axh.set_yticks([])
    fig.suptitle(f"Full posterior vs MAP + Laplace (N = {9 + 16 * a.k} nuisances, true sin²θ23 = 0.53, "
                 f"δCP = 215°, Poisson data)", fontsize=10, color=INK)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out, dict(p_upper_posterior=pu_p, p_upper_laplace=pu_l, n_draws=len(post)))


if __name__ == "__main__":
    main()
