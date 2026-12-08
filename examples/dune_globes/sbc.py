"""Check 1d of PLAN.md: simulation-based calibration (SBC) of the fit at N = 25 (k = 1).

Each replicate draws a truth from the prior, Poisson data at that truth, and fits it with the random
walk, 8 chains, sampling until every parameter has R-hat < 1.01 and ESS >= 200, up to a cap. Two
fitting recipes (``--recipe``):

- ``ridge`` (default, the recipe of fit.py): the ridge of conditional modes along θ23 over its whole
  prior range; the MAP refined from the best ridge point; Laplace covariance there; half the chains
  start at the upper-octant ridge maximum and half at the lower-octant one; the ridge-following
  octant hop (``octant_mirror_hop``) with probability 0.2, the value the scan's pilot froze.
- ``reflect`` (the first, pre-registered run, which failed): MAP from the default start, Laplace,
  half the chains at the MAP and half at its plain θ23 reflection, the plain reflection hop with
  probability 0.1. When the true θ23 is in the lower octant, the MAP from the default start is often
  the wrong-octant mode, and the plain reflection cannot reach the true one, which also has other θ13
  and normalizations. Kept to reproduce that result.
 The rank of the truth among 99 draws, thinned evenly from the chains, is
recorded for the 6 oscillation parameters and 5 systematics chosen before running (``TESTED``). If the
posteriors are calibrated, the ranks are uniform on 0..99.

    python sbc.py run --first 0 --last 9 --out sbc/      # replicates 0..9, one JSON each
    python sbc.py summarize --out sbc/                   # rank histograms, χ² tests, figure

Replicate i uses seed 10_000 + i for its truth and data, and 20_000 + i for its chains.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

TESTED = ("theta12", "theta13", "theta23", "deltacp", "dm21", "dm31",
          "glb_err_nue_sig", "glb_err_nc_bgdis", "flux_FHC_mu_0", "xsec_CCnue_0", "det_nue_app_0")
L_DRAWS, N_BINS, N_CHAINS = 99, 20, 8
ESS_TARGET, RHAT_TARGET = 200.0, 1.01

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=("run", "summarize"))
ap.add_argument("--out", default="sbc")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=0)
ap.add_argument("--cap", type=float, default=3600.0, help="sampling seconds per replicate")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--recipe", choices=("ridge", "reflect"), default="ridge")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def summarize():
    files = sorted(f for f in os.listdir(a.out) if f.startswith("rep_") and f.endswith(".json"))
    reps = [json.load(open(os.path.join(a.out, f))) for f in files]
    used = [r for r in reps if r["converged"]]
    from scipy.stats import chi2 as chi2_dist

    res = dict(n_replicates=len(reps), n_converged=len(used), quantities={})
    for q in TESTED:
        ranks = np.array([r["ranks"][q] for r in used], dtype=int)
        h = np.bincount(ranks * N_BINS // (L_DRAWS + 1), minlength=N_BINS)
        e = len(ranks) / N_BINS
        stat = float(np.sum((h - e) ** 2 / e)) if e > 0 else float("nan")
        p = float(chi2_dist.sf(stat, N_BINS - 1)) if e > 0 else float("nan")
        res["quantities"][q] = dict(hist=h.tolist(), chi2=stat, p=p, p_bonferroni=min(1.0, p * len(TESTED)))
    res["rule"] = f"pass if every Bonferroni-corrected p > 0.01 ({len(TESTED)} quantities, {N_BINS}-bin χ² test)"
    res["passed"] = bool(all(v["p_bonferroni"] > 0.01 for v in res["quantities"].values()))
    res["not_converged"] = [r["replicate"] for r in reps if not r["converged"]]
    json.dump(res, open(os.path.join(a.out, "sbc_summary.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import binom
    fig, axs = plt.subplots(2, 6, figsize=(14, 4.6), constrained_layout=True, sharey=True)
    n = len(used)
    lo, hi = binom.ppf(0.005, n, 1 / N_BINS), binom.ppf(0.995, n, 1 / N_BINS)
    for ax, q in zip(axs.ravel(), TESTED):
        h = res["quantities"][q]["hist"]
        ax.axhspan(lo, hi, color="#dddddd", lw=0)
        ax.bar(np.arange(N_BINS), h, width=0.85, color="#2f6db5")
        ax.set_title(f"{q}\np = {res['quantities'][q]['p_bonferroni']:.2f} (corrected)", fontsize=8)
        ax.set_xticks([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs.ravel()[-1].axis("off")
    axs.ravel()[-1].text(0, 0.5, f"{n} replicates, N = 25 nuisances.\nRank of the truth among {L_DRAWS} posterior "
                         f"draws,\nin {N_BINS} bins. Grey: the 99 % band\nof a single bin if the ranks are uniform.",
                         fontsize=8, va="center")
    fig.suptitle("Simulation-based calibration: the ranks should be flat", fontsize=10)
    fig.savefig(os.path.join(a.out, "fig_sbc.png"), dpi=150)
    print(json.dumps({k: v for k, v in res.items() if k != "quantities"}, indent=1))
    print({q: round(v["p_bonferroni"], 3) for q, v in res["quantities"].items()})


if a.cmd == "summarize":
    summarize()
    sys.exit(0)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import bananafit as bf  # noqa: E402
from bananafit.diagnostics import ess as ess_fn  # noqa: E402
from bananafit.sampling import conditional_modes, map_fit, octant_mirror_hop, run_mcmc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

AN = M.build(1)
ps = AN.parameter_set
names, all_names = list(ps.free_names), list(ps.names)
FM = bf.build_forward_model(AN.samples, ps)
i23 = names.index("theta23")


def draw_truth(rng):
    """A truth from the prior: Gaussian/flat per parameter, the correlated blocks jointly (positive values)."""
    t = {}
    for s in ps.specs:
        pr = s.prior
        if hasattr(pr, "sigma"):
            v = rng.normal(pr.mu, pr.sigma)
            while s.bounds[0] is not None and v <= s.bounds[0]:
                v = rng.normal(pr.mu, pr.sigma)
            t[s.name] = v
        elif s.circular:
            t[s.name] = rng.uniform(-math.pi, math.pi)
        elif s.bounds[0] is not None and s.bounds[1] is not None:
            t[s.name] = rng.uniform(*s.bounds)
        else:
            t[s.name] = s.init     # block members: filled below
    for b in ps.blocks:
        L = np.linalg.cholesky(np.asarray(b.cov))
        while True:
            v = np.asarray(b.mean) + L @ rng.normal(size=len(b.names))
            if np.all(v > 0):
                break
        t.update(dict(zip(b.names, v.tolist())))
    return t


RIDGE_GRID = np.linspace(-4.0, 4.0, 9 if a.smoke else 41)   # z(θ23) = ±4 is sin²θ23 ≈ 0.28 / 0.72: the prior's range


def ridge_setup(z0):
    """The recipe of fit.py: ridge along z(θ23) over the prior range, both octant maxima, MAP, ridge hop."""
    n = 10 if a.smoke else 200
    modes, lds = conditional_modes(LD, z0, i23, RIDGE_GRID, n_steps=n)
    modes, lds = np.asarray(modes), np.asarray(lds)
    j23 = all_names.index("theta23")
    s2 = np.array([math.sin(float(ps.constrain(jnp.asarray(m))[j23])) ** 2 for m in modes])
    peak = {}
    for lab, mask in (("upper", s2 > 0.5), ("lower", s2 < 0.5)):
        idx = np.flatnonzero(mask)
        peak[lab] = float(RIDGE_GRID[idx[np.argmax(lds[idx])]])
    pm, pl = conditional_modes(LD, jnp.asarray(modes[int(np.argmax(lds))]), i23, [peak["upper"], peak["lower"]],
                               n_steps=n)
    best = jnp.asarray(modes[int(np.argmax(lds))])
    z_map, ld_map = map_fit(LD, best, n_steps=30 if a.smoke else 500)
    c = 0.5 * (peak["upper"] + peak["lower"])
    e = jnp.zeros(ps.n_free).at[i23].set(1.0)
    m = octant_mirror_hop(i23, RIDGE_GRID - c, modes)
    hop = (lambda z: m(z - c * e) + c * e)
    extra = dict(ridge_upper=peak["upper"], ridge_lower=peak["lower"],
                 ld_upper_minus_lower=float(pl[0] - pl[1]), ld_map=float(ld_map))
    return z_map, (jnp.asarray(pm[0]), jnp.asarray(pm[1])), hop, extra


for i in range(a.first, a.last + 1):
    fn = os.path.join(a.out, f"rep_{i:04d}.json")
    if os.path.exists(fn):
        continue
    t0 = time.perf_counter()
    rng = np.random.default_rng(10_000 + i)
    truth = draw_truth(rng)
    tvec = jnp.asarray([truth[n] for n in all_names])
    data = bf.poisson_fluctuate(FM.expected(tvec)[0], seed=10_000 + i)
    post = bf.make_posterior(FM, data, ps)
    LD = jax.jit(post.logdensity)
    z_map, _ = map_fit(LD, jnp.asarray(ps.init_z), n_steps=30 if a.smoke else 500)
    extra = {}
    if a.recipe == "ridge":
        z_map, starts, hop, extra = ridge_setup(z_map)
    hess = np.asarray(jax.jit(jax.jacrev(jax.grad(post.logdensity)))(z_map))
    w, V = np.linalg.eigh(-0.5 * (hess + hess.T))
    cov = jnp.asarray((V / np.maximum(w, 0.1)) @ V.T)
    if a.recipe == "ridge":
        init = jnp.concatenate([jnp.tile(starts[0], (N_CHAINS // 2, 1)), jnp.tile(starts[1], (N_CHAINS // 2, 1))])
        kw = dict(algorithm="rwm", proposal_cov=cov, hop_prob=0.2, hop_move_fn=hop)
    else:
        mirror = z_map.at[i23].set(-z_map[i23])
        init = jnp.concatenate([jnp.tile(z_map, (N_CHAINS // 2, 1)), jnp.tile(mirror, (N_CHAINS // 2, 1))])
        kw = dict(algorithm="rwm", proposal_cov=cov, hop_prob=0.1, hop_indices=(i23,))
    w0 = run_mcmc(post.logdensity, init, n_warmup=50 if a.smoke else 2000, n_samples=1, seed=20_000 + i, **kw)
    state, chunks, t_s, seed = w0.positions[:, -1], [], time.perf_counter(), 30_000 + i
    while True:                                     # chunks of 500 kept draws (1 step in 10) until the targets
        r = run_mcmc(post.logdensity, state, n_warmup=0, n_samples=20 if a.smoke else 500, thinning=10, seed=seed,
                     **kw)
        seed += 1
        chunks.append(np.asarray(r.positions))
        state = r.positions[:, -1]
        pos = np.concatenate(chunks, axis=1)

        class _R:
            positions = jnp.asarray(pos)
        e = ess_fn(_R, names=names, parameter_set=ps)
        from blackjax import diagnostics as bd
        rh = np.ravel(bd.potential_scale_reduction(jnp.asarray(pos), chain_axis=0, sample_axis=1))
        ok = min(e.values()) >= ESS_TARGET and float(np.max(rh)) < RHAT_TARGET
        if ok or time.perf_counter() - t_s > (5 if a.smoke else a.cap):
            break
    # 99 draws thinned evenly over all chains, in physical units
    nc, ns, nf = pos.shape
    idx = np.linspace(0, nc * ns - 1, L_DRAWS).round().astype(int)
    flat = pos.reshape(-1, nf)[idx]
    phys = np.asarray(jax.vmap(ps.constrain)(jnp.asarray(flat)))
    ranks = {}
    for q in TESTED:
        j = all_names.index(q)
        x, tv = phys[:, j], truth[q]
        if q == "deltacp":                           # any function of the parameter works: wrap into (-π, π]
            x, tv = np.angle(np.exp(1j * x)), math.atan2(math.sin(tv), math.cos(tv))
        ranks[q] = int(np.sum(x < tv))
    out = dict(replicate=i, recipe=a.recipe, **extra, converged=bool(ok), min_ess=float(min(e.values())), max_rhat=float(np.max(rh)),
               n_draws_per_chain=int(ns), wall_s=time.perf_counter() - t0, ranks=ranks,
               truth={q: float(truth[q]) for q in TESTED})
    json.dump(out, open(fn, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("ranks", "truth")}), flush=True)
