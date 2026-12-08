"""Fit the DUNE GLoBES model and follow the run live.

    python fit.py --laptop     # N = 25 nuisance parameters, 8 chains, on the CPU (about 10 minutes on 8 cores)
    python fit.py --gpu        # N = 105, 16 chains, on one GPU: the setting of figure 2

    python -m bananafit.monitor fit_k1/monitor --open      # in a second terminal: the live page

The data are the pseudo-data of figures 2 and 3: NuFIT 4.0 normal ordering with δCP = 215° and
sin²θ23 = 0.53, all systematics nominal, Poisson-fluctuated with seed 1 (``model.truth``,
``model.pseudo_data``). The recipe is the one the scan (``scan.py``, PLAN.md) found best:

1. The ridge of conditional modes along θ23 over its whole prior range. It gives the maximum in each
   octant (half the chains start at each), the MAP, and the octant hop (``octant_mirror_hop``): a
   move to the mirror point in the other octant, accepted by Metropolis-Hastings. This is the recipe
   that passed simulation-based calibration (``sbc.py``).
2. Laplace covariance from the exact Hessian at the MAP.
3. A short random-walk run with the Laplace proposal and the hop; the covariance of its draws becomes
   the mass matrix of NUTS. With the Laplace covariance alone, NUTS diverged in 5-7 % of its
   transitions at N = 105; with this covariance, about 1 %.
4. NUTS with the hop, with step-size warmup, and the monitor on.

``--sampler rw`` replaces steps 3-4 with the random walk alone. At the end the script checks every
parameter against R-hat < 1.01 and ESS >= 400, prints the oscillation results next to the Laplace
answer, and writes ``draws.npz``, ``result.json`` and a static copy of the monitor page
(``monitor.html``, which opens offline).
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

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
mode = ap.add_mutually_exclusive_group(required=True)
mode.add_argument("--laptop", action="store_true", help="k = 1 (N = 25), 8 chains, 200 draws per chain")
mode.add_argument("--gpu", action="store_true", help="k = 6 (N = 105), 16 chains, 500 draws per chain")
ap.add_argument("--k", type=int, help="override: N = 9 + 16 k nuisance parameters")
ap.add_argument("--chains", type=int, help="override the number of chains")
ap.add_argument("--draws", type=int, help="override the draws per chain")
ap.add_argument("--sampler", choices=("nuts", "rw"), default="nuts")
ap.add_argument("--seed", type=int, default=1, help="MCMC seed (the data always use seed 1)")
ap.add_argument("--out", help="output folder (default fit_kK)")
a = ap.parse_args()
# ridge: grid points and optimiser steps per point (the GPU setting is the one SBC validated; the laptop's
# coarser ridge only changes where the chains start and how often the hop is accepted)
CFG = dict(laptop=dict(k=1, chains=8, draws=200, ridge=(21, 100), map=200, burn=2000, pilot=200, warmup=100),
           gpu=dict(k=6, chains=16, draws=500, ridge=(41, 200), map=500, burn=5000, pilot=300, warmup=200))
CFG = CFG["laptop" if a.laptop else "gpu"]
K = a.k if a.k is not None else CFG["k"]
NC = a.chains or CFG["chains"]
DRAWS = a.draws or CFG["draws"]
OUT = a.out or f"fit_k{K}"
HOP_P = dict(rw=0.2, nuts=0.9)      # frozen by the scan's hop pilot (PLAN.md)
OSC = ("theta12", "theta13", "theta23", "deltacp", "dm21", "dm31")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
import bananafit as bf  # noqa: E402
from bananafit.diagnostics import ess, rhat  # noqa: E402
from bananafit.monitor import RunMonitor, octant_fraction, snapshot  # noqa: E402
from bananafit.sampling import conditional_modes, map_fit, octant_mirror_hop, run_mcmc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

os.makedirs(OUT, exist_ok=True)
t_start = time.perf_counter()


def say(msg):
    print(f"[{time.perf_counter() - t_start:6.0f} s] {msg}", flush=True)


say(f"devices {jax.devices()}, bananafit {bf.__version__}")
AN = M.build(K)
ps = AN.parameter_set
TRUE = M.truth(AN)
fm, DATA = M.pseudo_data(AN, TRUE, seed=1)
LD = jax.jit(bf.make_posterior(fm, DATA, ps).logdensity)
names, all_names = list(ps.free_names), list(ps.names)
i23 = names.index("theta23")
n_nuis = len([n for n in names if n not in OSC and n != "rho_scale"])
say(f"model: k = {K}, {n_nuis} nuisance parameters, {ps.n_free} free parameters, {NC} chains")

# ---- 1. the ridge along θ23 over its whole prior range -> both octant maxima, the MAP, the octant hop
#         (the recipe of sbc.py --recipe ridge, which passed simulation-based calibration)
z0, _ = map_fit(LD, jnp.asarray(ps.init_z), n_steps=CFG["map"])
grid = np.linspace(-4.0, 4.0, CFG["ridge"][0])  # z(θ23) = ±4 is sin²θ23 ≈ 0.28 / 0.72, the prior's range
modes, lds = conditional_modes(LD, z0, i23, grid, n_steps=CFG["ridge"][1])
modes, lds = np.asarray(modes), np.asarray(lds)
s2_of = lambda z: math.sin(float(ps.constrain(jnp.asarray(z))[all_names.index("theta23")])) ** 2  # noqa: E731
s2 = np.array([s2_of(m) for m in modes])
z_up, z_lo = (float(grid[idx[np.argmax(lds[idx])]]) for idx in (np.flatnonzero(s2 > 0.5), np.flatnonzero(s2 < 0.5)))
best = jnp.asarray(modes[int(np.argmax(lds))])
starts, _ = conditional_modes(LD, best, i23, [z_up, z_lo], n_steps=CFG["ridge"][1])     # one start per octant
z_map, _ = map_fit(LD, best, n_steps=CFG["map"])
c = 0.5 * (z_up + z_lo)
e23 = jnp.zeros(ps.n_free).at[i23].set(1.0)
_m = octant_mirror_hop(i23, grid - c, modes)
HOP = lambda z: _m(z - c * e23) + c * e23  # noqa: E731  (the mirror about z23 = c: an involution)
say(f"MAP sin²θ23 = {s2_of(z_map):.4f}; ridge maxima at z23 = {z_up:+.2f} (upper) and {z_lo:+.2f} (lower)")

# ---- 2. Laplace covariance from the exact Hessian (16 rows at a time, to bound memory)
rows = jax.jit(jax.vmap(lambda z, v: jax.vjp(jax.grad(LD), z)[1](v)[0], in_axes=(None, 0)))
eye = jnp.eye(ps.n_free)
H = np.concatenate([np.asarray(rows(z_map, eye[j:j + 16])) for j in range(0, ps.n_free, 16)])
w, V = np.linalg.eigh(-0.5 * (H + H.T))
COV = (V / np.maximum(w, 0.1)) @ V.T          # precision eigenvalues floored at 0.1
COV = 0.5 * (COV + COV.T)
say("Laplace covariance done")

half = NC // 2
INIT = jnp.concatenate([jnp.tile(starts[0], (half, 1)), jnp.tile(starts[1], (NC - half, 1))])
thin = max(20, ps.n_free)                      # random walk: keep 1 step in d
DERIVED = {"P(upper octant)": octant_fraction(ps)}


def monitor(every):
    return RunMonitor(os.path.join(OUT, "monitor"), every=every, parameter_set=ps,
                      watch=["theta23", "deltacp", "dm31"], derived=DERIVED)


rw_kw = dict(algorithm="rwm", proposal_cov=jnp.asarray(COV), hop_prob=HOP_P["rw"], hop_move_fn=HOP)
if a.sampler == "rw":
    say(f"random walk: {CFG['burn']} burn-in steps, then {DRAWS} draws per chain (1 kept in {thin})")
    run = run_mcmc(LD, INIT, n_warmup=CFG["burn"], n_samples=DRAWS, thinning=thin, seed=10 + a.seed,
                   monitor=monitor(max(10, DRAWS // 20)), **rw_kw)
else:
    # ---- 3. short random-walk run: its draws give the mass matrix of NUTS
    n_pilot = max(CFG["pilot"], 4 * ps.n_free // NC + 1)
    say(f"random-walk pilot: {CFG['burn']} burn-in steps, then {n_pilot} draws per chain, for the NUTS mass matrix")
    pilot = run_mcmc(LD, INIT, n_warmup=CFG["burn"], n_samples=n_pilot, thinning=thin, seed=100 + a.seed, **rw_kw)
    flat = np.asarray(pilot.positions).reshape(-1, ps.n_free)
    MASS = jnp.asarray(np.cov(flat, rowvar=False))
    # ---- 4. NUTS with the hop
    say(f"NUTS: {CFG['warmup']} step-size warmup steps, then {DRAWS} draws per chain")
    run = run_mcmc(LD, pilot.positions[:, -1], algorithm="nuts", inverse_mass_matrix=MASS, warmup="step-size",
                   n_warmup=CFG["warmup"], n_samples=DRAWS, max_num_doublings=8, hop_prob=HOP_P["nuts"],
                   hop_move_fn=HOP, seed=200 + a.seed, monitor=monitor(max(10, DRAWS // 20)))
jax.block_until_ready(run.positions)
say("sampling done")

# ---- results
R, E = rhat(run, names=names, parameter_set=ps), ess(run, names=names, parameter_set=ps)
worst_r, worst_e = max(R, key=R.get), min(E, key=E.get)
pos = np.asarray(run.positions)
phys = np.asarray(jax.vmap(ps.constrain)(jnp.asarray(pos.reshape(-1, ps.n_free))))
j = {n: all_names.index(n) for n in ("theta23", "deltacp", "dm31", "dm21")}


def quantities(p):
    dcp = np.degrees(p[:, j["deltacp"]]) % 360
    return dict(sin2_theta23=np.sin(p[:, j["theta23"]]) ** 2, deltacp_deg=dcp,
                dm32_1e3_eV2=1e3 * (p[:, j["dm31"]] - p[:, j["dm21"]]))


def summarise(q):
    out = {}
    for k, x in q.items():
        if k == "deltacp_deg":                  # quantiles on the circle, about the circular mean
            mu = math.degrees(math.atan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean())) % 360
            x = (x - mu + 180) % 360 - 180 + mu
        lo, med, hi = np.quantile(x, [0.16, 0.5, 0.84])
        out[k] = dict(median=float(med), lo68=float(lo), hi68=float(hi))
    out["P_upper_octant"] = float(np.mean(q["sin2_theta23"] > 0.5))
    return out


post = summarise(quantities(phys))
zl = np.random.default_rng(0).multivariate_normal(np.asarray(z_map), COV, size=20000)
lap = summarise(quantities(np.asarray(jax.vmap(ps.constrain)(jnp.asarray(zl)))))
info = {k: np.asarray(v) for k, v in run.info.items()}
res = dict(k=K, n_nuisance=n_nuis, n_free=ps.n_free, chains=NC, draws_per_chain=DRAWS, sampler=a.sampler,
           max_rhat=[worst_r, R[worst_r]], min_ess=[worst_e, E[worst_e]],
           divergent_fraction=float(info["is_divergent"].mean()) if "is_divergent" in info else None,
           ok=bool(R[worst_r] < 1.01 and E[worst_e] >= 400), posterior=post, laplace=lap,
           wall_s=time.perf_counter() - t_start)
json.dump(res, open(os.path.join(OUT, "result.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "draws.npz"), positions=pos, physical=phys.reshape(pos.shape[0], pos.shape[1], -1),
         names=np.array(all_names))
snapshot(os.path.join(OUT, "monitor"), os.path.join(OUT, "monitor.html"))

print(f"\nconvergence: max R-hat {R[worst_r]:.4f} ({worst_r}), min ESS {E[worst_e]:.0f} ({worst_e})"
      + (f", divergent {100 * res['divergent_fraction']:.2f} %" if res["divergent_fraction"] is not None else ""))
if not res["ok"]:
    print("WARNING: below the targets (R-hat < 1.01, ESS >= 400 for every parameter): run longer with --draws.")
print(f"\n{'':16s}{'posterior (median, 68 %)':>32s}{'MAP + Laplace':>30s}")
for k, lab in (("sin2_theta23", "sin²θ23"), ("deltacp_deg", "δCP (°)"), ("dm32_1e3_eV2", "Δm²32 (1e-3 eV²)")):
    p, q = post[k], lap[k]
    print(f"{lab:16s}{p['median']:>14.4g} [{p['lo68']:.4g}, {p['hi68']:.4g}]"
          f"{q['median']:>12.4g} [{q['lo68']:.4g}, {q['hi68']:.4g}]")
print(f"{'P(upper octant)':16s}{post['P_upper_octant']:>14.3f}{'':18s}{lap['P_upper_octant']:>12.3f}")
say(f"wrote {OUT}/result.json, draws.npz and monitor.html")
