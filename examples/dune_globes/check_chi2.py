"""Check 1b of PLAN.md: BANANA's χ² equals MANGO's GLoBES χ² (and GLoBES 3's, when given).

At 200 random oscillation points, with the configuration's 9 normalization errors minimised at
fixed oscillation parameters and the matter density fixed. Data: Asimov at NuFIT 4.0 with
δCP = −π/2. Both codes are minimised the same way (L-BFGS-B on exact gradients, tight
tolerances), so any difference beyond the minimiser's tolerance is a difference in the χ².

    python check_chi2.py --out chi2_check.json [--globes path/to/chi2_points.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

import bananafit as bf  # noqa: E402
import bananafit.likelihood  # noqa: E402,F401


def points(n=200, seed=20261202):
    """The shared test points (also written to the GLoBES reference's inputs/points.json)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        io = i >= n - 20
        dm21 = rng.uniform(7.0e-5, 7.8e-5)
        p = dict(theta12=rng.uniform(0.55, 0.63), theta13=rng.uniform(0.140, 0.160),
                 theta23=rng.uniform(0.65, 0.92), deltacp=rng.uniform(-math.pi, math.pi), dm21=dm21,
                 dm31=(-rng.uniform(2.40e-3, 2.60e-3) + dm21) if io else rng.uniform(2.40e-3, 2.65e-3))
        out.append(p)
    return out


TRUE = dict(M.NUFIT4, deltacp=-math.pi / 2, theta23=0.866)
OSC = ("theta12", "theta13", "theta23", "deltacp", "dm21", "dm31")


def lbfgs(fun_vg, x0):
    def f(x):
        v, g = fun_vg(jnp.asarray(x))
        return float(v), np.asarray(g, dtype=np.float64)
    r = minimize(f, np.asarray(x0, dtype=np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=2000, ftol=1e-15, gtol=1e-10))
    return float(r.fun), r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="chi2_check.json")
    ap.add_argument("--globes", help="GLoBES 3 reference (chi2_points.json)")
    a = ap.parse_args()
    pts = points()

    # ---- BANANA: the example's model with the 9 base errors only, density fixed
    an = M.build(0, priors="flat", density=False)
    ps = an.parameter_set
    names = list(ps.names)
    norm_names = [n for n in names if n.startswith("glb_")]
    sig = np.array([float(ps.specs[names.index(n)].prior.sigma) for n in norm_names])
    fm = bf.build_forward_model(an.samples, ps)
    base = np.array([TRUE.get(n, 1.0) for n in names])
    data = fm.expected(jnp.asarray(base))[0]
    lnl_sat = float(jnp.sum(jnp.where(data > 0, data * jnp.log(data) - data, 0.0)))
    i_osc = [names.index(n) for n in OSC]
    i_norm = jnp.asarray([names.index(n) for n in norm_names])

    @jax.jit
    def chi2_banana(x_norm, osc):
        phys = jnp.asarray(base).at[jnp.asarray(i_osc)].set(osc).at[i_norm].set(x_norm)
        mu = fm.expected(phys)[0]
        return -2.0 * (bf.likelihood.poisson_loglike(mu, data) - lnl_sat) + jnp.sum(((x_norm - 1.0) / sig) ** 2)

    vg_banana = jax.jit(jax.value_and_grad(chi2_banana))

    # ---- MANGO: its GLoBES χ² (mango.globes.GlobesExperiment.chi2), same data
    import mango

    exp = an.exp
    labels = list(exp.sys_labels)
    perm = jnp.asarray([labels.index(n[len("glb_"):]) for n in norm_names])   # banana order -> mango order

    def osc_params(osc):
        return mango.OscParams(**{k: osc[j] for j, k in enumerate(OSC)})

    mdata = exp.spectra(osc_params(jnp.asarray([TRUE[k] for k in OSC])))

    @jax.jit
    def chi2_mango(x_norm, osc):
        xi = jnp.zeros(len(labels)).at[perm].set(x_norm - 1.0)
        return exp.chi2(osc_params(osc), xi, mdata)

    vg_mango = jax.jit(jax.value_and_grad(chi2_mango))

    rows = []
    for p in pts:
        osc = jnp.asarray([p[k] for k in OSC])
        cb, rb = lbfgs(lambda x: vg_banana(x, osc), np.ones(len(norm_names)))
        cm, rm = lbfgs(lambda x: vg_mango(x, osc), np.ones(len(norm_names)))
        nosys_b = float(chi2_banana(jnp.ones(len(norm_names)), osc))
        nosys_m = float(chi2_mango(jnp.ones(len(norm_names)), osc))
        rows.append(dict(point=p, banana=cb, mango=cm, banana_nosys=nosys_b, mango_nosys=nosys_m,
                         norms_banana=list(map(float, rb.x)), norms_mango=list(map(float, rm.x))))
    rel = np.array([abs(r["banana"] - r["mango"]) / max(abs(r["mango"]), 1e-12) for r in rows])
    rel0 = np.array([abs(r["banana_nosys"] - r["mango_nosys"]) / max(abs(r["mango_nosys"]), 1e-12) for r in rows])
    summary = dict(n=len(rows), max_rel_banana_vs_mango=float(rel.max()), median_rel=float(np.median(rel)),
                   max_rel_nosys=float(rel0.max()), rule="pass if max_rel_banana_vs_mango < 1e-6",
                   passed=bool(rel.max() < 1e-6))
    if a.globes:
        g = json.load(open(a.globes))
        gl = g["points"] if isinstance(g, dict) and "points" in g else g
        gv = np.array([float(x["chi2_sys_on"]) for x in gl])
        relg = np.abs(np.array([r["banana"] for r in rows]) - gv) / np.maximum(np.abs(gv), 1e-12)
        summary.update(max_rel_banana_vs_globes=float(relg.max()), median_rel_globes=float(np.median(relg)),
                       globes_rule="pass if max_rel_banana_vs_globes < 1e-4", globes_passed=bool(relg.max() < 1e-4))
    json.dump(dict(summary=summary, rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
