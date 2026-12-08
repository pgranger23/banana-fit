"""Check 1c of PLAN.md: CP-violation and mass-ordering sensitivities, against GLoBES 3.

True points: NuFIT 4.0 normal ordering (sin²θ23 ≈ 0.58), true δCP on 51 points in [−π, π]; Asimov data.
The χ² is BANANA's Poisson likelihood ratio plus Gaussian pulls: the 9 normalization errors, θ13
(1.5 %), the matter density (2 %) and, in variant B, θ12 (2.3 %) and Δm²21 (2.8 %). In variant A, θ12
and Δm²21 are fixed at the truth. θ23 and Δm²31 are free.

- CP violation: the minimum over test δCP ∈ {0, π}, with θ23 started in both octants.
- Mass ordering: the minimum over inverted-ordering fits started at Δm²31 = −2.512e-3 + 7.39e-5 eV²,
  with δCP started at −π/2, 0, π/2 and π and θ23 in both octants.

These are the same starts as the GLoBES reference. Each profile is an L-BFGS-B fit on exact gradients
in scaled coordinates, restarted from its own minimum until it stops improving.

    python check_sensitivity.py --out sensitivity_check.json [--globes path/to/sensitivity.json]
"""
from __future__ import annotations

import argparse
import json
import math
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

OSC = ("theta12", "theta13", "theta23", "deltacp", "dm21", "dm31")
SCALE = dict(theta12=0.01, theta13=0.003, theta23=0.02, deltacp=0.1, dm21=2e-6, dm31=2e-5, rho_scale=0.02)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sensitivity_check.json")
    ap.add_argument("--globes", help="GLoBES 3 reference (sensitivity.json)")
    ap.add_argument("--n", type=int, default=51)
    a = ap.parse_args()

    an = M.build(0, priors="bayes")             # Gaussian θ12, θ13, Δm²21, ρ and the 9 normalizations
    ps = an.parameter_set
    names = list(ps.names)
    fm = bf.build_forward_model(an.samples, ps)
    centre = {n: (M.NUFIT4[n] if n in M.NUFIT4 else 1.0) for n in names}
    scale = np.array([SCALE.get(n, float(ps.specs[i].prior.sigma) if hasattr(ps.specs[i].prior, "sigma") else 0.01)
                      for i, n in enumerate(names)])
    lp_max = float(ps.log_prior(jnp.asarray([centre[n] for n in names])))

    @jax.jit
    def chi2(phys, data):
        mu = fm.expected(phys)[0]
        sat = jnp.sum(jnp.where(data > 0, data * jnp.log(jnp.where(data > 0, data, 1.0)) - data, 0.0))
        return (-2.0 * (bananafit.likelihood.poisson_loglike(mu, data) - sat)
                - 2.0 * (ps.log_prior(phys) - lp_max))

    @jax.jit
    def vg_full(u, x0, data):                       # one compiled function for every fit
        v, g = jax.value_and_grad(lambda q: chi2(q, data))(x0 + u * jnp.asarray(scale))
        return v, g * jnp.asarray(scale)

    def profile(data, start, free):
        """Minimise over the coordinates in ``free`` (scaled), the others held at ``start``."""
        idx = np.array([names.index(n) for n in free])
        x0 = jnp.asarray(np.asarray(start, dtype=np.float64))

        def f(uf):
            u = np.zeros(len(names))
            u[idx] = uf
            v, g = vg_full(jnp.asarray(u), x0, data)
            return float(v), np.asarray(g)[idx]

        uf = np.zeros(len(idx))
        best = math.inf
        for _ in range(30):                          # restart from the minimum until it stops improving
            r = minimize(f, uf, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, ftol=1e-15, gtol=1e-9))
            uf = r.x
            done = best - r.fun < 1e-7 * max(1.0, abs(r.fun))
            best = min(best, float(r.fun))
            if done:
                break
        x = np.asarray(x0).copy()
        x[idx] += uf * scale[idx]
        return best, x

    out = {}
    for variant, fixed in (("A", ("theta12", "dm21")), ("B", ())):
        free_base = [n for n in names if n not in fixed]
        res = dict(deltacp_true=[], dchi2_cpv=[], dchi2_mo=[], chi2_at_truth=[], cpv_fits=[], mo_fits=[])
        for dtrue in np.linspace(-np.pi, np.pi, a.n):
            truth = dict(centre, deltacp=float(dtrue))
            tvec = np.array([truth[n] for n in names])
            data = fm.expected(jnp.asarray(tvec))[0]
            res["chi2_at_truth"].append(float(chi2(jnp.asarray(tvec), data)))
            t23 = truth["theta23"]
            cpv = []
            for dtest in (0.0, np.pi):
                for o in (t23, np.pi / 2 - t23):
                    st = tvec.copy()
                    st[names.index("deltacp")], st[names.index("theta23")] = dtest, o
                    c, x = profile(data, st, [n for n in free_base if n != "deltacp"])
                    cpv.append(dict(deltacp_test=dtest, theta23_start=o, chi2=c, theta23=float(x[names.index("theta23")])))
            mo = []
            for dstart in (-np.pi / 2, 0.0, np.pi / 2, np.pi):
                for o in (t23, np.pi / 2 - t23):
                    st = tvec.copy()
                    st[names.index("deltacp")], st[names.index("theta23")] = dstart, o
                    st[names.index("dm31")] = M.DM31_IO
                    c, x = profile(data, st, free_base)
                    mo.append(dict(deltacp_start=dstart, theta23_start=o, chi2=c, dm31=float(x[names.index("dm31")]),
                                   valid=bool(x[names.index("dm31")] < 0)))
            res["deltacp_true"].append(float(dtrue))
            res["dchi2_cpv"].append(min(f["chi2"] for f in cpv))
            res["dchi2_mo"].append(min([f["chi2"] for f in mo if f["valid"]], default=math.inf))
            res["cpv_fits"].append(cpv)
            res["mo_fits"].append(mo)
            print(f"{variant} δ={dtrue:+.3f}: sqrt(dchi2) CPV {math.sqrt(max(res['dchi2_cpv'][-1], 0)):.4f}  "
                  f"MO {math.sqrt(max(res['dchi2_mo'][-1], 0)):.4f}", flush=True)
        res["sqrt_dchi2_cpv"] = [math.sqrt(max(v, 0.0)) for v in res["dchi2_cpv"]]
        res["sqrt_dchi2_mo"] = [math.sqrt(max(v, 0.0)) for v in res["dchi2_mo"]]
        out[variant] = res

    summary = {}
    if a.globes:
        g = json.load(open(a.globes))["variants"]
        for v in out:
            for kind in ("cpv", "mo"):
                b = np.array(out[v][f"sqrt_dchi2_{kind}"])
                r = np.array(g[v][f"sqrt_dchi2_{kind}"])
                tol = np.maximum(0.01 * r, 0.05)
                summary[f"{v}_{kind}"] = dict(max_abs_diff=float(np.max(np.abs(b - r))),
                                              max_diff_over_tolerance=float(np.max(np.abs(b - r) / tol)),
                                              passed=bool(np.all(np.abs(b - r) <= tol)))
        summary["rule"] = "pass if |sqrt(dchi2) BANANA - GLoBES| <= max(1 %, 0.05) at every point"
        summary["passed"] = all(x["passed"] for k, x in summary.items() if isinstance(x, dict))
    json.dump(dict(summary=summary, variants=out), open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
