"""Study A of PLAN.md: profiled fits with MINUIT, with and without BANANA's exact gradient.

The workload is check 1c's: CP-violation and mass-ordering sensitivities on Asimov data, now with all
N = 9 + 16 k nuisance parameters of the model profiled. True point: NuFIT 4.0 normal ordering,
true δCP on 12 points (−150° to 180° in 30° steps). For each true point, 12 fits:

- CP violation: test δCP ∈ {0, π} (fixed), θ23 started in both octants (4 fits);
- mass ordering: inverted ordering, δCP started at −π/2, 0, π/2, π, θ23 in both octants (8 fits).

Every fit is one MINUIT MIGRAD call (iminuit, tolerance 0.1, errordef 1), in scaled coordinates
(1 unit ≈ the prior width), from the same start, once per arm.

Strategy 0 (primary; the minimum only, which is all a profiled sensitivity needs). Only the gradient
differs between the arms:

- ``numerical``: MINUIT's own numerical derivatives (the usual setup);
- ``fd_batched``: central finite differences of the χ², all 2 n evaluations in one batched call
  (the best a gradient-free code can do on parallel hardware);
- ``exact``: BANANA's exact gradient (reverse-mode autodiff).

Strategy 1 (secondary; MINUIT also refines its error matrix, with numerical second derivatives
unless it is given a Hessian):

- ``numerical``: as above;
- ``exact_hessian``: BANANA's exact gradient and exact Hessian (autodiff), passed to MINUIT.

The arms run back to back on each fit, on the same machine, in an order that rotates from fit to fit.
JIT compilation is done before any timing.

    python profile_bench.py run --k 3 --points 0-11 --out bench_cpu
    python profile_bench.py run --k 3 --points 3,6,9 --strategy 1 --out bench_cpu
    python profile_bench.py summarize --out bench_cpu [--check1c sensitivity_check.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

ARMS = ("numerical", "fd_batched", "exact", "exact_hessian")
DEFAULT_ARMS = {0: "numerical,fd_batched,exact", 1: "numerical,exact_hessian"}
TRUE_DEG = np.arange(-150, 181, 30)                 # 12 true δCP values
FD_STEP = 1e-4                                      # in scaled units
OK_TOL = 0.01                                       # a fit fails if its χ² is this far above the best of the arms


def parse_points(s):
    out = []
    for part in s.replace("+", ",").split(","):          # "+" too: HTCondor splits queue lines on commas
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("run")
p.add_argument("--k", type=int, required=True)
p.add_argument("--points", default="0-11", help="indices into the 12 true δCP values, e.g. 0-11 or 0,5")
p.add_argument("--strategy", type=int, choices=(0, 1), default=0)
p.add_argument("--arms", help="default: all the arms of the strategy (module docstring)")
p.add_argument("--fits", default="all", help="'all', or indices of the 12 fits of each point (for tests)")
p.add_argument("--out", required=True)
p = sub.add_parser("summarize")
p.add_argument("--out", required=True)
p.add_argument("--check1c", help="check 1c's sensitivity_check.json, compared with the exact arm at k = 0")
a = ap.parse_args()


# ------------------------------------------------------------------------------------------- summarize
def bootstrap_ratio(num, den, groups, rng, n=4000):
    """Ratio of summed times, with a 95 % interval from resampling the true points."""
    g = np.unique(groups)
    sn = np.array([num[groups == x].sum() for x in g])
    sd = np.array([den[groups == x].sum() for x in g])
    r = sn.sum() / sd.sum()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    rb = sn[idx].sum(1) / sd[idx].sum(1)
    return float(r), float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))


def verdict(lo, hi):
    if lo > 2:
        return "exact gradient faster"
    if hi < 0.5:
        return "exact gradient slower"
    return "comparable"


if a.cmd == "summarize":
    rows = []
    for f in sorted(Path(a.out).glob("pb_*.json")):
        d = json.load(open(f))
        for fit in d["fits"]:
            rows.append(dict(fit, k=d["k"], n_nuisance=d["n_nuisance"], hw=f'{d["hardware"]["kind"]} s{d.get("strategy", 0)}'))
    rng = np.random.default_rng(0)
    out = dict(rule=f"per (hardware, N, arm): summed MIGRAD time over the fits, divided by the exact arm's; 95 % "
                    f"interval from resampling the 12 true points; 'exact gradient faster' if the interval is above "
                    f"2, 'slower' if below 0.5. A fit fails if invalid or its χ² is more than {OK_TOL} above the best "
                    f"of the arms.", results=[])
    lines = ["| hardware, strategy | N | arm | time per fit (s, median) | fits failed | time / exact (95 %) | verdict |",
             "|---|---|---|---|---|---|---|"]
    for hw in sorted({r["hw"] for r in rows}):
        for k in sorted({r["k"] for r in rows if r["hw"] == hw}):
            rs = [r for r in rows if r["hw"] == hw and r["k"] == k]
            keys = sorted({(r["point"], r["fit"]) for r in rs})
            by = {(r["point"], r["fit"], r["arm"]): r for r in rs}
            arms = [x for x in ARMS if any(r["arm"] == x for r in rs)]
            full = [kk for kk in keys if all((kk[0], kk[1], x) in by for x in arms)]
            best = {kk: min(by[(kk[0], kk[1], x)]["fval"] for x in arms) for kk in full}
            groups = np.array([kk[0] for kk in full])
            t = {x: np.array([by[(kk[0], kk[1], x)]["time_s"] for kk in full]) for x in arms}
            res = dict(hardware=hw, k=k, n_nuisance=rs[0]["n_nuisance"], n_fits=len(full), arms={})
            for x in arms:
                fl = [kk for kk in full if not by[(kk[0], kk[1], x)]["valid"]
                      or by[(kk[0], kk[1], x)]["fval"] > best[kk] + OK_TOL]
                e = dict(median_time_s=float(np.median(t[x])), total_time_s=float(t[x].sum()), n_failed=len(fl),
                         median_nfcn=float(np.median([by[(kk[0], kk[1], x)]["nfcn"] for kk in full])),
                         median_ngrad=float(np.median([by[(kk[0], kk[1], x)]["ngrad"] for kk in full])))
                ref = "exact" if "exact" in arms else ("exact_hessian" if "exact_hessian" in arms else None)
                if ref and x != ref:
                    r, lo, hi = bootstrap_ratio(t[x], t[ref], groups, rng)
                    e.update(ratio_to_exact=r, lo=lo, hi=hi, verdict=verdict(lo, hi))
                res["arms"][x] = e
                rr = f"{e['ratio_to_exact']:.1f} ({e['lo']:.1f}–{e['hi']:.1f})" if "ratio_to_exact" in e else "1"
                lines.append(f"| {hw} | {res['n_nuisance']} | {x} | {e['median_time_s']:.3g} | {len(fl)} / {len(full)} "
                             f"| {rr} | {e.get('verdict', '')} |")
            # sensitivity curves per arm: CPV = min over the CPV fits, MO = min over the valid MO fits
            curves = {}
            for x in arms:
                cpv, mo = {}, {}
                for kk in full:
                    r = by[(kk[0], kk[1], x)]
                    if r["kind"] == "cpv":
                        cpv[kk[0]] = min(cpv.get(kk[0], math.inf), r["fval"])
                    elif r["dm31"] < 0:
                        mo[kk[0]] = min(mo.get(kk[0], math.inf), r["fval"])
                pts = sorted(cpv)
                curves[x] = dict(points=pts, deltacp_true_deg=[float(TRUE_DEG[i]) for i in pts],
                                 sqrt_dchi2_cpv=[math.sqrt(max(cpv[i], 0)) for i in pts],
                                 sqrt_dchi2_mo=[math.sqrt(max(mo.get(i, math.inf), 0)) for i in pts])
            ref = "exact" if "exact" in curves else ("exact_hessian" if "exact_hessian" in curves else None)
            if ref:
                res["max_abs_sqrt_dchi2_diff_to_exact"] = {
                    x: max(float(np.max(np.abs(np.array(curves[x][c]) - np.array(curves[ref][c]))))
                           for c in ("sqrt_dchi2_cpv", "sqrt_dchi2_mo")) for x in arms if x != ref}
            res["curves"] = curves
            if a.check1c and k == 0 and "exact" in curves:
                ref = json.load(open(a.check1c))["variants"]["B"]
                xd = np.degrees(np.array(ref["deltacp_true"]))
                for c in ("cpv", "mo"):
                    yi = np.interp(curves["exact"]["deltacp_true_deg"], xd, ref[f"sqrt_dchi2_{c}"])
                    res[f"check1c_max_abs_diff_{c}"] = float(np.max(np.abs(yi - np.array(curves["exact"][f"sqrt_dchi2_{c}"]))))
            out["results"].append(res)
    json.dump(out, open(os.path.join(a.out, "bench_summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "bench.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for r in out["results"]:
        extra = {k_: v for k_, v in r.items() if k_.startswith("max_abs") or k_.startswith("check1c")}
        print(r["hardware"], r["n_nuisance"], extra)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------- run
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from iminuit import Minuit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

import bananafit as bf  # noqa: E402
import bananafit.likelihood  # noqa: E402,F401

jax.config.update("jax_enable_x64", True)
SCALE = dict(theta12=0.01, theta13=0.003, theta23=0.02, deltacp=0.1, dm21=2e-6, dm31=2e-5, rho_scale=0.02)

os.makedirs(a.out, exist_ok=True)
t0 = time.perf_counter()
an = M.build(a.k, priors="bayes")
ps = an.parameter_set
names = list(ps.names)
fm = bf.build_forward_model(an.samples, ps)
centre = {n: (M.NUFIT4[n] if n in M.NUFIT4 else 1.0) for n in names}
cvec = np.array([centre[n] for n in names])


def scale_of(i, n):
    if n in SCALE:
        return SCALE[n]
    pr = ps.specs[i].prior
    if hasattr(pr, "sigma"):
        return float(pr.sigma)
    return M.FAMILY_SIGMA[n.split("_")[0]]          # members of a correlated block: the family's width


scale = np.array([scale_of(i, n) for i, n in enumerate(names)])
lp_max = float(ps.log_prior(jnp.asarray(cvec)))
D = len(names)
n_nuis = len([n for n in names if n not in M.NUFIT4 and n != "rho_scale"])
print(f"k={a.k}: {n_nuis} nuisance parameters, {D} parameters; built in {time.perf_counter() - t0:.0f} s", flush=True)


def chi2_u(u, data):
    phys = jnp.asarray(cvec) + u * jnp.asarray(scale)
    mu = fm.expected(phys)[0]
    sat = jnp.sum(jnp.where(data > 0, data * jnp.log(jnp.where(data > 0, data, 1.0)) - data, 0.0))
    return (-2.0 * (bananafit.likelihood.poisson_loglike(mu, data) - sat) - 2.0 * (ps.log_prior(phys) - lp_max))


f_val = jax.jit(chi2_u)
f_grad = jax.jit(jax.grad(chi2_u))
f_hess = jax.jit(jax.hessian(chi2_u))
E = jnp.eye(D) * FD_STEP
f_fd = jax.jit(lambda u, data: (jax.vmap(lambda v: chi2_u(v, data))(u + E)
                                - jax.vmap(lambda v: chi2_u(v, data))(u - E)) / (2 * FD_STEP))

dev = jax.devices()[0]
cpu_model = ""
try:
    cpu_model = next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name"))
except (OSError, StopIteration):
    pass
hardware = dict(kind="gpu" if dev.platform in ("gpu", "cuda") else "cpu", device=str(dev), host=socket.gethostname(),
                cpu_model=cpu_model, python=platform.python_version(), jax=jax.__version__,
                xla_flags=os.environ.get("XLA_FLAGS", ""))
print("hardware", hardware, flush=True)

# warm-up (compilation) and the per-call costs on this machine
u_test = jnp.zeros(D)
data0 = fm.expected(jnp.asarray(cvec))[0]
arms = (a.arms or DEFAULT_ARMS[a.strategy]).split(",")
for f in (f_val, f_grad) + ((f_fd,) if "fd_batched" in arms else ()) + ((f_hess,) if "exact_hessian" in arms else ()):
    jax.block_until_ready(f(u_test, data0))


def per_call(f, n=5):
    t = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(f(u_test, data0))
    return (time.perf_counter() - t) / n


costs = dict(chi2_s=per_call(f_val), grad_s=per_call(f_grad))
if "fd_batched" in arms:
    costs["fd_batched_s"] = per_call(f_fd, 2)
if "exact_hessian" in arms:
    costs["hessian_s"] = per_call(f_hess, 2)
print("per-call costs", costs, flush=True)

i_d, i_t23, i_m = names.index("deltacp"), names.index("theta23"), names.index("dm31")


def run_fit(arm, data, start, fix_deltacp):
    d_j = jnp.asarray(data)

    def fcn(u):
        return float(f_val(jnp.asarray(u), d_j))

    grad = hess = g2 = None
    if arm in ("exact", "exact_hessian"):
        def grad(u):
            return np.asarray(f_grad(jnp.asarray(u), d_j))
    if arm == "exact_hessian":
        def hess(u):
            return np.asarray(f_hess(jnp.asarray(u), d_j))

        def g2(u):
            return np.diag(hess(u))
    elif arm == "fd_batched":
        def grad(u):
            return np.asarray(f_fd(jnp.asarray(u), d_j))
    u0 = (start - cvec) / scale
    m = Minuit(fcn, u0, grad=grad, hessian=hess, g2=g2, name=names)
    m.errordef = Minuit.LEAST_SQUARES
    m.errors = np.ones(D)
    m.strategy = a.strategy
    m.print_level = 0
    if fix_deltacp:
        m.fixed["deltacp"] = True
    t = time.perf_counter()
    m.migrad()
    dt = time.perf_counter() - t
    x = cvec + np.asarray(m.values) * scale
    return dict(arm=arm, time_s=dt, fval=float(m.fval), valid=bool(m.valid), edm=float(m.fmin.edm),
                nfcn=int(m.nfcn), ngrad=int(m.ngrad), nhessian=int(m.nhessian), accurate=bool(m.accurate),
                call_limit=bool(m.fmin.has_reached_call_limit),
                theta23=float(x[i_t23]), dm31=float(x[i_m]), deltacp=float(x[i_d]))


fit_sel = None if a.fits == "all" else set(parse_points(a.fits))
for pi in parse_points(a.points):
    dtrue = math.radians(float(TRUE_DEG[pi]))
    truth = cvec.copy()
    truth[i_d] = dtrue
    data = np.asarray(fm.expected(jnp.asarray(truth))[0])
    t23 = truth[i_t23]
    specs = [("cpv", dtest, o, False) for dtest in (0.0, math.pi) for o in (t23, math.pi / 2 - t23)]
    specs += [("mo", dst, o, True) for dst in (-math.pi / 2, 0.0, math.pi / 2, math.pi) for o in (t23, math.pi / 2 - t23)]
    fits = []
    for fi, (kind, dval, o, is_mo) in enumerate(specs):
        if fit_sel is not None and fi not in fit_sel:
            continue
        st = truth.copy()
        st[i_d], st[i_t23] = dval, o
        if is_mo:
            st[i_m] = M.DM31_IO
        order = arms[fi % len(arms):] + arms[:fi % len(arms)]
        for arm in order:
            r = run_fit(arm, data, st, fix_deltacp=(kind == "cpv"))
            r.update(point=pi, fit=fi, kind=kind, deltacp_start=dval, theta23_start=o)
            fits.append(r)
            print(f"p{pi} fit{fi:2d} {kind} {arm:10s} {r['time_s']:8.2f} s  chi2 {r['fval']:.4f}  nfcn {r['nfcn']:6d}  "
                  f"ngrad {r['ngrad']:5d}  valid {r['valid']}", flush=True)
    out = dict(k=a.k, n_nuisance=n_nuis, n_params=D, point=pi, deltacp_true_deg=float(TRUE_DEG[pi]), strategy=a.strategy,
               hardware=hardware, costs=costs, fits=fits)
    tag = f"{hardware['kind']}_s{a.strategy}_k{a.k}_p{pi:02d}"
    json.dump(out, open(os.path.join(a.out, f"pb_{tag}.json"), "w"), indent=1)
print("done", flush=True)
