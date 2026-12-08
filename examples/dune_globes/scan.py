"""Figure 3 of PLAN.md: random walk and NUTS on this example's posterior, for N = 9 ... 201 nuisances.

Stages (each writes into ``--out``):

  prep --k K            timings, MAP, ridge along θ23, Laplace covariance, NUTS step-size calibration
                        -> prep_kK.npz, prep_kK.json
  pilot-hop             hop probabilities from short runs at k = 1 on MCMC seeds of their own, then frozen
                        -> hop_choice.json
  run --k K --sampler {rw,nuts} --seed S
                        one run, sampled in chunks until every parameter has R-hat < 1.01 and ESS >= 400
                        (or the time cap is hit, in which case the run does not count)
                        -> run_kK_SAMPLER_sS.json, *_chains.npz, *_monitor/ (the live page's files)
  compare               ESS per second, the verdicts and the agreement checks -> compare.json, compare.md
  postcov --k K --dest F
                        covariance of the pooled draws of runs (default rw_s1, rw_s2), for run --cov

Both samplers start from the same points (half the chains at the MAP, half at the lower-octant maximum of
the ridge) with the same Laplace covariance and the same ridge-following octant hop.

    python scan.py --out runs prep --k 1
    python scan.py --out runs run --k 1 --sampler nuts --seed 1
    python -m bananafit.monitor runs/run_k1_nuts_s1_monitor      # watch it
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

OSC = ("theta12", "theta13", "theta23", "deltacp", "dm21", "dm31")
HEADLINE = ("min", "octant", "deltacp", "dm32", "median")
ESS_TARGET, RHAT_TARGET, DIV_MAX = 400.0, 1.01, 0.01
HOP_GRID = dict(rw=(0.05, 0.1, 0.2, 0.3), nuts=(0.1, 0.3, 0.6, 0.9))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="runs")
ap.add_argument("--smoke", action="store_true", help="tiny sizes, for a CPU check of the whole pipeline")
ap.add_argument("--chains", type=int, default=16)
ap.add_argument("--shifts", action="store_true", help="study B of PLAN.md: the model with the energy-scale and "
                                                     "resolution systematics (model.build(k, shifts=True))")
ap.add_argument("--kernel", choices=("tent", "gauss", "hard"), default="tent",
                help="with --shifts: re-binning kernel (tent: study B; gauss: study B'; hard: MaCh3 binning)")
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("prep")
p.add_argument("--k", type=int, required=True)
p = sub.add_parser("pilot-hop")
p.add_argument("--budget", type=float, default=300.0, help="sampling seconds per pilot run")
p = sub.add_parser("run")
p.add_argument("--k", type=int, required=True)
p.add_argument("--sampler", choices=("rw", "nuts"), required=True)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--cap", type=float, default=3 * 3600.0, help="sampling seconds after which the run stops anyway")
p.add_argument("--cov", help="npz whose 'cov' replaces the Laplace covariance, for both the proposal and the mass "
                             "matrix (the follow-up of PLAN.md; not used by the pre-registered scan)")
sub.add_parser("compare")
p = sub.add_parser("postcov")
p.add_argument("--k", type=int, required=True)
p.add_argument("--runs", default="rw_s1,rw_s2", help="runs whose pooled draws give the covariance")
p.add_argument("--dest", required=True, help="output npz (cov, n_draws, source), for run --cov")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SM = a.smoke
NC = 4 if SM else a.chains


def dump(name, obj):
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    return json.load(open(os.path.join(a.out, name)))


# ---------------------------------------------------------------------------------------------- compare
def _verdict(lo, hi):
    if lo > math.log(2):
        return "NUTS faster"
    if hi < math.log(0.5):
        return "random walk faster"
    return "comparable"


if a.cmd == "postcov":
    pos = [np.load(os.path.join(a.out, f"run_k{a.k}_{r}_chains.npz"))["positions"] for r in a.runs.split(",")]
    pos = np.concatenate([x.reshape(-1, x.shape[-1]) for x in pos]).astype(np.float64)
    src = "pooled draws of " + " and ".join(f"run_k{a.k}_{r}" for r in a.runs.split(","))
    np.savez(a.dest, cov=np.cov(pos, rowvar=False), n_draws=len(pos), source=src)
    print(f"wrote {a.dest}: {src}, {len(pos)} draws")
    sys.exit(0)


if a.cmd == "compare":
    runs = {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("run_k") and f.endswith(".json"):
            r = json.load(open(os.path.join(a.out, f)))
            runs.setdefault(r["k"], {}).setdefault(r["sampler"], []).append(r)
    table, verdicts, checks = [], {}, []
    for k in sorted(runs):
        by = runs[k]
        ok = {s: [r for r in rs if r["counts"]] for s, rs in by.items()}
        row = dict(k=k, n_nuisance=by[next(iter(by))][0]["n_nuisance"])
        for s, rs in ok.items():
            for q in HEADLINE:
                L = [math.log(r["rate"][q]) for r in rs if r["rate"][q] > 0]
                se = [r["rate_log_se"][q] for r in rs if r["rate"][q] > 0]
                if not L:
                    continue
                spread = (L[0] - L[-1]) / 2 if len(L) > 1 else 0.0
                row[f"{s}_{q}"] = dict(log_rate=float(np.mean(L)),
                                       se=float(math.sqrt(np.mean(np.square(se)) / len(L) + spread ** 2)))
        if all(s in ok and ok[s] for s in ("rw", "nuts")):
            verdicts[k] = {}
            for q in HEADLINE:
                if f"nuts_{q}" not in row or f"rw_{q}" not in row:
                    continue
                d = row[f"nuts_{q}"]["log_rate"] - row[f"rw_{q}"]["log_rate"]
                s = math.hypot(row[f"nuts_{q}"]["se"], row[f"rw_{q}"]["se"])
                verdicts[k][q] = dict(ratio=math.exp(d), lo=math.exp(d - 1.96 * s), hi=math.exp(d + 1.96 * s),
                                      verdict=_verdict(d - 1.96 * s, d + 1.96 * s))
            # agreement: each quantity, pooled per sampler (mean over seeds), within 3 combined MCSE
            for q in ok["rw"][0]["agree"]:
                v = {s: (np.mean([r["agree"][q]["value"] for r in ok[s]]),
                         math.sqrt(np.sum([r["agree"][q]["mcse"] ** 2 for r in ok[s]])) / len(ok[s]))
                     for s in ("rw", "nuts")}
                d = abs(v["rw"][0] - v["nuts"][0])
                sd = math.hypot(v["rw"][1], v["nuts"][1])
                checks.append(dict(k=k, quantity=q, rw=v["rw"][0], nuts=v["nuts"][0], pull=d / sd if sd > 0 else None,
                                   ok=bool(d <= 3 * sd)))
        table.append(row)
    crossover = next((k for k in sorted(verdicts) if verdicts[k].get("min", {}).get("verdict") == "NUTS faster"), None)
    not_counted = [f"k{r['k']} {r['sampler']} s{r['seed']}: {r['why_not']}" for k in runs for s in runs[k]
                   for r in runs[k][s] if not r["counts"]]
    out = dict(table=table, verdicts=verdicts, agreement=checks, all_agree=all(c["ok"] for c in checks),
               crossover_k=crossover, not_counted=not_counted)
    dump("compare.json", out)
    lines = ["| N | quantity | NUTS / random walk (95 % interval) | verdict |", "|---|---|---|---|"]
    for k, v in verdicts.items():
        for q, x in v.items():
            nn = next(r["n_nuisance"] for r in table if r["k"] == k)
            lines.append(f"| {nn} | {q} | {x['ratio']:.2f} ({x['lo']:.2f}–{x['hi']:.2f}) | {x['verdict']} |")
    lines += ["", f"Crossover (smallest N where NUTS is faster on the smallest ESS): "
              + ("none" if crossover is None else str(next(r["n_nuisance"] for r in table if r["k"] == crossover)))]
    bad = [c for c in checks if not c["ok"]]
    lines.append("Agreement: all within 3 combined MCSE." if not bad else
                 "Agreement FAILED: " + ", ".join(f"k={c['k']} {c['quantity']} (pull {c['pull']:.1f})" for c in bad))
    if not_counted:
        lines.append("Runs that do not count: " + "; ".join(not_counted))
    open(os.path.join(a.out, "compare.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0)

# ---------------------------------------------------------------------------------------------- model
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import bananafit as bf  # noqa: E402
from bananafit.diagnostics import ess as ess_fn, lockstep_efficiency  # noqa: E402
from bananafit.monitor import RunMonitor, octant_fraction  # noqa: E402
from bananafit.sampling import conditional_modes, map_fit, octant_mirror_hop, run_mcmc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402

K = 1 if a.cmd == "pilot-hop" else a.k
print("devices", jax.devices(), "bananafit", bf.__version__, flush=True)
t0 = time.perf_counter()
AN = M.build(K, shifts=a.shifts, kernel=a.kernel)
ps = AN.parameter_set
TRUE = M.truth(AN)
fm, DATA = M.pseudo_data(AN, TRUE, seed=1)
post = bf.make_posterior(fm, DATA, ps)
LD = post.logdensity
names = list(ps.free_names)
all_names = list(ps.names)
i23 = names.index("theta23")
N_NUIS = len([n for n in names if n not in OSC and n != "rho_scale"])
print(f"k={K}: {N_NUIS} nuisance parameters, {ps.n_free} free in all; built in {time.perf_counter() - t0:.0f} s",
      flush=True)


def timeit(f, x, n=10):
    jax.block_until_ready(f(x))
    t = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(f(x))
    return (time.perf_counter() - t) / n


def physical(pos):
    flat = jnp.asarray(pos.reshape(-1, pos.shape[-1]))
    return np.asarray(jax.vmap(ps.constrain)(flat)).reshape(pos.shape[0], pos.shape[1], -1)


def ess_1d(x):
    from blackjax import diagnostics as bd
    if np.ptp(x) == 0:
        return float("nan")
    return float(np.ravel(bd.effective_sample_size(jnp.asarray(x), chain_axis=0, sample_axis=1))[0])


def jackknife(f, pos):
    """Delete-one-chain jackknife: (value on all chains, standard error)."""
    v = f(pos)
    n = pos.shape[0]
    reps = np.array([f(np.delete(pos, i, axis=0)) for i in range(n)])
    return v, float(np.sqrt((n - 1) / n * np.sum((reps - reps.mean()) ** 2)))


def ridge_peak(grid, lds, mask):
    idx = np.flatnonzero(mask)
    j = idx[np.argmax(lds[idx])]
    if 0 < j < len(grid) - 1:
        y0, y1, y2 = lds[j - 1], lds[j], lds[j + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(grid[j] + 0.5 * (y0 - y2) / den * (grid[1] - grid[0]))
    return float(grid[j])


def make_hop(grid, modes, c):
    """octant_mirror_hop about z23 = c (conjugated by a translation): an involution with unit |Jacobian|."""
    e = jnp.zeros(ps.n_free).at[i23].set(1.0)
    m = octant_mirror_hop(i23, np.asarray(grid) - c, modes)
    return lambda z: m(z - c * e) + c * e


def prep_file(k):
    return os.path.join(a.out, f"prep_k{k}.npz")


HESS_CHUNK = 16   # Hessian rows per batch; with --kernel gauss each row carries an (events x bin edges) matrix


def hessian_rows(fun, z):
    """jax.jacrev(jax.grad(fun))(z), built HESS_CHUNK rows at a time so that memory stays bounded."""
    rows = jax.jit(jax.vmap(lambda z, e: jax.vjp(jax.grad(fun), z)[1](e)[0], in_axes=(None, 0)))
    eye = jnp.eye(z.shape[0], dtype=z.dtype)
    return np.concatenate([np.asarray(rows(z, eye[j:j + HESS_CHUNK])) for j in range(0, z.shape[0], HESS_CHUNK)])


# ---------------------------------------------------------------------------------------------- prep
if a.cmd == "prep":
    info = dict(k=K, n_nuisance=N_NUIS, n_free=ps.n_free)
    one = jnp.asarray(ps.init_z)
    many = jnp.tile(one, (NC, 1))
    info["t_logp_1"] = timeit(jax.jit(LD), one)
    info["t_logp_nc"] = timeit(jax.jit(jax.vmap(LD)), many)
    info["t_grad_1"] = timeit(jax.jit(jax.value_and_grad(LD)), one)
    info["t_grad_nc"] = timeit(jax.jit(jax.vmap(jax.value_and_grad(LD))), many)
    print("timings (s):", {k: round(v, 5) for k, v in info.items() if k.startswith("t_")}, flush=True)

    t = time.perf_counter()
    z_map, ld_map = map_fit(jax.jit(LD), one, n_steps=30 if SM else 500)
    info["t_map"] = time.perf_counter() - t
    j23 = all_names.index("theta23")
    print(f"MAP: logp {float(ld_map):.3f}, sin2_23 {math.sin(float(ps.constrain(z_map)[j23])) ** 2:.4f}", flush=True)

    zt = abs(float(z_map[i23]))
    grid = np.linspace(float(z_map[i23]) - 1.5, float(z_map[i23]) + 1.5, 5 if SM else 31)
    t = time.perf_counter()
    modes, lds = conditional_modes(LD, z_map, i23, grid, n_steps=10 if SM else 200)
    lds = np.asarray(lds)
    s2 = np.array([math.sin(float(ps.constrain(jnp.asarray(m))[j23])) ** 2 for m in np.asarray(modes)])
    z_up, z_lo = ridge_peak(grid, lds, s2 > 0.5), ridge_peak(grid, lds, s2 < 0.5)
    c = 0.5 * (z_up + z_lo)
    lower, ldl = conditional_modes(LD, z_map, i23, [z_lo], n_steps=10 if SM else 200)
    mirror = np.asarray(lower[0])
    info["t_ridge"] = time.perf_counter() - t
    info["ridge"] = dict(z_upper=z_up, z_lower=z_lo, hop_centre_z=c, ld_lower_minus_map=float(ldl[0] - ld_map))
    print(f"ridge: maxima at z23 {z_up:+.3f} / {z_lo:+.3f}; logp(lower) - logp(MAP) = "
          f"{info['ridge']['ld_lower_minus_map']:+.3f}", flush=True)
    hop = make_hop(grid, np.asarray(modes), c)

    # Laplace covariance: reverse-over-reverse Hessian; precision eigenvalues floored at 1/10 (z-variance <= 10)
    t = time.perf_counter()
    hess = hessian_rows(LD, z_map)
    prec = -0.5 * (hess + hess.T)
    w, V = np.linalg.eigh(prec)
    cov = (V / np.maximum(w, 0.1)) @ V.T
    cov = 0.5 * (cov + cov.T)
    info["t_hessian"] = time.perf_counter() - t
    info["precision_eig_min_max"] = [float(w[0]), float(w[-1])]
    info["n_eig_floored"] = int(np.sum(w < 0.1))
    print(f"Laplace: precision eigenvalues {w[0]:.3g} .. {w[-1]:.3g}, {info['n_eig_floored']} floored", flush=True)

    half = NC // 2
    init = jnp.concatenate([jnp.tile(z_map, (half, 1)), jnp.tile(jnp.asarray(mirror), (NC - half, 1))])
    t = time.perf_counter()
    r = run_mcmc(LD, init, algorithm="nuts", inverse_mass_matrix=jnp.asarray(cov), warmup="step-size",
                 n_warmup=5 if SM else 200, n_samples=3 if SM else 20, seed=7, max_num_doublings=3 if SM else 8,
                 hop_prob=0.2, hop_move_fn=hop)
    jax.block_until_ready(r.positions)
    info["nuts_cal"] = dict(wall_s=time.perf_counter() - t, step_size=np.asarray(r.tuned["step_size"]).tolist(),
                            lockstep=lockstep_efficiency(r), divergent=int(np.sum(np.asarray(r.info["is_divergent"]))))
    print("NUTS calibration:", {k: v for k, v in info["nuts_cal"].items() if k != "step_size"}, flush=True)
    np.savez(prep_file(K), z_map=np.asarray(z_map), mirror=mirror, grid=grid, modes=np.asarray(modes), lds=lds,
             c=c, cov=cov, hess=hess)
    dump(f"prep_k{K}.json", info)
    sys.exit(0)

# ---------------------------------------------------------------------------------------------- sampling
P = np.load(prep_file(K))
PI = load(f"prep_k{K}.json")
HOP = make_hop(P["grid"], P["modes"], float(P["c"]))
COV = jnp.asarray(np.load(a.cov)["cov"] if getattr(a, "cov", None) else P["cov"])
half = NC // 2
INIT = jnp.concatenate([jnp.tile(jnp.asarray(P["z_map"]), (half, 1)), jnp.tile(jnp.asarray(P["mirror"]), (NC - half, 1))])


class _Stop(Exception):
    pass


def sample(sampler, hop_prob, seed, mon_dir, *, cap, stop_on_target=True):
    """Warmup, then sampling in monitored chunks until the targets (or ``cap`` seconds). Returns the run dict."""
    res = dict(sampler=sampler, hop_prob=hop_prob, seed=seed, n_chains=NC)
    hop_kw = dict(hop_prob=hop_prob, hop_move_fn=HOP) if hop_prob > 0 else {}
    if sampler == "rw":
        thin = 5 if SM else max(20, ps.n_free)           # about one kept draw per d steps
        kw = dict(algorithm="rwm", proposal_cov=COV, **hop_kw)
        t = time.perf_counter()
        w = run_mcmc(LD, INIT, n_warmup=50 if SM else 5000, n_samples=1, seed=11 + 100 * seed, **kw)
        jax.block_until_ready(w.positions)
        res["wall_warmup_s"] = time.perf_counter() - t
        start, skw = w.positions[:, -1], dict(n_warmup=0, thinning=thin, **kw)
        per_draw = 1.2 * thin * PI["t_logp_nc"]
        n_max = 20_000      # kept draws requested; the run stops at the targets or the cap long before
        res["thinning"] = thin
    else:
        step0 = float(np.ravel(PI["nuts_cal"]["step_size"])[0])
        kw = dict(algorithm="nuts", inverse_mass_matrix=COV, max_num_doublings=3 if SM else 8, **hop_kw)
        t = time.perf_counter()
        w = run_mcmc(LD, INIT, warmup="step-size", step_size=step0, n_warmup=5 if SM else 200, n_samples=1,
                     seed=21 + 100 * seed, **kw)
        jax.block_until_ready(w.positions)
        res["wall_warmup_s"] = time.perf_counter() - t
        step = float(np.ravel(w.tuned["step_size"])[0])
        res["step_size"] = step
        start, skw = w.positions[:, -1], dict(warmup="none", step_size=step, n_warmup=0, **kw)
        per_draw = (PI["nuts_cal"]["lockstep"]["mean_max_steps"] + (1 if hop_kw else 0)) * PI["t_grad_nc"]
        n_max = 100_000
    every = 2 if SM else int(max(10, 60 / per_draw))               # about a minute per chunk

    class StopMonitor(RunMonitor):
        def update(self, *args):
            super().update(*args)
            last = self._history[-1]
            if time.time() - self._t0 >= cap:
                raise _Stop
            if stop_on_target and last["min_ess"] is not None and last["min_ess"] >= ESS_TARGET \
                    and last["max_rhat"] is not None and last["max_rhat"] < RHAT_TARGET:
                raise _Stop

    mon = StopMonitor(mon_dir, every=every, parameter_set=ps, watch=["theta23", "dm31", "deltacp"],
                      derived={"P(upper octant)": octant_fraction(ps)})
    try:
        # the sampler precomputes one key per step of n_samples * thinning, so n_samples must stay bounded
        run_mcmc(LD, start, n_samples=12 if SM else n_max, seed=12 + 100 * seed, monitor=mon, **skw)
    except _Stop:
        pass
    summ = json.load(open(os.path.join(mon_dir, "summary.json")))
    res["wall_sample_s"] = summ["elapsed_s"]
    files = sorted(f for f in os.listdir(os.path.join(mon_dir, "chunks")) if f.endswith(".npz"))
    parts = [np.load(os.path.join(mon_dir, "chunks", f)) for f in files]
    pos = np.concatenate([q["positions"] for q in parts], axis=1)
    info = {kk[5:]: np.concatenate([q[kk] for q in parts], axis=1) for kk in parts[0].files if kk.startswith("info_")}
    res["n_samples"], res["every"] = int(pos.shape[1]), every
    if "is_divergent" in info:
        res["divergent_fraction"] = float(np.mean(info["is_divergent"]))
    if "is_hop" in info:
        nh = float(np.mean(info["is_hop"]))
        res["hop_acceptance"] = float(np.mean(info["hop_accepted"])) / nh if nh > 0 else None
    return res, pos, info


def analyse(res, pos):
    class _Run:
        positions = jnp.asarray(pos)
    e = ess_fn(_Run, names=names, parameter_set=ps)
    ph = physical(pos)
    j = {n: all_names.index(n) for n in ("theta23", "deltacp", "dm31", "dm21")}
    s2 = np.sin(ph[..., j["theta23"]]) ** 2
    dm32 = ph[..., j["dm31"]] - ph[..., j["dm21"]]
    dcp = ph[..., j["deltacp"]]
    ind = (s2 > 0.5).astype(float)
    ess_oct = ess_1d(ind)
    from blackjax import diagnostics as bd
    rhat = {n: float(np.ravel(bd.potential_scale_reduction(jnp.asarray(pos[..., i]), chain_axis=0, sample_axis=1))[0])
            for i, n in enumerate(names)}
    headline = dict(min=float(min(e.values())), median=float(np.median(list(e.values()))),
                    octant=ess_oct if np.isfinite(ess_oct) else 0.0, deltacp=e["deltacp"], dm32=ess_1d(dm32))
    # the agreement quantities, each with a delete-one-chain jackknife standard error
    mu = math.atan2(np.sin(dcp).mean(), np.cos(dcp).mean())           # δCP: quantiles on the circle around its mean

    def rot(x):
        return (x - mu + np.pi) % (2 * np.pi) - np.pi + mu

    def q(x, p):
        return float(np.quantile(x.ravel(), p))

    agree = {}
    for name, x, f in (("P(upper octant)", ind, lambda x: float(x.mean())),
                       ("deltacp median", rot(dcp), lambda x: q(x, 0.5)),
                       ("deltacp 68% width", rot(dcp), lambda x: q(x, 0.84) - q(x, 0.16)),
                       ("sin2theta23 median", s2, lambda x: q(x, 0.5)),
                       ("sin2theta23 68% width", s2, lambda x: q(x, 0.84) - q(x, 0.16)),
                       ("dm32 median", dm32, lambda x: q(x, 0.5)),
                       ("dm32 68% width", dm32, lambda x: q(x, 0.84) - q(x, 0.16))):
        v, se = jackknife(f, x)
        agree[name] = dict(value=v, mcse=se)
    rate = {k: (v / res["wall_sample_s"] if v and np.isfinite(v) else 0.0) for k, v in headline.items()}
    # log-rate standard error from the jackknife of each headline ESS over chains
    rate_log_se = {}
    for k_, fn in (("octant", lambda x: ess_1d(x)), ("dm32", lambda x: ess_1d(x)), ("deltacp", None),
                   ("min", None), ("median", None)):
        if fn is not None:
            x = ind if k_ == "octant" else dm32
            v, se = jackknife(lambda y: fn(y), x)
            rate_log_se[k_] = float(se / v) if v and np.isfinite(v) and v > 0 else float("inf")
    for k_, sel in (("deltacp", lambda ee: ee["deltacp"]), ("min", lambda ee: min(ee.values())),
                    ("median", lambda ee: float(np.median(list(ee.values()))))):
        reps = []
        for i in range(pos.shape[0]):
            class _R:
                positions = jnp.asarray(np.delete(pos, i, axis=0))
            reps.append(sel(ess_fn(_R, names=names, parameter_set=ps)) * pos.shape[0] / (pos.shape[0] - 1))
        reps = np.array(reps)
        v = headline[k_]
        rate_log_se[k_] = float(np.sqrt((len(reps) - 1) / len(reps) * np.sum((reps - reps.mean()) ** 2)) / v) if v > 0 else float("inf")
    max_rhat = max(rhat.values())
    why = []
    if max_rhat >= RHAT_TARGET:
        why.append(f"max R-hat {max_rhat:.3f}")
    if headline["min"] < ESS_TARGET:
        why.append(f"min ESS {headline['min']:.0f}")
    if res.get("divergent_fraction", 0.0) >= DIV_MAX:
        why.append(f"divergent {100 * res['divergent_fraction']:.1f} %")
    res.update(ess=e, rhat=rhat, max_rhat=max_rhat, headline_ess=headline, rate=rate, rate_log_se=rate_log_se,
               agree=agree, counts=not why, why_not="; ".join(why))
    return res


# ---------------------------------------------------------------------------------------------- pilot-hop
if a.cmd == "pilot-hop":
    out = {}
    for sampler, grid in HOP_GRID.items():
        out[sampler] = {}
        for hp in grid[:2] if SM else grid:
            res, pos, _ = sample(sampler, hp, 1000 + int(100 * hp), os.path.join(a.out, f"pilot_{sampler}_h{hp}"),
                                 cap=a.budget if not SM else 5, stop_on_target=False)
            ph = physical(pos)
            ind = (np.sin(ph[..., all_names.index("theta23")]) ** 2 > 0.5).astype(float)
            e = ess_1d(ind)
            out[sampler][str(hp)] = dict(octant_ess=e, wall_sample_s=res["wall_sample_s"],
                                         octant_ess_per_s=(e / res["wall_sample_s"]) if np.isfinite(e) else 0.0,
                                         hop_acceptance=res.get("hop_acceptance"))
            print(sampler, hp, out[sampler][str(hp)], flush=True)
        best = max(out[sampler], key=lambda h: out[sampler][h]["octant_ess_per_s"])
        out[sampler]["chosen"] = float(best)
    dump("hop_choice.json", out)
    print("chosen:", {s: out[s]["chosen"] for s in out}, flush=True)
    sys.exit(0)

# ---------------------------------------------------------------------------------------------- run
choice = load("hop_choice.json")
hp = float(choice[a.sampler]["chosen"])
tag = f"run_k{K}_{a.sampler}_s{a.seed}"
print(f"{time.strftime('%H:%M:%S')} {tag}: hop probability {hp}", flush=True)
res, pos, info = sample(a.sampler, hp, a.seed, os.path.join(a.out, f"{tag}_monitor"), cap=5 if SM else a.cap)
res.update(k=K, n_nuisance=N_NUIS, cov_source=a.cov or "laplace", shifts=bool(a.shifts),
           kernel=a.kernel if a.shifts else None)
res = analyse(res, pos)
dump(f"{tag}.json", res)
np.savez_compressed(os.path.join(a.out, f"{tag}_chains.npz"), positions=pos.astype(np.float32))
print(json.dumps(dict(run=tag, counts=res["counts"], why_not=res["why_not"], n_samples=res["n_samples"],
                      wall_sample_s=round(res["wall_sample_s"]), wall_warmup_s=round(res["wall_warmup_s"]),
                      headline_ess={k: round(v, 1) for k, v in res["headline_ess"].items()})), flush=True)
