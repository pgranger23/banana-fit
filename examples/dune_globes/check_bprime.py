"""Study B' checks 1, 2 and 4 (PLAN.md), on the CPU at k = 0. Check 3 is the prep's NUTS calibration
(``scan.py --shifts --kernel gauss prep --k 0``).

    python check_bprime.py OUTDIR        # about 1.5 h on 4 CPU threads, under 5 GB of memory
    python fig_bprime.py checks OUTDIR   # its figures

Writes check_bprime.json, check1_scans.npz (the line scans) and check2_mu.npz (the nominal spectra).
"""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
import bananafit as bf, model as M
from bananafit.sampling import map_fit

OUT = sys.argv[1]
SCAN = ["MuEScaleFD", "HadEScaleSqrtFD", "TotalEScaleFD", "MuResFD", "EMEScaleFD", "glb_err_numu_sig"]
CHUNK = 8          # scan points per vmapped batch (200 needed > 60 GB with the Gaussian kernel)
HCHUNK = 6         # Hessian directions per batch
res = {}
t0 = time.perf_counter()


def hessian_chunked(fun):
    """Hessian as forward-over-reverse products, HCHUNK directions at a time (jax.hessian does all at once)."""
    hvp = jax.jit(jax.vmap(lambda z, v: jax.jvp(jax.grad(fun), (z,), (v,))[1], in_axes=(None, 0)))

    def h(z):
        n = z.shape[0]; E = jnp.eye(n, dtype=z.dtype)
        H = np.concatenate([np.asarray(hvp(z, E[j:j + HCHUNK])) for j in range(0, n, HCHUNK)])
        return 0.5 * (H + H.T)
    return h
AN = {k: M.build(0, shifts=True, kernel=k) for k in ("gauss", "tent", "hard")}
print(f"built in {time.perf_counter() - t0:.0f} s", flush=True)
res["resolution"] = AN["gauss"].meta["energy_kernel"]


def zt(A, T):
    return jnp.asarray(A.parameter_set.unconstrain(jnp.asarray([T[n] for n in A.parameter_set.names])))


# ------------------------------------------------------------------ check 1: smoothness of log p along the shifts
scan = {}
for kern in ("gauss", "tent"):
    A = AN[kern]; ps = A.parameter_set; T = M.truth(A)
    fm, D = M.pseudo_data(A, T, seed=1)
    LD = bf.make_posterior(fm, D, ps).logdensity
    vg = jax.jit(jax.vmap(jax.value_and_grad(LD)))
    free = list(ps.free_names); z0 = zt(A, T)
    for par in SCAN:
        i = free.index(par); sig = M.SHIFT_SIGMA.get(par, 0.05)
        xs = np.linspace(-3 * sig, 3 * sig, 3001)
        Z = jnp.tile(z0, (len(xs), 1)).at[:, i].set(z0[i] + xs)
        V, G = [], []
        for j in range(0, len(xs), CHUNK):     # small batches: each point carries an (events x edges) kernel matrix
            v, g = vg(Z[j:j + CHUNK]); V.append(np.asarray(v)); G.append(np.asarray(g)[:, i])
        V, G = np.concatenate(V), np.concatenate(G)
        resid = np.diff(V) - 0.5 * (G[1:] + G[:-1]) * np.diff(xs)
        core = np.abs(xs) <= sig
        xc, gc = xs[core], G[core]
        fine = np.max(np.abs(np.diff(gc) / np.diff(xc)))
        coarse = np.max(np.abs(np.diff(gc[::30]) / np.diff(xc[::30])))
        scan[(kern, par)] = dict(xs=xs, logp=V, grad=G)
        r = dict(max_jump=float(np.max(np.abs(resid))), fine_over_coarse=float(fine / coarse))
        if par in M.SHIFT_SIGMA:
            r["pass"] = bool(r["max_jump"] < 1e-4 and r["fine_over_coarse"] <= 1.5)
        res.setdefault("check1", {}).setdefault(kern, {})[par] = r
        print(f"check 1 {kern:5s} {par:18s} max jump {r['max_jump']:.2e}  fine/coarse {r['fine_over_coarse']:.2f}"
              f"  {r.get('pass', 'control')}  ({time.perf_counter() - t0:.0f} s)", flush=True)
res["check1_pass"] = all(v["pass"] for v in res["check1"]["gauss"].values() if "pass" in v)
np.savez(f"{OUT}/check1_scans.npz", **{f"{k}__{p}__{q}": v[q] for (k, p), v in scan.items() for q in v})

# ------------------------------------------------------------------ check 2: nominal spectra against hard binning
mu = {}
for kern, A in AN.items():
    T = M.truth(A); fm = bf.build_forward_model(A.samples, A.parameter_set)
    mu[kern] = np.asarray(fm.expected(jnp.asarray([T[n] for n in A.parameter_set.names]))[0])
big = mu["hard"] > 20
for kern in ("gauss", "tent"):
    d = np.abs(mu[kern][big] / mu["hard"][big] - 1)
    res.setdefault("check2", {})[kern] = dict(median_pct=100 * float(np.median(d)), max_pct=100 * float(np.max(d)),
                                              total_pct=100 * float(mu[kern].sum() / mu["hard"].sum() - 1))
    print(f"check 2 {kern}: per-bin change vs hard, median {res['check2'][kern]['median_pct']:.2f} %, "
          f"max {res['check2'][kern]['max_pct']:.2f} %, total {res['check2'][kern]['total_pct']:+.2f} %", flush=True)
np.savez(f"{OUT}/check2_mu.npz", **mu)

# ------------------------------------------------------------------ check 4: bias against hard binning (Asimov)
TH = M.truth(AN["hard"])
fm_h = bf.build_forward_model(AN["hard"].samples, AN["hard"].parameter_set)
ASIMOV = fm_h.expected(jnp.asarray([TH[n] for n in AN["hard"].parameter_set.names]))[0]


def fit(A):
    ps = A.parameter_set; T = M.truth(A)
    fm = bf.build_forward_model(A.samples, ps)
    LD = bf.make_posterior(fm, ASIMOV, ps).logdensity
    z0 = zt(A, T)
    zm, _ = map_fit(jax.jit(LD), z0, n_steps=500)
    f = jax.jit(lambda z: -LD(z)); g = jax.jit(jax.grad(lambda z: -LD(z))); h = hessian_chunked(lambda z: -LD(z))
    r = minimize(lambda z: float(f(jnp.asarray(z))), np.asarray(zm), jac=lambda z: np.asarray(g(jnp.asarray(z))),
                 hess=lambda z: np.asarray(h(jnp.asarray(z))), method="trust-exact", options=dict(gtol=1e-7))
    zm = jnp.asarray(r.x)
    cov_z = np.linalg.inv(np.asarray(h(zm)))
    J = np.asarray(jax.jacfwd(ps.constrain)(zm))
    cov = J @ cov_z @ J.T
    phys = np.asarray(ps.constrain(zm)); names = list(ps.names)
    i23, idc, i31, i21 = (names.index(n) for n in ("theta23", "deltacp", "dm31", "dm21"))
    q = dict(sin2_theta23=(math.sin(phys[i23]) ** 2, {i23: math.sin(2 * phys[i23])}, math.sin(T["theta23"]) ** 2),
             deltacp_deg=(math.degrees(phys[idc]), {idc: 180 / math.pi}, math.degrees(T["deltacp"])),
             dm32=(phys[i31] - phys[i21], {i31: 1.0, i21: -1.0}, T["dm31"] - T["dm21"]))
    out = dict(converged=bool(r.success), grad_norm=float(np.linalg.norm(r.jac)))
    for k, (val, gr, true) in q.items():
        gv = np.zeros(len(names))
        for j, v in gr.items():
            gv[j] = v
        sd = float(np.sqrt(gv @ cov @ gv))
        b = val - true
        if k == "deltacp_deg":
            b = (b + 180) % 360 - 180
        out[k] = dict(map=float(val), truth=float(true), sigma=sd, bias_over_sigma=float(b / sd))
    return out


r4 = dict(gauss_free=fit(AN["gauss"]))
fixed = tuple(M.SHIFT_SIGMA)
r4["gauss_fixed"] = fit(M.build(0, shifts=True, kernel="gauss", fixed=fixed))
r4["hard_fixed"] = fit(M.build(0, shifts=True, kernel="hard", fixed=fixed))
r4["tent_free"] = fit(AN["tent"])          # reference
Q = ("sin2_theta23", "deltacp_deg", "dm32")
r4["a_pass"] = all(abs(r4["gauss_free"][k]["bias_over_sigma"]) < 0.1 for k in Q)
r4["width_ratio_gauss_over_hard"] = {k: r4["gauss_fixed"][k]["sigma"] / r4["hard_fixed"][k]["sigma"] for k in Q}
r4["b_pass"] = all(abs(v - 1) < 0.05 for v in r4["width_ratio_gauss_over_hard"].values())
res["check4"] = r4
for k in Q:
    print(f"check 4 {k:13s}: gauss free bias {r4['gauss_free'][k]['bias_over_sigma']:+.3f} sigma "
          f"(tent {r4['tent_free'][k]['bias_over_sigma']:+.3f}); width gauss/hard (shifts fixed) "
          f"{r4['width_ratio_gauss_over_hard'][k]:.4f}", flush=True)
print("check 1 pass:", res["check1_pass"], " check 4a pass:", r4["a_pass"], " check 4b pass:", r4["b_pass"], flush=True)
json.dump(res, open(f"{OUT}/check_bprime.json", "w"), indent=1)
print(f"done in {time.perf_counter() - t0:.0f} s")
