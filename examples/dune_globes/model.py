"""The analysis of this example: DUNE's public TDR GLoBES configuration in BANANA.

Physics inputs come only from DUNE's public GLoBES files (arXiv:2103.04797), which are shipped
with MANGO (``analyses/dune/globes/``). ``bananafit.globes_bridge`` turns them into four samples:
FHC and RHC, appearance and disappearance. On top of the configuration's own 9 normalization
errors, ``build(k)`` adds three families of illustrative systematics. They are not DUNE's
systematic model. See PLAN.md.

- **flux-like:** per beam mode × initial flavour (νe, ν̄e, νμ, ν̄μ), in ``k`` bins of true
  energy, σ = 8 %;
- **cross-section-like:** per interaction class, in ``k`` bins of true energy, σ = 15 %. The
  classes are CC ν with an electron, CC ν with a muon or tau (the few ντ CC events share the
  νμ class), CC ν̄ of any flavour, and NC;
- **detector-like:** per sample, in ``k`` bins of reconstructed energy, σ = 3 %.

Each parameter multiplies the events it selects. The energy bins are log-spaced between 0.5 and
10 GeV, with the first and last bins open-ended. Within a group, bins are correlated with
exp(−|ΔE| / 1 GeV) between bin centres. So every ``k`` describes the same uncertainty, in finer
steps as ``k`` grows. There are 16 groups, so ``N = 9 + 16 k`` nuisance parameters:
k = 0, 1, 3, 6, 12 gives N = 9, 25, 57, 105, 201.

The matter density is a parameter too (``rho_scale``, a 2 % Gaussian), as in DUNE's GLoBES
sensitivities.

``build(k, shifts=True)`` adds energy-scale and resolution systematics (study B of PLAN.md). They
move events in reconstructed energy instead of re-weighting them, so the rates depend on them
non-linearly. They use ``bananafit.shifts``, which has MaCh3's functional form:
E' = E (1 + p0 + p1 √E + p2 / √E) per particle group, plus r (E_true − E) for resolution.
A GLoBES cell has no particles, so each cell's energy goes to one group: νe CC to the EM group,
νμ CC to the muon group, NC and ντ CC to the hadronic group (no resolution term). The Total group
acts on everything but the muon group. To behave like event-level simulation, each cell is split
into ceil(expected events at NuFIT 4.0 / 0.5) sub-events of equal weight (the sum of squared weights is kept), spread
around the bin centre by up to half the width of the narrowest of the bin and its neighbours, and
re-binned with banana's soft tent kernel. Without the split, all of a bin's events would cross a
bin centre at the same shift, and a heavy cell leaving the analysis window would make the rates
jump. The tent kernel shares part of each sub-event with the neighbouring bin, so the nominal
spectra of this variant differ slightly from the configuration's (median 1.5 % per bin). Cells
outside the analysis window do not move. The widths are illustrative (``SHIFT_SIGMA``). The neutron group and the hadronic resolution have no events to act on and
are fixed at 0. This adds 14 free parameters: N = 9 + 16 k + 14.
"""
from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path

import numpy as np

import bananafit as bf
from bananafit.globes_bridge import samples_from_globes
from bananafit.norms import from_selections
from bananafit.parameters import Flat, Gaussian, MVGaussianBlock, ParameterSet, ParamSpec
from bananafit.shifts import FD_DETECTOR_PARAM_NAMES, EnergyComponents, EnergyScaleModel, EnergyShift

# NuFIT 4.0, normal ordering (the values behind DUNE's GLoBES release). dm31 = m3^2 - m1^2.
NUFIT4 = dict(theta12=0.5903, theta13=0.150, theta23=0.866, deltacp=math.radians(215.0) - 2 * math.pi,
              dm21=7.39e-5, dm31=2.451e-3 + 7.39e-5)
DM31_IO = -2.512e-3 + 7.39e-5                  # NuFIT 4.0 inverted ordering
REL_PRIOR = dict(theta12=0.023, theta13=0.015, dm21=0.028, rho=0.02)   # relative 1σ, as DUNE
FAMILY_SIGMA = dict(flux=0.08, xsec=0.15, det=0.03)
CORR_LENGTH_GEV = 1.0
E_LO, E_HI = 0.5, 10.0                         # log-spaced systematic bins; outer bins open-ended
WINDOW = (0.5, 18.0)                           # the configuration's @energy_window (GeV)
K_FOR_N = {9: 0, 25: 1, 57: 3, 105: 6, 201: 12}
_FLAV = {0: "e", 1: "mu", 2: "tau"}
# Study B: illustrative 1σ widths of the energy-scale (p0, p1 [/√GeV], p2 [√GeV]) and resolution terms
SHIFT_SIGMA = dict(TotalEScaleFD=0.02, TotalEScaleSqrtFD=0.01, TotalEScaleInvSqrtFD=0.02,
                   HadEScaleFD=0.05, HadEScaleSqrtFD=0.025, HadEScaleInvSqrtFD=0.05,
                   MuEScaleFD=0.02, MuEScaleSqrtFD=0.005, MuEScaleInvSqrtFD=0.02, MuResFD=0.02,
                   EMEScaleFD=0.025, EMEScaleSqrtFD=0.0125, EMEScaleInvSqrtFD=0.025, EMResFD=0.02)
SHIFT_SPREAD = 0.5          # sub-event spread around the bin centre, in units of the narrowest neighbouring bin
SUB_EVENT_MAX = 0.5         # largest weight of a sub-event (events)
KERNEL_F = 0.15             # study B': Gaussian kernel width as a fraction of the energy resolution
_KERNEL_MODE = dict(tent="soft", gauss="gauss", hard="hard")
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def find_glb() -> Path:
    """DUNE_GLoBES.glb from a MANGO checkout: $MANGO_OSC_DIR, or next to this repository."""
    rel = Path("analyses") / "dune" / "globes" / "DUNE_GLoBES.glb"
    roots = [Path(os.environ["MANGO_OSC_DIR"])] if os.environ.get("MANGO_OSC_DIR") else []
    here = Path(__file__).resolve()
    roots += [here.parents[3] / "mango-osc", here.parents[2] / "mango-osc"]
    for r in roots:
        if (r / rel).is_file():
            return r / rel
    raise FileNotFoundError(f"{rel} not found under {[str(r) for r in roots]}: set MANGO_OSC_DIR "
                            "to a checkout of https://github.com/pgranger23/mango-osc")


def globes_scale(exp) -> float:
    """The factor that makes MANGO's rates equal GLoBES' own for this file.

    GLoBES multiplies each flux by its ``@norm`` divided by the baseline squared (in km²).
    MANGO's parser keeps ``@norm`` but does not apply it (its ``scale`` argument is the hook).
    For DUNE's file the factor is 1.02362, measured against GLoBES 3.2.18 to 5e-7 in every bin."""
    norms = {float(f["norm"]) for f in exp.flux.values()}
    if len(norms) != 1:
        raise ValueError(f"fluxes with different @norm: {norms}")
    return norms.pop() / exp.baseline ** 2 / (1e20 * 6.02214076e23 * 1e-33)


def load_experiment(glb=None, *, globes_norm: bool = True):
    """The DUNE GLoBES experiment, normalised as GLoBES normalises it (``globes_norm=False``: as
    MANGO's parser does by default, 2.4 % lower)."""
    import mango.globes

    path = str(glb or find_glb())
    exp = mango.globes.load(path)
    return mango.globes.load(path, scale=globes_scale(exp)) if globes_norm else exp


@dataclasses.dataclass
class Analysis:
    samples: list                 # bananafit SampleModels, one per GLoBES rule
    parameter_set: ParameterSet
    meta: dict                    # the bridge's metadata
    groups: dict                  # added-systematic group -> parameter names (in energy order)
    exp: object                   # the mango GlobesExperiment


def osc_specs(priors: str = "bayes", ordering: str = "NO", fixed=()) -> tuple:
    """The six oscillation parameters.

    ``priors="bayes"``: proper priors for the Bayesian fits and the SBC: Gaussian θ12, θ13
    and Δm²21 (NuFIT 4.0 centres, DUNE's relative widths), flat θ23 on [0.55, 1.02] rad
    (sin²θ23 from 0.27 to 0.72), flat circular δCP, flat Δm²31 on [2.2, 2.9]e-3 eV² (or the
    mirror range for the inverted ordering). ``priors="flat"``: the same bounds, no Gaussian
    terms (for χ² comparisons that add their own priors). Names in ``fixed`` are held at their
    initial value (NuFIT 4.0)."""
    def gauss(name):
        mu = NUFIT4[name]
        return Gaussian(mu, REL_PRIOR[name] * mu) if priors == "bayes" else Flat()

    dm31 = NUFIT4["dm31"] if ordering == "NO" else DM31_IO
    dm31_bounds = (2.2e-3, 2.9e-3) if ordering == "NO" else (-2.9e-3, -2.1e-3)
    specs = (
        ParamSpec("theta12", NUFIT4["theta12"], gauss("theta12"), (0.0, math.pi / 2)),
        ParamSpec("theta13", NUFIT4["theta13"], gauss("theta13"), (0.0, math.pi / 2)),
        ParamSpec("theta23", NUFIT4["theta23"], Flat(), (0.55, 1.02)),
        ParamSpec("deltacp", NUFIT4["deltacp"], Flat(), (None, None), False, True),
        ParamSpec("dm21", NUFIT4["dm21"], gauss("dm21"), (0.0, None)),
        ParamSpec("dm31", dm31, Flat(), dm31_bounds),
    )
    return tuple(dataclasses.replace(s, fixed=s.name in fixed) for s in specs)


def _log_bins(energy, k):
    edges = np.geomspace(E_LO, E_HI, k + 1)
    return np.clip(np.searchsorted(edges, energy, side="right") - 1, 0, k - 1), np.sqrt(edges[:-1] * edges[1:])


def build(k: int = 0, *, priors: str = "bayes", ordering: str = "NO", fixed=(), density: bool = True,
          exp=None, shifts: bool = False, kernel: str = "tent") -> Analysis:
    """The analysis with ``N = 9 + 16 k`` nuisance parameters (see the module docstring).

    ``kernel`` (with ``shifts``): how shifted sub-events are re-binned -- ``"tent"`` (study B),
    ``"gauss"`` (study B': Gaussian of width ``KERNEL_F`` x the sample's energy resolution) or
    ``"hard"`` (MaCh3 binning)."""
    if kernel not in _KERNEL_MODE:
        raise ValueError(f"kernel must be one of {sorted(_KERNEL_MODE)}, got {kernel!r}")
    exp = exp if exp is not None else load_experiment()
    edges = np.asarray(exp.reco_edges)
    win = edges[(edges >= WINDOW[0] - 1e-9) & (edges <= WINDOW[1] + 1e-9)]
    samples, meta = samples_from_globes(exp, rebin_edges={r: win for r in exp.rules})

    base_specs = {lab: ParamSpec(f"glb_{lab}", 1.0, Gaussian(1.0, float(exp.sys_sigma[lab])), (0.0, None))
                  for lab in exp.sys_labels}
    groups: dict[str, list[str]] = {}
    centres: dict[str, np.ndarray] = {}
    out = []
    for s in samples:
        rule = s.events.name
        rmeta = meta["rules"][rule]
        chans = rmeta["channels"]
        ev_ch = np.asarray(rmeta["event_channel"])
        e_true = np.asarray(s.events.true_energy)
        rbin = np.asarray(s.events.reco_bin)
        e_reco = np.where(rbin < len(win) - 1, 0.5 * (win[np.minimum(rbin, len(win) - 2)]
                                                      + win[np.minimum(rbin, len(win) - 2) + 1]), np.inf)
        R = exp.rules[rule]
        sys_of_channel = list(R.sys_sig) + list(R.sys_bkg)   # same order as the bridge's channel list
        names, sels = [], []

        def add(name, sel):
            if sel.any():
                names.append(name)
                sels.append(sel.astype(np.float64))

        for lab in dict.fromkeys(sys_of_channel):            # the configuration's own errors
            if lab:
                k_of = np.array([sys_of_channel[c] == lab for c in range(len(chans))])
                add(base_specs[lab].name, k_of[ev_ch])
        if k > 0:
            mode = np.array([c["channel"][:3] for c in chans])[ev_ch]
            src = np.array([c["src"] for c in chans])[ev_ch]
            dst = np.array([c["dst"] for c in chans])[ev_ch]
            anti = np.array([c["anti"] for c in chans])[ev_ch]
            nc = np.array([c["noosc"] for c in chans])[ev_ch]
            if np.any(np.isin(src, [2])):
                raise ValueError(f"{rule}: a channel with an initial tau flavour cannot get a flux group")
            flux_key = np.char.add(np.char.add(mode, "_"), np.char.add(np.where(anti, "anti", ""),
                                                                      np.vectorize(_FLAV.get)(src)))
            xsec_key = np.where(nc, "NC", np.where(anti, "CCnubar", np.where(dst == 0, "CCnue", "CCnumu")))
            tb, tc = _log_bins(e_true, k)
            rb, rc = _log_bins(np.minimum(e_reco, 1e9), k)
            for fam, keys, b, c in (("flux", flux_key, tb, tc), ("xsec", xsec_key, tb, tc),
                                    ("det", np.full(len(ev_ch), rule), rb, rc)):
                for key in sorted(set(keys)):
                    g = f"{fam}_{key}"
                    groups.setdefault(g, [f"{g}_{i}" for i in range(k)])
                    centres[g] = c
                    for i in range(k):
                        add(f"{g}_{i}", (keys == key) & (b == i) & (e_reco < np.inf if fam == "det" else True))
        events, es = s.events, None
        if shifts:
            events, idx, es, res = _energy_shift(s.events, s.osc, rbin, win, e_true, chans, ev_ch, kernel)
            if res is not None:
                meta.setdefault("energy_kernel", {})[rule] = res
            sels = [x[idx] for x in sels]
        norms = from_selections(names, sels, events.n_events) if names else None
        out.append(dataclasses.replace(s, events=events, norms=norms,
                                       density_param="rho_scale" if density else None, energy_shift=es))

    specs = list(osc_specs(priors, ordering, fixed))
    specs += list(base_specs.values())
    blocks = []
    for g, gnames in groups.items():
        fam = g.split("_")[0]
        c = centres[g]
        cov = FAMILY_SIGMA[fam] ** 2 * np.exp(-np.abs(c[:, None] - c[None, :]) / CORR_LENGTH_GEV)
        specs += [ParamSpec(n, 1.0, Flat(), (0.0, None)) for n in gnames]
        blocks.append(MVGaussianBlock(names=tuple(gnames), mean=np.ones(k), cov=cov))
    if density:
        specs.append(ParamSpec("rho_scale", 1.0, Gaussian(1.0, REL_PRIOR["rho"]), (0.0, None),
                               fixed="rho_scale" in fixed))
    if shifts:
        specs += [ParamSpec(n, 0.0, Gaussian(0.0, SHIFT_SIGMA[n]) if n in SHIFT_SIGMA else Flat(), (None, None),
                            fixed=n not in SHIFT_SIGMA or n in fixed) for n in FD_DETECTOR_PARAM_NAMES]
    return Analysis(out, ParameterSet(tuple(specs), tuple(blocks)), meta, groups, exp)


def _resolution(e_true, e_reco, wts):
    """The energy resolution sigma_E(E): central-68 % half-width of E_reco - E_true in log-spaced
    true-energy slices (0.5-18 GeV), weighted by expected events; slices under 5 events are skipped."""
    sl = np.geomspace(WINDOW[0], WINDOW[1], 25)
    cen, sig = [], []
    for lo, hi in zip(sl[:-1], sl[1:]):
        m = (e_true >= lo) & (e_true < hi)
        if wts[m].sum() < 5.0:
            continue
        d, w = (e_reco - e_true)[m], wts[m]
        o = np.argsort(d)
        c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
        q16, q84 = np.interp([0.16, 0.84], c, d[o])
        cen.append(np.sqrt(lo * hi))
        sig.append(0.5 * (q84 - q16))
    return np.array(cen), np.array(sig)


def _energy_shift(events, osc, rbin, win, e_true, chans, ev_ch, kernel="tent"):
    """Study B: split the cells into sub-events and give them energies by particle group, for
    ``bananafit.shifts`` (module docstring). Returns the new events, the cell of each sub-event, the
    ``EnergyShift`` and, for the Gaussian kernel, the resolution table it used (else None)."""
    import mango
    w0 = np.asarray(events.nominal_weight)
    p_true = np.asarray(osc.weights(mango.OscParams(**NUFIT4), events))   # split on the expected events
    m = np.maximum(1, np.ceil(w0 * p_true / SUB_EVENT_MAX)).astype(int)
    idx = np.repeat(np.arange(len(w0)), m)                  # keeps the neutrino / antineutrino order
    j = np.arange(len(idx)) - np.repeat(np.cumsum(m) - m, m)  # rank of the sub-event within its cell
    u = np.mod((np.arange(len(w0)) + 0.5) * _GOLDEN, 1.0)[idx]
    frac = np.mod((j + u) / m[idx], 1.0)                    # evenly spread, offset per cell
    wv = np.asarray(win)
    n_in = len(wv) - 1
    centres, widths = 0.5 * (wv[:-1] + wv[1:]), np.diff(wv)
    half = SHIFT_SPREAD * np.minimum(widths, np.minimum(np.r_[widths[0], widths[:-1]], np.r_[widths[1:], widths[-1]]))
    rb = rbin[idx]
    inside = rb < n_in
    rc = np.minimum(rb, n_in - 1)
    e = np.where(inside, centres[rc] + (2.0 * frac - 1.0) * half[rc], 0.0)   # outside the window: stays out
    et = np.where(inside, e_true[idx], 0.0)
    nc = np.array([c["noosc"] for c in chans])[ev_ch][idx]
    dst = np.array([c["dst"] for c in chans])[ev_ch][idx]
    em, mu = (~nc) & (dst == 0), (~nc) & (dst == 1)
    had = ~(em | mu)
    z = np.zeros(len(e))
    comp = EnergyComponents(
        e_had_reco=np.where(had, e, 0.0), e_had_true=np.where(had, e, 0.0),     # no resolution term
        e_mu_reco=np.where(mu, e, 0.0), e_mu_true=np.where(mu, et, 0.0),
        e_n_reco=z, e_n_true=z,
        e_em_reco=np.where(em, e, 0.0), e_em_true=np.where(em, et, 0.0),
        is_ccnumu=mu.astype(np.float64), is_ccnue=em.astype(np.float64))
    w2 = np.asarray(events.w2_scale)[idx] if events.w2_scale is not None else np.ones(len(idx))
    new = dataclasses.replace(
        events, anti_split=int(m[:events.anti_split].sum()),
        true_energy=np.asarray(events.true_energy)[idx], reco_bin=np.asarray(events.reco_bin)[idx],
        flavor_from=np.asarray(events.flavor_from)[idx], flavor_to=np.asarray(events.flavor_to)[idx],
        nominal_weight=w0[idx] / m[idx], w2_scale=w2 * m[idx])   # sum of w² per cell unchanged
    width, res = None, None
    if kernel == "gauss":
        # the sample's resolution, from its CC signal (the larger of CC nue / CC numu in the window)
        inc = rbin < n_in
        e_reco_c = np.where(inc, centres[np.minimum(rbin, n_in - 1)], 0.0)
        ncc = np.array([c["noosc"] for c in chans])[ev_ch]
        dcc = np.array([c["dst"] for c in chans])[ev_ch]
        wexp = w0 * p_true
        grp = [(~ncc) & (dcc == 0) & inc, (~ncc) & (dcc == 1) & inc]
        g = max(grp, key=lambda x: wexp[x].sum())
        cen, sig = _resolution(np.asarray(e_true)[g], e_reco_c[g], wexp[g])
        width = np.where(inside, KERNEL_F * np.interp(e, cen, sig), 1e-6)
        res = dict(e=cen.tolist(), sigma=sig.tolist(), f=KERNEL_F, group="CC nue" if g is grp[0] else "CC numu")
    es = EnergyShift(comp, EnergyScaleModel(), kernel_width=width, bin_edges=tuple(float(x) for x in win),
                     mode=_KERNEL_MODE[kernel])
    return new, idx, es, res


def truth(analysis: Analysis, sin2_theta23: float = 0.53, deltacp: float | None = None) -> dict:
    """The true point of figures 2 and 3: NuFIT 4.0 with sin²θ23 = 0.53, systematics nominal."""
    t = {sp.name: float(sp.init) for sp in analysis.parameter_set.specs}
    t.update({n: v for n, v in NUFIT4.items()})
    t["theta23"] = math.asin(math.sqrt(sin2_theta23))
    if deltacp is not None:
        t["deltacp"] = deltacp
    return t


def pseudo_data(analysis: Analysis, true: dict, seed: int | None = 1):
    """Poisson-fluctuated data at ``true`` (Asimov if ``seed`` is None), and the forward model."""
    model = bf.build_forward_model(analysis.samples, analysis.parameter_set)
    data = bf.asimov_data(model, analysis.parameter_set, overrides=true)
    return model, (data if seed is None else bf.poisson_fluctuate(data, seed=seed))
