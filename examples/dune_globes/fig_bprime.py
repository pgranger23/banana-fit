"""Figures of study B' (PLAN.md): the Gaussian event kernel against the tent.

    python fig_bprime.py checks DIR
        DIR holds check_bprime.py's outputs; writes DIR/fig_bprime_check1.png (gradient and curvature
        along the shift parameters, check 1) and DIR/fig_bprime_check4.png (bias against hard binning).
    python fig_bprime.py result --noshift R1 R2 --tent R1 R2 --gauss R1 R2 --out fig_bprime_result.png
        each pair: the scan.py output folders of recipe (1) and recipe (2) at k = 12; plots the smallest-ESS
        rate of every run and the NUTS / random-walk verdict of each recipe.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, BAND = "#222222", "#777777", "#ececec"
COL = dict(tent="#b5452f", gauss="#2f6db5", hard=MUTED, rw="#b5452f", nuts="#2f6db5")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})


def checks(d):
    z = np.load(f"{d}/check1_scans.npz")
    r = json.load(open(f"{d}/check_bprime.json"))
    pars = ["MuEScaleFD", "HadEScaleSqrtFD", "TotalEScaleFD", "MuResFD", "EMEScaleFD", "glb_err_numu_sig"]
    lab = dict(MuEScaleFD="muon scale", HadEScaleSqrtFD="hadronic √E scale", TotalEScaleFD="total scale",
               MuResFD="muon resolution", EMEScaleFD="EM scale", glb_err_numu_sig="νμ signal norm. (control)")
    fig, axs = plt.subplots(2, 6, figsize=(17, 5.4), constrained_layout=True, sharex="col")
    for j, p in enumerate(pars):
        sig = (z[f"gauss__{p}__xs"].max()) / 3          # the scans span ±3 prior σ
        for kern in ("tent", "gauss"):
            xs, g = z[f"{kern}__{p}__xs"], z[f"{kern}__{p}__grad"]
            c = r["check1"][kern][p]
            axs[0, j].plot(xs / sig, g, color=COL[kern], lw=0.9,
                           label=f"{kern}: jump {c['max_jump']:.0e}, fine/coarse {c['fine_over_coarse']:.1f}")
            axs[1, j].plot(0.5 * (xs[1:] + xs[:-1]) / sig, np.diff(g) / np.diff(xs), color=COL[kern], lw=0.5,
                           alpha=0.8)
        axs[0, j].set_title(lab[p], fontsize=8.5)
        axs[0, j].legend(frameon=False, fontsize=6.3, loc="upper right")
        axs[1, j].set_xlabel("value / prior σ")
        hg = np.diff(z[f"gauss__{p}__grad"]) / np.diff(z[f"gauss__{p}__xs"])
        pad = 0.5 * (hg.max() - hg.min()) + 1e-9
        axs[1, j].set_ylim(hg.min() - 3 * pad, hg.max() + 3 * pad)
    axs[0, 0].set_ylabel("d log p / dx")
    axs[1, 0].set_ylabel("curvature d²log p / dx²\n(axis fitted to the Gaussian)")
    fig.suptitle("Study B′ check 1 (k = 0): the gradient along the energy-scale parameters with the tent kernel "
                 "(red) and the Gaussian kernel, w = 0.15 σ_E (blue)", fontsize=10)
    fig.savefig(f"{d}/fig_bprime_check1.png", dpi=150)
    print("wrote", f"{d}/fig_bprime_check1.png")

    r4 = r["check4"]
    fits = [("hard_fixed", "hard kernel, shifts fixed\n(self-fit)", COL["hard"]),
            ("gauss_fixed", "Gaussian, shifts fixed", COL["gauss"]),
            ("gauss_free", "Gaussian, all free\n(check 4a)", COL["gauss"]),
            ("tent_free", "tent, all free\n(fit not converged)", COL["tent"])]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True, sharey=True)
    for ax, (q, ql) in zip(axs, [("sin2_theta23", "sin²θ23"), ("deltacp_deg", "δCP"), ("dm32", "Δm²32")]):
        ax.axvspan(-0.1, 0.1, color="#e3eefa", lw=0)
        ax.axvline(0, color=MUTED, lw=0.6)
        for i, (f, _, c) in enumerate(fits):
            b = r4[f][q]["bias_over_sigma"]
            ax.plot([b], [i], "o", color=c, ms=7, mfc=c if "free" in f else "white", mew=1.5)
            ax.text(b, i + 0.22, f"{b:+.2f}", ha="center", fontsize=7.5, color=INK)
        ax.set_title(ql, fontsize=9)
        ax.set_xlabel("(MAP − truth) / Laplace σ")
        ax.set_xlim(-0.8, 0.8)
    axs[0].set_yticks(range(len(fits)))
    axs[0].set_yticklabels([f[1] for f in fits], fontsize=7.5)
    axs[0].set_ylim(-0.6, len(fits) - 0.3)
    fig.suptitle("Study B′ check 4: Asimov data from hard binning (k = 0), fitted with each model; "
                 "pass band ±0.1σ (shaded)", fontsize=9.5)
    fig.savefig(f"{d}/fig_bprime_check4.png", dpi=150)
    print("wrote", f"{d}/fig_bprime_check4.png")


def result(cases, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3), constrained_layout=True,
                                 gridspec_kw=dict(width_ratios=[1.35, 1]))
    ticks, tl = [], []
    for ci, (name, dirs) in enumerate(cases):
        for ri, d in enumerate(dirs):
            x0 = ci * 3 + ri
            ticks.append(x0)
            tl.append(f"recipe ({ri + 1})")
            for si, smp in enumerate(("rw", "nuts")):
                for j, f in enumerate(sorted(glob.glob(f"{d}/run_k12_{smp}_s*.json"))):
                    r = json.load(open(f))
                    rate = min(r["ess"].values()) / r["wall_sample_s"]
                    a1.plot(x0 + (si - 0.5) * 0.3 + (j - 0.5) * 0.08, rate, "o", ms=6.5, color=COL[smp],
                            mfc=COL[smp] if r["counts"] else "white", mew=1.4)
            v = json.load(open(f"{d}/compare.json"))["verdicts"].get("12", {}).get("min")
            if v:
                a2.errorbar(x0, v["ratio"], yerr=[[v["ratio"] - v["lo"]], [v["hi"] - v["ratio"]]], fmt="o", ms=7,
                            color=INK, capsize=0, lw=1.4)
                a2.text(x0 + 0.12, v["ratio"], f"{v['ratio']:.1f}", fontsize=7.5, va="center")
            elif ri == 0:
                a2.text(ci * 3 + 0.5, 1.0, "no verdict with either recipe:\nno NUTS run counts", ha="center",
                        va="center", fontsize=7.5, color="#555555")
        for ax in (a1, a2):
            ax.text(ci * 3 + 0.5, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8)
    for ax in (a1, a2):
        ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=7.5)
        ax.set_xlim(-0.6, 3 * len(cases) - 1.4)
        for xs in range(2, 3 * len(cases) - 1, 3):
            ax.axvline(xs, color="#dddddd", lw=0.8)
    a1.set_ylabel("smallest ESS per second of sampling")
    a1.plot([], [], "o", color=COL["rw"], label="random walk")
    a1.plot([], [], "o", color=COL["nuts"], label="NUTS")
    a1.plot([], [], "o", color=MUTED, mfc="white", mew=1.4, label="run does not count (R-hat or ESS target)")
    a1.legend(frameon=False, fontsize=7, loc="lower left")
    a2.axhspan(0.5, 2, color=BAND, lw=0)
    a2.axhline(1, color=MUTED, lw=0.6)
    a2.set_ylabel("NUTS / random walk, smallest ESS (95 %)")
    a2.set_ylim(0.3, 150)
    a2.text(3 * len(cases) - 1.5, 2.15, "NUTS faster above 2", ha="right", fontsize=7, color=MUTED)
    fig.suptitle("DUNE GLoBES model, k = 12 (N = 215 with shifts, 201 without): NUTS against the random walk, "
                 "with energy-scale systematics", fontsize=10)
    fig.savefig(out, dpi=150)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("checks")
    p.add_argument("dir")
    p = sub.add_parser("result")
    for k in ("noshift", "tent", "gauss"):
        p.add_argument(f"--{k}", nargs=2, required=True, metavar=("RECIPE1", "RECIPE2"))
    p.add_argument("--out", default="fig_bprime_result.png")
    a = ap.parse_args()
    if a.cmd == "checks":
        checks(a.dir)
    else:
        result([("no energy shifts", a.noshift), ("B: tent kernel", a.tent),
                ("B′: Gaussian kernel\n(declared deviation)", a.gauss)], a.out)


if __name__ == "__main__":
    main()
