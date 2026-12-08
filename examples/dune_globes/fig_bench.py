"""Figure 4 of PLAN.md (study A): what the exact gradient buys in profiled MINUIT fits.

Reads the ``bench_summary.json`` files written by ``profile_bench.py summarize`` (one per hardware):

- left: median MIGRAD time per fit against N, per arm (strategy 0, the primary setting);
- middle: time of the gradient-free arms over the exact arm, with 95 % intervals, against the verdict line 2;
- right: the same for strategy 1 (MINUIT's error matrix too), numerical against exact gradient + Hessian.

    python fig_bench.py --summary cpu=bench_cpu/bench_summary.json --summary gpu=bench_gpu/bench_summary.json \
        --out fig4_bench.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

INK, MUTED, BAND = "#222222", "#777777", "#ececec"
COL = dict(numerical="#b5452f", fd_batched="#d9822b", exact="#2f6db5", exact_hessian="#2f6db5")
LAB = dict(numerical="MINUIT numerical derivatives", fd_batched="batched finite differences",
           exact="exact gradient (autodiff)", exact_hessian="exact gradient + Hessian (autodiff)")
LS = dict(cpu="-", gpu="--")
MK = dict(cpu="o", gpu="s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", action="append", required=True, help="label=path (label: cpu or gpu)")
    ap.add_argument("--out", default="fig4_bench.png")
    a = ap.parse_args()
    data = {}
    for s in a.summary:
        lab, path = s.split("=", 1)
        for r in json.load(open(path))["results"]:
            strat = int(r["hardware"].split("s")[-1]) if " s" in r["hardware"] else 0
            data.setdefault((lab, strat), []).append(r)
    Ns = sorted({r["n_nuisance"] for rs in data.values() for r in rs})

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)

    def xaxis(ax):
        ax.set_xscale("log")
        ax.set_xlim(7, 260)
        ax.xaxis.set_major_locator(FixedLocator(Ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_xlabel("nuisance parameters N")

    ax = axs[0]
    for (hw, strat), rs in sorted(data.items()):
        if strat != 0:
            continue
        rs = sorted(rs, key=lambda r: r["n_nuisance"])
        for arm in ("numerical", "fd_batched", "exact"):
            pts = [(r["n_nuisance"], r["arms"][arm]["median_time_s"]) for r in rs if arm in r["arms"]]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, marker=MK[hw], ls=LS[hw], color=COL[arm], ms=4.5, lw=1.3,
                        label=f"{LAB[arm]} ({hw.upper()})")
    ax.set_yscale("log")
    ax.set_ylabel("MIGRAD time per fit (s, median)")
    ax.set_title("profiled fits, MINUIT strategy 0 (minimum only)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    xaxis(ax)

    for ax, strat, title in ((axs[1], 0, "time over the exact-gradient arm, strategy 0"),
                             (axs[2], 1, "strategy 1 (error matrix too): numerical / exact gradient + Hessian")):
        ax.axhspan(0.5, 2.0, color=BAND, lw=0)
        ax.axhline(1.0, color=MUTED, lw=0.6)
        for (hw, st), rs in sorted(data.items()):
            if st != strat:
                continue
            rs = sorted(rs, key=lambda r: r["n_nuisance"])
            for arm in ("numerical", "fd_batched"):
                pts = [(r["n_nuisance"], r["arms"][arm]) for r in rs if "ratio_to_exact" in r["arms"].get(arm, {})]
                if not pts:
                    continue
                x = np.array([p[0] for p in pts]) * (1.03 if hw == "gpu" else 0.97)
                y = np.array([p[1]["ratio_to_exact"] for p in pts])
                lo = np.array([p[1]["lo"] for p in pts])
                hi = np.array([p[1]["hi"] for p in pts])
                ax.errorbar(x, y, yerr=[y - lo, hi - y], marker=MK[hw], ls=LS[hw], color=COL[arm], ms=4.5, lw=1.3,
                            capsize=0, label=f"{LAB[arm]} ({hw.upper()})")
        ax.set_yscale("log")
        ax.set_ylabel("time / exact arm")
        ax.set_title(title, fontsize=9, color=INK)
        ax.text(250, 2.15, "exact gradient faster above 2", fontsize=7, color=MUTED, ha="right")
        ax.legend(frameon=False, fontsize=6.8, loc="upper left")
        xaxis(ax)
    fig.suptitle("What the exact gradient buys in profiled fits: CP-violation and mass-ordering sensitivities "
                 "(144 MINUIT fits per N; same minimiser, same starts)", fontsize=10, color=INK)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
