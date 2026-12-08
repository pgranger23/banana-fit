# BANANA DUNE GLoBES example: report

A full Bayesian long-baseline fit with up to 215 nuisance parameters, built only from public inputs: DUNE's public TDR GLoBES configuration (arXiv:2103.04797, shipped with MANGO), 4 samples, 624 kt·MW·yr, normal ordering fixed. The added systematics are illustrative, not DUNE's model. The plan, its pass rules and every later decision are in [`PLAN.md`](PLAN.md), each dated before the result it concerns. Where this report and the plan differ, the plan records why.

Try it first:

```bash
python fit.py --laptop     # N = 25, 8 chains, CPU: about 10 minutes on 8 cores
python fit.py --gpu        # N = 105, 16 chains, one GPU: the setting of figure 2
```

[`monitor.html`](monitor.html) is the saved monitor page of a `fit.py --laptop` run. It opens offline.

## Summary

| question | answer |
|---|---|
| Is it right? | Rates and χ² match GLoBES 3 to below 10⁻⁶. The CP-violation and mass-ordering sensitivities match to 10⁻⁵. Simulation-based calibration (SBC) over 295 replicates passes with the recipe of `fit.py`, after a first recipe failed. |
| What does a full posterior add? | Its shape. At N = 105, P(upper octant) is 0.76, against 0.71 from MAP + Laplace. The posterior in sin²θ23 is narrower and cut off on the high side, while Laplace is broad and symmetric. |
| How do the samplers scale? | Without energy-scale systematics, NUTS and the random walk (both with the octant hop) are comparable from N = 25 to 201, and the random walk is faster at N = 9. There is no crossover. |
| Where does the gradient pay? | Profiled MINUIT fits on a CPU (up to 7× over the best gradient-free code), and MINUIT's error matrix (13–29× over its numerical second derivatives). With energy-scale systematics and a smooth event kernel, NUTS is 30× faster than the random walk at N = 215. On a GPU, finding a profiled minimum gains nothing from the gradient at these sizes. |

"Faster because of the gradient" is only claimed against a gradient-free alternative run with the same code on the same hardware. GPU speed-ups, the octant hop and the Laplace covariance are not counted.

## Model

- **Samples:** `bananafit.globes_bridge` turns the configuration into 4 samples (FHC and RHC, νe appearance and νμ disappearance), with 80 reconstructed-energy bins each and the 0.5–18 GeV window.
- **Base systematics (N = 9):** the configuration's 9 normalization errors.
- **Added systematics:** flux-like (8 %), cross-section-like (15 %) and detector-like (3 %) normalizations over energy bins, each family with the prior correlation exp(−|ΔE| / 1 GeV) between bins. There are 16 groups, so N = 9 + 16 k; the runs use k = 0, 1, 3, 6 and 12 (N = 9, 25, 57, 105, 201).
- **Energy-scale systematics (studies B and B′ only):** 14 energy-scale and resolution parameters in MaCh3's functional form, with illustrative widths. These move events across bins, so each GLoBES cell is split into sub-events that are re-binned with a kernel (see B′).
- **Data:** Asimov at NuFIT 4.0 for the checks. For the fits: NuFIT 4.0 with sin²θ23 = 0.53 and δCP = 215°, Poisson-fluctuated with seed 1.

## 1. Is it right?

![Figure 1](figures/fig1_checks.png)

- **1a. Rates.** BANANA's spectra equal GLoBES 3.2.18's to better than 5 × 10⁻⁷ relative in every bin, at four values of δCP (middle row). Against MANGO's GLoBES spectra they agree to 10⁻¹⁰, which is a CI test.
- **1b. χ².** At 200 random points, with the 9 normalizations profiled: BANANA vs MANGO's GLoBES χ² to 1.2 × 10⁻¹² relative (rule: 10⁻⁶), and BANANA vs GLoBES 3 to 7.3 × 10⁻⁷ (rule: 10⁻⁴). GLoBES computes its own oscillation probabilities, hence the larger difference. **Pass.**
- **1c. Sensitivities.** CP violation and mass ordering at 51 true δCP values, profiled as GLoBES does it, with θ12 and Δm²21 either fixed or with priors. BANANA's √Δχ² equals GLoBES' to 9 × 10⁻⁶ at every point (rule: 1 % or 0.05). **Pass.**
- **1d. Calibration (SBC).** 300 replicates at N = 25, each with a truth drawn from the prior and fresh Poisson data, fitted with the random walk and the octant hop.
  - **First run (as planned): fail.** In 123 replicates the truth lay outside all 99 posterior draws. The per-replicate recipe started from a single MAP. For a lower-octant truth that MAP was often in the wrong octant, with other θ13 and normalizations, and the plain reflection hop could not reach the right mode. The chains then agreed with each other (R-hat passed) while all sitting in the wrong octant.
  - **Follow-up: pass.** The ridge recipe traces the ridge of conditional modes along θ23 over the whole prior range, starts half the chains at each octant's maximum, and uses the ridge-following hop. 295 replicates converged, and all 11 tested quantities have corrected p = 1.00 (raw p 0.33–0.93). Of the 5 that did not converge, 4 have true sin²θ23 at the edge of the prior (0.28–0.31 and 0.71–0.72), and one fell short on ESS. `fit.py` uses this recipe.

![Figure 1d](figures/fig1d_sbc.png)

## 2. What a full posterior adds (N = 105)

![Figure 2](figures/fig2_posterior.png)

- The plan expected MAP + Laplace to put P(upper octant) close to 0 or 1. It does not: 0.71, against 0.76 from the posterior. With these data the θ23 ridge has a single maximum near sin²θ23 ≈ 0.50–0.53, so a Gaussian there spreads over both octants.
- The difference is in the shape. In sin²θ23 the posterior is narrower and falls off sharply above 0.56, while the Laplace Gaussian is broader and symmetric. The posterior in δCP has a heavier tail towards 270–300°, and its 95 % region in the θ23–δCP plane is not an ellipse.
- Δm²32 is close to Gaussian, as expected.

## 3. How the samplers scale

![Figure 3](figures/fig3_scan_followup.png)

Random walk and NUTS start from the same MAP and covariance, both with the octant hop, 16 chains on one V100. A run counts only if R-hat < 1.01, ESS ≥ 400 for every parameter and NUTS divergences stay below 1 %. Solid lines: the pre-registered scan (Laplace covariance). Dashed lines: the follow-up (posterior covariance from the random-walk runs).

| N | 9 | 25 | 57 | 105 | 201 |
|---|---|---|---|---|---|
| smallest ESS, NUTS / random walk, as planned | 0.33 (0.30–0.37) | 1.52 (1.20–1.91) | NUTS did not count | NUTS did not count | 1.53 (0.68–3.45) |
| same, follow-up with the posterior covariance | 0.23 (0.21–0.26) | 1.27 (1.03–1.56) | 1.14 (0.82–1.58) | 1.09 (0.83–1.43) | 2.11 (1.46–3.05) |
| verdict | random walk faster | comparable | comparable | comparable | comparable |

- **No crossover.** The plan expected NUTS to overtake the random walk between N = 25 and 100. It did not, up to N = 201.
- **Why the expectation failed.** On the V100 a gradient for 16 chains costs 10–25 log-density evaluations, not the 2.4 measured on a CPU that the expectation used. The random walk with the hop moves between octants easily, so it stays ahead on the octant indicator up to N = 105.
- **What NUTS needed.** With the Laplace covariance, NUTS diverged in 4–7 % of its transitions at N = 57 and 105. The posterior near maximal mixing is far from Gaussian: the curvature at typical draws reaches 78 times its value at the MAP along θ23 and the cross-section norms near 2–3 GeV. With the posterior covariance, divergences dropped to 0.2–1.0 %. NUTS is then faster on Δm²32 and on the median parameter at the largest N (up to 3.7×).
- **Physics against N.** The medians of sin²θ23, δCP and Δm²32 stay within their 68 % widths while the widths grow. P(upper octant) does not settle: it falls from 0.90 at N = 9 to 0.72 at N = 201. The two samplers agree on it within 3 Monte Carlo errors at every N, so the drift comes from the model, not the sampler. The plan set no pass rule here, and expected the posteriors to settle.

## 4. Where the gradient pays

### A. Profiled fits with MINUIT

![Figure 4](figures/fig4_bench.png)

`profile_bench.py` runs check 1c's sensitivities as MINUIT (iminuit 2.32, MIGRAD) fits, 144 fits per N: CP violation and mass ordering at 12 true δCP values, with every arm on the same fits and starts. The arms differ only in the gradient: MINUIT's numerical derivatives, batched central finite differences, or BANANA's exact gradient.

| N | CPU: numerical / exact | CPU: batched FD / exact | GPU: numerical / exact | GPU: batched FD / exact | error matrix (strategy 1), CPU / GPU |
|---|---|---|---|---|---|
| 9 | 3.0 | 1.6 | 1.8 | 0.6 | 2.7 / 2.3 |
| 25 | 8.1 | 2.2 | 4.7 | 0.6 | 7.5 / 6.1 |
| 57 | 11.1 | 2.4 | 7.0 | 0.7 | 11.9 / 8.9 |
| 105 | 11.9 | 6.6 | 9.6 | 1.1 | 11.2 / 10.9 |
| 201 | 13.2 | 7.3 | 11.1 | 1.5 | 29.1 / 13.5 |

(Time per fit of each arm over the exact-gradient arm; 95 % intervals in PLAN.md and in the figure.)

- **No fit failed** in any arm, and the arms' sensitivity curves agree to 10⁻⁸ (4 × 10⁻⁴ with strategy 1).
- **On a CPU** the exact gradient is faster than the best gradient-free code (batched finite differences) from N = 25 on, by 7.3× at N = 201.
- **On a GPU** the 2N evaluations of a batched finite difference run in parallel. They cost about as much as one exact gradient up to N ≈ 200, so at these sizes the gradient brings no gain there.
- **With MINUIT's error matrix (strategy 1)**, the exact Hessian is 13.5× (GPU) to 29× (CPU) faster than MINUIT's numerical second derivatives at N = 201. There was no batched finite-difference Hessian to compare with.

### B and B′. Sampling with energy-scale systematics

Energy-scale and resolution parameters move events across bins, so the rates depend on them non-linearly. The muon scale trades off against Δm²32, the classic curved correlation. This is where a gradient sampler should help. To make the expected rates differentiable in these parameters, each GLoBES cell is split into sub-events, which are shifted and re-binned with a smooth kernel instead of hard bin edges.

![Figure B′ checks](figures/fig_bprime_check1.png)

- **B, piecewise-linear (tent) kernel: no verdict.** The tent makes the gradient jump each time a sub-event crosses a bin centre, and the hard window cut makes log p itself jump by 0.07–0.19 within ±3σ (red). NUTS adapted a step of 0.005 instead of 0.3 (in calibration at k = 0, every trajectory hit the maximum length), and no NUTS run at k = 12 converged within the 3 h cap.
- **B′, Gaussian kernel.** Each sub-event is spread by a Gaussian of 0.15 times the sample's energy resolution, integrated over each bin. The choice was made on physics grounds before any check. Log p is smooth (blue): the largest jump is 2 × 10⁻⁶. At k = 0, NUTS's step returns to 0.66 (0.72 without shifts).

![Figure B′ fidelity](figures/fig_bprime_check4.png)

- **The price of the smooth kernel.** Fitted to Asimov data from hard binning of the same sub-events (k = 0), the Gaussian model is biased by +0.35σ in sin²θ23 and −0.32σ in Δm²32. That fails the pre-registered 0.1σ rule. The added smearing (about 1 % of resolution) makes the disappearance dip shallower, and the fit compensates through θ23 and the resolution parameters. The posterior widths agree with hard binning within 3 %.
- The main runs went ahead as a **declared deviation**. Both samplers sample the same self-consistent posterior, so the comparison stands, but it is about sampling on this model, not about an analysis equivalent to hard binning.

![Figure B′ result](figures/fig_bprime_result.png)

| k = 12 | NUTS / random walk, smallest ESS (95 %) | verdict | warmup included |
|---|---|---|---|
| no energy shifts (N = 201), recipe (2) | 2.11 (1.46–3.05) | comparable | 0.97 |
| B′, recipe (1): Laplace covariance | 7.3 (1.2–43) | comparable | 5.5 |
| B′, recipe (2): posterior covariance (primary) | **29.7 (9.7–91)** | **NUTS faster** | 8.9 |

- **NUTS is faster** on every other quantity too: the octant (4.5–6.9×), δCP (11–14×), Δm²32 (22–27×) and the median parameter (24–37×). The two samplers' posteriors agree.
- **One random-walk run per recipe hit the 3 h cap** without converging and does not count. Those were the slower runs, so leaving them out favours the random walk.
- **Part of the factor is the kernel's cost.** On the V100 the Gaussian kernel makes log p 7.4× costlier than the tent, but the gradient only 1.9× costlier. If the random walk's cost per draw fell back by the full 7.4× and NUTS gained nothing, NUTS would still be about 4× faster (1.3–12). The random walk also mixes worse: its slowest parameters are now the energy scales.

## Deviations from the plan

All recorded in PLAN.md before the corresponding result:

1. **SBC:** the first recipe failed. The ridge recipe was added as a follow-up and passed; both are reported.
2. **Scan:** the posterior-covariance follow-up, reported next to the pre-registered scan, not instead of it.
3. **Study B′:** added after B was found to be confounded by its kernel. Its main runs went ahead despite the failed fidelity check, as a declared deviation.
4. **Implementation fixes, no effect on results:**
   - the random-walk thinning (1 step in max(20, d)) and the cap on requested draws, after a GPU memory error;
   - the prep's Hessian built 16 rows at a time, identical to 10⁻¹² relative.

## Rerunning

Every number here comes from the scripts in this folder:

| what | command |
|---|---|
| check 1b, 1c | `check_chi2.py`, `check_sensitivity.py` (GLoBES 3 reference optional), `fig_checks.py` |
| check 1d | `sbc.py run` (one job per batch of replicates), `sbc.py summarize` |
| figures 2 and 3 | `scan.py prep / pilot-hop / run / compare / postcov` (one GPU), `fig_posterior.py`, `fig_scan.py` |
| study A | `profile_bench.py run / summarize` (CPU and GPU), `fig_bench.py` |
| studies B and B′ | `scan.py --shifts [--kernel gauss]`, `check_bprime.py`, `fig_bprime.py` |

Each script's docstring gives its exact command line.
