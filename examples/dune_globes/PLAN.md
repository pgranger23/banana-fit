# BANANA DUNE GLoBES example: plan (fixed 2 December 2026, before any result)

**Goal.** Give banana-fit one example that shows what it is for: a full Bayesian long-baseline fit with many nuisance parameters, built only from public inputs. Anyone must be able to rerun it, on a laptop in a small version and on one GPU in the full version.

It answers three questions, one figure each:

1. Is it right?
2. What does a full posterior give that a MAP fit with a Gaussian error does not?
3. How do the two samplers scale with the number of nuisance parameters?

No DUNE-internal inputs or results, and no comparison with other fitters. This file can therefore be committed to the public repo as the plan, fixed before any result is seen.

## Model

- **Physics inputs:** DUNE's public TDR GLoBES configuration (arXiv:2103.04797), shipped with MANGO. `bananafit.globes_bridge` turns it into 4 samples, FHC and RHC, appearance and disappearance. Measured: 78,573 weighted cells and 80 reconstructed-energy bins per sample. The configuration's 0.5–18 GeV energy window applies.
- **Exposure:** 624 kt·MW·yr, as in the configuration. Normal ordering is fixed.
- **Base systematics (N = 9):** the configuration's own 9 normalization errors: 2 % νe signal, 5 % νμ signal and background, 5 % beam νe, 20 % ντ, 10 % NC.
- **Added systematics:** illustrative only, not DUNE's model. Three families, each a set of normalizations over bins of true energy, with a correlated Gaussian prior:
  - **flux-like:** per beam mode × flavour (νμ, ν̄μ, νe, ν̄e), σ = 8 %;
  - **cross-section-like:** per CC νμ, CC νe, CC ν̄ and NC, σ = 15 %;
  - **detector-like:** per sample, over bins of *reconstructed* energy, σ = 3 %.

  Within a family the prior correlation between two energy bins is exp(−|ΔE|/1 GeV), using the bin centres, so neighbouring bins move together.
- **Dimension scan:** the energy-bin count is the only knob. N = 9, 25, 50, 100 and 200 nuisance parameters. Every N uses the same correlated prior process, so a larger N describes the same uncertainty in finer steps, and the physics posteriors should settle as N grows. The extra parameters are not designed to be easy or hard for either sampler.
- **Pseudo-data:**
  - for figure 1: Asimov at NuFIT 4.0 (normal ordering), as in DUNE's reference figures;
  - for figures 2 and 3: NuFIT 4.0 except sin²θ23 = 0.53, which leaves posterior mass in both octants, Poisson-fluctuated with seed 1.

## Figure 1: is it right?

- **1a. Rates.** BANANA's expected spectra equal MANGO's GLoBES spectra to 10⁻¹⁰. This is already a CI test. The νe appearance peak matches DUNE's reference spectrum.
- **1b. Same χ² as MANGO and GLoBES.** At 200 random points, with the 9 base systematics minimised at fixed oscillation parameters, BANANA's χ² must agree with:
  - MANGO's GLoBES χ² to 10⁻⁶ relative;
  - GLoBES 3 to 10⁻⁴ relative.

  GLoBES computes its own oscillation probabilities, hence the looser tolerance. Any difference is explained, not tuned away.
- **1c. Sensitivities against GLoBES itself.** GLoBES 3 is run on the same files. The reference is the CP-violation and mass-ordering sensitivities (√Δχ² against true δCP, 51 points), profiled with the same priors and the same fixed parameters as in BANANA:
  - θ13: the NuFIT 4.0 reactor prior;
  - θ23: free, both octants;
  - Δm²31: free;
  - matter density: 2 % prior;
  - θ12 and Δm²21: fixed at the truth in one variant, with NuFIT 4.0 priors in a second.

  Pass rule: BANANA's √Δχ² equals GLoBES' to within 1 % or 0.05, whichever is larger, at every point. DUNE's published figures are shown for context only. MANGO found its curves 6–10 % above them, and the two variants should show how much of that comes from fixing θ12 and Δm²21.
- **1d. Calibration (SBC).** Simulation-based calibration checks that the posteriors have the right coverage. Setup:
  - 300 replicates at N = 25, each with a truth drawn from the prior and fresh Poisson data;
  - each fitted with MAP, Laplace, then the random walk with an octant hop, 8 chains, aiming at ESS ≥ 200;
  - for every oscillation parameter and 5 systematics chosen before running: a 20-bin rank histogram, χ² test, Bonferroni-corrected, pass at p > 0.01.

  This is the check that covers the sampler, not only the model. Until now it could not be public, because it used DUNE inputs.

## Figure 2: what a full posterior adds (N = 100)

- The θ23–δCP posterior, with 68 % and 95 % regions, next to the MAP + Laplace (Gaussian) regions.
- P(upper octant) from the posterior, next to the Laplace answer, which is close to 0 or 1.
- The 1D posteriors of δCP, sin²θ23 and Δm²32.
- The saved monitor page of this run, published with the example.

## Figure 3: how the samplers scale

Both samplers start from the same MAP and Laplace covariance:

- **random walk:** Laplace proposal with the package's adaptive scaling, plus the θ23 octant hop;
- **NUTS:** Laplace mass matrix, step-size warmup, plus the octant hop.

The hop probabilities are chosen in a pilot run at N = 25 on a separate seed, then frozen.

Runs: 5 values of N × 2 samplers × 2 seeds, 16 chains each, on one GPU. A run counts only if R-hat < 1.01, ESS ≥ 400 for every parameter, and NUTS divergences stay below 1 %.

- **Agreement:** the two samplers agree on P(upper octant), and on the medians and 68 % widths of δCP, sin²θ23 and Δm²32, within 3 combined Monte Carlo errors.
- **Speed:** ESS per second of sampling, compilation excluded. Warmup time is shown separately and in an "including warmup" variant. Five quantities:
  - the smallest ESS over all parameters;
  - the octant indicator;
  - δCP;
  - Δm²32;
  - the median parameter.
- **Verdict per N:** take the ratio NUTS / random walk, with an interval from the two seeds and a jackknife over chains:
  - "NUTS faster" if the interval lies above 2;
  - "random walk faster" if it lies below 0.5;
  - "comparable" otherwise.

  The crossover is the smallest N at which NUTS is faster on the smallest-ESS quantity.
- **Written-down expectation (not a pass rule):** a crossover between N = 25 and 100. The reasoning:
  - a preconditioned random walk's ESS per step falls like 1/d, where d is the number of free parameters (Roberts, Gelman and Gilks 1997);
  - NUTS's ESS per gradient falls like d^(−1/4) (Beskos et al. 2013);
  - one gradient costs 2.4 likelihood evaluations here, measured on a CPU.

  The README's 17-parameter result is a different effect. There the random walk with the hop is about 90 times faster on the octant because moves between the octants dominate, not the dimension. That is why both samplers get the hop here.
- **Physics vs N:** the posteriors of δCP, sin²θ23, Δm²32 and P(upper octant) for each N, to show they settle. There is no pass rule here.

## Steps and budget

| step | what | where | cost |
|---|---|---|---|
| 0 | build the model and systematics; build GLoBES 3 and its reference outputs; checks 1a–1b; CPU and GPU timings; pilot at N = 25 | this machine, then one Lyon GPU job | 2–3 days of work, < 1 GPU h |
| 1 | figure 1c (profiles) | CPU | < 1 h |
| 2 | scan for figure 3, which also gives figure 2 | Lyon, one GPU job at a time | ≈ 5 V100 h; confirm after step 0 |
| 3 | SBC (figure 1d) | CERN HTCondor, `nice_user`, CPU | ≈ 100 CPU h |
| 4 | laptop version, README section, report | — | 1 day |

- **Measured so far:** likelihood with gradient, without added systematics, in 10.5 ms for one chain and 99 ms for 16 chains, on 4 CPU threads. The norm masks add a cost that grows with N, the same for both samplers.
- **Laptop target:** N = 25, 8 chains, under 15 minutes on a laptop CPU.

## Deliverables (public repo, `examples/dune_globes/`)

- `model.py`: the GLoBES model plus the systematics recipe, with N as an argument.
- `fit.py`: `--laptop` and `--gpu` modes, with the monitor on.
- `scan.py`, `sbc.py` and the figure scripts.
- `REPORT.md`.
- A README section that replaces the 400k-event example's sampler statements.

## Out of scope

- The mass-ordering posterior: the ordering is fixed. Mass-ordering sensitivity appears only in figure 1c.
- A near detector, DUNE's real systematic model, or any DUNE-internal input.
- Comparisons with other fitters.
- Speed claims attributed to differentiability: gains go to the sampler, wall-clock gains to the GPU.

## Decisions (2 December 2026)

1. GLoBES 3 is built and run as the sensitivity and χ² reference (checks 1b and 1c).
2. sin²θ23 = 0.53 for figures 2 and 3.
3. Started on 2 December, without waiting for the monitor PR.

## Implementation notes (2 December 2026, before any result)

Choices made while writing the code. They are fixed before any posterior or timing of the scan is seen.

- **N values:** there are 16 groups of added systematics, so N = 9 + 16 k. The scan uses k = 0, 1, 3, 6 and 12, giving N = 9, 25, 57, 105 and 201. The 50 and 100 above become 57 and 105.
- **Interaction classes:** the cross-section-like classes are CC ν with an electron, CC ν with a muon or tau, CC ν̄ of any flavour, and NC. The few ντ CC events share the νμ class. NC events take the flux group of their channel's source flavour.
- **True point for figures 2 and 3:** NuFIT 4.0 normal ordering with δCP = 215°, sin²θ23 = 0.53, all systematics nominal. The data are Poisson-fluctuated with seed 1.
- **Priors for the fits:**
  - Gaussian θ12, θ13 and Δm²21, with DUNE's relative widths;
  - flat θ23 on [0.55, 1.02] rad;
  - flat circular δCP;
  - flat Δm²31 on [2.2, 2.9] × 10⁻³ eV²;
  - `rho_scale` Gaussian(1, 0.02).
- **Random walk:** the package's random walk uses the fixed Roberts–Rosenthal scale 2.38²/d on the Laplace covariance. It does not adapt, so "adaptive scaling" above is wrong. It gets 5000 burn-in steps and keeps 1 step in 20.
- **NUTS:** 200 step-size warmup steps, starting from a step size calibrated in the prep, with at most 8 tree doublings.
- **Shared setup:**
  - Laplace covariance from the Hessian at the MAP, with precision eigenvalues floored at 0.1.
  - The hop is `octant_mirror_hop` along the ridge of conditional modes in z(θ23), reflected about the midpoint of the two ridge maxima, as in the README's recipe.
  - Half of the 16 chains start at the MAP and half at the lower-octant ridge maximum.
- **Hop pilot:** at N = 25, on MCMC seeds not used in the scan, 300 s of sampling per setting.
  - Random walk p ∈ {0.05, 0.1, 0.2, 0.3}; NUTS p ∈ {0.1, 0.3, 0.6, 0.9}.
  - The p with the highest octant-indicator ESS per second is chosen for each sampler and frozen (`hop_choice.json`).
- **Stopping rule:** sampling runs in chunks of about a minute. It stops after the first chunk at which every free parameter has R-hat < 1.01 and ESS ≥ 400, as computed by the monitor. A run that reaches the 3-hour cap first does not count. Both samplers follow the same rule.
- **Intervals for the verdicts:**
  - For each run, the log of each ESS per second gets a standard error from a delete-one-chain jackknife of that ESS.
  - For a sampler: L̄ is the mean log rate over its 2 seeds, with SE² = (mean of the per-run SE²) / 2 + ((L₁ − L₂)/2)².
  - The 95 % interval for the ratio is exp(ΔL̄ ± 1.96 √(SE²_NUTS + SE²_RW)).
- **Agreement quantities** are computed on all draws of all chains, each with a delete-one-chain jackknife MCSE. For each sampler the 2 seeds are averaged. δCP quantiles are taken on the circle, centred on its circular mean.
- **Amendment (2 December 2026, 13:20, after the preps and before any pilot or scan result):**
  - The random walk keeps 1 step in max(20, d), where d is the number of free parameters, instead of 1 in 20.
  - Runs request at most 20,000 kept draws (random walk) or 100,000 (NUTS), and still stop at the targets or the cap.
  - Reason: the first pilot job ran out of GPU memory, because the sampler precomputes a random key for every step requested.
- **Observed in the preps (no sampling result):** with these data the ridge along θ23 has a single maximum near sin²θ23 ≈ 0.50–0.53, and the lower octant is its tail. The "lower-octant maximum" found by the code is then a point next to the main maximum. All chains start near it, and the hop centre sits beside the MAP. The recipe is unchanged and the same for both samplers.

## Scan result and follow-up (2 December 2026, 17:10, after the scan, before any follow-up run)

The pre-registered scan is complete and stays the primary result (`compare.md`). Four NUTS runs do not count: N = 57 (4.4 % and 4.3 % divergent) and N = 105 (6.6 % and 5.4 %). So there is no verdict at those N.

Cause, found on the stored chains:
- Near maximal mixing the posterior along θ23 is far from Gaussian. At typical draws the curvature, measured in units of the Laplace covariance, ranges from negative to 78 times its value at the MAP.
- The stiff direction is θ23 together with the cross-section norms near 2–3 GeV.
- A leapfrog step is unstable when it exceeds 2/√78 ≈ 0.23, which is the step size the warmup chose at N = 105.
- With the posterior covariance from the random-walk runs instead, the worst curvature ratio at the same draws drops to 21 (N = 105) and 18 (N = 57), and the stable step bound rises to 0.44 and 0.47.

Measured on the V100, a gradient for 16 chains costs 10 to 25 times a log-density evaluation, not the 2.4 times measured on a CPU that the written expectation used.

**Follow-up (exploratory, not pre-registered).** Rerun the whole scan with one change: both samplers use the posterior covariance instead of the Laplace covariance, as the random walk's proposal and as NUTS's mass matrix.
- The covariance for each N is the sample covariance of the pooled draws of the two pre-registered random-walk runs at that N (`postcov_kK.npz`).
- New MCMC seeds 3 and 4.
- Everything else is unchanged: starts, hop and its frozen probabilities, warmups, acceptance rules, verdict rules.
- The cost of estimating the covariance is not charged to either sampler. Both get the same one.
- The results are reported next to the primary scan, labelled as a follow-up. They do not replace it.

## SBC result and follow-up (2 December 2026, 18:00, before any follow-up SBC run)

The pre-registered SBC (check 1d) **fails**.
- All 300 replicates ran, and 270 converged.
- Five of the 11 quantities have corrected p < 0.01: θ13, θ23, Δm²31, `flux_FHC_mu_0` and `xsec_CCnue_0`.
- The failure is gross. In 123 of the 270 converged replicates the truth is below or above all 99 posterior draws, for θ23, θ13 or `xsec_CCnue_0`.

Cause:
- The failing replicates are those whose true θ23 is in the lower octant. Their median true sin²θ23 is 0.38; the others' is 0.61.
- `sbc.py` used a simpler recipe than the main fit: MAP from the default start (θ23 = 0.866), and half the chains at the plain θ23 reflection of the MAP, with the plain reflection hop.
- For a lower-octant truth, that MAP is often the wrong-octant mode. It has other θ13 and normalizations, so the plain reflection cannot reach the true mode, and all chains stay in the wrong octant while passing R-hat.
- Replicate 15 (true sin²θ23 = 0.37): the MAP from the default start has sin²θ23 = 0.66 and `xsec_CCnue_0` = 0.81. Started at the truth, the fit finds sin²θ23 = 0.37 with a log-density 23.5 higher.

The data match the model; the per-replicate fitting recipe was wrong.

A related limit of `scan.py prep`: its ridge grid spans ±1.5 in z(θ23) around the MAP. That covers both octants for this example's data (MAP near maximal mixing), but not in general. `fit.py` will trace the ridge over the whole prior range, as below.

**Follow-up SBC (not pre-registered): the ridge recipe** (`sbc.py --recipe ridge`, now the default). Per replicate:
- the ridge of conditional modes over z(θ23) ∈ [−4, 4] (41 points, the prior's sin²θ23 range of about 0.28–0.72);
- the MAP refined from the best ridge point, with the Laplace covariance there;
- half the chains at the upper-octant ridge maximum and half at the lower-octant one;
- the ridge-following hop with p = 0.2 (the scan's frozen random-walk value).

Same 300 truths and data (same seeds), same tested quantities, convergence targets, cap and pass rule. The first run is kept (`--recipe reflect`) and reported as failed.

## Scan follow-up result (2 December 2026, 20:45)

The follow-up ran as written above (Lyon jobs 65550930–69, `out_postcov/compare.md`). It is exploratory and sits next to the primary result in figure 3 (`fig_scan.py --followup`).

- Divergences drop from 4–7 % to 0.2–0.4 % at N = 57 and 0.6–1.0 % at N = 105. All NUTS runs count except N = 105 seed 4 (1.03 %, just over the 1 % rule), so N = 105 has one NUTS seed.
- Smallest ESS, NUTS / random walk: 0.23 (N = 9, random walk faster), then 1.27, 1.14, 1.09 and 2.11 (1.46–3.05) for N = 25 to 201, all "comparable". No crossover, as in the primary scan.
- NUTS is faster, interval above 2, on the median parameter at N = 25, 105 and 201 (up to 3.7) and on Δm²32 at N = 201 (3.6). The random walk stays faster on the octant indicator up to N = 105, since octant moves come from the hop.
- With warmup included, the smallest-ESS rates at N = 201 are equal (3.4/s random walk, 3.3/s NUTS). NUTS warmup takes 150–330 s against 20–60 s for the random walk.
- The random walk changes little with the new covariance (rate ×1.0–1.2). NUTS at N = 201 goes from 5.9/s to 9.4/s.
- Agreement: all within 3 combined MCSE.

## SBC follow-up result (2 December 2026, 21:20)

The ridge-recipe SBC (HTCondor cluster 13717821, `out_ridge/`) **passes**. It is a follow-up, not pre-registered; the first run stays reported as failed.
- 295 of 300 replicates converged (270 in the first run).
- All 11 quantities have corrected p = 1.00. The raw p-values range from 0.33 to 0.93, with the lowest for `flux_FHC_mu_0`.
- With the 5 non-converged replicates included as they stand, it still passes: the lowest raw p is 0.25.
- Non-converged: replicates 28, 159, 134 and 227 have true sin²θ23 = 0.276, 0.305, 0.718 and 0.714, at the edges of the prior (0.27–0.73). The ridge maxima sit at the grid ends (±4), and three have R-hat 5–13 at the cap. Replicate 59 (sin²θ23 = 0.476) only fell short on ESS (167 < 200). Truths at the prior boundary are where this recipe is weakest.
- Figures: `fig_sbc.png` (all 11 quantities) and `fig_sbc_compare.png` (first run against the follow-up, for the five quantities that failed and δCP).

## Studies A and B: where the gradient pays (2 December 2026, 23:00, before any main run)

Asked for after the scan: demonstrations where differentiability brings a measurable benefit. A benefit counts only against a gradient-free alternative run with the same code, on the same hardware. GPU speed, the octant hop and the use of a Laplace covariance are not counted. Study C (design gradients, step 3 of the programme order) waits until after this example.

### A. Profiled fits with MINUIT, with and without the exact gradient (`profile_bench.py`)

- **Model.** The model at k = 0, 1, 3, 6, 12 (N = 9 … 201), `priors="bayes"`: Gaussian θ12, θ13, Δm²21, ρ, the 9 normalizations and the added correlated blocks, as check 1c variant B plus the blocks.
- **Workload.** Check 1c's sensitivities, on Asimov data at NuFIT 4.0 normal ordering, for 12 true δCP values (−150° to 180°, 30° steps). Per true point there are 12 fits: 4 for CP violation (test δCP ∈ {0, π} fixed, θ23 in both octants) and 8 for mass ordering (inverted ordering, δCP started at −π/2, 0, π/2, π, θ23 in both octants).
- **Fits.** iminuit 2.32 MIGRAD, tolerance 0.1, errordef 1, scaled coordinates with initial errors 1 (about one prior width), one `migrad()` call with iminuit's defaults.
- **Setting 1 (primary): strategy 0, the minimum only.** That is all a profiled sensitivity needs. Three arms, differing only in the gradient:
  - `numerical`: MINUIT's own numerical derivatives;
  - `fd_batched`: central differences (step 10⁻⁴), all 2n evaluations in one batched call;
  - `exact`: the autodiff gradient.
- **Setting 2 (secondary): strategy 1**, which also refines MINUIT's error matrix. Two arms: `numerical`, and `exact_hessian` (the autodiff gradient and Hessian passed to MINUIT). It runs on 3 true points (−90°, 0°, 90°) × 12 fits.
- **Hardware.**
  - CPU: CERN HTCondor nodes, 4 cores, XLA intra-op threads 4, one job per (k, true point).
  - GPU: one Lyon V100, one job per (k, setting).
  - The arms run back to back on each fit, in an order that rotates from fit to fit. Compilation happens before any timing.
- **Measures.**
  - The summed MIGRAD wall time of each arm over the fits, divided by the exact arm's, with a 95 % interval from resampling the true points.
  - Failed fits: invalid, or χ² more than 0.01 above the best of the arms.
  - Agreement of the sensitivity curves between arms, and at k = 0 with check 1c variant B.
- **Verdict** per (hardware, setting, N, arm): "exact gradient faster" if the interval lies above 2, "slower" if below 0.5, "comparable" otherwise. If an arm fails more than 5 % of its fits at some N, its ratio there is reported but flagged.
- **What isolates the gradient.** In setting 1, `fd_batched` / `exact` compares two batched codes that differ only in how the gradient is computed. `numerical` / `exact` compares against the usual MINUIT setup.
- **Known before writing** (tests on this machine, 4 threads; they set the expectation, not the verdict):
  - One exact gradient costs 2–4 χ² evaluations. Batched finite differences cost 2.2× (N = 9), 4.7× (N = 57) and 61× (N = 201) one exact gradient.
  - One mass-ordering fit at N = 57, strategy 0: 4.7 s exact, 68 s numerical. With strategy 1: 4.6 s exact with Hessian, 82 s numerical. With strategy 1 and the exact gradient alone, MINUIT's numerical second derivatives dominate (43 s), which is why setting 2 passes the Hessian too.
  - At N = 9 (4 test fits) the exact arm is 3.2× faster than numerical (strategy 0) and 4.2× faster with strategy 1. Mass-ordering results match check 1c to 0.004.
- **Expectation.** On the CPU the ratios grow with N, to tens at N = 201. On the GPU a batched finite difference is relatively cheaper, so the `fd_batched` ratio may be much smaller. No GPU prediction.

### B. NUTS and the random walk with energy-scale and resolution systematics (`scan.py --shifts`)

- **Model.** `model.build(12, shifts=True)`: the k = 12 model plus 14 energy-scale and resolution parameters (`bananafit.shifts`, MaCh3's functional form, illustrative widths in `model.SHIFT_SIGMA`). That gives N = 215 nuisances, 222 free parameters.
  - These parameters move events in reconstructed energy, so the rates depend on them non-linearly. The muon scale trades off against Δm²32, the classic curved correlation.
  - To behave like event-level simulation, the GLoBES cells are split into sub-events of at most 0.5 expected events, spread around the bin centres, and re-binned with banana's soft tent kernel. The nominal spectra therefore differ slightly from the configuration's (median 0.9 % per bin, at most 21 %). The pseudo-data come from this model, so it is self-consistent. A first version without the split had rate jumps (a 179-event cell leaving the analysis window) and kinks at zero shift, and was dropped before any run.
- **Truth and data.** The example's truth (sin²θ23 = 0.53, δCP = 215°), shift parameters 0, Poisson seed 1.
- **Pipeline.** `scan.py --shifts`, otherwise unchanged: prep (MAP, ridge, Laplace, NUTS step calibration), the frozen hop probabilities (random walk 0.2, NUTS 0.9), 16 chains, and the same targets, cap, divergence rule, verdict rule and agreement check.
- **Runs.**
  - (1) Laplace recipe, as the pre-registered scan: random walk and NUTS, seeds 1 and 2.
  - (2) Posterior-covariance recipe, as the scan follow-up: the covariance comes from the pooled draws of random-walk seeds 1 and 2; random walk and NUTS, seeds 3 and 4.
- **Primary verdict.** Recipe (2) on the smallest ESS, by the scan's rule. Recipe (2) was the better one for both samplers in the follow-up. Recipe (1) is reported next to it, and so are the rates with warmup included.
- **Comparison.** The k = 12 model without the shifts: NUTS / random walk on the smallest ESS = 2.11 (1.46–3.05) with recipe (2) and 1.53 (0.68–3.45) with recipe (1).
- **Expectation, no number.** If these systematics make the posterior non-Gaussian enough to hurt a fixed-covariance proposal, the ratio rises above k = 12's. If the posterior stays close to Gaussian, it stays near 2. Either result is reported.

### B, recipe (1) result (3 December 2026, 11:30, before recipe (2) finished)

- Both NUTS runs fail the convergence rule (max R-hat 1.026, smallest ESS 364 and 337), so recipe (1) gives no ratio. Both random-walk runs pass. The posteriors agree within 3 combined MCSE.
- NUTS adapted a step size of 0.0056, against 0.34 for the same k = 12 model without the shifts. Its rate on the smallest ESS is 0.03 per second; the random walk's is 0.56–0.87 per second, and 4.7 per second without the shifts.
- Diagnosis, at k = 0 (`figB_gradient_kinks.png`): along the energy-scale parameters the gradient is jagged, with curvature spikes up to 26× (hadronic √E scale) and 690× (muon scale) the median. Along a normalization it is smooth. The tent kernel is linear between bin centres, so each sub-event adds a kink where it crosses one. Thousands of small kinks give a sawtooth gradient, and NUTS shrinks its step to keep the energy error down.
- Reading: as built, B measures the roughness of the tent re-binning more than the shape of the posterior. A fair test of gradient samplers with energy-scale systematics needs a smoother kernel (for example a quadratic B-spline or a Gaussian). That would be a new design, not part of this study. Recipe (2) runs as registered.

### B, recipe (2) result (5 December 2026, 13:10, all B runs complete)

Recipe (2) (posterior covariance from the pooled random-walk draws of seeds 1 and 2; seeds 3 and 4) behaves like recipe (1):

| recipe | sampler | seed | NUTS step | smallest ESS | sampling time (s) | rate (/s) | counts |
|---|---|---|---|---|---|---|---|
| (1) | NUTS | 1, 2 | 0.0056, 0.0053 | 364, 337 | 10826, 10821 (cap) | 0.034, 0.031 | no (R-hat 1.026, 1.026; ESS below target) |
| (1) | random walk | 1, 2 | | 715, 705 | 1276, 813 | 0.56, 0.87 | yes |
| (2) | NUTS | 3, 4 | 0.0050, 0.0051 | 375, 353 | 10896, 10921 (cap) | 0.034, 0.032 | no (R-hat 1.033, 1.030; ESS below target) |
| (2) | random walk | 3, 4 | | 899, 672 | 816, 796 | 1.10, 0.84 | yes |

**No verdict for B with either recipe.** No NUTS run counts, and the scan's rule gives no ratio without them. The uncounted rates put NUTS about 25–35× behind the random walk. Checks 1 and 3 of B′ trace this to the tent kernel and the hard window cut, not to NUTS itself: with the tent, log p jumps by 0.07–0.19 within ±3σ, and NUTS adapts a step of 0.005 instead of 0.66.

### A result (4 December 2026, 16:35, all runs complete)

All 75 CPU and 75 GPU jobs finished: 144 fits per N in setting 1 and 36 in setting 2, on each hardware. No fit failed in any arm, on either hardware, at any N. The sensitivity curves agree between arms to 10⁻⁸ in setting 1 and 4 × 10⁻⁴ in setting 2. At k = 0 they agree with check 1c variant B to 0.011 for mass ordering and to 0.108 for CP violation (one point, −60°, where the curve has a cusp).

Time per fit relative to the exact arm, with 95 % intervals (figure 4, `fig_bench.py`):

| N | CPU `numerical` | CPU `fd_batched` | GPU `numerical` | GPU `fd_batched` | setting 2, CPU | setting 2, GPU |
|---|---|---|---|---|---|---|
| 9 | 3.0 (3.0–3.1) | 1.6 (1.6–1.6) | 1.8 (1.8–1.8) | 0.6 (0.6–0.6) | 2.7 (2.7–2.8) | 2.3 (2.2–2.3) |
| 25 | 8.1 (7.9–8.3) | 2.2 (2.0–2.3) | 4.7 (4.6–4.7) | 0.6 (0.6–0.6) | 7.5 (6.8–8.1) | 6.1 (6.0–6.3) |
| 57 | 11.1 (10.9–11.3) | 2.4 (2.2–2.6) | 7.0 (6.9–7.1) | 0.7 (0.7–0.7) | 11.9 (10.9–13.7) | 8.9 (8.6–9.0) |
| 105 | 11.9 (11.6–12.3) | 6.6 (6.0–7.4) | 9.6 (9.4–9.7) | 1.1 (1.1–1.1) | 11.2 (9.8–13.0) | 10.9 (10.8–11.0) |
| 201 | 13.2 (12.8–13.6) | 7.3 (6.5–8.1) | 11.1 (10.9–11.3) | 1.5 (1.5–1.5) | 29.1 (25.4–43.9) | 13.5 (13.3–13.7) |

The exact arm's median time per fit (setting 1) is 0.89, 3.9, 5.2, 6.6 and 13.7 s on the CPU, and 0.054, 0.23, 0.32, 0.42 and 0.71 s on the GPU.

- **Verdicts, gradient isolated (`fd_batched` / `exact`).**
  - CPU: comparable at N = 9; exact gradient faster from N = 25, reaching 7.3× at N = 201.
  - GPU: comparable at every N. On a V100 the 2N evaluations of a batched finite difference run in parallel and cost about as much as one reverse-mode pass up to N ≈ 200. Up to N = 57 they are even faster, although the rule does not call this "slower", since every interval is above 0.5.
- **Verdicts against MINUIT's usual setup (`numerical` / `exact`).** Exact gradient faster everywhere, except on the GPU at N = 9 (1.8, comparable): 11–13× at N = 201 on both hardware.
- **Setting 2.** The exact gradient and Hessian are faster than MINUIT's numerical derivatives everywhere: 29× on the CPU and 13.5× on the GPU at N = 201. There is no batched finite-difference Hessian arm, so this gain is against the usual MINUIT setup, not isolated.
- **Reading.** For profiled fits on a CPU, differentiability saves real time: 7× over the best gradient-free code at N = 201. On a GPU at these N it does not, for the minimum alone. What is left on the GPU is the error matrix, measured only against MINUIT's own numerical second derivatives. The CPU-to-GPU speed-up is not credited to differentiability.

## Study B′: B with a Gaussian event kernel (4 December 2026, before any check or run)

Why: in B the tent kernel makes the gradient jump each time a sub-event crosses a bin centre, and the hard window cut makes log p itself jump (by 0.06–0.16 within ±1σ). NUTS then adapts a step of 0.0056 instead of 0.34. B′ asks B's question again with a kernel chosen on physics grounds; it does not replace B, which completes as registered.

- **Kernel.** The weight of sub-event i in bin k is Φ((e_k+1 − E_i)/w_i) − Φ((e_k − E_i)/w_i), with E_i its shifted reconstructed energy. This is a Gaussian kernel density estimate of the reconstructed-energy distribution, integrated over each bin. Weight falling below 0.5 GeV or above 18 GeV leaves the analysis smoothly. `mode="hard"` (MaCh3) and `"soft"` (tent) stay available.
- **Width, fixed by physics and not tuned.** w_i = f σ_E(E_i⁰) with f = 0.15, where E_i⁰ is the sub-event's nominal reconstructed energy.
  - σ_E(E) is measured per sample from its CC signal (νe CC for appearance, νμ CC for disappearance): the central-68 % half-width of E_reco − E_true in true-energy slices of the configuration's migration (reco energy at the bin centres), weighted by the expected events at NuFIT 4.0, interpolated linearly in E.
  - The added smearing raises the effective resolution by √(1 + f²) − 1 ≈ 1.1 %, about half the 1σ prior of the resolution parameters (2 %). At 2.5 GeV it is about as wide as the tent's (bin width / √6).
  - Sub-events outside the window keep E = 0 and get w = 10⁻⁶ GeV, so they stay out.
- **Everything else as in B:** sub-events, priors, truth, pseudo-data seed, pipeline, hop probabilities, chains, targets, verdict rule and agreement check.

### Checks, run on the CPU at k = 0 before any main run

If any check fails, there is no main run; the result is reported and the design comes back for discussion.

1. **Smoothness.** Line scans of log p and its gradient through the truth, ±3σ, 3001 points, along MuEScaleFD, HadEScaleSqrtFD, TotalEScaleFD, MuResFD and EMEScaleFD, with the νμ signal normalization as a control.
   - (a) The jump residual (the change in log p minus the trapezoid of the gradient) stays below 10⁻⁴ at every step. With the tent it reaches 0.06–0.16.
   - (b) Within ±1σ, the largest curvature on the fine grid is at most 1.5× the largest on a 30× coarser grid. A smooth function gives about 1; a sawtooth gives much more. The tent's value is computed alongside, for reference.
2. **Nominal spectrum.** The per-bin change of the zero-shift rates against hard binning of the same sub-events (bins with more than 20 events), median and maximum, reported next to the tent's. No threshold: check 4 measures the effect that matters.
3. **NUTS step size.** The prep's NUTS step calibration at k = 0 with the Gaussian kernel is at least half that of the k = 0 model without shifts. The tent's value is computed alongside.
4. **Bias against hard binning.** Asimov data from hard binning of the same sub-events at the example's truth (k = 0), fitted with the Gaussian model.
   - (a) With all parameters free, the MAP of sin²θ23, δCP and Δm²32 lies within 0.1σ of the truth, with σ from the Laplace approximation of the same fit.
   - (b) With the shift parameters fixed at 0, the Laplace σ of those three agrees within 5 % between the Gaussian and hard models.

### Main runs, once A's GPU jobs are done

- **Runs.** As in B at k = 12 with `--kernel gauss`: recipe (1), random walk and NUTS, seeds 1 and 2; recipe (2), with the posterior covariance from the pooled random-walk draws of seeds 1 and 2, seeds 3 and 4.
- **Primary verdict.** Recipe (2) on the smallest ESS, by the scan's rule.
- **Comparisons.** The k = 12 model without shifts (2.11, 1.46–3.05, recipe (2); 1.53 with recipe (1)), and B's tent results.
- **Expectation, no number.** If check 3 shows NUTS's step restored, B′ tests B's original question. Either result is reported.

### B′ check results (4 December 2026, 17:55, before any main run)

Run on the CPU at k = 0 (`check_bprime.py`, and `scan.py --shifts --kernel gauss prep --k 0` for check 3). Figures `fig_bprime_check1.png` and `fig_bprime_check4.png`.

1. **Smoothness: pass.**

   | parameter | Gaussian: max jump | Gaussian: fine/coarse | tent: max jump | tent: fine/coarse |
   |---|---|---|---|---|
   | MuEScaleFD | 8.6 × 10⁻⁸ | 1.01 | 0.150 | 2.46 |
   | HadEScaleSqrtFD | 7.5 × 10⁻⁸ | 1.02 | 0.072 | 4.76 |
   | TotalEScaleFD | 7.4 × 10⁻⁸ | 1.00 | 0.158 | 16.3 |
   | MuResFD | 1.7 × 10⁻⁶ | 1.42 | 0.194 | 12.6 |
   | EMEScaleFD | 1.1 × 10⁻⁷ | 1.00 | 0.134 | 9.69 |
   | νμ signal norm. (control) | 2.0 × 10⁻⁹ | 1.00 | 2.0 × 10⁻⁹ | 1.00 |

   MuResFD is the closest to the threshold (1.42 against 1.5).
2. **Nominal spectrum, against hard binning (bins over 20 events):** Gaussian median 1.40 % per bin, at most 25.5 %, total −0.28 %; tent median 0.94 %, at most 20.7 %, total 0.00 %.
3. **NUTS step size: pass.** 0.659 with the Gaussian kernel against 0.715 without shifts (92 %; threshold 50 %). No divergences in calibration. With the tent, at the same k = 0: 0.0056 (0.8 %), with every trajectory at the 255-step maximum, and 9.5 h of calibration against about 1 h.
4. **Bias against hard binning.**
   - (a) **Fail.** With all parameters free, the Gaussian fit to hard-binned Asimov data is biased by +0.35σ in sin²θ23, −0.06σ in δCP and −0.32σ in Δm²32. The fit converged: gradient norm 9 × 10⁻⁷, although scipy's flag reports failure.
   - (b) **Pass.** With the shifts fixed at 0, the Laplace σ ratio Gaussian / hard is 1.027 (sin²θ23), 1.004 (δCP) and 0.992 (Δm²32).
   - With the shifts fixed, the Gaussian fit's own bias is −0.54σ in sin²θ23 and +0.01σ in Δm²32. The extra smearing makes the disappearance dip shallower, and the fit deepens it by moving θ23 towards maximal mixing. With the shifts free, the resolution and scale parameters take up part of the difference, and the bias moves to Δm²32.
   - The hard self-fit, which should return the truth exactly, gives −0.06σ in sin²θ23. That is most likely the Jacobian of the unconstrained coordinates, in which the check maximises (not verified). Measured against the hard self-fit instead of the truth, the Gaussian biases are +0.41σ and −0.31σ, so the verdict does not change.
   - Tent reference (not part of the rule): −0.17σ and −0.25σ, but its fit did not converge (gradient norm 3.2), as expected from check 1.

**Outcome, by the rule written above: no main run.** The design comes back for discussion.

### B′ decision: main runs as a declared deviation (5 December 2026, 13:00, before any main run)

The user chose to run B′'s main runs anyway, labelled as a deviation from the rule above. Nothing else changes: runs, seeds, primary verdict and comparisons as registered under "Main runs".

- **Why.** Check 4a guards fidelity to hard binning, not the sampler comparison. Both samplers sample the same self-consistent posterior: the pseudo-data come from the Gaussian model itself. Its shape passed: posterior widths within 3 % of hard binning (4b), and NUTS's step size restored (check 3).
- **How it is reported.** Every B′ result carries this caveat: the Gaussian model differs from hard binning by 0.3–0.4σ in the location of sin²θ23 and Δm²32 at k = 0. B′'s verdict is about sampling efficiency on that model, not about a MaCh3-equivalent analysis. The fidelity cost of a smooth kernel is reported as a result in its own right.
- **Implementation fix (6 December 2026, before any main-run result).** The first B′ prep (Lyon job 65961385) ran out of GPU memory in the Laplace Hessian. `jax.jacrev(jax.grad(LD))` does all 222 rows at once, and with the Gaussian kernel each row carries an events × bin-edges matrix (24 GB). `scan.py` now builds the same reverse-over-reverse Hessian 16 rows at a time (`hessian_rows`). On the k = 0 Gaussian model it matches `jacrev` to 1.5 × 10⁻¹² on entries up to 1.1 × 10⁶. The chain was resubmitted unchanged (jobs 66008201–210).

### B′ result (7 December 2026, all runs complete; declared deviation, see "B′ decision")

All 10 Lyon jobs (66008201–210) finished without errors. Figure `fig_bprime_result.png`.

**Caveat carried by every number here:** at k = 0, the Gaussian-kernel model sits 0.3–0.4σ from hard binning in sin²θ23 and Δm²32 (check 4a failed). These results are about sampling efficiency on that model.

| recipe | NUTS / random walk, smallest ESS (95 %) | verdict | with warmup included | runs that do not count |
|---|---|---|---|---|
| (1) | 7.26 (1.23–42.86) | comparable | 5.5 | random walk s1 (R-hat 1.035, smallest ESS 167, at the 3 h cap) |
| (2), primary | **29.7 (9.66–91.4)** | **NUTS faster** | 8.9 | random walk s3 (R-hat 1.062, smallest ESS 91, at the 3 h cap) |

- **Every other quantity is "NUTS faster" with both recipes:** octant 6.9× / 4.5×, δCP 11× / 14×, Δm²32 27× / 22×, median 37× / 24×. The draws of the two samplers agree within 3 combined MCSE.
- **Excluded runs.** Each recipe's ratio rests on one random-walk run, because the other did not count. The excluded runs are the slower ones (0.015/s and 0.008/s, against 0.065/s and 0.091/s), so excluding them favours the random walk.
- **Against the references.**
  - Without shifts (k = 12): 1.53 and 2.11 (1.46–3.05); with warmup, 0.64 and 0.97.
  - B (tent): no verdict with either recipe.
  - So adding energy-scale systematics moves the k = 12 comparison from about 2× to about 30× in NUTS's favour, once the likelihood is smooth.
- **Where the factor comes from (V100, 16 chains).**
  - Cost per evaluation: with the Gaussian kernel, log p costs 43 ms (tent 5.8 ms) and the gradient 97 ms (tent 51 ms). The random walk's only operation is 7.4× costlier than with the tent, NUTS's gradient only 1.9×.
  - Random walk: 355–396 draws/s (tent 2260–2390). Smallest ESS per 1000 draws 0.02–0.23 (tent 0.24–0.46). Its worst parameters are now the energy scales (EMEScaleSqrtFD, MuResFD), not δCP and θ23.
  - NUTS: step 0.30–0.33 (tent 0.005), 4.7–9.3 draws/s (tent 1.0–1.1).
  - So part of the gain is this kernel's cost structure: log p is expensive and the gradient costs only 2.3× as much. If the random walk's cost per draw dropped by the full 7.4× and NUTS gained nothing, recipe (2)'s ratio would still be about 4.0 (1.3–12).
- **Warmup.** NUTS's warmup (580–630 s) is longer than its recipe (2) sampling (235–260 s). With warmup included, the ratios are 5.5 and 8.9.
- **Reading.** On this model with energy-scale systematics and a smooth likelihood, the gradient-based sampler beats the gradient-free one on the same code and hardware. This holds under both recipes, and is the registered verdict under recipe (2). The result depends on the kernel: with the tent, NUTS could not run at all.

## `fit.py` (7 December 2026, after all results)

- **Recipe.** The ridge recipe that passed SBC, then a short random-walk run whose draw covariance becomes NUTS's mass matrix (the scan's follow-up showed that the Laplace covariance leaves NUTS diverging in 5–7 % of transitions at N = 105). `--sampler rw` runs the random walk alone. At the end, every parameter is checked against R-hat < 1.01 and ESS ≥ 400, with a warning if not.
- **Settings.** `--gpu`: k = 6, 16 chains, the SBC ridge (41 points, 200 optimiser steps), 500 draws per chain. `--laptop`: k = 1, 8 chains, a coarser ridge (21 points, 100 steps), 200 draws per chain. A coarser ridge only moves the starting points and the hop's acceptance; the hop stays an exact involution.
- **Laptop target met.** 10.4 minutes on 8 cores of this machine: R-hat 1.0005, smallest ESS 1390, no divergences. With 100 draws per chain it took 10 minutes but θ23's R-hat was 1.015, hence 200.

## Name (8 December 2026, before publication)

The example's working name was replaced by its public name, `dune_globes`, and `model.py`'s prior option became `priors="bayes"`. Only names changed in the sections above: no rule, result or number did.
