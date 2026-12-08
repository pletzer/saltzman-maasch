# Fitting the Saltzman–Maasch ice-age model to the Pleistocene record

## 1. Summary

I implemented the forced Saltzman–Maasch (SM90) model in Python (numba RK4, ~40 µs per 2 Myr run) and fitted it to the LR04 benthic δ¹⁸O stack (ice-volume proxy) and, in a second experiment, EPICA Dome C/Vostok CO₂. The forcing is Berger & Loutre (1991) 65°N July insolation.

**Revision history.** The first version of the model lacked the −w·y·z term of the published SM90 y-equation. After checking the equations against the literature (§2) I added it and refitted everything. The first-version results are kept in `results/v1_no_w/`, `figs/v1_no_w/` and `results/v1_no_w/REPORT_v1.md`. **Adding w changed the conclusions very little**; the one real difference is a loss of robustness (below).

- On 0–800 ka the best fit reaches **r = 0.83 with δ¹⁸O** (0.83 also without w), against r = 0.42 for the best linear-response model driven by the same insolation. The model reproduces the 100-kyr peak plus the 41-kyr band and the sawtooth shape (Fig. 3).
- A joint fit to δ¹⁸O and CO₂ reaches r = 0.81 (δ¹⁸O) and r = 0.71 (CO₂), the same as before.
- **The published parameter sets do not fit these data.** Set A (SM90), B (Hargreaves & Annan) and C (MS90) score r between −0.35 and +0.50 on 0–800 ka δ¹⁸O, depending on initial condition (§5). They were tuned for different forcing and a 500-kyr window, and sit in regimes where the trajectory depends on the initial condition.
- **With w the fits are less robust.** Without w, the best fit gives r = 0.83 from every one of 30 random initial conditions. With w, about 40% of random initial conditions land on a worse solution (r = 0.66–0.74 for the δ¹⁸O fit), so there are coexisting or long-lived alternative solutions. My "robust" fitting only guards against the 3 initial conditions it tests.
- **No generalisation.** On a held-out window (800–1500 ka) correlation is 0.1–0.45 (median ≈ 0.23), no better than the linear model (0.49). That window is the "41-kyr world" before the mid-Pleistocene transition, and a fixed-parameter model is a 100-kyr oscillator.
- **Parameters are not identified.** Eight restarts give fit correlations of 0.74–0.83 at very different parameter values (Fig. 4). The fitted w ranges from 0.06 to 1.2 across seeds, so the data cannot tell whether the w term is needed.

## 2. Model

With x = ice mass, y = CO₂, z = deep-ocean state and F(t) the standardised insolation anomaly:

```
dx/dt = -x - y - v z - u F(t)
dy/dt = -p z + r y + s z² - w y z - y z²
dz/dt = -q (x + z)
```

Time is in units of τ kyr (fitted). F < 0 (cool northern summers) builds ice. Parameters are θ = (p, q, r, s, v, u, τ, w).

**Verification against the literature (done after the fits).** I could not read the original papers (paywalled), so this was checked against two published secondary sources that write the equations out: Mitsui & Aihara (arXiv:1302.0915, Eq. 6 and Table 1) for SM90, and Engler, Kaper, Kaper & Vo (arXiv:1705.06336, Eq. 1.1) for the unforced Maasch–Saltzman (MS90) model.

- **MS90 (unforced) matches mine exactly**: ẋ = −x − y, ẏ = ry − pz + sz² − yz², ż = −qx − qz.
- **SM90 (forced)** is τẋ = −x − y − vz − uF, τẏ = −pz + ry + sz² − w·y·z − z²y, τż = −q(x+z), with τ = 10 kyr. My first version omitted the −w·y·z term; it is now included (w is a seventh-plus-one fitted parameter; τ is also fitted rather than fixed).
- **The "literature values" I quoted in the first version were wrong** (recalled from memory). The published sets (p, q, r, s, u, v, w) are A = (1.0, 2.5, 0.9, 1.0, 0.6, 0.2, 0.5) (the SM90 paper), B = (0.82, 4.24, 0.95, 0.53, 0.32, 0.02, 0.66) (Hargreaves & Annan 2002 data assimilation) and C = (1.0, 1.2, 0.8, 0.8, 0.7, 0, 0) (MS90). Only q = 2.5 and v = 0.2 of my old values matched set A.
- In the papers the state variables are anomalies relative to 1 Myr means, z is deep-water temperature in SM90 (NADW volume in MS90), and F is 65°N summer-solstice insolation normalised to unit variance, as here. τ is fixed at 10 kyr; my fitted τ = 8.9–10.3 kyr is consistent with that.
- Fitted values are compared with the published sets in §5.

Code: `sm.py`.

## 3. Data

All in `data/`, all downloaded from public sources (NOAA/NCEI, L. Lisiecki's site):

| Data | Source | Used for |
|---|---|---|
| Benthic δ¹⁸O stack, 0–5.3 Ma | Lisiecki & Raymo (2005), LR04 | primary fit target for x |
| 65°N July insolation, 0–5 Ma, 1 kyr | Berger & Loutre (1991) (`orbit91`; the file is named `insol_la2004.txt` locally, but it is the 1991 solution) | forcing F |
| CO₂ composite, 0–798 ka (EDC3 gas age) | Lüthi et al. (2008) incl. Vostok, Dome C | target for y; also an independent check |

Everything is put on a 1-kyr grid by linear interpolation; model output is mapped to data by a free affine map (slope, offset), so only *shape* is tested, not amplitude/units.

## 4. Fitting method (`fit.py`, `analyze.py`)

- Integrate from 2 Ma (long spin-up) to the present, with F fixed from data.
- Cost = 1 − Pearson r(x, δ¹⁸O) over 0–800 ka; for the joint fit add 1 − r(y, CO₂).
- Differential evolution (8 parameters incl. w ∈ [0, 1.5], bounded) + Nelder–Mead polish, 8 seeds.
- Two variants: **naive** (one initial condition) and **robust** (cost is the worst case over 3 different initial conditions, so the result is a property of the forced system rather than one transient). The robust best fit changes at most 0.09 in x when the initial condition changes, i.e. the model is phase-locked to the forcing, not chaotic or transient-dominated. Naive and robust results are statistically indistinguishable.
- Baseline: the linear special case x′ = −x − uF with τ scanned.
- Held-out test: 800–1500 ka, same trajectory, nothing refitted.
- Published sets A, B, C (τ = 10 kyr, forcing as here) are scored directly with `published_sets.py`, with no fitting.

## 5. Results

Best parameters, robust δ¹⁸O fit: p=2.28, q=4.34, r=1.28, s=1.48, v=0.31, u=1.75, τ=14.0 kyr, w=0.11. Best joint fit: p=0.41, q=1.46, r=0.54, s=0.20, v=0.22, u=0.50, τ=7.1 kyr, w=0.44. These differ from the first-version values and from sets A/B/C; with 0.74–0.83 correlations at scattered parameters I would not interpret them physically.

| Fit | r(δ¹⁸O) 0–800 ka | r(δ¹⁸O) 800–1500 ka (held out) | r(CO₂) 0–798 ka |
|---|---|---|---|
| Linear response (τ=12.5 kyr) | 0.42 | 0.49 | – |
| SM + w, δ¹⁸O fit, best | **0.83** | 0.24 | 0.49 (**not fitted**) |
| SM + w, δ¹⁸O fit, 8 seeds (min / median / max) | 0.80 / 0.83 / 0.83 | 0.18 / 0.23 / 0.43 | 0.49 / 0.55 / 0.69 |
| SM + w, joint fit, best | 0.81 | 0.20 | **0.71** |
| SM + w, joint fit, 8 seeds | 0.74 / 0.80 / 0.81 | 0.10 / 0.23 / 0.38 | 0.66 / 0.70 / 0.74 |
| *First version, no w, δ¹⁸O fit (best)* | *0.83* | *0.45* | *0.56* |
| *First version, no w, joint fit (best)* | *0.81* | *0.21* | *0.71* |

Published sets, unfitted (r over 0–800 ka for three initial conditions; "diff" is the largest difference in x between two initial conditions):

| Set | r(δ¹⁸O) 0–800 ka | r(δ¹⁸O) 800–1500 ka | r(CO₂) | diff in x |
|---|---|---|---|---|
| A (SM90) | −0.24 / −0.33 / −0.33 | 0.34 / 0.38 / 0.47 | −0.39 to −0.40 | 1.7 |
| B (Hargreaves & Annan) | −0.25 / 0.50 / 0.50 | 0.20 / 0.24 / 0.32 | −0.38 / 0.29 / 0.29 | 2.2 |
| C (MS90, forced) | 0.17 / −0.26 / −0.35 | 0.08 / 0.37 / 0.39 | 0.20 / −0.38 / −0.35 | 3.5 |

Observations:

1. **The nonlinearity matters.** A linear response to insolation captures little of the 100-kyr cycle (r=0.42). The SM model roughly doubles that, mostly by producing a ~100-kyr internal oscillation that the insolation entrains (Fig. 3). At the best parameters the *unforced* model still oscillates, so the 100-kyr cycle is a free-oscillation property, with forcing setting the phase and the 41-kyr/precession modulation.
2. **The w term does not help the fit.** With w the best δ¹⁸O fit is r=0.83, the same as without (0.83); the joint fit is also unchanged (0.81/0.71). Fitted w varies from 0.06 to 1.2 across seeds. In this data and with this cost, w is not identified.
3. **Published parameters fail, for identifiable reasons.** Sets A–C were tuned to a 500-kyr window with Berger (1978) forcing, and the correlation depends on the initial condition (sign flips for A and C), i.e. these systems are not locked to the forcing. Failing to reproduce LR04 with them says little about the model's validity; it says correlation with a particular δ¹⁸O record is a demanding target for a nonlinear oscillator.
4. **CO₂ comes largely for free.** A model fitted to δ¹⁸O alone gives r≈0.5–0.7 with CO₂ it never saw; fitting both lifts that to 0.7 for a −0.02 loss in δ¹⁸O. Peak heights (e.g. 125, 330, 410 ka interglacials) are underestimated (Fig. 2).
5. **Held-out failure.** The model predicts 100-kyr cycles throughout 800–1500 ka, where the real record is dominated by 41 kyr obliquity cycles (the mid-Pleistocene transition, which a constant-parameter SM model cannot represent). Held-out correlation is lower with w than without (median 0.23 vs 0.30), but with 8 seeds and this spread I would not read that as a difference.
6. **Robustness decreased with w.** Starting the best δ¹⁸O fit from 30 random initial conditions gives r=0.81 for 17 of them, 0.66–0.74 for 13 (joint fit: 0.43–0.79 for 12 of 30); without w all 30 give 0.83. So the fitted systems with w have more than one stable response to the same forcing, and my 3-initial-condition "robust" cost does not remove that. A 3-point guard is too weak; a stronger version would sample many initial conditions.
7. **Equifinality.** Fits with r from 0.74 to 0.83 sit at different corners of parameter space (Fig. 4).

## 6. Caveats

- r is invariant to scale and offset, so amplitude and the physical meaning of x, y, z are not tested. RMSE after affine fit is 0.25‰ against a data s.d. of 0.45‰.
- Dating of LR04 is tuned to orbital forcing (an orbital age model), which flatters any orbitally entrained model. The ice-core CO₂ uses an independent (EDC3) gas age, so the CO₂ comparison is the less circular one.
- Fit window of ~8 cycles; correlations on 1-kyr-interpolated autocorrelated series have few effective degrees of freedom, so no p-values are quoted.
- Orbital forcing is 65°N July insolation only; I did not test other latitude/season choices or an obliquity/precession weighting.
- Only 8 DE restarts per experiment; the initial-condition guard samples 3 points (§5 obs. 6).

## 7. Possible next steps

Fix the published sets' forcing (Berger 1978, 500 kyr) to see whether they are reproduced on their own terms; sample many initial conditions in the cost; fit with a slowly varying parameter across the mid-Pleistocene transition; try alternative forcing (summer energy at 65°N, integrated insolation); put uncertainty on the parameters with MCMC to quantify the equifinality; fit in a held-out-by-cycle cross-validation instead of a single split.

## 8. Files

- `sm.py` – model and integrator (with w); `published_sets.py` – scores the published sets; `results/v1_no_w/`, `figs/v1_no_w/` – first-version (no w) results; `smdata.py` – data loaders; `fit.py` – fitting; `analyze.py` – statistics and figures; `run_all.sh` – reproduces everything (~2 min).
- `results/` – fits (`fit_*.json`), `summary.json`, logs. `figs/` – figures below.

![Fig 1](figs/fit_d18O.png)
*Fig. 1. LR04 δ¹⁸O vs best SM fit (fit window shaded blue, held-out orange); bottom: forcing.*

![Fig 2](figs/fit_joint_co2.png)
*Fig. 2. δ¹⁸O-only and joint fits against δ¹⁸O (top) and CO₂ (bottom).*

![Fig 3](figs/spectra.png)
*Fig. 3. Spectra, 0–800 ka. The model shares the 100-kyr and 41-kyr peaks with the data. Insolation has almost no power at 100 kyr.*

![Fig 4](figs/param_spread.png)
*Fig. 4. Fit quality vs each parameter across seeds.*
