"""Fit the forced Saltzman-Maasch model to the LR04 d18O stack (and optionally EPICA CO2)."""
import json, sys
import numpy as np
from scipy.optimize import differential_evolution, minimize
import sm, smdata

T0 = 2000                # integration starts at 2 Ma (long spin-up)
FIT = (0, 800)           # ages (ka) used for fitting
TEST = (800, 1500)       # held-out window
F = sm.forcing_series(T0)

age_o, d18 = smdata.lr04()
age_c, co2 = smdata.co2()
ages = np.arange(0, T0 + 1)
D18 = np.interp(ages, age_o, d18)
CO2 = np.interp(ages, age_c, co2)  # only meaningful for 0-798 ka

BOUNDS = [(0, 3), (0.1, 5), (0, 3), (0, 3), (0, 1), (0.01, 2), (4, 25), (0, 1.5)]


def sl(w):  # indices into trajectory (index i <-> age T0-i) for window ages w=(a0,a1)
    return slice(T0 - w[1], T0 - w[0] + 1)


def corr(a, b):
    if not np.all(np.isfinite(a)) or a.std() < 1e-9:
        return -1.0
    return float(np.corrcoef(a, b)[0, 1])


ICS = [(0.1, 0.1, 0.1), (2.0, -1.0, 1.0), (-1.0, 3.0, -2.0)]
ROBUST = False


def scores(theta, w=FIT, ic=ICS[0]):
    tr = sm.run(theta, F, ic)
    s = sl(w)
    ag = T0 - np.arange(T0 + 1)[s]
    wc = slice(T0 - min(w[1], 798), T0 - w[0] + 1)   # CO2 record ends at 798 ka
    agc = T0 - np.arange(T0 + 1)[wc]
    c2 = corr(tr[wc, 1], CO2[agc]) if w[0] < 798 else np.nan
    return corr(tr[s, 0], D18[ag]), c2


def _worst(theta, f):
    """Cost; if ROBUST, the worst case over several initial conditions (forces the
    result to be a property of the forced system, not of one transient/chaotic orbit)."""
    ics = ICS if ROBUST else ICS[:1]
    return max(f(*scores(theta, FIT, ic)) for ic in ics)


def cost_d18(theta):
    return _worst(theta, lambda c1, c2: 1 - c1)


def cost_joint(theta):
    return _worst(theta, lambda c1, c2: (1 - c1) + (1 - c2))


def fit(cost, seed):
    r = differential_evolution(cost, BOUNDS, seed=seed, popsize=30, maxiter=350,
                               tol=1e-9, mutation=(0.4, 1.0), recombination=0.8, polish=False)
    r2 = minimize(cost, r.x, method="Nelder-Mead",
                  options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    x = np.clip(r2.x, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
    return x, cost(x)


def linear_baseline():
    best = (-1, None)
    for tau in np.arange(1, 60, 0.25):
        x = sm.integrate_linear(F, 1.0, tau, 0.0)
        c = corr(x[sl(FIT)], D18[T0 - np.arange(T0 + 1)[sl(FIT)]])
        if c > best[0]:
            best = (c, tau)
    c, tau = best
    x = sm.integrate_linear(F, 1.0, tau, 0.0)
    ct = corr(x[sl(TEST)], D18[T0 - np.arange(T0 + 1)[sl(TEST)]])
    return dict(tau=tau, corr_fit=c, corr_test=ct)


if __name__ == "__main__":
    mode = sys.argv[1]            # d18O | joint
    ROBUST = sys.argv[2] == "robust"
    nseeds = int(sys.argv[3])
    cost = cost_d18 if mode == "d18O" else cost_joint
    runs = []
    for sd in range(nseeds):
        th, c = fit(cost, sd)
        c1, c2 = scores(th)
        ct1, _ = scores(th, TEST)
        runs.append(dict(seed=sd, theta=th.tolist(), cost=c, corr_d18O_fit=c1,
                         corr_co2_fit=c2, corr_d18O_test=ct1))
        print(mode, sys.argv[2], sd, f"cost={c:.4f} d18O={c1:.3f} CO2={c2:.3f} test={ct1:.3f}", flush=True)
        json.dump(dict(runs=runs, linear=linear_baseline()),
                  open(f"results/fit_w_{sys.argv[2]}_{mode}.json", "w"), indent=1)
