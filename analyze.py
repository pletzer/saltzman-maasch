"""Analysis + figures from results/fit.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sm, smdata, fit as ft

R = {"d18O": json.load(open("results/fit_w_robust_d18O.json"))["runs"],
     "joint": json.load(open("results/fit_w_robust_joint.json"))["runs"],
     "naive_d18O": json.load(open("results/fit_w_naive_d18O.json"))["runs"],
     "naive_joint": json.load(open("results/fit_w_naive_joint.json"))["runs"],
     "linear": json.load(open("results/fit_w_robust_d18O.json"))["linear"]}
T0, F, D18, CO2, FIT, TEST = ft.T0, ft.F, ft.D18, ft.CO2, ft.FIT, ft.TEST
ages = np.arange(T0 + 1)
out = {}


def best(name):
    return min(R[name], key=lambda r: r["cost"])


def affine(m, d):
    A = np.c_[m, np.ones_like(m)]
    c, *_ = np.linalg.lstsq(A, d, rcond=None)
    return A @ c, c


def lowpass_note(a):
    return a

bd, bj = best("d18O"), best("joint")
res = {}
for nm, b in [("d18O", bd), ("joint", bj)]:
    th = np.array(b["theta"])
    tr = sm.run(th, F)[::-1]  # now index = age (ka)
    # fit-window and test-window stats
    s = {}
    for w, lab in [(FIT, "fit"), (TEST, "test")]:
        a = slice(w[0], w[1] + 1)
        m = tr[a, 0]; d = D18[a]
        pred, c = affine(m, d)
        s[lab] = dict(corr=float(np.corrcoef(m, d)[0, 1]),
                      rmse=float(np.sqrt(np.mean((pred - d) ** 2))), data_std=float(d.std()),
                      slope=float(c[0]), offset=float(c[1]))
    a = slice(0, 799)
    s["co2_corr"] = float(np.corrcoef(tr[a, 1], CO2[a])[0, 1])
    pred, c = affine(tr[a, 1], CO2[a])
    s["co2_rmse_ppm"] = float(np.sqrt(np.mean((pred - CO2[a]) ** 2)))
    res[nm] = dict(theta=dict(zip(sm.PNAMES, th.tolist())), **s)

# spread over seeds
for nm in ("d18O", "joint", "naive_d18O", "naive_joint"):
    res.setdefault(nm, {})
    cs = np.array([r["corr_d18O_fit"] for r in R[nm]])
    ct = np.array([r["corr_d18O_test"] for r in R[nm]])
    cc = np.array([r["corr_co2_fit"] for r in R[nm]])
    res[nm]["seed_spread"] = dict(corr_fit=[float(cs.min()), float(np.median(cs)), float(cs.max())],
                                  corr_test=[float(ct.min()), float(np.median(ct)), float(ct.max())],
                                  corr_co2=[float(cc.min()), float(np.median(cc)), float(cc.max())])
res["linear"] = R["linear"]

# unforced / convergence diagnostics at best-d18O params
th = np.array(bd["theta"])
r0 = sm.run(th, F)[::-1]
conv = []
for ic in [(2, -1, 1), (-1, 3, -2), (0.5, 0.5, 0.5)]:
    r1 = sm.run(th, F, ic)[::-1]
    conv.append(float(np.abs(r1[:800, 0] - r0[:800, 0]).max()))
res["d18O"]["ic_sensitivity_max_abs_diff_x"] = conv
th0 = th.copy(); th0[5] = 0.0
f0 = np.zeros_like(F)
fu = sm.run(th0, f0, (0.3, 0.1, -0.2))[::-1]
x = fu[:1000, 0]
res["d18O"]["unforced_x_range_last_1Myr"] = [float(x[:500].min()), float(x[:500].max())]
res["d18O"]["unforced_x_std_last_500kyr"] = float(x[:500].std())

# spectra
def psd(x):
    x = x - x.mean(); x = x * np.hanning(len(x))
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0)
    return f, P

fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
a = slice(0, 1501)
tr = sm.run(np.array(bd["theta"]), F)[::-1]
pred, c = affine(tr[a, 0], D18[a])
ax[0].plot(ages[a], D18[a], "k", lw=1.2, label="LR04 benthic $\\delta^{18}$O")
ax[0].plot(ages[a], pred, "C3", lw=1.2, label="SM model (best fit, 0-800 ka)")
ax[0].axvspan(0, 800, color="C0", alpha=.07); ax[0].axvspan(800, 1500, color="C1", alpha=.07)
ax[0].text(0.27, 0.96, "fit window", transform=ax[0].transAxes, ha="center", va="top")
ax[0].text(0.72, 0.96, "held-out", transform=ax[0].transAxes, ha="center", va="top")
ax[0].invert_yaxis(); ax[0].set_ylabel("$\\delta^{18}$O (‰)"); ax[0].legend(loc="lower right")
ax[1].plot(ages[a], F[::-1][a], "C2", lw=.8)
ax[1].set_ylabel("standardised 65°N July insolation"); ax[1].set_xlabel("age (ka)")
plt.tight_layout(); plt.savefig("figs/fit_d18O.png", dpi=140); plt.close()

# joint: CO2
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
a = slice(0, 799)
for nm, col in [("d18O", "C3"), ("joint", "C0")]:
    th = np.array(res[nm]["theta"].values()) if False else np.array(list(res[nm]["theta"].values()))
    tr = sm.run(th, F)[::-1]
    ax[0].plot(ages[a], affine(tr[a, 0], D18[a])[0], col, lw=1.1, label=f"model, {nm} fit")
    ax[1].plot(ages[a], affine(tr[a, 1], CO2[a])[0], col, lw=1.1, label=f"model y, {nm} fit")
ax[0].plot(ages[a], D18[a], "k", lw=1.2, label="LR04"); ax[0].invert_yaxis(); ax[0].legend(); ax[0].set_ylabel("$\\delta^{18}$O (‰)")
ax[1].plot(ages[a], CO2[a], "k", lw=1.2, label="EPICA Dome C / Vostok CO$_2$"); ax[1].legend(); ax[1].set_ylabel("CO$_2$ (ppmv)")
ax[1].set_xlabel("age (ka)"); plt.tight_layout(); plt.savefig("figs/fit_joint_co2.png", dpi=140); plt.close()

# spectra figure
fig, ax = plt.subplots(figsize=(8, 4.5))
tr = sm.run(np.array(bd["theta"]), F)[::-1]
for lab, x, col in [("LR04", D18[:801], "k"), ("model", tr[:801, 0], "C3"), ("insolation", F[::-1][:801], "C2")]:
    f, P = psd(x); ax.loglog(f[1:], P[1:] / P[1:].max(), col, label=lab)
for p in (100, 41, 23):
    ax.axvline(1 / p, color="gray", ls=":"); ax.text(1/p, 1.5, f"{p}", ha="center", fontsize=8)
ax.set_xlabel("frequency (1/kyr)"); ax.set_ylabel("normalised power"); ax.set_ylim(1e-6, 3); ax.legend()
plt.tight_layout(); plt.savefig("figs/spectra.png", dpi=140); plt.close()

# parameter scatter across seeds
fig, ax = plt.subplots(1, 8, figsize=(16, 3))
for i, n in enumerate(sm.PNAMES):
    ax[i].plot([r["theta"][i] for r in R["d18O"]], [r["corr_d18O_fit"] for r in R["d18O"]], "o", label="d18O")
    ax[i].plot([r["theta"][i] for r in R["joint"]], [r["corr_d18O_fit"] for r in R["joint"]], "s", label="joint")
    ax[i].set_xlabel(n); ax[i].set_xlim(*ft.BOUNDS[i])
ax[0].set_ylabel("fit corr"); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figs/param_spread.png", dpi=140); plt.close()

json.dump(res, open("results/summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
