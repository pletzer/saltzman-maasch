"""Score the published SM90/MS90 parameter sets (Mitsui & Aihara 2013, Table 1) on the data. tau = 10 kyr."""
import json
import numpy as np
import fit as ft, sm

# (p, q, r, s, v, u, tau, w)
SETS = {"A (SM90)": (1.0, 2.5, 0.9, 1.0, 0.2, 0.6, 10.0, 0.5),
        "B (Hargreaves-Annan)": (0.82, 4.24, 0.95, 0.53, 0.02, 0.32, 10.0, 0.66),
        "C (MS90, forced)": (1.0, 1.2, 0.8, 0.8, 0.0, 0.7, 10.0, 0.0)}
out = {}
for k, th in SETS.items():
    th = np.array(th)
    rows = []
    for ic in ft.ICS:
        c1, c2 = ft.scores(th, ft.FIT, ic)
        ct, _ = ft.scores(th, ft.TEST, ic)
        rows.append((c1, c2, ct))
    rows = np.array(rows)
    tr0 = sm.run(th, ft.F, ft.ICS[0]); tr1 = sm.run(th, ft.F, ft.ICS[1])
    out[k] = dict(theta=th.tolist(), corr_d18O_fit=rows[:, 0].tolist(), corr_co2=rows[:, 1].tolist(),
                  corr_d18O_test=rows[:, 2].tolist(),
                  ic_diff_max=float(np.nanmax(np.abs(tr0[-800:, 0] - tr1[-800:, 0]))))
    print(k, {a: np.round(b, 3) for a, b in out[k].items() if a != "theta"})
json.dump(out, open("results/published_sets.json", "w"), indent=1)
