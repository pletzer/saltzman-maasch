"""Loaders for the observational data (all on a common 1-kyr grid, age in ka, 0 = present)."""
import os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def lr04():
    """LR04 benthic d18O stack (Lisiecki & Raymo 2005): age ka, d18O permil."""
    d = np.loadtxt(os.path.join(D, "lr04.txt"), skiprows=5)
    return d[:, 0], d[:, 1]


def insolation(col="65NJul"):
    """Berger & Loutre (1991) insolation, 0-5 Ma, 1-kyr steps. Returns age (ka), W/m2.
    Columns: ECC OMEGA OBL PREC 65NJul 65SJan 15NJul 15SJan."""
    names = ["ECC", "OMEGA", "OBL", "PREC", "65NJul", "65SJan", "15NJul", "15SJan"]
    rows = []
    with open(os.path.join(D, "insol_la2004.txt")) as f:
        for line in f:
            w = line.split()
            if len(w) == 9:
                try:
                    rows.append([float(a) for a in w])
                except ValueError:
                    pass
    a = np.array(rows)
    return -a[:, 0], a[:, 1 + names.index(col)]


def co2():
    """EPICA Dome C / Vostok composite CO2 (Luthi et al. 2008): age ka, ppmv."""
    rows, on = [], False
    with open(os.path.join(D, "edc_co2.txt")) as f:
        for line in f:
            if line.startswith("Age(yrBP)"):
                on = True
                continue
            if on:
                w = line.split()
                if len(w) == 2:
                    rows.append([float(w[0]) / 1e3, float(w[1])])
    a = np.array(rows)
    return a[:, 0], a[:, 1]


def grid(t0, t1, dt=1.0):
    return np.arange(t0, t1 + 0.5 * dt, dt)


if __name__ == "__main__":
    for n, f in [("LR04", lr04), ("insol", insolation), ("CO2", co2)]:
        a, v = f()
        print(n, len(a), a.min(), a.max(), v.min(), v.max())
