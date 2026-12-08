"""Forced Saltzman-Maasch ice-age model (3 ODE) and its linear special case.

    dx/dt = -x - y - v z - u F(t)          x: global ice mass
    dy/dt = -p z + r y + s z^2 - w y z - y z^2   y: atmospheric CO2
    dz/dt = -q (x + z)                     z: deep-ocean state (circulation / temperature)

Time is in units of tau (kyr); F is the standardised 65N July insolation anomaly
(Berger & Loutre 1991) so that low summer insolation (F<0) builds ice (x grows).
Integrated with fixed-step RK4, h = 1 kyr, forcing linearly interpolated (numba).
"""
import numpy as np
from numba import njit
import smdata

PNAMES = ["p", "q", "r", "s", "v", "u", "tau", "w"]


def forcing_series(T0, col="65NJul", norm_span=2000):
    """Standardised insolation F at ages T0, T0-1, ..., 0 (ka)."""
    age, I = smdata.insolation(col)
    ref = I[age <= norm_span]
    F = (I - ref.mean()) / ref.std()
    return F[: int(T0) + 1][::-1].copy()  # F[i] is at age T0-i


@njit(cache=True)
def _rhs(x, y, z, f, p, q, r, s, v, u, w):
    return (-x - y - v * z - u * f,
            -p * z + r * y + s * z * z - w * y * z - y * z * z,
            -q * (x + z))


@njit(cache=True)
def integrate(F, p, q, r, s, v, u, tau, w, x0, y0, z0):
    """Return (n+1, 3) trajectory, one point per kyr, from F[0] to F[-1]."""
    n = F.shape[0]
    out = np.empty((n, 3))
    h = 1.0 / tau
    x, y, z = x0, y0, z0
    out[0, 0], out[0, 1], out[0, 2] = x, y, z
    for i in range(n - 1):
        f0, f2 = F[i], F[i + 1]
        f1 = 0.5 * (f0 + f2)
        a1, b1, c1 = _rhs(x, y, z, f0, p, q, r, s, v, u, w)
        a2, b2, c2 = _rhs(x + .5*h*a1, y + .5*h*b1, z + .5*h*c1, f1, p, q, r, s, v, u, w)
        a3, b3, c3 = _rhs(x + .5*h*a2, y + .5*h*b2, z + .5*h*c2, f1, p, q, r, s, v, u, w)
        a4, b4, c4 = _rhs(x + h*a3, y + h*b3, z + h*c3, f2, p, q, r, s, v, u, w)
        x += h * (a1 + 2*a2 + 2*a3 + a4) / 6
        y += h * (b1 + 2*b2 + 2*b3 + b4) / 6
        z += h * (c1 + 2*c2 + 2*c3 + c4) / 6
        out[i + 1, 0], out[i + 1, 1], out[i + 1, 2] = x, y, z
        if abs(x) + abs(y) + abs(z) > 1e6 or x != x:
            out[i + 1:, :] = np.nan
            break
    return out


def run(theta, F, ic=(0.1, 0.1, 0.1)):
    p, q, r, s, v, u, tau, w = theta
    return integrate(F, p, q, r, s, v, u, tau, w, *ic)


@njit(cache=True)
def integrate_linear(F, u, tau, x0):
    """Linear response x' = -x - uF (the SM model with the y,z feedbacks removed)."""
    n = F.shape[0]
    out = np.empty(n)
    h = 1.0 / tau
    x = x0
    out[0] = x
    for i in range(n - 1):
        f0, f2 = F[i], F[i + 1]
        f1 = 0.5 * (f0 + f2)
        k1 = -x - u * f0
        k2 = -(x + .5*h*k1) - u * f1
        k3 = -(x + .5*h*k2) - u * f1
        k4 = -(x + h*k3) - u * f2
        x += h * (k1 + 2*k2 + 2*k3 + k4) / 6
        out[i + 1] = x
    return out
