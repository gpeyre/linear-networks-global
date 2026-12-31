"""Reproduce the planar target-Jacobian diagnostic in inverse-predictor.tex.

Run with Python 3.11+, NumPy and SciPy: python inverse_response.py
The two numerical methods check one another; neither certifies a sign.
"""

import numpy as np
from scipy.integrate import solve_ivp

from angular_map import mean_and_difference, velocity


TARGET = np.array([[-0.50846064, 0.14780469], [0.21452595, -0.28697381]])
TIMES = np.array([150, 180, 200, 240, 600])


def integrate(field, initial):
    sol = solve_ivp(
        field, (0, TIMES[-1]), initial.ravel(), t_eval=TIMES,
        method="DOP853", rtol=1e-11, atol=3e-13,
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y.T.reshape((len(TIMES),) + initial.shape)


def target_jacobians(target, basis):
    """Evolve state and target variations, keeping the initial state fixed."""
    initial = np.zeros((1 + len(basis),) + target.shape)
    initial[0] = np.eye(len(target))

    def field(_, flat):
        state = flat.reshape(initial.shape)
        rates = velocity(target, state)
        # Add the inhomogeneous term K_P[H] to the initial-data variation.
        u, p, vt = np.linalg.svd(state[0])
        m, _ = mean_and_difference(p**2)
        rates[1:] += u @ (m * (u.T @ basis @ vt.T)) @ vt
        return rates.ravel()

    ys = integrate(field, initial)[:, 1:]
    return ys.reshape(len(TIMES), len(basis), -1).swapaxes(1, 2)


def predictors(target):
    def field(_, flat):
        p = flat.reshape(target.shape)
        u, s, vt = np.linalg.svd(p)
        m, _ = mean_and_difference(s**2)
        return (u @ (m * (u.T @ (target - p) @ vt.T)) @ vt).ravel()

    return integrate(field, np.eye(len(target)))


if __name__ == "__main__":
    basis = np.eye(TARGET.size).reshape((-1,) + TARGET.shape)
    jac = target_jacobians(TARGET, basis)
    step = 1e-6
    columns = [
        (predictors(TARGET + step*h) - predictors(TARGET - step*h)) / (2*step)
        for h in basis
    ]
    fd = np.stack(columns, axis=-1).reshape(jac.shape)
    np.testing.assert_allclose(jac, fd, rtol=2e-5, atol=2e-6)
    print("time    det(variation)    det(difference)    max entry error")
    for t, j, k in zip(TIMES, jac, fd):
        print(f"{t:4d}    {np.linalg.det(j):+.8f}       {np.linalg.det(k):+.8f}"
              f"         {np.max(abs(j-k)):.2e}")
