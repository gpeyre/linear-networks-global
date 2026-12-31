"""Reproduce the two ends of the moving-plane experiment in zero-init.tex.

Run: python target_response.py
Requires NumPy and SciPy. These finite-time checks do not infer collapse.
"""

import numpy as np
from scipy.integrate import quad, solve_ivp

from angular_map import mean_and_difference, velocity


def skew(x):
    return (x - x.swapaxes(-1, -2)) / 2


def probe(eps, eta, times, tol):
    """Use forward variations to check the scalar adjoint test independently."""
    beta = 1.0 + eps * np.arange(4)
    target = np.diag(beta)
    negative = np.array([[1, 0], [-1, -eps * eta], [0, 1], [-1, -1]])
    n = np.linalg.qr(negative)[0]
    r = np.eye(4) - 2 * n @ n.T
    i, j = np.triu_indices(4, 1)
    basis = np.zeros((len(i), 4, 4))
    basis[np.arange(len(i)), i, j] = 1
    basis = 2 * skew(basis) / np.sqrt(2)
    h = np.sqrt(2) * basis[0]
    # X, all six initial skew variations, one directly forced response to H.
    # At a symmetric base, symmetric variations make zero skew observation.
    start = np.concatenate([r[None], basis, np.zeros_like(r[None])])

    def field(_, flat):
        state = flat.reshape(start.shape).copy()
        state[0] = (state[0] + state[0].T) / 2
        state[1:] = skew(state[1:])
        rates = velocity(target, state)
        lam, u = np.linalg.eigh(state[0])
        weights, _ = mean_and_difference(lam**2)
        rates[-1] += u @ (weights * (u.T @ h @ u)) @ u.T
        rates[0] = (rates[0] + rates[0].T) / 2
        rates[1:] = skew(rates[1:])
        return rates.ravel()

    sol = solve_ivp(field, (0, times[-1]), start.ravel(), t_eval=times,
                    method="DOP853", rtol=tol, atol=tol * 0.01)
    if not sol.success:
        raise ArithmeticError(sol.message)

    generators = basis / (beta[i] + beta[j])[:, None, None]
    initial = -(generators @ r + r @ generators)
    coeff = np.einsum("aij,bij->ab", initial, basis)
    for t, flat in zip(times, sol.y.T):
        data = flat.reshape(start.shape)
        x, psi, forced = data[0], data[1:-1], data[-1]
        # V_t for all skew target directions via frame equivariance.
        correction = np.einsum("ab,bij->aij", coeff, psi)
        predicted = np.sqrt(2) * (generators[0] @ x + x @ generators[0] + correction[0])
        np.testing.assert_allclose(forced, predicted, atol=100 * tol, rtol=100 * tol)
        u_row = np.einsum("ij,aij->a", basis[0], psi)
        v_row = np.einsum("ij,aij->a", basis[0], correction)
        yield t, np.sum(h * forced), np.linalg.norm(v_row) / np.linalg.norm(u_row)


def main():
    def drift(s):
        return np.exp(-6 * s) / ((1 + np.exp(-2 * s))**2 + np.exp(-6 * s))

    half = quad(drift, 0, np.inf)[0] / 2
    print("epsilon    eta     time     <H,Y>     full ratio")
    for eps in (0.06, 0.15):
        for eta in (-half, half):
            times = [100, 700, 2800]
            for t, pairing, ratio in probe(eps, eta, times, 3e-10):
                print(f"{eps:5.2f} {eta:+.6f} {t:5} {pairing:+.6e} {ratio:.7f}", flush=True)


if __name__ == "__main__":
    main()
