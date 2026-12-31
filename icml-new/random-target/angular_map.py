"""Probe the finite-time angular Jacobian from the zero-init note.

Run: python angular_map.py --trials 25 --dims 3 4 5 6
     python angular_map.py --stress
Requires NumPy and SciPy. All reported signs are numerical diagnostics.
"""

import argparse

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import exprel
from scipy.stats import special_ortho_group


def mean_and_difference(x):
    """L(x_i,x_j), then its first divided difference on (x_i,x_k;x_j)."""
    logx = np.log(x)
    mean = x[:, None] * exprel(logx[None, :] - logx[:, None])
    dx = x[:, None] - x[None, :]
    midpoint = (x[:, None] + x[None, :]) / 2
    w = np.log(midpoint)[:, :, None] - logx
    # At equal arguments, d_1 L(x,y) = (w - 1 + exp(-w))/w^2.
    # Use the midpoint derivative for near ties (relative error O((dx/x)^2)).
    out = np.divide(
        w + np.expm1(-w), w**2,
        out=0.5 - w / 6 + w**2 / 24 - w**3 / 120, where=np.abs(w) > 1e-3,
    )
    np.divide(
        mean[:, None, :] - mean[None, :, :], dx[:, :, None],
        out=out, where=(np.abs(dx) > 1e-5 * midpoint)[:, :, None],
    )
    return mean, out


def velocity(target, state):
    """Evolve X and a batch of tangent matrices, without differentiating SVD frames."""
    u, s, vt = np.linalg.svd(state[0])
    e = u.T @ target @ vt.T - np.diag(s)
    y = u.T @ state[1:] @ vt.T
    mean, diff = mean_and_difference(s**2)
    left = y * s
    right = s[:, None] * y
    dy = -mean * y
    dy += np.einsum("ikj,nik,kj->nij", diff, left + left.swapaxes(-1, -2), e)
    dy += np.einsum("jki,ik,nkj->nij", diff, e, right + right.swapaxes(-1, -2))
    return u @ np.concatenate([(mean * e)[None], dy]) @ vt


def angular_jacobian(state, indices):
    """Left-trivialized polar derivative in the same skew basis at both ends."""
    u, s, vt = np.linalg.svd(state[0])
    z = u.T @ state[1:] @ vt.T
    omega = (z - z.swapaxes(-1, -2)) / (s[:, None] + s)
    return (vt.T @ omega @ vt)[:, indices[0], indices[1]].T


def probe(target, rotation, times, tol):
    d = len(target)
    indices = np.triu_indices(d, 1)
    n = len(indices[0])
    basis = np.zeros((n, d, d))
    basis[np.arange(n), *indices] = 1
    basis -= basis.swapaxes(-1, -2).copy()
    initial = np.concatenate([rotation[None], rotation @ basis])

    def field(_, flat):
        return velocity(target, flat.reshape(initial.shape)).ravel()

    solution = solve_ivp(
        field, (0, times[-1]), initial.ravel(), t_eval=times,
        method="DOP853", rtol=tol, atol=tol * 0.01,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    for flat in solution.y.T:
        yield angular_jacobian(flat.reshape(initial.shape), indices)


def check_variation():
    rng = np.random.default_rng(7)
    d = 5
    u, v = special_ortho_group.rvs(d, size=2, random_state=rng)
    target = np.diag(np.linspace(0.1, 1, d))
    direction = rng.normal(size=(d, d))
    for s in (np.ones(d), [2, 1, 1, 0.5, 0.25], np.linspace(0.3, 1, d)):
        x = u @ np.diag(s) @ v
        h = 1e-5
        plus = velocity(target, (x + h * direction)[None])[0]
        minus = velocity(target, (x - h * direction)[None])[0]
        tangent = velocity(target, np.stack([x, direction]))[1]
        np.testing.assert_allclose((plus - minus) / (2 * h), tangent, atol=1e-7)
    # Along the constant solution at I each angular mode decays as exp(-t).
    for t, jac in zip([0.1, 1, 3], probe(np.eye(d), np.eye(d), [0.1, 1, 3], 1e-11)):
        np.testing.assert_allclose(jac, np.eye(len(jac)) * np.exp(-t), atol=1e-10)


def stress_test(tol, cadence):
    """Track a symmetric 4D trajectory with a two-dimensional reversing plane.

    QR acts on full predictor variations, before projecting onto polar rotations.
    Its triangular diagonal is chosen positive to preserve orientation.
    """
    target = np.diag([0.05, 0.34, 0.67, 1.0])
    plane = np.array([[2, 2], [3, 9], [2, -2], [-9, 3]], dtype=float)
    frame = np.linalg.qr(plane, mode="complete")[0]
    frame[:, -1] *= np.linalg.slogdet(frame)[0]
    signs = np.diag([-1, -1, 1, 1])
    indices = np.triu_indices(4, 1)
    basis = np.zeros((6, 4, 4))
    basis[np.arange(6), *indices] = 1
    basis -= basis.swapaxes(-1, -2).copy()
    state = frame @ np.concatenate([signs[None], signs @ basis]) @ frame.T
    # The first and last tangent are skew; the four mixed ones are symmetric.
    parity = np.array([1, -1, 1, 1, 1, 1, -1])[:, None, None]

    def project(x):
        return (x + parity * x.swapaxes(-1, -2)) / 2

    def field(_, flat):
        return project(velocity(target, project(flat.reshape(state.shape)))).ravel()

    growth = 1.0
    for t in range(cadence, 241, cadence):
        sol = solve_ivp(field, (0, cadence), state.ravel(), method="DOP853",
                        rtol=tol, atol=tol * 0.01)
        if not sol.success:
            raise RuntimeError(sol.message)
        state = project(sol.y[:, -1].reshape(state.shape))
        for group in ([1, 6], [2, 3, 4, 5]):
            q, r = np.linalg.qr(state[group].reshape(len(group), -1).T)
            diag = r.diagonal()
            if np.any(diag == 0):
                raise ArithmeticError("Tangent frame lost rank")
            state[group] = (q * np.sign(diag)).T.reshape(len(group), 4, 4)
            if group[0] == 1:
                # The first QR column follows exactly the initial plane perturbation.
                growth *= abs(diag[0])

        if t not in (120, 147, 180, 240):
            continue
        eig, out = np.linalg.eigh(state[0])
        assert eig[1] < 0 < eig[2]
        out[:, -1] *= np.linalg.slogdet(out)[0]
        jac = angular_jacobian(out.T @ state @ out, indices)
        skew = np.linalg.det(jac[np.ix_([0, 5], [0, 5])])
        mixed = np.linalg.det(jac[1:5, 1:5])
        assert np.sign(skew * mixed) == np.linalg.slogdet(angular_jacobian(state, indices))[0]
        dist = np.linalg.norm(out @ signs @ out.T - signs)
        print(f"{t:3} {skew:+.7e} {mixed:+.7e} {dist:.6g} {growth:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--dims", type=int, nargs="+", default=[3, 4, 5, 6])
    parser.add_argument("--seed", type=int, default=730)
    parser.add_argument("--stress", action="store_true", help="Run the 4D sign-reversal check")
    args = parser.parse_args()
    check_variation()
    if args.stress:
        for tol, cadence in [(1e-9, 3), (1e-12, 1)]:
            print(f"rtol={tol} QR interval={cadence}")
            print("t   det(skew)      det(mixed)     polar gap   response")
            stress_test(tol, cadence)
        return
    times = 2.0 ** np.arange(-3, 7)
    print("d  positive  negative  unresolved")
    for d in args.dims:
        rng = np.random.default_rng([args.seed, d])
        counts = {1: 0, -1: 0, 0: 0}
        for trial in range(args.trials):
            spectrum = np.sort(10 ** rng.uniform(-2, 0, d))
            target = np.diag(spectrum / spectrum[-1])
            if trial % 2:
                # Perturb a signed rotation with a random even lost dimension.
                signs = np.ones(d)
                signs[rng.choice(d, 2 * rng.integers(1, d // 2 + 1), replace=False)] = -1
                a = rng.normal(size=(d, d))
                rotation = np.diag(signs) @ expm(10 ** rng.uniform(-3, -0.5) * (a - a.T))
            else:
                rotation = special_ortho_group.rvs(d, random_state=rng)
            coarse = probe(target, rotation, times, 1e-8)
            fine = probe(target, rotation, times, 1e-11)
            for t, a, b in zip(times, coarse, fine):
                floor = 1e-10 * max(1, np.linalg.norm(b, 2))
                cutoff = max(floor, 20 * np.linalg.norm(a - b, 2))
                sign = 0
                if np.linalg.svd(b, compute_uv=False)[-1] > cutoff:
                    sign = int(np.linalg.slogdet(b)[0])
                counts[sign] += 1
                if sign < 0:
                    print(f"Negative candidate: d={d} trial={trial} t={t} seed={args.seed}")
        print(d, counts[1], counts[-1], counts[0], flush=True)


if __name__ == "__main__":
    main()
