"""Reproduce the half-turn experiment from the paper; no training data required."""

from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
I = np.eye(2)
J = np.array([[0.0, -1.0], [1.0, 0.0]])
TIMES = np.linspace(0, 40, 801)
SEED = 42
COLORS = ("#23324D", "#008477", "#CF572B", "#8060AF")


def initialize(n):
    """Evaluate the first 1 + ceil(2 log2 n) modes at the layer midpoints."""
    j = np.arange(1 + int(np.ceil(2 * np.log2(n))))
    # Restarting at the same seed couples the shared coefficients across depths.
    coefficients = np.random.default_rng(SEED).standard_normal((len(j), 2, 2))
    midpoints = (np.arange(n) + 0.5) / n
    basis = np.cos(np.pi * np.outer(midpoints, j))
    return 0.25 * np.einsum("kj,jab,j->kab", basis, coefficients, 2.0 ** (-j))


def products(a):
    """Prefixes, suffixes and endpoint, in input-to-output order."""
    n = len(a)
    u = I + a / n
    prefix = np.empty((n + 1, 2, 2))
    suffix = np.empty_like(prefix)
    prefix[0] = suffix[n] = I
    # Batched binary scans leave one product per layer, without Python loops over depth.
    prefix[1:] = suffix[:-1] = u
    step = 1
    while step < n:
        prefix[1 + step:] = prefix[1 + step:] @ prefix[1:-step]
        suffix[:n - step] = suffix[step:n] @ suffix[:n - step]
        step *= 2
    return prefix[:-1], suffix[1:], prefix[-1]


def gradient(a):
    prefix, suffix, p = products(a)
    return suffix.transpose(0, 2, 1) @ (p + I) @ prefix.transpose(0, 2, 1)


def loss(p):
    return np.sum((p + I) ** 2, axis=(-2, -1)) / 2


def integrate(rhs, x0, times):
    sol = solve_ivp(rhs, (0, times[-1]), x0.ravel(), t_eval=times, method="DOP853",
                    rtol=2e-10, atol=2e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape((len(times),) + x0.shape)


def run(n, eta=0.0):
    a = initialize(n)
    if eta:
        def rhs(_, state):
            x, v = state.reshape(2, n, 2, 2)
            return np.stack((v, (-v - gradient(x)) / eta**2)).ravel()

        weights = integrate(rhs, np.stack((a, np.zeros_like(a))), TIMES)[:, 0]
    else:
        weights = integrate(lambda _, x: -gradient(x.reshape(a.shape)).ravel(), a, TIMES)
    # Evaluate full products independently of the scans used in the gradient.
    p = np.broadcast_to(I, (len(TIMES), 2, 2))
    for k in range(n):
        p = (I + weights[:, k] / n) @ p
    return p


def planar(epsilon, times):
    def rhs(_, state):
        a, b = state
        r = np.exp(a)
        return [-r * (r + np.cos(b)), r * np.sin(b)]

    a, b = integrate(rhs, np.array([0.0, epsilon]), times).T
    return np.exp(a[:, None, None]) * (np.cos(b)[:, None, None] * I
                                      + np.sin(b)[:, None, None] * J)


def error(p, q):
    return np.max(np.linalg.norm(p - q, axis=(1, 2)))


def checks():
    rng = np.random.default_rng(17)
    for n in (1, 2, 7, 32):
        a = initialize(n)
        v = rng.normal(size=a.shape)
        h = 1e-5

        def objective(x):
            p = I
            for layer in x:
                p = (I + layer / n) @ p
            return loss(p)

        fd = (objective(a + h * v) - objective(a - h * v)) / (2 * h)
        np.testing.assert_allclose(fd, np.sum(gradient(a) * v) / n, atol=3e-9)
    # Independently recover the shared low-frequency coefficients by orthogonality.
    expected = np.random.default_rng(SEED).standard_normal((9, 2, 2))
    for n in (16, 32, 64):
        x = (np.arange(n) + 0.5) / n
        a = initialize(n)
        for j, matrix in enumerate(expected):
            c = np.cos(np.pi * j * x)
            recovered = 4 * (2**j) * np.einsum("k,kij->ij", c, a) / (c @ c)
            np.testing.assert_allclose(recovered, matrix, atol=1e-11, rtol=0)
    for e in (0.1, 0.2, 0.4):
        t = (np.pi / 2 - e) / np.tan(e / 2) + np.log(np.sin(e))
        np.testing.assert_allclose(planar(e, np.array([0.0, t]))[-1],
                                   J * np.tan(e / 2), atol=1e-8)


def main():
    checks()
    depths = np.array([8, 16, 32, 64, 128, 256])
    etas = np.array([0.05, 0.07, 0.10, 0.14, 0.20, 0.28])
    paths = {n: run(n) for n in (*depths, 1024, 2048)}
    depth_err = np.array([error(paths[n], paths[2048]) for n in depths])
    inertia_err = np.array([error(run(64, e), paths[64]) for e in etas])
    print("depth, max predictor error vs depth 2048, last loss")
    for n, err in zip(depths, depth_err):
        print(n, err, loss(paths[n][-1]))
    print("reference check (1024 vs 2048)", error(paths[1024], paths[2048]))
    print("inertia, max predictor error vs gradient flow at depth 64")
    for e, err in zip(etas, inertia_err):
        print(e, err)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.titlesize": 7.6, "axes.labelsize": 7, "legend.fontsize": 6.5,
                         "pdf.fonttype": 42, "lines.linewidth": 1.35,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(7.1, 1.88))
    fig.subplots_adjust(left=0.043, right=0.985, top=0.82, bottom=0.23, wspace=0.46)
    times = np.linspace(0, 70, 1401)
    for e, color in zip((0, 0.1, 0.2, 0.4), COLORS):
        a.plot(times, loss(planar(e, times)), color=color, label=f"{e:g}")
    a.set(xlim=(0, 70), ylim=(-0.1, 4.1), xlabel="Training time", ylabel="Loss")
    a.legend(title=r"$\varepsilon$", title_fontsize=7, frameon=False, loc="upper right",
             ncol=2, handlelength=1, columnspacing=0.7, borderpad=0)
    for n, color, ls in zip((8, 32, 2048), (COLORS[2], COLORS[1], COLORS[0]), ("-", "--", ":")):
        b.plot(TIMES, loss(paths[n]), color=color, ls=ls, label=f"{n}")
    b.set(xlim=(0, 40), ylim=(-0.1, 4.1), xlabel="Training time", ylabel="Loss")
    b.legend(title=r"$N$", title_fontsize=7, frameon=False, loc="upper right", borderpad=0)
    for ax, x, y, power, label, ticks, color in (
        (c, depths, depth_err, -1, r"Depth $N$", [8, 32, 128, 256], COLORS[1]),
        (d, etas, inertia_err, 2, r"Inertia $\eta$", [0.05, 0.1, 0.2], COLORS[2]),
    ):
        ax.loglog(x, y, "o-", color=color, markersize=3.5)
        ax.loglog(x, 0.5 * y[2] * (x / x[2]) ** power, "--", color=COLORS[0], lw=1,
                  label=r"$N^{-1}$" if power < 0 else r"$\eta^2$")
        ax.legend(frameon=False, loc="lower left" if power < 0 else "upper left", borderpad=0)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set(xlabel=label)
    for ax, title in zip((a, b, c, d), ("(a) Rotational starts", "(b) Matrix profile",
                                        "(c) Depth error", "(d) Inertia error")):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.55)
        ax.minorticks_off()
        ax.tick_params(length=2.5, pad=2)
    fig.savefig(ROOT / "figures" / "half-turn.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
