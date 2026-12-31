"""Volume of the zero-initialization certificates for a uniform target direction.

Run 'python coverage.py' to regenerate the CSV and both figures (NumPy
and Matplotlib). Use '--plot-only' to redraw from the saved estimates.
The target law is a standard Gaussian matrix conditional on det > 0;
homogeneity makes this equivalent to normalized Frobenius-ball volume.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "coverage.csv"
BATCH = 8192
SEED = 724116


def pair_gain(skew, beta, u, vt):
    """Evaluate the two transposed tests in the target singular frames."""
    i, j = np.triu_indices(skew.shape[-1], 1)
    squared = (beta / beta[:, :1])**2
    q = (squared[:, i] + squared[:, j]) / 2
    delta = 0.5 - np.log(2) / 3
    weights = (3/8) / (1 - delta * (1-q))

    def gain(frame):
        local = frame @ skew @ frame.swapaxes(1, 2)
        return (weights * local[:, i, j]**2).sum(axis=1) / beta[:, 0]

    return np.maximum(gain(vt), gain(u.swapaxes(1, 2)))


def quaternion_test(beta):
    """Quaternion cone, middle alignment ceiling, descending singular values."""
    c, b, a = beta.T
    r = 11/20
    theta, spread = a + 2*b + c, c - a
    p = (b-a)/(b+c)
    alpha = a - (a+b)*r**2*p
    # Invalid alpha must fail even before taking the square root.
    valid = alpha >= c/4
    ratio = 1.5*c/np.where(valid, alpha, c)
    chi = 2*np.sqrt(ratio)/(1+ratio)
    entry = spread < r*(2*(a+b)-theta*p)
    barrier = (spread*(np.sqrt(1-r*r*p) + np.sqrt(1-p)/r)
               < theta*chi*(1-(1+r*r)*p))
    cone = valid & entry & barrier

    # Complementary low-plane energy test. Work in log scale in the
    # large-gap criterion to avoid overflow close to singular targets.
    gap = b-a
    separation = 2*(c-b-gap)
    eligible = (gap > 0) & (separation >= 4*(2*b+gap)/3)
    safe_gap = np.where(eligible, gap, 1.)
    safe_sep = np.where(eligible, separation, 1.)
    log_m = (np.log(1 + np.log(2*c/a) + 8*b*gap/(a*(a+b)))
             + 16*b*gap/(a*safe_sep))
    short = np.log(1 + np.log(c/np.where(b < 2*a, 2*a-b, a)))
    log_m = np.where(b < 2*a, np.minimum(short, log_m), log_m)
    rhs = (np.log(4) + np.logaddexp(0., .5*(np.log(2) + log_m))
           + .5*(np.log(b+c) + np.log(safe_gap)))
    planes = eligible & (np.log(safe_sep) > rhs)
    return cone | planes | (gap == 0)


def certificates(x):
    """Return original, skew-corrected, combined, and pairwise tests."""
    u, beta, vt = np.linalg.svd(x)  # decreasing singular values
    b = (beta.sum(axis=1) - x.trace(axis1=1, axis2=2)) / 2
    skew = (x - x.swapaxes(1, 2)) / 2
    gain = np.sum(skew**2, axis=(1, 2)) / (8 * beta[:, 0])
    cutoff = beta[:, -1] + beta[:, -3]
    corrected = b - gain < cutoff
    combined = (corrected | quaternion_test(beta)) if x.shape[1] == 3 else corrected
    pairwise = b - pair_gain(skew, beta, u, vt) < cutoff
    assert np.all(~corrected | pairwise)
    return np.column_stack((b < cutoff, corrected, combined, pairwise))


def sample(rng, n, d, direct):
    g = rng.standard_normal((n, d, d))
    if direct:
        # A fixed reflection pairs the two equally likely determinant signs.
        g[:, 0, :] *= np.linalg.slogdet(g)[0][:, None]
        return certificates(g).astype(float)

    # Targeted Gaussian sampling in three mutually orthogonal subspaces.
    # These proposal parameters affect variance, not the target law.
    mu = d - 2.7
    vs = 0.18 + 2.65/d
    va = 5.2/(d + 0.5)
    m = d*(d-1)//2
    p = d*d - 1 - m
    e = np.eye(d) / np.sqrt(d)
    t = g.trace(axis1=1, axis2=2)
    t /= np.sqrt(d)
    skew = (g - g.swapaxes(1, 2)) / 2
    sym = g - skew - t[:, None, None]*e
    x = (t + mu)[:, None, None]*e + np.sqrt(vs)*sym + np.sqrt(va)*skew
    # Ratio of the original iid Gaussian density to the proposal density.
    log_weight = (
        -mu*(t + mu/2)
        + (p*np.log(vs) + (1-vs)*np.sum(sym**2, axis=(1, 2)))/2
        + (m*np.log(va) + (1-va)*np.sum(skew**2, axis=(1, 2)))/2
    )
    # Do not reflect the tilted samples. Conditioning contributes a factor two.
    positive = np.linalg.slogdet(x)[0] > 0
    return (2*positive*np.exp(log_weight))[:, None] * certificates(x)


def estimate(d, count, direct=False):
    if d < 3:
        # Exact scalar and planar results; neither uses the beta_3 test.
        return (d, "exact", 0, 1., 0., 1., 0., 1., 0., 1., 0.)
    direct = direct or d <= 4
    rng = np.random.default_rng([SEED, d, int(direct)])
    total = np.zeros(4)
    squares = np.zeros(4)
    for i in range(0, count, BATCH):
        w = sample(rng, min(BATCH, count-i), d, direct)
        total += w.sum(axis=0)
        squares += (w*w).sum(axis=0)
    mean = total/count
    se = np.sqrt(np.maximum(0, squares/count - mean**2)/(count-1))
    return (d, "direct" if direct else "importance", count,
            mean[0], se[0], mean[1], se[1], mean[2], se[2], mean[3], se[3])


def simulate(count):
    rows = []
    for d in range(1, 11):
        row = estimate(d, count)
        print(f"d={d:2d}  corrected={row[5]:.5g}  pairwise={row[9]:.5g}  se={row[10]:.2g}",
              flush=True)
        rows.append(row)
    with TABLE.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["d", "method", "draws", "original", "original_se",
                         "corrected", "corrected_se", "combined", "combined_se",
                         "pairwise", "pairwise_se"])
        writer.writerows(rows)


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext

    data = np.genfromtxt(TABLE, names=True, delimiter=",", dtype=None, encoding="utf-8")
    d, old, new = data["d"], data["original"], data["pairwise"]
    assert np.array_equal(d, np.arange(1, 11))
    assert np.all(new >= data["corrected"]) and np.all(data["corrected"] >= old)
    assert np.all(old > 0)

    ink, gray = "#182634", "#546270"
    teal, copper, grid = "#00796C", "#BC4D28", "#E0E7E9"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold",
        "xtick.color": gray, "ytick.color": gray, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": grid, "axes.axisbelow": True,
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.65))
    fig.subplots_adjust(left=.063, bottom=.16, right=.97, top=.8, wspace=.27)
    for ax in (a, b):
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel("Dimension $d$", labelpad=7)
    a.set_title("A   Certified fraction", loc="left", fontsize=12, pad=29)
    a.text(0, 1.05, "Exact for $d=1,2$; pairwise test for $d\\geq 3$",
           transform=a.transAxes, color=gray, fontsize=9.5)
    a.set_xticks(d[:6])
    a.set_ylim(0, 1.18)
    a.set_yticks(np.linspace(0, 1, 5))
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    a.grid(axis="y", color=grid, linewidth=.7)
    a.axhline(1, ls=(0, (4, 3)), color=ink, lw=1.2)
    a.text(6.56, 1.03, "Conjecture: 100%", ha="right", fontsize=9)
    a.set_xlim(.43, 6.57)
    a.bar(d[:6], new[:6], width=.63, color=[ink, ink] + [teal]*4)
    # A thin cap makes the top of a subpixel bar visible without changing its height.
    a.hlines(new[2:6], d[2:6]-.315, d[2:6]+.315, linewidth=1.1, color=teal, zorder=4)
    for j, p in zip(d[:6], new[:6]):
        precision = 0 if j < 3 else 1 if p >= .1 else 2 if p >= .01 else 3
        a.text(j, p-.09 if j < 3 else p+.027, f"{p:.{precision}%}", ha="center",
               fontsize=9.5, fontweight="bold", color="white" if j < 3 else teal)
    b.set_title("B   Proof coverage on a log scale", loc="left", fontsize=12, pad=29)
    b.text(0, 1.05, "Uniform Frobenius-ball volume, conditional on $\\det T>0$",
           transform=b.transAxes, color=gray, fontsize=9.5)
    b.set_yscale("log")
    b.set_ylim(1e-20, 2.4)
    b.set_xlim(2.8, 10.22)
    b.set_xticks(d[2:])
    b.yaxis.set_major_locator(FixedLocator(10.**np.arange(-20, 1, 4)))
    b.yaxis.set_major_formatter(LogFormatterMathtext())
    b.grid(axis="y", color=grid, linewidth=.7)
    for name, y, marker, style, color in (
        ("Pairwise correction", new, "o", "-", teal),
        ("Scalar correction", data["corrected"], "^", ":", gray),
        ("Original alignment", old, "s", "--", copper)
    ):
        b.plot(d[2:], y[2:], marker=marker, markersize=5.5, ls=style,
               lw=1.9, color=color, label=name, markeredgecolor="white", markeredgewidth=.5)
    b.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=9.5)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"coverage.{ext}", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=1_000_000)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        simulate(args.draws)
    plot()
