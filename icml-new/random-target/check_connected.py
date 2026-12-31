"""Exact finite checks for 'Connected products and the second exchange'.

Run python check_connected.py with SymPy installed. Generate the slow walks
from the graph alone. Compare with the proposed extension of the sign list,
group incoming costs modulo the clock, and test the resonance tables.
This checks the enumeration and rate arithmetic, not the ODE coefficients.
"""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product

import sympy as sp

a, b, c, d, r, s, t = sp.symbols("a b c d r s t")  # d denotes d_4
clock = c * (d - c)  # all costs below are doubled
cost = {"x": c * (c - a), "W": c * (c + a), "w": c * (c + d),
        "y": 0, "f": 0, "p": b * (b - a), "U": b * (b + a),
        "z": b * (b - d), "V": b * (b + d)}
for i in (r, s, t):
    for name, shift in zip("puzv", (-a, a, -d, d)):
        cost[name + str(i)] = i * (i + shift)


def word(*edges):
    return tuple(sorted(edges))


def walks(axes):
    graph = defaultdict(list)

    def edge(i, j, name, odd):
        graph[i].append((j, name, odd))
        if i != j:
            graph[j].append((i, name, odd))

    for name in "xyWf":
        edge(0, 1, name, name in "Wf")
    edge(0, 0, "w", True)
    for i in "b" + axes:
        for j, name in enumerate("pUzV" if i == "b" else "puzv"):
            edge(i, int(j < 2), name if i == "b" else name + i, j % 2)

    # A repeated vertex on the same parity sheet gives a removable loop.
    candidates = set()

    def visit(i, parity, seen, path):
        if (i, parity) == (0, 0):
            candidates.add(word(*path))
            return
        for j, name, odd in graph[i]:
            state = (j, parity ^ odd)
            if state not in seen:
                visit(*state, seen | {state}, path + (name,))

    visit("b", 0, {("b", 0)}, ())
    minimal = {}
    for path in sorted(candidates, key=len):
        counts = Counter(path)
        if all(other - counts for other in minimal.values()):
            minimal[path] = counts
    return set(minimal)


def sign_minimal(path):
    # Sign bits: parity and odd degrees at vertices other than 0.
    # A sign-neutral subword is precisely a linear dependence over F_2.
    basis = {}
    for name in path:
        bit = int(name[0] in "WwfUVuv")
        if name[0] in "xyWfpUu":
            bit ^= 2
        if name[0] in "pUuzVv":
            i = name[1] if len(name) == 2 else "b"
            bit ^= 4 << "brst".index(i)
        while bit and bit.bit_length() in basis:
            bit ^= basis[bit.bit_length()]
        if not bit:
            return False
        basis[bit.bit_length()] = bit
    return True


def additions(axes):
    extra = set()
    for i in axes:
        prefix = ("V", "p" + i, "u" + i)
        for e in ("p", "U", "z" + i, "v" + i):
            extra.add(word(*prefix, e, e))
        for direct, paths in (("xy", ("pz", "uv")), ("Wf", ("uz", "pv"))):
            options = [(e,) for e in direct]
            for j, pair in product(axes.replace(i, ""), paths):
                options.append(tuple(e + j for e in pair))
            for x, y in combinations_with_replacement(options, 2):
                if x != y and len(x) == len(y) == 2 and x[0][1] == y[0][1]:
                    continue
                extra.add(word(*prefix, *x, *y))
    return extra


def rate(path):
    return sp.expand(sum(cost[e] for e in path))


def check_groups(paths):
    groups = defaultdict(list)
    for path in paths:
        k = rate(path)
        groups[sp.expand(k - k.coeff(c*d) * clock)].append(path)
    shifted = {word("w", "V"), word("x", "W", "V")}
    for group in groups.values():
        if len(group) == 1 or set(group) == shifted:
            continue
        if len(group) == 3:
            assert any(set(group) == {word("V", "z"+i, "v"+i),
                       *(word("V", "p"+i, "u"+i, h, h) for h in "yf")}
                       for i in "rst"), group
        else:
            assert len(group) == 2
            left, right = map(Counter, group)
            diff = {word(*(left-right).elements()), word(*(right-left).elements())}
            assert any(diff == {word("p"+i, "u"+i), word("z"+i, "v"+i)}
                       for i in "rst"), group
    print(f"{len(paths)} products, {len(groups)} groups modulo the clock")

def test(paths, source, receiver, order, surface, expected=None):
    """Compare exact polynomials on the test surface, setting c=1 last."""
    def restrict(expr):
        return expr.subs(surface, simultaneous=True).subs(c, 1)

    source, receiver = word(*source.split()), word(*receiver.split())
    assert source in paths and receiver in paths
    assert sp.cancel(restrict(rate(source) - rate(receiver) - order*clock)) == 0
    hits = {}
    for path in paths:
        if path not in (source, receiver):
            q = sp.cancel(restrict((rate(source) - rate(path))/clock))
            if q.is_Integer:
                hits[path] = int(q)
        if path != ("z",):
            gap = (rate(path) - rate(("z",))).subs({c: d, d: c}, simultaneous=True)
            q = sp.cancel(restrict(gap/(d*(d-c))))
            assert not (q.is_Integer and q <= 0), (source, path, q)
    assert hits == (expected or {}), (source, hits)


def check_poles(one, two):
    prefix = "V pr ur "
    for sign, p, x, path in [(1, "p", "x", "ps"), (-1, "U", "W", "us")]:
        test(one, prefix + f"{p} {p}", "p V U", 0, {a: sign*r**2/b})
        test(one, prefix + f"{x} {x}", "x W V", 0, {a: sign*r**2},
             {word("w", "V"): -1})
        test(two, prefix + f"{path} zs {path} zs", "V ps us zs zs",
             0, {a: sign*r**2/s})
    old = {w for w in one if sign_minimal(w)}
    for sign, z, u, p in [(1, "zr", "ur", "pr"), (-1, "vr", "pr", "ur")]:
        j = sign*r
        test(one, prefix + f"{z} {z}", f"U {u} {z}", 0,
             {b: j*(d+a-2*j)/(d-a)})
        test(old, f"U {u} {z}", "z", 0, {a: 0, b: j*(d-2*j)/d},
             {word("p", p, z): 0})
    for sign, y, f, u, p, out in [(1, "y", "f", "ur", "pr", "p"),
                                  (-1, "f", "y", "pr", "ur", "U")]:
        av = sign*(d - 2*(d-1)/r)
        bv = r*(d-r**2-1)/(d*r-d+1)
        receiver = f"{y} V {u} zr"
        v0, partner = word("V", "zr", "vr"), word(y, "V", p, "vr")
        test(one, prefix + f"{y} {y}", receiver, 2, {a: av},
             {v0: 0, word("V", "pr", "ur", f, f): 0, partner: -2})
        test(old, receiver, f"{y} {out}", 0, {a: av, b: bv},
             {v0: -2, partner: -4})
    print("All primary and auxiliary pole comparisons passed.")


if __name__ == "__main__":
    one, two, three = (walks(axes) for axes in ("r", "rs", "rst"))
    for axes, paths, count in zip(("r", "rs", "rst"), (one, two, three), (50, 133, 288)):
        assert len(paths) == count
        assert {w for w in paths if not sign_minimal(w)} == additions(axes)
        check_groups(paths)
    check_poles(one, two)
