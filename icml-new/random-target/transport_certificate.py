"""Verify the transport energy certificate with Python's standard library.

Run: python3 transport_certificate.py
The proof uses the lower auxiliary equation, cyclicity and transposition.
The letters a,c denote symmetric blocks and B,X,Y the transposes of b,x,y.
The empty word denotes an identity. For the completion test only, h is
a symmetric perturbation satisfying h*y=0. The independent square blocks
w,v,j and their transposes are used in the one-outlier cancellation.
The unrestricted counterexample in transport-counter.tex is checked
separately, using the same trace polynomial with rational 2-by-2 blocks.
The two-band check uses u for the adjoint, without auxiliary equations.
"""

from fractions import Fraction as F
from pathlib import Path


LOWER, T, H, J = F(1, 256), F(3, 4), F(2), F(3, 2)


def transpose(w):
    return w[::-1].translate(str.maketrans("bBxXyYuUwWvVjJ", "BbXxYyUuWwVvJj"))


class Poly(dict):
    """Sparse noncommutative polynomial, with exact rational coefficients."""

    def __add__(self, other):
        out = self.copy()
        for w, v in other.items():
            out[w] = out.get(w, 0) + v
        return Poly({w: v for w, v in out.items() if v})

    def __sub__(self, other):
        return self + other * (-1)

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return Poly({w: v * other for w, v in self.items() if v * other})
        out = {}
        for u, x in self.items():
            for v, y in other.items():
                out[u + v] = out.get(u + v, 0) + x * y
        return Poly(out)

    @property
    def T(self):
        return Poly({transpose(w): v for w, v in self.items()})

    def trace(self):
        out = {}
        for w, v in self.items():
            # Check that every monomial closes in the two block sizes.
            def left(x):
                return x in "ahByuwWvVjJ"
            if any(left(transpose(x)) != left(y) for x, y in zip(w, w[1:] + w[:1])):
                raise ValueError(f"Incompatible blocks: {w}")
            for key, weight in reduce_trace(w, v):
                out[key] = out.get(key, 0) + weight
        return Poly({w: v for w, v in out.items() if v})


def reduce_trace(w, weight):
    # Rotate and transpose to put bY first, including across the cyclic seam.
    rotations = [t[i:] + t[:i] for t in (w, transpose(w)) for i in range(len(t))]
    for t in rotations:
        if t.startswith("hy"):
            return
        if t.startswith("by"):
            for pair, s in (("cx", -1), ("xc", -H), ("cX", -J)):
                yield from reduce_trace(pair + t[2:], weight*s)
            return
    yield min(rotations), weight


def dot(x, y):
    return (x.T * y).trace()


def derivative(a, b, c, x, y, v):
    p, f, j = v - y*c*(1+T), x*c, c*x
    da = a*b.T*b + b.T*b*a
    dc = b*a*b.T*(-2)
    db = c*b*a - b*a*a
    dv = a*a*v - a*v*c - (v*b + b.T*v.T)*b.T
    lhs = dot(p, dv) + (dot(y, da*y*c) + dot(x, db*y*c)*2 + dot(x, dc*x*c)
                        - dot(a*y, y*dc) + dot(j + f*(2*H) + f.T*(2*J), x*dc))*((1+T)/2)

    return lhs


def check_moment_formula(a, b, c, x, y, v, weight, lhs):
    # G_ij are the products of columns 0=b^T, 1=y, 2=v and 3=av.
    k = 1 + T
    h, j, s, r = b*b.T, b*a*b.T, b*y, b*v
    l = r - s*c*T - h*x
    z = a*v
    value = (z.T*z - c*v.T*z*(k+1) + c*c*y.T*z*(k*k)
             - (v.T*v - c*y.T*v*k)*h - (r - s*c*k)*r).trace()
    value += (dot(l, s*c) + dot(x, (c*l + l*c*T)*c) + (weight*j).trace())*k
    if value != lhs:
        raise ValueError(f"Moment mismatch: {value - lhs}")


def check_scalar_formula(a, b, c):
    # u is unconstrained, unlike the y in the auxiliary system.
    u = Poly({"u": F(1)})
    v, p = u*c, a*u - u*c
    da = a*b.T*b + b.T*b*a
    dc = b*a*b.T*(-2)
    dv = a*a*v - a*v*c - (v*b + b.T*v.T)*b.T
    lhs = dot(p, dv) + (dot(da*u, v) - dot(a*u, u*dc))*F(1, 2)
    skew = (b*p - p.T*b.T)*F(1, 2)
    rhs = (dot(p, a*p*c) + dot(u*b, a*u*b*a) - dot(p*b, a*u*b)
           + dot(p*b, p*b) + dot(b*v + skew, b*v + skew) - dot(skew, skew))
    if lhs != rhs:
        raise ValueError(f"Scalar mismatch: {lhs - rhs}")


def check_outlier():
    # v = r e^T, j = c p e^T. No rank identities are needed here.
    w, v, j = (Poly({s: F(1)}) for s in ("w", "v", "j"))
    b = v + w
    before = (dot(b, b) - dot(b + v.T, b + v.T)*F(1, 2)
              + dot(v.T, v + j + w) - dot(j.T, w))
    after = dot(w, w)*F(1, 2) + dot(v - j.T, w) + dot(v.T, j)
    if before != after:
        raise ValueError(f"Mixed-block mismatch: {before - after}")

    # Endpoint bounds in the two regimes of the proof.
    m, a, cutoff = F(8, 5), F(4, 5), F(2, 11)
    if not ((m + 1 - F(1, 14))**2 < 4*m and m == 2*a):
        raise ValueError("Spectral constants failed")
    for u in (cutoff, m):
        if (F(1, 2) - 1/(14*u))*(2-u) <= F(9, 56):
            raise ValueError("Compressed determinant bound failed")
    if not ((m-1)**2/(4*(1-cutoff)) < F(1, 9) and m*cutoff < F(3, 10)
            and a - F(1, 9) - F(3, 40) >= F(5, 9)
            and a - F(11, 63) - m*(F(2, 7) + F(9, 7)**2/22) > 0):
        raise ValueError("Small-column bound failed")


def check_counterexample(a, b, c, x, y, v, p, lhs):
    """Evaluate every trace word exactly, with matrices stored in row order."""
    data = {
        "a": (1000, 0, 0, F(9, 2000)),
        "b": (F(1, 8), 0, 0, 2),
        "c": (1, 0, 0, 1000),
        "x": (0, F(-463, 296704), F(889375, 445056), 0),
        "y": (0, 1, -1000, 0),
    }

    def trace_value(poly):
        total = F(0)
        for word, coeff in poly.items():
            u, w, z, v0 = 1, 0, 0, 1
            for letter in word:
                i, j, k, l = data[letter.lower()]
                if letter.isupper():
                    j, k = k, j
                u, w, z, v0 = (u*i + w*k, u*j + w*l, z*i + v0*k, z*j + v0*l)
            total += coeff * (u + v0)
        return total

    # Check the auxiliary relation before any use of reduce_trace.
    error = b*y + c*x + x*c*H + c*x.T*J
    checks = [
        (error.T*error, 0),
        (b*a*v, 0),
        (p.T*v, F(-38036754725725813655, 50707159842816)),
        (lhs, F(-882774351372886251741, 22008315904000000)),
    ]
    for poly, expected in checks:
        value = trace_value(poly)
        if value != expected:
            raise ValueError(f"Counterexample mismatch: {value} != {expected}")


def check_bands(a, b, c):
    """Verify the ambient lift, error blocks and the exact two-level coefficient."""
    v = Poly({"u": F(1)})
    s, p, r = (v*b)*(-1), a*v-v*c, b*v
    dv = a*a*v-a*v*c-(v*b+b.T*v.T)*b.T
    # Twice the derivative of U V N^T, including the two frame derivatives.
    direct = [s*a, dv, Poly(), b*a*v]
    lifted = [s*a, a*p+(s+s.T)*b.T, Poly(), b*p+r*c]
    # S D + G [D,S] H + error, in the same four blocks.
    comm = a*p+b.T*r-s*b.T-p*c
    expanded = [s*a+p*b-p*b, s*b.T+p*c+comm+(s+s.T)*b.T-b.T*r,
                r*b-r*b, r*c+b*p]
    if direct != lifted or lifted != expanded:
        raise ValueError("Two-band ambient lift failed")

    # Polynomial identity of degree at most three in each of x,y,ci,cj.
    # Four distinct values per variable suffice by interpolation.
    for x in range(1, 5):
        for y in range(11, 15):
            for ci in range(5, 9):
                for cj in range(5, 9):
                    ai, aj = x+y-ci, x+y-cj
                    gi, gj = (ci-x)*(y-ci), (cj-x)*(y-cj)
                    gap = aj-ci
                    if aj*gap**2+gap*(gj-gi) != ai*gap**2 or ai*ci-gi != x*y:
                        raise ValueError("Two-level diagonal coefficient failed")

    # w/m and q w M log(M/m)/m^2 are both <= 1/4096 by the width test.
    if (F(1, 4)-F(12, 4096)-F(1, 16))**2 <= F(128, 4096):
        raise ValueError("Two-band integrated bound failed")


def certificate():
    a, b, c, x, y, one = (Poly({w: F(1)}) for w in ("a", "b", "c", "x", "y", ""))
    e, g, f, j, w = b.T*x, b.T*x.T, x*c, c*x, y*b
    v = a*y + y*c*T + e
    p = v - y*c*(1+T)
    lhs = derivative(a, b, c, x, y, v)

    # In the completion formula the residual must be unchanged under a -> a+h.
    ah = a + Poly({"h": F(1)})
    weight = y.T*a*y + y.T*b.T*x + x.T*b*y + x.T*c*x

    def completion(block):
        r = block*v - v*c*F(11, 8)
        return dot(r, r) + dot(weight, b*block*b.T)*F(7, 4)

    residual = derivative(ah, b, c, x, y, v) - lhs - completion(ah) + completion(a)
    if residual:
        raise ValueError(f"Completion mismatch: {residual}")

    check_moment_formula(a, b, c, x, y, v, weight, lhs)
    check_scalar_formula(a, b, c)
    check_outlier()
    check_counterexample(a, b, c, x, y, v, p, lhs)
    check_bands(a, b, c)

    def gram(words):
        return [[dot(xi, yj) for yj in words] for xi in words]

    grams = [gram([p, e, g, a*p, p*c, b.T*f, b.T*j, b.T*f.T, b.T*j.T,
                   a*e, a*g, w*b.T, b.T*y.T*b.T])]
    for words in ([f, j, b*p, b*e, b*g, c*f, c*j, f*c],
                  [w, p*b, e*b, g*b, w*a, a*w, y*c*b]):
        for sign in (1, -1):
            grams.append(gram([(m + m.T*sign)*F(1, 2) for m in words]))

    # A full matrix with a single nonzero block is stored as (row, column, word).
    lo = [[a-one*LOWER, b.T], [b, c-one*LOWER]]
    hi = [[one-a, b.T*(-1)], [b*(-1), one-c]]
    product = [[lo[i][0]*hi[0][j] + lo[i][1]*hi[1][j]
                for j in range(2)] for i in range(2)]
    identity = [[one, Poly()], [Poly(), one]]
    atoms = [(0, 1, p), (0, 1, e), (0, 1, g), (1, 1, f), (1, 1, j), (0, 0, w)]
    atoms += [(j, i, w.T) for i, j, w in atoms]
    for l, r in ((lo, lo), (lo, hi), (product, identity)):
        grams.append([[dot(x, l[i][k]*y*r[m][j]) for k, m, y in atoms]
                      for i, j, x in atoms])
    return lhs, grams


def check_positive(matrix):
    """Strictly positive pivots without permutations certify definiteness."""
    while matrix:
        pivot = matrix[0][0]
        if pivot <= 0:
            raise ValueError(f"Nonpositive pivot: {pivot}")
        matrix = [[v - row[0]*w/pivot for v, w in zip(row[1:], matrix[0][1:])]
                  for row in matrix[1:]]


def main():
    source = Path(__file__).with_name("transport-energy.tex").read_text()
    table = source.split(r"\begin{verbatim}")[1].split(r"\end{verbatim}")[0]
    entries = iter(map(int, table.split()))
    scale = next(entries)
    lhs, grams = certificate()
    rhs = Poly()
    for index, block in enumerate(grams):
        n = len(block)
        matrix = [[None]*n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                matrix[i][j] = matrix[j][i] = F(next(entries), scale)
        # The first five Grams give a quantitative commutator bound.
        floor = F(1, 10**8) if index < 5 else F(0)
        check_positive([[v - (floor if i == j else 0) for j, v in enumerate(row)]
                        for i, row in enumerate(matrix)])
        for i in range(n):
            for j in range(n):
                rhs = rhs + block[i][j]*matrix[i][j]
    if next(entries, None) is not None or lhs != rhs:
        raise ValueError(f"Certificate mismatch: {lhs - rhs}")
    print(f"Verified {len(grams)} Gram bounds, energy, completion, moment and scalar "
          "identities, one-outlier bounds, the counterexample and two-band identities.")


if __name__ == "__main__":
    main()
