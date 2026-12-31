"""Exact coefficient check for the three-level energy in transport-endpoints.tex.

Run with python3 transport_three_levels.py. Only the standard library is needed.
The variables are l, m, n, rho; the off-diagonal z satisfies z^2=mn.
"""

from itertools import permutations


class Polynomial(dict):
    """Integer coefficients indexed by sorted strings of variable names."""

    def __add__(self, other):
        result = self.copy()
        for term, value in other.items():
            result[term] = result.get(term, 0) + value
        return Polynomial({t: v for t, v in result.items() if v})

    def __neg__(self):
        return Polynomial({t: -v for t, v in self.items()})

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        result = {}
        for u, x in self.items():
            for v, y in other.items():
                word = "".join(sorted(u + v))
                if word.endswith("zz"):
                    word = "".join(sorted(word[:-2] + "mn"))
                result[word] = result.get(word, 0) + x * y
        return Polynomial({t: v for t, v in result.items() if v})


zero = Polynomial()
one, l, m, n, rho, z = (Polynomial({s: 1}) for s in ("", "l", "m", "n", "r", "z"))
delta = one + l + m + n + l*n


class Matrix(tuple):
    """Two-by-two matrices in row order."""

    def __add__(self, other):
        return Matrix(x+y for x, y in zip(self, other))

    def __sub__(self, other):
        return Matrix(x-y for x, y in zip(self, other))

    def __matmul__(self, other):
        a, b0, c, d = self
        e, f, g, h = other
        return Matrix((a*e+b0*g, a*f+b0*h, c*e+d*g, c*f+d*h))

    @property
    def T(self):
        a, b0, c, d = self
        return Matrix((a, c, b0, d))

    @property
    def adj(self):
        a, b0, c, d = self
        return Matrix((d, -b0, -c, a))

    def trace(self):
        return self[0] + self[3]


def energy(x):
    """The quadratic form multiplied by delta*l*n, before polarization."""
    e = Matrix((-one, zero, zero, one))
    slope = Matrix((-one, zero, zero, rho))
    eye = Matrix((delta, zero, zero, delta))
    r = Matrix((one+n, z, z, one+l+m))
    h = eye - r
    aux = slope @ (eye + r @ slope)
    eb = e @ aux
    c = Matrix((eb[0], zero, zero, eb[3]))  # Symmetric part of E B.
    if eb[1] + eb[2]:
        raise ArithmeticError("Unexpected symmetric off-diagonal")
    first = (c @ x @ h.adj @ x.T).trace()
    second = (c @ x.T @ r.adj @ x).trace()
    third = (e @ (x @ aux @ x.T + x.T @ aux @ x)).trace()
    fourth = ((r @ e @ x - x @ e @ h).T @ slope @ (x + x.T) @ slope).trace()
    return first + l*n*(second - third - fourth)


def gram():
    basis = [Matrix(one if i == j else zero for i in range(4)) for j in range(4)]
    diagonal = [energy(x) for x in basis]
    result = []
    for i, x in enumerate(basis):
        row = []
        for j, y in enumerate(basis):
            twice = energy(x+y) - diagonal[i] - diagonal[j]
            if any(v % 2 for v in twice.values()):
                raise ArithmeticError("Nonintegral coefficient")
            row.append(Polynomial({t: v//2 for t, v in twice.items()}))
        result.append(row)
    return result


def minor(matrix, indices):
    result = zero
    for p in permutations(range(len(indices))):
        inversions = sum(x > y for i, x in enumerate(p) for y in p[i+1:])
        term = -one if inversions % 2 else one
        for i, j in enumerate(p):
            term = term * matrix[indices[i]][indices[j]]
        result = result + term
    return result


def main():
    matrix = gram()
    if matrix[0][3]:
        raise ArithmeticError("First two pivots are not decoupled")
    for indices, power, count in [([0], 2, 44), ([3], 2, 104),
                                  ([0, 3, 1], 2, 1040), ([0, 3, 1, 2], 4, 4080)]:
        result = minor(matrix, indices)
        for _ in range(power):
            result = result * delta
        if (len(result) != count or min(result.values()) <= 0
                or any("z" in t for t in result) or not any("m" not in t for t in result)):
            raise ArithmeticError(f"Failed minor {indices}")
        print(f"{indices}: {count} positive coefficients; sum {sum(result.values())}")


if __name__ == "__main__":
    main()
