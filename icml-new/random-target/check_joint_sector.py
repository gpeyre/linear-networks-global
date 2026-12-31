"""Exact certificates for the averaged angular bound. Run with Python + SymPy."""

from math import factorial

from sympy import Poly, Rational as Q

from check_polar_sector import positive, r


N = 20
EPS = Q("0.000001")
CASES = [
    # z ceiling, log ceiling, delta ceiling, cost of the Schur complement
    ("9", "2.2", "5/9", "18"),
    ("8", "2.08", "3/5", "21"),
    ("25/4", "1.84", "5/7", "37"),
]

# Each polynomial uses the local variable (r-left)/(right-left).
ROWS = [
    ("F", "5/9", "8/5", "3", [
        ("-.25", "0", "1.2651 .7045 -.137 .0335 .0078"),
        ("0", ".75", "1.8739 1.6402 -.8976 1.2345 -.8833")]),
    ("G", "3/5", "8/5", "11/4", [
        ("0", ".85", "1.2651 2.3107 -1.7883 2.4011 -1.4567")]),
    ("H", "7/10", "17/10", "5/2", [
        (".714", ".99", "1.304 1.2071 -.2548 .2422")]),
    ("I", "5/7", "7/4", "5/2", [
        (".85", ".995", "1.323 1.0212 .1542")]),
]


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def moments(t):
    """Normalized coefficient polynomials at log spread t, through n=N-1."""
    xs = [t**n/factorial(n+1) for n in range(N)]
    fs = [t**n/factorial(n+2) for n in range(N)]
    gs = [sum(t**k/factorial(k+3) for k in range(n, N)) for n in range(N)]
    return tuple(Poly.from_list(list(reversed(a)) + [0], r, domain="QQ").mul_ground(1/sum(a))
                 for a in (xs, fs, gs))


def check_scalar(case, count=64):
    z, t, delta, cost = map(Q, case)
    exp_lo = sum(t**n/factorial(n) for n in range(N+1))
    exp_hi = exp_lo + 2*t**(N+1)/factorial(N+1)
    require(z < exp_lo and t <= Q("2.2"), "log ceiling")
    require(6*(N+1)*t**N/factorial(N) < EPS, "moment tail")
    rate = (exp_hi-1)/t-1
    width = exp_lo-1-2*rate
    ratio = delta*rate**2/width
    require(width > 0 and ratio < 1+delta, "Schur denominator")
    require((1+delta)*ratio <= cost*(1+delta-ratio), "Schur cost")
    half_lo = sum((t/2)**n/factorial(n) for n in range(N+1))
    require(2*(exp_hi-1-2*((exp_lo-1)/t-1)) < Q("1.36")*(half_lo-1)**2,
            "integrated power bound")
    y = Poly(r, r, domain="QQ")
    end = y-y*y
    _, _, g = moments(0*t)
    for j in range(1, count+1):
        x, f, g_next = moments(j*t/count)
        lower = x-EPS*end
        cert = lower-g*g-(y-lower)**2*Q(1, 4)-cost*(g-f+EPS*end)**2
        quotient = cert.exquo(end)
        require(positive(quotient.as_expr(), Q(0), Q(1)), f"scalar {t}, {j}")
        g = g_next
    print(f"z <= {z}: Schur bound and {count} polynomial intervals verified")


def check_barrier(row, count=32):
    name, spread, norm, cap, pieces = row
    delta, norm, cap = map(Q, (spread, norm, cap))
    require(any(delta <= Q(d) and cap**2 <= Q(z) for z, _, d, _ in CASES),
            f"{name}: coverage of angular estimate")
    prev = None
    for left, right, coefficients in pieces:
        a, b = Q(left), Q(right)
        coeffs = list(map(Q, coefficients.split()))
        if prev is None:
            require(coeffs[0]**2 >= norm >= 1, f"{name}: initial height")
        else:
            require(prev == (a, coeffs[0]), f"{name}: continuity")
        prev = (b, sum(coeffs))
        p = sum(c*r**i for i, c in enumerate(coeffs))
        slope = p.diff(r)/(b-a)
        angle = a+(b-a)*r
        if a < 0:
            require(a >= Q("-0.25") and b <= 0, "square root bound")
            h = factor = 1-Q(".51")*angle**2
            c = Q(2)
        else:
            h, factor, c = 1, 1-angle**2, Q("1.36")
        offset = c*(p-1)-(h-delta)*(p+1)
        rhs = 1+delta-(angle-delta)*p**2
        full = 4*c*(h-delta)-offset**2
        margin = 2*p*slope*factor*full-4*c*rhs
        plain = 2*p*slope*factor*(h-delta)-rhs
        for j in range(count):
            lo, hi = Q(j, count), Q(j+1, count)
            require(positive(slope, lo, hi), f"{name}: slope {j}")
            ok = positive(full, lo, hi) and positive(margin, lo, hi)
            require(ok or (positive(-offset, lo, hi) and positive(plain, lo, hi)),
                    f"{name}: barrier {j}")
    stop, height = prev
    require(height <= cap and (stop-delta)*height**2 > 1+delta, f"{name}: endpoint")
    print(f"{name}: endpoints and {count*len(pieces)} barrier intervals verified")


if __name__ == "__main__":
    for case in CASES:
        check_scalar(case)
    for row in ROWS:
        check_barrier(row)
