"""Verify the polar-sector barriers with exact rational arithmetic (SymPy).

Run: python check_polar_sector.py
Each row lists the condition number and norm caps, the angle-cosine
threshold, the cap on sqrt(z), the end of the curved barrier, the
lower bound coefficient for h, and p in ascending shifted powers.
"""

from math import comb

from sympy import Poly, Rational as Q, symbols


r = symbols("r")
ROWS = {
    "A": ("2", "3/2", "-.7", "18/5", ".57", ".59", "1.225 4.465 -5.26 4.48 -1.555"),
    "B": ("3", "3/2", "-.25", "11/4", ".71", ".51", "1.225 2.44 -2.14 2.44 -1.185"),
    "C": ("7/2", "8/5", "0", "11/4", ".8", "0", "1.265 2.2 -1.14 .875"),
    "D": ("4", "4", "2/3", "5/2", "7/8", "0", "2 7/3"),
    "E": ("5", "5/3", ".745", "59/25", ".97", "0", "1.291 4.4 -8.65 44.7"),
}


def positive(polynomial, lo, hi):
    """Check all coefficients after r = (lo + hi*y)/(1+y).

    First expand in x=(r-lo)/(hi-lo). Then each term x^i contributes
    y^i (1+y)^(degree-i) after multiplication by the denominator.
    """
    poly = Poly(polynomial, r, domain="QQ")
    if poly.is_zero:
        return False
    deg = poly.degree()
    shifted = poly.shift(lo)
    coeffs = [shifted.nth(i)*(hi-lo)**i for i in range(deg+1)]
    return all(sum(coeffs[i]*comb(deg-i, j-i) for i in range(j+1)) > 0
               for j in range(deg+1))


def check(name, row):
    ratio, norm, start, cap, end, gamma = map(Q, row[:-1])
    delta = (ratio-1)/(ratio+1)
    p = sum(Q(x)*(r-start)**i for i, x in enumerate(row[-1].split()))
    slope = p.diff(r)
    first, last = p.subs(r, start), p.subs(r, end)
    if not (first > 0 and first**2 >= max(1, norm) and last <= cap
            and (end-delta)*last**2 > 1+delta):
        raise ArithmeticError(f"Endpoint conditions failed in {name}")
    if start < 0 and not (1-gamma*start**2 > 0 and 2*gamma-1 >= gamma**2*start**2):
        raise ArithmeticError(f"Incorrect square-root bound in {name}")

    pieces = 0
    for a, b in [(start, min(end, 0)), (max(start, 0), end)]:
        if a >= b:
            continue
        h = 1-gamma*r**2 if a < 0 else Q(1)
        factor = h if a < 0 else 1-r**2
        offset = (1+delta)*(1+p)-2*(1+h)
        rhs = 1+delta-(r-delta)*p**2
        den = 4*(1+h)
        full = den*(h-delta)-offset**2
        margin = 2*p*slope*factor*full-den*rhs
        plain = 2*p*slope*factor*(h-delta)-rhs
        for j in range(8):
            lo, hi = a+(b-a)*Q(j, 8), a+(b-a)*Q(j+1, 8)
            if not positive(slope, lo, hi):
                raise ArithmeticError(f"Non-increasing barrier in {name}")
            if not (positive(full, lo, hi) and positive(margin, lo, hi)):
                if not all(positive(f, lo, hi) for f in (-offset, h-delta, plain)):
                    raise ArithmeticError(f"Failed on {name}: {lo} to {hi}")
            pieces += 1
    print(f"{name}: endpoints and {pieces} intervals verified")


if __name__ == "__main__":
    for key, data in ROWS.items():
        check(key, data)
