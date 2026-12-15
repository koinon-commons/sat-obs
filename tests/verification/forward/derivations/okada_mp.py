"""mpmath (50 digit) evaluation of Okada (1985) (25)-(28) for the cos(dip) != 0 forms (test support, design 2.3).

Independent of the JAX code path: a direct transcription of equations (24)-(28), (30) from the equation sheet. Used to
measure ``vertical_tol`` and the AD margins (design Q5) and to cross-check cells. Not a test.
"""

import mpmath as mp

mp.mp.dps = 50


def _corner(xi, eta, q, s, c, m):
    r = mp.sqrt(xi**2 + eta**2 + q**2)
    x_ = mp.sqrt(xi**2 + q**2)
    yt = eta * c + q * s
    dt = eta * s - q * c
    at = mp.mpf(0) if q == 0 else mp.atan(xi * eta / (q * r))
    lre = mp.log(r + eta) if (r + eta) != 0 else -mp.log(r - eta)
    i5 = mp.mpf(0) if xi == 0 else m * 2 / c * mp.atan((eta * (x_ + q * c) + x_ * (r + x_) * s) / (xi * (r + x_) * c))
    i4 = m / c * (mp.log(r + dt) - s * lre)
    i3 = m * (yt / (c * (r + dt)) - lre) + s / c * i4
    i2 = m * (-lre) - i3
    i1 = m * (-xi / (c * (r + dt))) - s / c * i5
    ire = 0 if (r + eta) == 0 else 1 / (r + eta)
    ixi = 0 if (r + xi) == 0 else 1 / (r + xi)
    xq = xi * q * ire / r
    strike = [xq + at + i1 * s, yt * q * ire / r + q * c * ire + i2 * s, dt * q * ire / r + q * s * ire + i4 * s]
    dip = [q / r - i3 * s * c, yt * q * ixi / r + c * at - i1 * s * c, dt * q * ixi / r + s * at - i5 * s * c]
    tens = [
        q**2 * ire / r - i3 * s**2,
        -dt * q * ixi / r - s * (xq - at) - i1 * s**2,
        yt * q * ixi / r + c * (xq - at) - i5 * s**2,
    ]
    return strike, dip, tens


def displacement(x, y, d, dip, length, width, u, m):
    """Return the paper-frame displacement (3,) of the finite source at strike 0 offsets (x, y); cos(dip) != 0."""
    s, c = mp.sin(dip), mp.cos(dip)
    p = y * c + d * s
    q = y * s - d * c
    corners = [(x, p, 1), (x, p - width, -1), (x - length, p, -1), (x - length, p - width, 1)]
    pref = [-1, -1, 1]
    out = [mp.mpf(0)] * 3
    for xi, eta, sg in corners:
        br = _corner(mp.mpf(xi), mp.mpf(eta), q, s, c, m)
        for k in range(3):
            for comp in range(3):
                out[comp] += sg * pref[k] * u[k] / (2 * mp.pi) * br[k][comp]
    return out
