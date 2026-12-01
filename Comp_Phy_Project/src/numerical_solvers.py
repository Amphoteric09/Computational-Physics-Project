import math

from .function_decoder import MathFunctionParser
from .models import G, G_prime

MAX_STEP = 0.01          # largest RK4 step used by `solver` (time in units of 1/lam)
_CACHE = {}              # G(t) does not depend on the initial state, so it is computed once per (gamma0, lam, grid)


def _axpy(y, k, c):
    if isinstance(y, (list, tuple)):
        return [a + c * b for a, b in zip(y, k)]
    return y + c * k


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, _axpy(y, k1, h / 2))
    k3 = f(t + h / 2, _axpy(y, k2, h / 2))
    k4 = f(t + h, _axpy(y, k3, h))
    if isinstance(y, (list, tuple)):
        return [yi + h * (a + 2 * b + 2 * c + d) / 6 for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def rk4(f, y0, t0, tf, h):
    if h == 0:
        raise ValueError("step size h must not be zero")
    if tf != t0 and (tf - t0) * h < 0:
        raise ValueError("h must point from t0 toward tf")

    times, values = [t0], [y0]
    t, y = t0, y0
    while t != tf:
        step = (1 if tf > t else -1) * min(abs(h), abs(tf - t))
        y = rk4_step(f, t, y, step)
        t += step
        if abs(tf - t) < 1e-14 * max(1.0, abs(tf)):
            t = tf
        times.append(t)
        values.append(y)
    return times, values


def simpson_one_third(f, a, b, n):
    if n <= 0:
        raise ValueError("n must be positive")
    if n % 2:
        n += 1

    h = (b - a) / n
    total = f(a) + f(b)

    for i in range(1, n):
        x = a + i * h
        total += (4 if i % 2 else 2) * f(x)

    return total * h / 3

 finding
def derivative(func, h=1e-6):
    def dfunction(x):
        return (func(x + h) - func(x - h)) / (2 * h)
    return dfunction


def newton(f, xnot, df=None, iterations=1000, tolerance=1e-10):
    d = df if df is not None else derivative(f)

    for _ in range(iterations):
        fx = f(xnot)

        if abs(fx) < tolerance:
            return xnot

        dfx = d(xnot)

        if abs(dfx) < 1e-12:
            return None

        xnext = xnot - fx / dfx

        if abs(xnext) > 1e10:
            return None

        if abs(xnext - xnot) < 1e-14 * (1 + abs(xnext)):     # steps have stopped changing: converged
            return xnext

        xnot = xnext

    if abs(f(xnot)) < tolerance:
        return xnot

    return None


def multiplicity(f, x0, df=None, max_steps=100, min_step=1e-3):
    d = df if df is not None else derivative(f)
    x = x0
    prev_step = None
    m_est = None

    for _ in range(max_steps):
        dfx = d(x)
        if abs(dfx) < 1e-14:
            break

        step = f(x) / dfx

        if abs(step) < min_step:
            break

        if prev_step is not None:
            r = step / prev_step
            if r < 1:
                m_est = 1 / (1 - r)

        prev_step = step
        x = x - step

    if m_est is None:
        return 1
    return max(1, round(m_est))


def modified_newton(f, x, m, df=None, tol=1e-8, max_iter=100):
    d = df if df is not None else derivative(f)

    for _ in range(max_iter):
        fx = f(x)
        if fx == 0:
            return x

        dfx = d(x)
        if dfx == 0:
            return x

        step = m * fx / dfx
        x = x - step

        if abs(step) <= tol * (1 + abs(x)):
            return x

    return x


def find_roots(f, lo=-10, hi=10, n=81, df=None):
    roots = []

    for k in range(n):
        x0 = lo + (hi - lo) * k / (n - 1)

        try:
            r = newton(f, x0, df)
            if r is None:
                continue

            m = multiplicity(f, x0, df)
            if m > 1:                                         # polish only multiple roots; keep it only if it helps
                r2 = modified_newton(f, r, m, df)
                if abs(f(r2)) <= abs(f(r)):
                    r = r2

            if abs(f(r)) > 1e-6 or not (lo - 1e-9 <= r <= hi + 1e-9):
                continue
        except (ZeroDivisionError, OverflowError, ValueError):
            continue

        if all(abs(r - s) > 1e-3 for s, _ in roots):
            roots.append((r, m))

    return sorted(roots)

 input
def decode_function(text):
    return MathFunctionParser.decode(text)


def roots_of_text(text, lo=-10, hi=10, n=81):
    return find_roots(decode_function(text), lo, hi, n)


def integrate_text(text, a, b, n=1000):
    return simpson_one_third(decode_function(text), a, b, n)


def _G_numeric(gamma0, lam, t, max_step=MAX_STEP):
    key = (gamma0, lam, max_step, tuple(t))
    if key in _CACHE:
        return _CACHE[key]

    w2 = gamma0 * lam / 2.0

    def f(_, y):
        return [y[1], -lam * y[1] - w2 * y[0]]

    y, tcur, out = [1.0, 0.0], 0.0, []
    for ti in t:
        if ti < tcur:
            raise ValueError("the time grid must be increasing and start at t >= 0")
        if ti > tcur:
            n = max(1, math.ceil((ti - tcur) / max_step - 1e-12))
            _, ys = rk4(f, y, tcur, ti, (ti - tcur) / n)
            y, tcur = ys[-1], ti
        out.append(y[0])

    if len(_CACHE) >= 8:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = out
    return out


def solver(gamma0, lam, rho0, t):
    if lam <= 0 or gamma0 < 0:
        raise ValueError("need lam > 0 and gamma0 >= 0")
    gs = _G_numeric(float(gamma0), float(lam), list(t))
    r01, r10, r11 = complex(rho0[0][1]), complex(rho0[1][0]), complex(rho0[1][1])
    out = []
    for g in gs:
        ee = g * g * r11
        out.append([[1.0 - ee, g * r01], [g * r10, ee]])
    return out


def blp_by_quadrature(gamma0, lam, theta, t_max, n_simpson=200):
    s2, c2 = math.sin(theta) ** 2, math.cos(theta) ** 2
    d = math.sqrt(abs(lam * lam - 2.0 * gamma0 * lam))
    n_start = 200 + int(20 * t_max * d)

    def fG(x): return G(x, gamma0, lam)
    def fGp(x): return G_prime(x, gamma0, lam)
    def fGpp(x): return -lam * fGp(x) - (gamma0 * lam / 2.0) * fG(x)

    pts = [0.0, float(t_max)]
    pts += [r for r, _ in find_roots(fG, 0.0, t_max, n_start, fGp)]
    pts += [r for r, _ in find_roots(fGp, 0.0, t_max, n_start, fGpp)]
    pts = sorted(p for p in pts if 0.0 <= p <= t_max)
    cuts = [pts[0]]
    for p in pts[1:]:
        if p - cuts[-1] > 1e-9:
            cuts.append(p)

    total = 0.0
    for a, b in zip(cuts, cuts[1:]):
        sgn = 1.0 if fG(0.5 * (a + b)) > 0 else -1.0

        def dD(x, sgn=sgn):                                   # D = sqrt(G^2 sin^2 + G^4 cos^2),  dD/dt on this piece
            g = fG(x)
            S = s2 + g * g * c2
            return 0.0 if S <= 0 else sgn * fGp(x) * (s2 + 2.0 * g * g * c2) / math.sqrt(S)

        if dD(0.5 * (a + b)) > 0:
            total += simpson_one_third(dD, a, b, n_simpson)
    return total

if __name__ == "__main__":
    text = input("function of x (e.g. 2x^2 - 8): ")
    lo = float(input("search roots from: "))
    hi = float(input("search roots up to: "))
    for r, m in roots_of_text(text, lo, hi):
        print("root %.10f   (multiplicity about %d)" % (r, m))
    a = float(input("integral from a = "))
    b = float(input("integral to   b = "))
    n = int(input("number of subintervals (even) = "))
    print("integral = %.10f" % integrate_text(text, a, b, n))
