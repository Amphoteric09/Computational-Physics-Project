def modified_newton_raphson(func):

    def convert(x):
        x = x.replace(" ", "")
        answer = ""

        for i in range(len(x)):
            answer += x[i]

            if i + 1 < len(x):
                a = x[i]
                b = x[i + 1]

                if (a.isdigit() and b in ("x", "(")) \
                or (a == "x" and (b.isdigit() or b in ("x", "("))) \
                or (a == ")" and (b.isdigit() or b in ("x", "("))):
                    answer += "*"

        return answer.replace("^", "**")
    function=convert(func)

    def f(x):
        return eval(function)

    def derivative(func, h=1e-6):
        def dfunction(x):
            return (func(x+h)-func(x-h))/(2*h)
        return dfunction

    def newton(xnot, iterations=1000, tolerance=1e-10):
        derifunction = derivative(f)

        for _ in range(iterations):
            fx = f(xnot)

            if abs(fx) < tolerance:
                return xnot

            dfx = derifunction(xnot)

            if abs(dfx) < 1e-12:
                return None

            xnext = xnot - fx / dfx

            if abs(xnext) > 1e10:
                return None

            xnot = xnext

        if abs(f(xnot)) < tolerance:
            return xnot

        return None


    def multiplicity(x0, max_steps=100, min_step=1e-3):
        d = derivative(f)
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

    def modified_newton(x, m, tol=1e-8, max_iter=100):
        d = derivative(f)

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


    def find_roots(lo=-10, hi=10, n=81):
        roots = []

        for k in range(n):
            x0 = lo + (hi - lo) * k / (n - 1)

            try:
                r = newton(x0)
                if r is None:
                    continue

                m = multiplicity(x0)
                r = modified_newton(r, m)

                if abs(f(r)) > 1e-6:
                    continue
            except (ZeroDivisionError, OverflowError, ValueError):
                continue

            if all(abs(r - s) > 1e-3 for s, _ in roots):
                roots.append((r, m))

        return sorted(roots)


    roots = find_roots()

    if roots:
        for r,m in roots:
            return r
    else:
        return 1


def rk4_step(f, t, y, h):
	k1 = f(t, y)
	k2 = f(t + h / 2, y + h * k1 / 2)
	k3 = f(t + h / 2, y + h * k2 / 2)
	k4 = f(t + h, y + h * k3)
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

