from .math_primitives import trace_distance, pure_pair

def sigma(t, D):
    n = len(D)
    out = [(D[1] - D[0]) / (t[1] - t[0])]
    for i in range(1, n - 1):
        out.append((D[i + 1] - D[i - 1]) / (t[i + 1] - t[i - 1]))
    out.append((D[-1] - D[-2]) / (t[-1] - t[-2]))
    return out

def blp_measure(t, D, tol=1e-10):
    total = 0.0
    for i in range(len(D) - 1):
        inc = D[i + 1] - D[i]
        if inc > tol:
            total += inc
    return float(total)

def backflow_intervals(t, D, tol=1e-10):
    dD = [D[i + 1] - D[i] for i in range(len(D) - 1)]
    rising = [x > tol for x in dD]
    out, k, n = [], 0, len(rising)
    while k < n:
        if rising[k]:
            j = k
            while j + 1 < n and rising[j + 1]:
                j += 1
            out.append((float(t[k]), float(t[j + 1]), float(sum(dD[k:j + 1]))))
            k = j + 1
        else:
            k += 1
    return out

def blp_for_pair(solver, gamma0, lam, rho1_0, rho2_0, t):
    rho1 = solver(gamma0, lam, rho1_0, t)
    rho2 = solver(gamma0, lam, rho2_0, t)
    D = trace_distance(rho1, rho2)
    return D, blp_measure(t, D)

def blp_scan(solver, gamma0, lam, t, thetas):
    thetas = [float(th) for th in thetas]
    Ns = [blp_for_pair(solver, gamma0, lam, *pure_pair(th), t)[1] for th in thetas]
    k = 0
    for i in range(1, len(Ns)):                      
        if Ns[i] > Ns[k]:
            k = i
    return thetas, Ns, thetas[k], Ns[k]
