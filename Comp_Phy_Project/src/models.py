import math

def _G_scalar(t, gamma0, lam):
    env = math.exp(-lam * t / 2.0)
    s = lam ** 2 - 2.0 * gamma0 * lam                  
    if abs(s) < 1e-12 * lam ** 2:                      
        return env * (1.0 + lam * t / 2.0)
    if s > 0:                                          
        d = math.sqrt(s)
        x = d * t / 2.0
        return env * (math.cosh(x) + (lam / d) * math.sinh(x))
    d = math.sqrt(-s)                               
    x = d * t / 2.0
    return env * (math.cos(x) + (lam / d) * math.sin(x))

def G(t, gamma0, lam):
    if isinstance(t, (list, tuple)):
        return [_G_scalar(float(ti), gamma0, lam) for ti in t]
    return _G_scalar(float(t), gamma0, lam)

def _G_prime_scalar(t, gamma0, lam):
    env = math.exp(-lam * t / 2.0)
    s = lam ** 2 - 2.0 * gamma0 * lam
    if abs(s) < 1e-12 * lam ** 2:                     
        return -env * lam ** 2 * t / 4.0
    if s > 0:
        d = math.sqrt(s)
        return -env * (gamma0 * lam / d) * math.sinh(d * t / 2.0)
    d = math.sqrt(-s)
    return -env * (gamma0 * lam / d) * math.sin(d * t / 2.0)

def G_prime(t, gamma0, lam):
    if isinstance(t, (list, tuple)):
        return [_G_prime_scalar(float(ti), gamma0, lam) for ti in t]
    return _G_prime_scalar(float(t), gamma0, lam)

def analytic_rho(t, rho0, gamma0, lam):
    r01, r10, r11 = complex(rho0[0][1]), complex(rho0[1][0]), complex(rho0[1][1])
    out = []
    for g in G(list(t), gamma0, lam):
        ee = g * g * r11                              
        out.append([[1.0 - ee, g * r01],               
                    [g * r10, ee]])
    return out

def analytic_solver(gamma0, lam, rho0, t):
    return analytic_rho(t, rho0, gamma0, lam)


def analytic_D_pair(t, theta, gamma0, lam):
    s2, c2 = math.sin(theta) ** 2, math.cos(theta) ** 2
    return [math.sqrt(g * g * s2 + g ** 4 * c2) for g in G(list(t), gamma0, lam)]
