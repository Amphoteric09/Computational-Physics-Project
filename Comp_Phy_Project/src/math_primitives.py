import math

Matrix2x2 = list[list[complex]]

def mat2_zero() -> Matrix2x2:
    return [[0j, 0j], [0j, 0j]]


def mat2_identity() -> Matrix2x2:
    return [[1.0 + 0j, 0j], [0j, 1.0 + 0j]]


def mat2_add(a: Matrix2x2, b: Matrix2x2) -> Matrix2x2:
    return [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]


def mat2_sub(a: Matrix2x2, b: Matrix2x2) -> Matrix2x2:
    return [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]


def mat2_scale(scalar: complex, a: Matrix2x2) -> Matrix2x2:
    return [
        [scalar * a[0][0], scalar * a[0][1]],
        [scalar * a[1][0], scalar * a[1][1]],
    ]


def mat2_mul(a: Matrix2x2, b: Matrix2x2) -> Matrix2x2:
    return [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]


def mat2_dagger(a: Matrix2x2) -> Matrix2x2:
    """Hermitian adjoint (conjugate transpose) of a 2x2 matrix."""
    return [
        [a[0][0].conjugate(), a[1][0].conjugate()],
        [a[0][1].conjugate(), a[1][1].conjugate()],
    ]


def mat2_trace(a: Matrix2x2) -> complex:
    return a[0][0] + a[1][1]


def mat2_det(a: Matrix2x2) -> complex:
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def hermitian2_eigenvalues(h: Matrix2x2) -> list[float]:
    """Closed-form real eigenvalues of a 2x2 Hermitian matrix via trace and determinant."""
    tr = mat2_trace(h).real
    det = mat2_det(h).real
    disc = max(0.0, 0.25 * tr * tr - det)
    root = math.sqrt(disc)
    return [0.5 * tr - root, 0.5 * tr + root]


def trace_distance_2x2(rho1: Matrix2x2, rho2: Matrix2x2) -> float:
    """BLP trace distance D(rho1, rho2) = 0.5 * Tr|rho1 - rho2| for 2x2 states."""
    diff = mat2_sub(rho1, rho2)
    eigs = hermitian2_eigenvalues(diff)
    return 0.5 * sum(abs(lam) for lam in eigs)

def linspace(a, b, n):
    """n evenly spaced floats from a to b inclusive (list)."""
    if n == 1:
        return [float(a)]
    step = (b - a) / (n - 1)
    out = [a + i * step for i in range(n)]
    out[-1] = float(b)
    return out

def _is_series(r):
    return isinstance(r[0][0], (list, tuple))

def _hermitian_part(m) -> Matrix2x2:
    """0.5 * (m + m^dagger), as complex nested lists (removes rounding asymmetry)."""
    c = [[complex(m[i][j]) for j in range(2)] for i in range(2)]
    return mat2_scale(0.5, mat2_add(c, mat2_dagger(c)))

def bloch_to_rho(rx: float, ry: float, rz: float, tol: float = 1e-12) -> Matrix2x2:
    """Density matrix rho = 0.5 * (I + rx*sigma_x + ry*sigma_y + rz*sigma_z), PROJECT CONVENTION:
    index 0 = |g>, index 1 = |e>, so rz = +1 is |e><e| and rz = -1 is |g><g|.
    (Your old version had rho00 = (1 + rz)/2, i.e. rz = +1 at index 0; that is flipped here.)"""
    if rx * rx + ry * ry + rz * rz > 1.0 + tol:
        raise ValueError("Bloch vector norm must not exceed 1 for a valid state.")
    return [[complex(0.5 * (1.0 - rz)), 0.5 * (rx - 1j * ry)],
            [0.5 * (rx + 1j * ry), complex(0.5 * (1.0 + rz))]]


def rho_to_bloch(rho: Matrix2x2) -> tuple[float, float, float]:
    """(rx, ry, rz) of one density matrix, project convention (inverse of bloch_to_rho)."""
    r10 = complex(rho[1][0])
    return 2.0 * r10.real, 2.0 * r10.imag, complex(rho[1][1]).real - complex(rho[0][0]).real


def state_from_bloch(x, z):
    """Real density matrix from a point (x, z) of the Bloch disc (needs x^2 + z^2 <= 1)."""
    if x ** 2 + z ** 2 > 1 + 1e-9:
        raise ValueError("point lies outside the Bloch disc: x^2 + z^2 > 1")
    return bloch_to_rho(x, 0.0, z, tol=1e-9)


def bloch_from_rho(rho):
    """(x, z) of a density matrix (or two lists, one value per matrix, for a series); y is ignored."""
    if _is_series(rho):
        xs, zs = [], []
        for r in rho:
            x, z = bloch_from_rho(r)
            xs.append(x)
            zs.append(z)
        return xs, zs
    x, _, z = rho_to_bloch(rho)
    return x, z


STATE_E = state_from_bloch(0.0, 1.0)     
STATE_G = state_from_bloch(0.0, -1.0)    


def pure_pair(theta):
    """Antipodal pure pair on the disc boundary at angle theta (radians) from the z axis.
    theta = 0 gives (|e>, |g>). Returns (rho1_0, rho2_0)."""
    x, z = math.sin(theta), math.cos(theta)
    return state_from_bloch(x, z), state_from_bloch(-x, -z)


def parse_state(spec):
    """'e' or 'g' or a 2x2 nested list -> 2x2 density matrix."""
    if isinstance(spec, str):
        if spec.lower() == "e":
            return [row[:] for row in STATE_E]
        if spec.lower() == "g":
            return [row[:] for row in STATE_G]
        raise ValueError("state label must be 'e' or 'g'")
    return [[complex(v) for v in row] for row in spec]


def trace_distance(rho1, rho2):
    """D = 1/2 Tr|rho1 - rho2|.
    Two 2x2 matrices -> float; two lists of 2x2 matrices -> list of floats."""
    if _is_series(rho1):
        return [trace_distance_2x2(a, b) for a, b in zip(rho1, rho2)]
    return trace_distance_2x2(rho1, rho2)


def trace_distance_disc(rho1, rho2):
    """Same quantity from the disc formula D = 1/2 |Delta r| (cross-check; valid when y = 0)."""
    if _is_series(rho1):
        return [trace_distance_disc(a, b) for a, b in zip(rho1, rho2)]
    x1, z1 = bloch_from_rho(rho1)
    x2, z2 = bloch_from_rho(rho2)
    return 0.5 * math.hypot(x1 - x2, z1 - z2)

def check_states(rho, tol=1e-8):
    """Return a list of problems found in a list of 2x2 density matrices (empty = OK)."""
    if not _is_series(rho):
        rho = [rho]
    for m in rho:
        for row in m:
            for v in row:
                v = complex(v)
                if not (math.isfinite(v.real) and math.isfinite(v.imag)):
                    return ["NaN or inf in rho"]
    problems = []
    if max(abs(complex(m[0][0]) + complex(m[1][1]) - 1) for m in rho) > tol:
        problems.append("trace of rho is not 1")
    if max(abs(complex(m[i][j]) - complex(m[j][i]).conjugate())
           for m in rho for i in range(2) for j in range(2)) > tol:
        problems.append("rho is not Hermitian")
    if min(hermitian2_eigenvalues(_hermitian_part(m))[0] for m in rho) < -tol:
        problems.append("rho has a negative eigenvalue")
    return problems
