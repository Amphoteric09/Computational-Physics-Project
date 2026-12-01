import math
import random
from src.models import G, analytic_solver, analytic_D_pair
from src.math_primitives import (linspace, state_from_bloch, trace_distance, trace_distance_disc,
                         pure_pair, check_states)
from src.backflow_metric import blp_measure, backflow_intervals, blp_for_pair, blp_scan
from src.function_decoder import MathFunctionParser, evaluate
from src.config import parse_json, validate_config, load_config

PI = math.pi
CONFIG_PATH = "experiments/configs/damped_qubit_non_markovian.json"

def _norm(p):
    return (p[0] ** 2 + p[1] ** 2) ** 0.5

def _close(a, b, tol=1e-13):
    return abs(a - b) <= tol * max(1.0, abs(b))

def test_trace_distance_two_ways():
    rng = random.Random(0)
    for _ in range(200):
        p = [[rng.uniform(-1, 1), rng.uniform(-1, 1)], [rng.uniform(-1, 1), rng.uniform(-1, 1)]]
        s = max(1.0, _norm(p[0]), _norm(p[1]))
        p = [[v / s for v in row] for row in p]
        r1, r2 = state_from_bloch(*p[0]), state_from_bloch(*p[1])
        assert abs(trace_distance(r1, r2) - trace_distance_disc(r1, r2)) < 1e-12


def test_pair_is_maximally_distinguishable():
    for th in linspace(0, PI, 7):
        assert abs(trace_distance(*pure_pair(th)) - 1.0) < 1e-12


def test_blp_toy_curves():
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert blp_measure(t, [1, .8, .6, .4, .2]) == 0.0          
    assert abs(blp_measure(t, [1, 0, 1, 0, 1]) - 2.0) < 1e-12  
    assert len(backflow_intervals(t, [1, 0, 1, 0, 1])) == 2


def test_critical_coupling_is_continuous():
    t = linspace(0, 10, 50)
    a, b, c = G(t, 0.5 - 1e-6, 1), G(t, 0.5, 1), G(t, 0.5 + 1e-6, 1)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4 and max(abs(x - y) for x, y in zip(c, b)) < 1e-4


def test_states_valid():
    t = linspace(0, 20, 1000)
    for g0 in (0.1, 5.0):
        for r0 in pure_pair(0.7):
            assert check_states(analytic_solver(g0, 1.0, r0, t)) == []


def test_markovian_has_no_backflow():
    t = linspace(0, 20, 4000)
    _, N = blp_for_pair(analytic_solver, 0.1, 1.0, *pure_pair(0.0), t)
    assert N == 0.0


def test_non_markovian_has_backflow_and_matches_formula():
    t = linspace(0, 20, 4000)
    D, N = blp_for_pair(analytic_solver, 5.0, 1.0, *pure_pair(0.0), t)
    assert N > 0.1
    ref = analytic_D_pair(t, 0.0, 5.0, 1.0)
    assert max(abs(a - b) for a, b in zip(D, ref)) < 1e-9   # D = G^2 for (e, g)


def test_grid_convergence():
    N = []
    for n in (2000, 8000):
        t = linspace(0, 20, n)
        N.append(blp_for_pair(analytic_solver, 5.0, 1.0, *pure_pair(0.0), t)[1])
    assert abs(N[0] - N[1]) < 2e-3, N


def test_D_never_exceeds_start():
    t = linspace(0, 20, 4000)
    for th in (0, 0.5, 1.0, PI / 2):
        D, _ = blp_for_pair(analytic_solver, 5.0, 1.0, *pure_pair(th), t)
        assert max(D) <= D[0] + 1e-9

def test_parser_basic_and_precedence():
    d = MathFunctionParser.decode
    assert d("2x^2")(3) == 18 and d("-x^2")(3) == -9 and d("2^3^2")(0) == 512 and d("2^-1")(0) == 0.5
    assert _close(d("sin(x)^2+cos(x)^2")(0.7), 1.0) and d("(x+1)(x-1)")(4) == 15 and d("1/2x")(6) == 3
    assert _close(d("2pi")(0), 2 * PI) and d("x**2")(5) == 25 and d("3-2-1")(0) == 0
    assert _close(d("atan(1)")(0), PI / 4) and _close(d("tanh(1)")(0), math.tanh(1)) and _close(d("ln(x)")(7.3), math.log(7.3))

def test_parser_numbers_and_variables():
    d = MathFunctionParser.decode
    assert d("1e-3*x")(2) == 0.002 and d("2.5E2")(0) == 250.0 and d("2e")(1) == 2 * math.e
    f = d("g*exp(-l*t)", ("g", "l", "t"))
    assert _close(f(2.0, 0.5, 4.0), 2.0 * math.exp(-2.0))
    assert _close(evaluate("2*lam + pi", lam=1.5), 3 + PI) and _close(evaluate("gamma0/2", gamma0=5), 2.5)
    assert evaluate("sqrt(x)", x=-1.0) != evaluate("sqrt(x)", x=-1.0)       # nan

def test_parser_errors():
    d = MathFunctionParser.decode
    for bad in ("", "sin x", "2 3", "(1+2", "1+2)", "foo(1)", "1.2.3", "3 $ 4", "2*", "sin()"):
        try:
            d(bad)
        except ValueError:
            continue
        raise AssertionError("no error for %r" % bad)

def test_json_reader():
    v = parse_json('{"a": [1, -2.5e-1, "x\\n\\u00e9", true, false, null], "b": {}, "c": []}')
    assert v == {"a": [1, -0.25, "x\n\u00e9", True, False, None], "b": {}, "c": []}
    for bad in ('{"a": 1,}', '{"a" 1}', '[1 2]', '{"a": 1} x', '"open', '{"a": 1, "a": 2}', '', 'tru'):
        try:
            parse_json(bad)
        except ValueError:
            continue
        raise AssertionError("no error for %r" % bad)

def test_config_validation():
    run = {"run_id": 1, "gamma0": 5, "lam": 1, "theta_deg": 90, "t_max": "20/lam", "n_steps": "2*1000"}
    cfg = validate_config({"runs": [run]})
    r = cfg["runs"][0]
    assert r["t_max"] == 20.0 and r["n_steps"] == 2000 and isinstance(r["n_steps"], int) and r["run_id"] == "1"
    assert cfg["solver"] == "numerical" and cfg["output_dir"] == "experiments/outputs/"
    bad_runs = [dict(run, lam=0), dict(run, n_steps=1), dict(run, n_steps=10.5), dict(run, gamma0=-1),
                dict(run, typo=3), {k: v for k, v in run.items() if k != "lam"}, dict(run, t_max="20/foo")]
    for b in bad_runs:
        try:
            validate_config({"runs": [b]})
        except ValueError:
            continue
        raise AssertionError("no error for %r" % b)
    for bad in ({}, {"runs": []}, {"runs": [run, run]}, {"runs": [run], "solver": "x"}, {"runs": [run], "oops": 1}):
        try:
            validate_config(bad)
        except ValueError:
            continue
        raise AssertionError("no error for %r" % bad)


def test_real_config_file_loads():
    cfg = load_config(CONFIG_PATH)
    assert len(cfg["runs"]) == 6 and cfg["runs"][3]["gamma0"] == 5.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
        print("PASS ", f.__name__)
    t = linspace(0, 20, 4000)
    th, Ns, bt, bN = blp_scan(analytic_solver, 5.0, 1.0, t, linspace(0, PI / 2, 19))
    print("\ntheta scan (gamma0=5, lam=1): best theta = %.1f deg, N = %.4f;  N(theta=0) = %.4f" %
          (math.degrees(bt), bN, Ns[0]))
    print("\nAll %d tests passed." % len(tests))
