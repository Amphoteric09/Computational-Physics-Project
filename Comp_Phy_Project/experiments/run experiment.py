import math
from src.config import load_config
from src.math_primitives import linspace, pure_pair, trace_distance, check_states
from src.backflow_metric import blp_measure, backflow_intervals, blp_scan
from src.models import analytic_solver, analytic_D_pair

CONFIG_PATH = "experiments/configs/damped_qubit_non_markovian.json"

def load_solver(kind):
    if kind == "analytic":
        return analytic_solver, "analytic"
    try:
        from src.numerical_solvers import solver
        return solver, "src/numerical_solvers.py"
    except ImportError as e:
        print("WARNING: could not import solver from src/numerical_solvers.py (%s)."
              " Falling back to the analytic model." % e)
        return analytic_solver, "analytic (fallback)"


def load_plotting():
    try:
        from src import plotting
        return plotting
    except ImportError:
        print("NOTE: src/plotting.py not found, skipping figures.")
        return None


def _max_abs_diff(m1, m2):
    return max(abs(complex(m1[i][j]) - complex(m2[i][j])) for i in range(2) for j in range(2))


def _cell(v):
    return str(v).replace(",", ";").replace("\n", " ")


def _write(path, text):
    try:
        with open(path, "w") as f:
            f.write(text)
    except OSError as e:
        raise OSError("cannot write %s (does the output folder exist?): %s" % (path, e))


def run_one(p, solver, scan):
    g0, lam = p["gamma0"], p["lam"]
    theta = math.radians(p["theta_deg"])
    t = linspace(0.0, p["t_max"], p["n_steps"])

    rho1_0, rho2_0 = pure_pair(theta)
    rho1 = solver(g0, lam, rho1_0, t)
    rho2 = solver(g0, lam, rho2_0, t)

    problems = []
    shape_ok = len(rho1) == len(t) and len(rho1[0]) == 2 and len(rho1[0][0]) == 2
    if not shape_ok:
        problems.append("solver output is not a list of %d 2x2 matrices" % len(t))
    else:
        problems += check_states(rho1) + check_states(rho2)
        if _max_abs_diff(rho1[0], rho1_0) > 1e-8 or _max_abs_diff(rho2[0], rho2_0) > 1e-8:
            problems.append("rho(0) does not equal the initial state")

    D = trace_distance(rho1, rho2)
    if max(D) > D[0] + 1e-6:
        problems.append("D exceeds D(0): not allowed for a CPTP map")

    N = blp_measure(t, D)
    n_int = len(backflow_intervals(t, D))
    D_ref = analytic_D_pair(t, theta, g0, lam)
    err = max(abs(a - b) for a, b in zip(D, D_ref))   
    out = {"run_id": p["run_id"], "gamma0": "%g" % g0, "lam": "%g" % lam, "theta_deg": "%g" % p["theta_deg"],
           "N_blp": round(N, 6), "n_backflow_intervals": n_int,
           "max_err_vs_analytic": "%.2e" % err,
           "status": "OK" if not problems else "CHECK: " + "; ".join(problems)}

    if scan:
        th, Ns, best_th, best_N = blp_scan(solver, g0, lam, t, linspace(0.0, math.pi / 2, 19))
        out["best_theta_deg"] = round(math.degrees(best_th), 1)
        out["best_N"] = round(best_N, 6)
    return out, t, D


def main(config_path=CONFIG_PATH, solver=None, scan=None):
    cfg = load_config(config_path)
    solver_fn, solver_name = load_solver(solver or cfg["solver"])
    scan = cfg["scan_theta"] if scan is None else scan
    plotting = load_plotting()
    out_dir = cfg["output_dir"]
    print("Config: %s   Solver in use: %s" % (cfg["name"], solver_name))

    results, curves, labels = [], [], []
    t = None
    for p in cfg["runs"]:
        rid = p["run_id"]
        try:
            out, t, D = run_one(p, solver_fn, scan)
            _write("%sD_%s.csv" % (out_dir, rid), "t,D\n" + "".join("%r,%r\n" % (a, b) for a, b in zip(t, D)))
            label = "gamma0=%g, lam=%g, theta=%g deg" % (p["gamma0"], p["lam"], p["theta_deg"])
            curves.append(D)
            labels.append(label)
            if plotting is not None:
                try:
                    plotting.plot_trace_distance(t, D, label)
                    plotting.plot_backflow_intervals(t, D)
                except Exception as e:                       
                    print("  plotting failed for run %s: %s" % (rid, e))
            results.append(out)
            print("run %s  N=%s  %s" % (rid, out["N_blp"], out["status"]))
        except Exception as e:
            results.append({"run_id": rid, "status": "FAILED: %s" % e})
            print("run %s FAILED: %s" % (rid, e))

    if plotting is not None and curves:
        try:
            plotting.plot_comparison(t, curves, labels)      
        except Exception as e:
            print("comparison plot failed: %s" % e)

    keys = []
    for r in results:
        for k in r:
            if k not in keys:
                keys.append(k)
    text = ",".join(keys) + "\n" + "".join(",".join(_cell(r.get(k, "")) for k in keys) + "\n" for r in results)
    _write(out_dir + "summary.csv", text)
    ok = sum(1 for r in results if r.get("status") == "OK")
    print("\n%d of %d runs passed all checks. Summary: %ssummary.csv" % (ok, len(results), out_dir))


if __name__ == "__main__":
    main()
