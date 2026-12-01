import math
import matplotlib

SHOW = False
PLOT_DIR = "experiments/outputs/"

if not SHOW:
    matplotlib.use("Agg")            # no windows; must be chosen before pyplot is imported
import matplotlib.pyplot as plt

SIGMA_TOL = 1e-8                     # slopes smaller than this count as rounding noise, not backflow


def _slug(text):
    """'gamma0=5, lam=1, theta=90 deg' -> 'gamma0_5_lam_1_theta_90_deg' (safe file name)."""
    out = "".join(c if c.isalnum() else "_" for c in str(text))
    while "__" in out:
        out = out.replace("_", "")
    return out.strip("_")


def _finish(name):
    """Save the current figure as PLOT_DIR + name + .png, optionally show it, then close it."""
    path = PLOT_DIR + name + ".png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW:
        plt.show()
    plt.close()                      # without this every run keeps a figure in memory
    return path


def plot_trace_distance(t, D, label):

    plt.figure(figsize=(9, 5))

    plt.plot(t, D, label=label, linewidth=2)

    plt.xlabel("Time t (units of 1/λ)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Trace Distance vs Time")

    plt.legend()
    plt.grid(alpha=0.3)

    return finish("trace_distance" + _slug(label))


def plot_backflow_intervals(t, D, label=None):

    sigma = []

    for i in range(len(t)):

        if i == 0:
            derivative = (D[i+1] - D[i]) / (t[i+1] - t[i])

        elif i == len(t)-1:
            derivative = (D[i] - D[i-1]) / (t[i] - t[i-1])

        else:
            derivative = (D[i+1] - D[i-1]) / (t[i+1] - t[i-1])

        sigma.append(derivative)

    mask = []

    for value in sigma:
        mask.append(value > SIGMA_TOL)

    N = 0.0                                          # BLP measure: sum of all rises of D
    for i in range(len(D) - 1):
        if D[i+1] - D[i] > 1e-10:
            N += D[i+1] - D[i]

    plt.figure(figsize=(9, 5))

    plt.plot(t, D, color="navy",
             linewidth=2, label="Trace distance D(t)")

    plt.fill_between(
        t,
        D,
        0,
        where=mask,
        interpolate=True,
        color="orange",
        alpha=0.4,
        label="Information backflow (N = %.3f)" % N
    )

    plt.xlabel("Time t (units of 1/λ)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Non-Markovian Information Backflow" + ("" if label is None else "\n" + str(label)))

    plt.legend()
    plt.grid(alpha=0.3)

    finish("backflow_intervals" + ("" if label is None else "" + _slug(label)))

    return sigma, mask


def plot_comparison(t, D_list, labels):

    plt.figure(figsize=(9, 5))

    for i in range(len(D_list)):

        plt.plot(
            t,
            D_list[i],
            linewidth=2,
            label=labels[i]
        )

    plt.xlabel("Time t (units of 1/λ)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Markovian vs Non-Markovian Dynamics")

    plt.legend()
    plt.grid(alpha=0.3)

    return _finish("trace_distance_comparison")


if _name_ == "_main_":
    # dummy-data demo: only runs with  python -m src.plotting  , never on import
    PLOT_DIR = ""
    t = []
    D = []

    N = 500

    for i in range(N):

        time = 10 * i / (N - 1)

        distance = math.exp(-0.3*time) * (
            1 + 0.5*math.cos(3*time)
        )

        t.append(time)
        D.append(distance)

    plot_trace_distance(t, D, "Dummy data")

    sigma, mask = plot_backflow_intervals(t, D, "Dummy data")

    D_markovian = []
    D_non_markovian = D

    for time in t:

        distance = math.exp(-0.3*time)

        D_markovian.append(distance)

    plot_comparison(
        t,
        [D_markovian, D_non_markovian],
        ["Markovian", "Non-Markovian"]
    )
