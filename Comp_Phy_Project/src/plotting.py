import numpy as np
import matplotlib.pyplot as plt


def plot_trace_distance(t, D, label):

    plt.figure(figsize=(9, 5))

    plt.plot(t, D, label=label, linewidth=2)

    plt.xlabel("Time (t)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Trace Distance vs Time")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig("trace_distance.png", dpi=300, bbox_inches="tight")

    plt.show()

def plot_backflow_intervals(t, D):

    sigma = np.gradient(D, t)

    mask = sigma > 0

    plt.figure(figsize=(9, 5))

    plt.plot(t, D, color="navy", linewidth=2,
             label="Trace distance D(t)")

    plt.fill_between(
        t,
        D,
        0,
        where=mask,
        interpolate=True,
        color="orange",
        alpha=0.4,
        label="Information backflow (sigma > 0)"
    )

    plt.xlabel("Time (t)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Non-Markovian Information Backflow")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig("backflow_intervals.png",
                dpi=300, bbox_inches="tight")

    plt.show()

    return sigma, mask


def plot_comparison(t, D_list, labels):

    plt.figure(figsize=(9, 5))

    for D, label in zip(D_list, labels):

        plt.plot(t, D, linewidth=2, label=label)

    plt.xlabel("Time (t)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Markovian vs Non-Markovian Dynamics")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig("trace_distance_comparison.png",
                dpi=300, bbox_inches="tight")

    plt.show()


t = np.linspace(0, 10, 500)

D = np.exp(-0.3*t) * (1 + 0.5*np.cos(3*t))

plot_trace_distance(t, D, "Dummy trace distance")

sigma, mask = plot_backflow_intervals(t, D)



D_markovian = np.exp(-0.3*t)

D_non_markovian = D

D_list = [D_markovian, D_non_markovian]

labels = [
    "Markovian",
    "Non-Markovian"
]

plot_comparison(t, D_list, labels)
