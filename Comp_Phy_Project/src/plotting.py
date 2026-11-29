import math
import matplotlib.pyplot as plt

def plot_trace_distance(t, D, label):

    plt.figure(figsize=(9, 5))

    plt.plot(t, D, label=label, linewidth=2)

    plt.xlabel("Time (t)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Trace Distance vs Time")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig("trace_distance.png",
                dpi=300, bbox_inches="tight")

    plt.show()


def plot_backflow_intervals(t, D):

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
        mask.append(value > 0)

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
        label="Information backflow"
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

    for i in range(len(D_list)):

        plt.plot(
            t,
            D_list[i],
            linewidth=2,
            label=labels[i]
        )

    plt.xlabel("Time (t)")
    plt.ylabel("Trace Distance D(t)")
    plt.title("Markovian vs Non-Markovian Dynamics")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig("trace_distance_comparison.png",
                dpi=300, bbox_inches="tight")

    plt.show()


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

sigma, mask = plot_backflow_intervals(t, D)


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
