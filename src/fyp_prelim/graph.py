import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray


def save_histogram(
    histogram: NDArray[np.int64],
    edges: NDArray[np.float64],
    efficiency_1: float,
    efficiency_2: float,
    noiseless: bool,
    count: int,
) -> None:
    plt.stairs(histogram, edges, color="b", fill=True)
    plt.title(
        f"counts - taus (efficiency_1 = {efficiency_1}, efficiency_2 = {efficiency_2})"
    )
    plt.xlabel("taus")
    plt.ylabel("counts")
    plt.legend()
    plt.savefig(f"graphs/{'noiseless' if noiseless else 'noisy'}_histogram_{count}.png")
    plt.close("all")


def save_results(
    train: NDArray[np.float64], valid: NDArray[np.float64], metric: str, path: str
) -> None:
    epochs = np.arange(1, len(train) + 1)
    plt.plot(epochs, train, label=f"train {metric}", color="b")
    plt.plot(epochs, valid, label=f"valid {metric}", color="y")

    plt.title(f"epochs - {metric}")
    plt.xlabel("epochs")
    plt.ylabel(metric)

    plt.legend()
    plt.grid(True)
    plt.savefig(path)
    plt.close("all")
