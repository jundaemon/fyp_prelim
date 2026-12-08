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
