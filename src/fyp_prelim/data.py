import sqlite3
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from fyp_prelim import BATCH_SIZE, BINS, CHANNELS, INPUTS_SEQUENCE_LEN, TOTAL_SAMPLES


class Querier:
    def __init__(self, name: str) -> None:
        self.name = name
        if Path(name).is_file():
            return

        schema = """
CREATE TABLE samples (
eff_1 REAL NOT NULL,
eff_2 REAL NOT NULL,
channels BLOB NOT NULL,
histogram BLOB NOT NULL,
label REAL NOT NULL
);
"""
        connection = sqlite3.connect(name)
        cursor = connection.cursor()
        cursor.execute(schema)
        connection.commit()
        connection.close()

    def store_samples(
        self,
        efficiencies_1: NDArray[np.float64],
        efficiencies_2: NDArray[np.float64],
        sequences: NDArray[np.float32],
        histograms: NDArray[np.float32],
        labels: NDArray[np.float32],
    ) -> None:
        values = []
        for efficiency_1, efficiency_2, channels, histogram, label in zip(
            efficiencies_1, efficiencies_2, sequences, histograms, labels
        ):
            values.append(
                (
                    efficiency_1,
                    efficiency_2,
                    channels.tobytes(),
                    histogram.tobytes(),
                    label,
                )
            )

        connection = sqlite3.connect(self.name)
        cursor = connection.cursor()
        cursor.executemany(
            "INSERT INTO samples (eff_1, eff_2, channels, histogram, label) VALUES (?, ?, ?, ?, ?)",
            values,
        )
        connection.commit()
        connection.close()

    def retrieve_histograms(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        histograms = np.empty((TOTAL_SAMPLES, BINS), dtype=np.float32)
        labels = np.empty(TOTAL_SAMPLES, dtype=np.float32)

        conn = sqlite3.connect(self.name)
        cursor = conn.cursor()
        for i, row in enumerate(
            cursor.execute("SELECT histogram, label FROM samples;")
        ):
            histograms[i] = np.frombuffer(row[0], dtype=np.float32)
            labels[i] = np.frombuffer(row[1], dtype=np.float32)[0]

        conn.close()

        return histograms, labels

    def retrieve_sequences(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        sequences = np.empty(
            (TOTAL_SAMPLES, CHANNELS, INPUTS_SEQUENCE_LEN), dtype=np.float32
        )
        labels = np.empty(TOTAL_SAMPLES, dtype=np.float32)

        conn = sqlite3.connect(self.name)
        cursor = conn.cursor()
        for i, row in enumerate(cursor.execute("SELECT channels, label FROM samples;")):
            sequences[i] = np.frombuffer(row[0], dtype=np.float32).reshape(
                CHANNELS, INPUTS_SEQUENCE_LEN
            )
            labels[i] = np.frombuffer(row[1], dtype=np.float32)[0]
        conn.close()

        return sequences, labels


def train_valid_test_split(
    X: NDArray[np.float32],
    y: NDArray[np.float32],
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[NDArray[np.float32], ...]:
    valid_count = int(len(X) * valid_ratio)
    test_count = int(len(X) * test_ratio)

    X_temp, X_valid, y_temp, y_valid = train_test_split(
        X, y, test_size=valid_count, shuffle=True, random_state=1
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X_temp, y_temp, test_size=test_count, shuffle=True, random_state=1
    )

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def hist_to_tensor(
    X: NDArray[np.float32], y: NDArray[np.float32]
) -> tuple[torch.Tensor, torch.Tensor]:
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)
    X_tensor = X_tensor.unsqueeze(1)

    return X_tensor, y_tensor


def seq_to_tensor(
    X: NDArray[np.float32], y: NDArray[np.float32]
) -> tuple[torch.Tensor, torch.Tensor]:
    X = X.swapaxes(-1, -2)
    X_tensor = torch.from_numpy(X).contiguous()
    y_tensor = torch.from_numpy(y)

    return X_tensor, y_tensor


def create_loader(X_tensor: torch.Tensor, y_tensor: torch.Tensor) -> DataLoader:
    return DataLoader(
        dataset=TensorDataset(X_tensor, y_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
    )


def hist_pipeline(
    X: NDArray[np.float32],
    y: NDArray[np.float32],
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    X_train, X_valid, X_test, y_train, y_valid, y_test = train_valid_test_split(
        X=X, y=y, valid_ratio=valid_ratio, test_ratio=test_ratio
    )

    X_train_tensor, y_train_tensor = hist_to_tensor(X_train, y_train)
    train_loader = create_loader(X_tensor=X_train_tensor, y_tensor=y_train_tensor)
    X_valid_tensor, y_valid_tensor = hist_to_tensor(X_valid, y_valid)
    valid_loader = create_loader(X_tensor=X_valid_tensor, y_tensor=y_valid_tensor)
    X_test_tensor, y_test_tensor = hist_to_tensor(X_test, y_test)

    return train_loader, valid_loader, X_test_tensor, y_test_tensor


def seq_pipeline(
    X: NDArray[np.float32],
    y: NDArray[np.float32],
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    scale: bool = False,
) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    X_train, X_valid, X_test, y_train, y_valid, y_test = train_valid_test_split(
        X=X, y=y, valid_ratio=valid_ratio, test_ratio=test_ratio
    )

    X_train_tensor, y_train_tensor = seq_to_tensor(X_train, y_train)
    X_valid_tensor, y_valid_tensor = seq_to_tensor(X_valid, y_valid)
    X_test_tensor, y_test_tensor = seq_to_tensor(X_test, y_test)
    if scale:
        X_train_tensor = torch.log1p(X_train_tensor)
        X_valid_tensor = torch.log1p(X_valid_tensor)
        X_test_tensor = torch.log1p(X_test_tensor)

    train_loader = create_loader(X_tensor=X_train_tensor, y_tensor=y_train_tensor)
    valid_loader = create_loader(X_tensor=X_valid_tensor, y_tensor=y_valid_tensor)

    return train_loader, valid_loader, X_test_tensor, y_test_tensor


def mae(predicted: torch.Tensor, actual: torch.Tensor) -> float:
    return (actual - predicted).abs().mean().item()
