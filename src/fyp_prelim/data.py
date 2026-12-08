import sqlite3

import numpy as np
from numpy.typing import NDArray

from fyp_prelim import BINS, CHANNELS, INPUTS_SEQUENCE_LEN, TOTAL_SAMPLES


class Querier:
    def __init__(self, name: str) -> None:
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

        self.name = name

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
                    channels.to_bytes(),
                    histogram.to_bytes(),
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
