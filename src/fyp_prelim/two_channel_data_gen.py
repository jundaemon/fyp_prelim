import numpy as np

from fyp_prelim import (
    BACKGROUND_RATIO,
    BINS,
    CHANNELS,
    DARK_COUNT_RATE_NS,
    EFFICIENCIES_1,
    EFFICIENCIES_2,
    INPUTS_SEQUENCE_LEN,
    LABELS_SEQUENCE_LEN,
    LIFETIME_NS,
    PULSE_PERIOD_NS,
    SEED,
    TOTAL_SAMPLES,
    WINDOW_SIZE,
)
from fyp_prelim.data import Querier
from fyp_prelim.graph import save_histogram
from fyp_prelim.simulation import Generator, TwoChannelCalculator

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)

    sequences = np.empty(
        (TOTAL_SAMPLES, CHANNELS, INPUTS_SEQUENCE_LEN), dtype=np.float32
    )
    histograms = np.empty((TOTAL_SAMPLES, BINS), dtype=np.float32)
    labels = np.empty(TOTAL_SAMPLES, dtype=np.float32)

    input_generator = Generator(
        sequence_len=INPUTS_SEQUENCE_LEN,
        dark_count_rate_ns=DARK_COUNT_RATE_NS,
        background_ratio=BACKGROUND_RATIO,
        pulse_period_ns=PULSE_PERIOD_NS,
        lifetime_ns=LIFETIME_NS,
        rng=rng,
    )
    label_generator = Generator(
        sequence_len=LABELS_SEQUENCE_LEN,
        dark_count_rate_ns=DARK_COUNT_RATE_NS,
        background_ratio=BACKGROUND_RATIO,
        pulse_period_ns=PULSE_PERIOD_NS,
        lifetime_ns=LIFETIME_NS,
        rng=rng,
    )
    calculator = TwoChannelCalculator(
        pulse_period_ns=PULSE_PERIOD_NS,
        tau_calculation_window_size_ns=WINDOW_SIZE,
        histogram_bins=BINS,
        rng=rng,
    )

    for i, (efficiency_1, efficiency_2) in enumerate(
        zip(EFFICIENCIES_1, EFFICIENCIES_2)
    ):
        label_detection_times_1 = label_generator.generate_noiseless_detection_times(
            efficiency=efficiency_1
        )
        label_detection_times_2 = label_generator.generate_noiseless_detection_times(
            efficiency=efficiency_2
        )
        label_channel_1, label_channel_2 = calculator.simulate_beam_splitter(
            detection_times_ns_1=label_detection_times_1,
            detection_times_ns_2=label_detection_times_2,
        )
        label_histogram, label_edges = calculator.retrieve_histogram(
            channel_1=label_channel_1, channel_2=label_channel_2
        )
        label = calculator.calculate_second_order_correlation(
            histogram=label_histogram, edges=label_edges
        )
        labels[i] = label.astype(np.float32)

        input_detection_times_1 = input_generator.generate_noiseless_detection_times(
            efficiency=efficiency_1
        )
        input_detection_times_2 = input_generator.generate_noiseless_detection_times(
            efficiency=efficiency_2
        )
        input_detection_times_1 = input_generator.incorporate_noise(
            detection_times_ns=input_detection_times_1
        )
        input_detection_times_2 = input_generator.incorporate_noise(
            detection_times_ns=input_detection_times_2
        )
        input_channel_1, input_channel_2 = calculator.simulate_beam_splitter(
            detection_times_ns_1=input_detection_times_1,
            detection_times_ns_2=input_detection_times_2,
        )
        input_histogram, input_edges = calculator.retrieve_histogram(
            channel_1=input_channel_1, channel_2=input_channel_2
        )
        histograms[i] = input_histogram.astype(np.float32)
        input_dual_channels = np.vstack(
            (
                input_channel_1[:INPUTS_SEQUENCE_LEN].astype(np.float32),
                input_channel_2[:INPUTS_SEQUENCE_LEN].astype(np.float32),
            )
        )
        sequences[i] = input_dual_channels

        # fmt: off
        if efficiency_1 == 1 and round(efficiency_2, 2) in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1):
            save_histogram(histogram=label_histogram, edges=label_edges, efficiency_1=efficiency_1, efficiency_2=efficiency_2, noiseless=True, count=i)
            save_histogram(histogram=input_histogram, edges=input_edges, efficiency_1=efficiency_1, efficiency_2=efficiency_2, noiseless=False, count=i)
        # fmt: on

        print(f"\n====set {i}====")
        print(f"efficiency_1 = {efficiency_1}")
        print(f"efficiency_2 = {efficiency_2}")
        print(f"label = {label}")
        print(f"histogram.shape = {input_histogram.shape}")
        print(f"channels.shape = {input_dual_channels.shape}\n")

    print("\n====final stats=====")
    print(f"mean label = {labels.mean()}")
    print(f"max label = {labels.max()}")
    print(f"min label = {labels.min()}")
    print(f"labels.shape = {labels.shape}")
    print(f"histograms.shape = {histograms.shape}")
    print(f"sequences.shape = {sequences.shape}\n")
    # ====final stats=====
    # mean label = 0.3621779680252075
    # max label = 0.5095476508140564
    # min label = 0.017465583980083466
    # labels.shape = (10000,)
    # histograms.shape = (10000, 500)
    # sequences.shape = (10000, 2, 3000)

    querier = Querier("samples.db")
    querier.store_samples(
        efficiencies_1=EFFICIENCIES_1,
        efficiencies_2=EFFICIENCIES_2,
        sequences=sequences,
        histograms=histograms,
        labels=labels,
    )
