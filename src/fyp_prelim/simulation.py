import numpy as np
from numpy.typing import NDArray


class Generator:
    def __init__(
        self,
        sequence_len: int,
        dark_count_rate_ns: float,
        background_ratio: float,
        pulse_period_ns: float,
        lifetime_ns: float,
        rng: np.random.Generator,
    ) -> None:
        self.sequence_len = sequence_len
        self.dark_count_rate_ns = dark_count_rate_ns
        self.background_ratio = background_ratio
        self.pulse_period_ns = pulse_period_ns
        self.lifetime_ns = lifetime_ns
        self.rng = rng

    def generate_noiseless_detection_times(
        self, efficiency: float
    ) -> NDArray[np.float64]:
        time_to_emit_ns = (
            np.log(self.rng.random(size=self.sequence_len, dtype=np.float64))
            * -self.lifetime_ns
        )

        if efficiency == 1:
            pulse_indices = np.arange(1, self.sequence_len + 1, dtype=np.float64)
        else:
            generated_probabilities = self.rng.random(
                self.sequence_len, dtype=np.float64
            )
            # using geometric distribution to find number of pulses leading to a successful photon detection
            pulses_to_detection = (
                np.floor(np.log(generated_probabilities) / np.log(1 - efficiency)) + 1
            )
            pulse_indices = np.cumsum(pulses_to_detection)

        detection_times_ns = (pulse_indices * self.pulse_period_ns) + time_to_emit_ns

        return detection_times_ns

    def incorporate_noise(
        self, detection_times_ns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        background_photon_count = np.floor(
            len(detection_times_ns) * self.background_ratio, dtype=int
        )
        background_times_ns = self.rng.uniform(
            detection_times_ns[0], detection_times_ns[-1], background_photon_count
        ).astype(np.float64)

        updated_detection_times_ns = np.sort(
            np.concat((detection_times_ns, background_times_ns))
        )

        return updated_detection_times_ns


class TwoChannelCalculator:
    def __init__(
        self,
        pulse_period_ns: float,
        tau_calculation_window_size_ns: float,
        histogram_bins: int,
        rng: np.random.Generator,
    ) -> None:
        self.pulse_period_ns = pulse_period_ns
        self.half_window_size_ns = tau_calculation_window_size_ns / 2
        self.histogram_bins = histogram_bins
        self.rng = rng

    def simulate_beam_splitter(
        self,
        detection_times_ns_1: NDArray[np.float64],
        detection_times_ns_2: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # passed in arrays are pre beam splitter detection times, this simulates a 50/50 beam splitter
        merged = np.sort(np.concat((detection_times_ns_1, detection_times_ns_2)))
        mask = self.rng.random(len(merged), dtype=np.float64) <= 0.5
        channel_1 = merged[mask]
        channel_2 = merged[~mask]

        return channel_1, channel_2

    def retrieve_histogram(
        self,
        channel_1: NDArray[np.float64],
        channel_2: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        channel_1_len = len(channel_1)
        channel_2_len = len(channel_2)
        starts = np.empty(channel_1_len, dtype=int)
        ends = np.empty(channel_1_len, dtype=int)

        # tau calculation between a photon in channel 1 and every other photon in channel 2 within a window
        size = 0
        ptr_1 = 0
        ptr_2 = 0
        for i in range(channel_1_len):
            while (
                ptr_1 < channel_2_len
                and channel_2[ptr_1] < channel_1[i] - self.half_window_size_ns
            ):
                ptr_1 += 1

            ptr_2 = max(ptr_2, ptr_1)

            while (
                ptr_2 < channel_2_len
                and channel_2[ptr_2] < channel_1[i] + self.half_window_size_ns
            ):
                ptr_2 += 1

            starts[i] = ptr_1
            ends[i] = ptr_2
            size += ptr_2 - ptr_1

        taus = np.empty(size, dtype=np.float64)
        i = 0
        for j in range(channel_1_len):
            for k in range(starts[j], ends[j]):
                taus[i] = channel_1[j] - channel_2[k]
                i += 1

        histogram, edges = np.histogram(taus, bins=self.histogram_bins)
        return histogram, edges

    def calculate_second_order_correlation(
        self,
        histogram: NDArray[np.int64],
        edges: NDArray[np.float64],
    ) -> np.float64:
        bins_per_pulse = int(self.pulse_period_ns / (edges[1] - edges[0]))

        # skipping over the first and last peaks because they might not be fully formed
        peak_indices = np.arange(
            bins_per_pulse, self.histogram_bins, bins_per_pulse, dtype=int
        )

        # removing index at tau = 0
        tau_zero_index = self.histogram_bins // 2
        peak_indices = peak_indices[peak_indices != tau_zero_index]
        peak_indices_len = len(peak_indices)

        half_bins_per_pulse = bins_per_pulse // 2
        areas_of_side_peaks = np.empty(peak_indices_len, np.float64)
        for i in range(peak_indices_len):
            areas_of_side_peaks[i] = histogram[
                peak_indices[i] - half_bins_per_pulse : peak_indices[i]
                + half_bins_per_pulse
            ].sum()

        second_order_correlation = (
            histogram[
                tau_zero_index - half_bins_per_pulse : tau_zero_index
                + half_bins_per_pulse
            ].sum()
            / areas_of_side_peaks.mean()
        )

        return second_order_correlation
