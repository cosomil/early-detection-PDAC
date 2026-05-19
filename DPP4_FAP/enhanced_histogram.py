import numpy as np
from scipy.ndimage import gaussian_filter1d


def make(data, num_bins=200, sigma=2):
    bin_edges = np.logspace(
        np.log10(data.min()), np.log10(np.percentile(data, 99.9)), num=num_bins + 1
    )

    hist, bin_edges = np.histogram(
        data, bins=bin_edges, range=(0, np.percentile(data, 99.9))
    )

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    hist_smoothed = gaussian_filter1d(hist, sigma)

    return bin_centers, hist_smoothed


def visualize(data, num_bins=200, sigma=2):
    bin_edges = np.logspace(
        np.log10(data.min()), np.log10(data.max()), num=num_bins + 1
    )

    hist, bin_edges = np.histogram(
        data, bins=bin_edges, range=(0, np.percentile(data, 99.9)), density=True
    )

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    hist_smoothed = gaussian_filter1d(hist, sigma)

    return bin_centers, hist_smoothed


if __name__ == "__main__":
    print("OK")
