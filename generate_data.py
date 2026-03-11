import numpy as np
import torch
from torch.utils.data import Dataset
from scipy import signal


def sparse_interpolate(t, y, num_drawn, signal_length):
    """Simulate a user drawing by picking a sparse subset of points
    and linearly interpolating back to signal_length samples."""
    indices = np.sort(np.random.choice(signal_length, size=num_drawn, replace=False))
    t_sparse = t[indices]
    y_sparse = y[indices]
    t_full = np.linspace(0, 1, signal_length)
    return np.interp(t_full, t_sparse, y_sparse).astype(np.float32)


class WaveDataset(Dataset):
    def __init__(self, num_samples=30000, signal_length=100):
        self.data = []
        self.labels = []

        for _ in range(num_samples):
            wave_type = np.random.choice([0, 1, 2])

            freq = np.random.uniform(1, 8)
            t = np.linspace(0, 1, signal_length)

            if wave_type == 0:
                y = np.sin(2 * np.pi * freq * t)
            elif wave_type == 1:
                y = signal.square(2 * np.pi * freq * t)
            else:
                y = signal.sawtooth(2 * np.pi * freq * t)

            noise = 0.1 * np.random.randn(signal_length)
            y = y + noise

            num_drawn = np.random.randint(8, 30)
            y = sparse_interpolate(t, y, num_drawn, signal_length)

            self.data.append(y)
            self.labels.append(wave_type)

        self.data = torch.tensor(np.array(self.data))
        self.labels = torch.tensor(self.labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]