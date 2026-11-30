"""Mixed Doc3D + UVDoc dataset wrapper."""

from __future__ import annotations

import torch


class mixDataset(torch.utils.data.Dataset):
    """Alternating dataset yielding paired samples from Doc3D and UVDoc."""

    def __init__(self, *datasets: torch.utils.data.Dataset) -> None:
        self.datasets = datasets

    def __getitem__(self, ii: int):
        if len(self.datasets[0]) < len(self.datasets[1]):
            len_shortest = len(self.datasets[0])
            i_shortest = ii % len_shortest
            return self.datasets[0][i_shortest], self.datasets[1][ii]
        len_shortest = len(self.datasets[1])
        jj = ii % len_shortest
        return self.datasets[0][ii], self.datasets[1][jj]

    def __len__(self) -> int:
        return max(len(d) for d in self.datasets)
