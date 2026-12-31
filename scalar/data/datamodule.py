"""Training and validation batches."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader

from scalar.data.dataset import SlabUnitDataset, SlabUnitTable
from scalar.data.slab_units import SlabUnits
from scalar.utils.download import download_data


class SlabUnitDataModule(LightningDataModule):
    """Batches from the table of slab units.

    Args:
        path: The parquet file. None stands for the SCALAR dataset.
        batch_size: Number of slab units per batch.
        labels: Labels that the batches carry as targets.
        split_column: Column that assigns the rows to "train", "val" and "test". The
            generative models use "split", in which terminations of the same
            orientation can lie in different parts. The surrogates use
            "surrogate_split", in which they do not.
        finetuning_set: Reaction whose selected surfaces are used for fine-tuning,
            "her", "orr2e", "oer" or "orr4e". Each epoch contains them once and as many
            surfaces drawn from the training set.
        features: File with the SevenNet features of all atoms.
        num_workers: Number of processes that prepare batches.
        pin_memory: Copy the batches to pinned memory.
        seed: Seed for drawing training surfaces during fine-tuning.
    """

    def __init__(
        self,
        path: str | None,
        batch_size: int,
        labels: Sequence[str] = (),
        split_column: str = "split",
        finetuning_set: str | None = None,
        features: str | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.path = path
        self.batch_size = batch_size
        self.labels = labels
        self.split_column = split_column
        self.finetuning_set = finetuning_set
        self.features = features
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seed = seed
        self.table: SlabUnitTable | None = None

    def setup(self, stage: str | None = None) -> None:
        """Read the table."""
        if self.table is None:
            path = self.path or download_data("slab_units.parquet")
            self.table = SlabUnitTable(path, self.labels, self.features)

    def train_dataloader(self) -> DataLoader:
        """Build the shuffled training batches."""
        rows = self.table.rows(self.split_column, "train")
        if self.finetuning_set is None:
            return self._loader(rows, shuffle=True, drop_last=True)
        selected = self.table.finetuning_rows(self.finetuning_set)
        generator = torch.Generator().manual_seed(
            self.seed + self.trainer.current_epoch
        )
        drawn = torch.randperm(len(rows), generator=generator)[: len(selected)]
        return self._loader(torch.cat([selected, rows[drawn]]), shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Build the validation batches."""
        if self.finetuning_set is None:
            return self._loader(self.table.rows(self.split_column, "val"))
        return self._loader(self.table.rows("finetuning_validation"))

    def label_statistics(self, label: str) -> dict[str, list[float]]:
        """Compute the statistics of a label over the training set.

        Args:
            label: One of the labels that the batches carry.

        Returns:
            Lists "mean" and "std" with one number per channel. Missing values are
            skipped.
        """
        rows = self.table.rows(self.split_column, "train")
        # Sums in single precision would depend on the number of threads.
        channels = self.table.labels[label][rows].double().unbind(dim=1)
        known = [channel[channel.isfinite()] for channel in channels]
        return {
            "mean": [float(channel.mean()) for channel in known],
            "std": [float(channel.std(unbiased=False)) for channel in known],
        }

    def _loader(
        self, rows: Tensor, shuffle: bool = False, drop_last: bool = False
    ) -> DataLoader:
        return DataLoader(
            SlabUnitDataset(self.table, rows),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=_unchanged,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )


def _unchanged(batch: SlabUnits) -> SlabUnits:
    return batch
