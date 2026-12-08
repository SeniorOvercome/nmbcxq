"""Batch samplers that preserve one target-date cross-section per batch."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from tensoralpha.training.dataset import PanelSequenceDataset


class DateGroupedBatchSampler(Sampler[list[int]]):
    def __init__(self, dataset: PanelSequenceDataset, *, shuffle: bool = False, seed: int = 42):
        self._batches: list[list[int]] = []
        grouped: dict[object, list[int]] = defaultdict(list)
        for index, metadata in enumerate(dataset.metadata):
            grouped[metadata.date].append(index)
        for date in sorted(grouped):
            self._batches.append(grouped[date])
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self) -> Iterator[list[int]]:
        batches = [list(batch) for batch in self._batches]
        if self.shuffle:
            random.Random(self.seed).shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self._batches)


def liquidity_sample_weights(
    dataset: PanelSequenceDataset,
    panel: pd.DataFrame,
    *,
    amount_column: str = "amount",
    high_weight: float = 2.0,
) -> np.ndarray:
    """Return same-session liquidity weights for pointwise training sampling.

    The weight only reads the amount attached to the sample's target session;
    it never reads a later session or a forward label.
    """

    if high_weight < 1.0:
        raise ValueError("high_weight must be at least one")
    required = {"date", "symbol", amount_column}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"panel missing liquidity columns: {sorted(missing)}")
    source = panel[["date", "symbol", amount_column]].copy()
    source["date"] = pd.to_datetime(source["date"]).dt.normalize()
    source["symbol"] = source["symbol"].astype(str)
    if source.duplicated(["date", "symbol"]).any():
        raise ValueError("panel has duplicate date/symbol liquidity rows")
    samples = pd.DataFrame(
        {
            "date": [item.date for item in dataset.metadata],
            "symbol": [item.symbol for item in dataset.metadata],
        }
    )
    merged = samples.merge(source, how="left", on=["date", "symbol"], validate="one_to_one")
    amount = pd.to_numeric(merged[amount_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    percentile = amount.groupby(merged["date"], sort=False).rank(pct=True, method="average")
    return (1.0 + (high_weight - 1.0) * percentile.fillna(0.0)).to_numpy(dtype=np.float64)
