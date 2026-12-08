# free signals: https://194-242-56-10.sslip.io/m/gh
import pandas as pd


def test_date_grouped_batch_sampler_keeps_each_batch_in_one_target_date():
    from tensoralpha.training import DateGroupedBatchSampler, PanelSequenceDataset

    rows = []
    for symbol in ["A", "B"]:
        for day, date in enumerate(pd.bdate_range("2024-01-02", periods=5)):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "feature": float(day),
                    "target": float(day % 2),
                }
            )
    dataset = PanelSequenceDataset(
        pd.DataFrame(rows), feature_names=["feature"], target_name="target", sequence_length=2
    )

    batches = list(DateGroupedBatchSampler(dataset))

    assert len(batches) == 4
    assert all(
        {dataset.metadata[index].date for index in batch}.__len__() == 1 for batch in batches
    )


def test_liquidity_sample_weights_follow_same_day_amount_ranking():
    from tensoralpha.training import PanelSequenceDataset, liquidity_sample_weights

    rows = []
    for symbol, amount in [("A", 100.0), ("B", 1_000.0)]:
        for day, date in enumerate(pd.bdate_range("2024-01-02", periods=3)):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "feature": float(day),
                    "target": 0.5,
                    "amount": amount,
                }
            )
    panel = pd.DataFrame(rows)
    dataset = PanelSequenceDataset(
        panel, feature_names=["feature"], target_name="target", sequence_length=2
    )

    weights = liquidity_sample_weights(dataset, panel, high_weight=3.0)

    by_symbol = {
        metadata.symbol: weight for metadata, weight in zip(dataset.metadata, weights, strict=True)
    }
    assert by_symbol["B"] > by_symbol["A"]
