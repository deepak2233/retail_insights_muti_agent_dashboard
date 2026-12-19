"""Analytics, upload contracts and failure recovery."""

from io import BytesIO

import pandas as pd
import pytest

from utils.data_layer import read_upload


def test_data_loading(scenario):
    assert scenario.data.get_summary_stats()["overall"]["total_revenue"] == 300


def test_schema(scenario):
    assert scenario.data.year_range == (2021, 2022)
    assert set(scenario.data.get_summary_stats()) == {
        "overall",
        "top_states",
        "by_category",
        "by_fulfillment",
        "monthly_trend",
        "by_status",
    }


def test_basic_queries(scenario):
    totals = scenario.data.get_summary_stats()["overall"]
    assert totals["total_profit"] == 90
    assert totals["avg_order_value"] == 150


def test_advanced_queries(scenario):
    frame = pd.read_csv(scenario.csv)
    frame["order_id"] = "one-order"
    frame["sku"] = ["a", "b"]
    assert scenario.data.load_frame(frame)
    totals = scenario.data.get_summary_stats()["overall"]
    assert (totals["rows"], totals["total_orders"], totals["avg_order_value"]) == (2, 1, 300)


@pytest.mark.parametrize("suffix", [".csv", ".json", ".xlsx"])
def test_file_types(scenario, suffix):
    df = pd.read_csv(scenario.csv)
    buf = BytesIO()
    if suffix == ".xlsx":
        df.to_excel(buf, index=False)
    elif suffix == ".csv":
        df.to_csv(buf, index=False)
    else:
        buf.write(df.to_json(orient="records").encode())
    assert scenario.data.load_frame(read_upload(buf.getvalue(), suffix))
    assert scenario.data.get_summary_stats()["overall"]["total_revenue"] == 300


@pytest.mark.parametrize(
    "key,value",
    [
        ("revenue", -2),
        ("revenue", float("inf")),
        ("date", "invalid"),
        ("currency", "EUR"),
        ("status", "Cancelled"),
        ("is_b2b", "maybe"),
        ("order_id", None),
        ("quantity", None),
    ],
)
def test_rejected_snapshot_is_atomic(scenario, key, value):
    frame = pd.read_csv(scenario.csv)
    frame[key] = value
    assert not scenario.data.load_frame(frame)
    assert scenario.data.version == 1
    assert scenario.data.get_summary_stats()["overall"]["total_revenue"] == 300


def test_international_rows_disclosed(scenario):
    frame = pd.read_csv(scenario.csv)
    frame["data_source"] = ["Amazon India", "International"]
    frame.loc[1, "order_id"] = None
    assert scenario.data.load_frame(frame)
    assert scenario.data.excluded_rows == 1
    assert scenario.data.get_summary_stats()["overall"]["total_revenue"] == 100


def test_two_sessions_upload_separately(scenario):
    from utils.data_layer import DataLayer

    with DataLayer(scenario.csv) as second:
        assert scenario.data.load_frame(pd.read_csv(scenario.csv).head(1))
        assert scenario.data.get_summary_stats()["overall"]["total_revenue"] == 100
        assert second.get_summary_stats()["overall"]["total_revenue"] == 300


def test_readme_example_totals_and_offline_summary(scenario):
    from pathlib import Path

    from utils.data_ingestion import DataIngestionPipeline

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    data = readme.split("```csv\n", 1)[1].split("```", 1)[0]
    frame = read_upload(data.encode(), ".csv")
    assert scenario.data.load_frame(frame)
    totals = scenario.data.get_summary_stats()["overall"]
    assert totals["total_orders"] == 2
    assert totals["total_revenue"] == 1000
    assert totals["total_profit"] == 300
    assert totals["cancelled_orders"] == 1
    assert totals["avg_order_value"] == 600
    pipeline = DataIngestionPipeline()
    pipeline.processed_data = frame.assign(
        date=pd.to_datetime(frame.date),
        sku=["a", "b", "a"],
        is_cancelled=frame.status.eq("Cancelled"),
        data_source="Amazon India",
    )
    result = pipeline.get_data_summary()
    assert result["cancellation_rate"] == 50
    for field in ("total_orders", "cancelled_orders", "avg_order_value", "total_revenue"):
        assert result[field] == totals[field]


def test_invalid_import_date_never_becomes_a_sale():
    from utils.data_ingestion import DataIngestionPipeline

    pipeline = DataIngestionPipeline()
    dates = pipeline._parse_dates(pd.Series(["04-30-22", "2025-03-01", "31-01-2023"]))
    assert dates.dt.year.tolist() == [2022, 2025, 2023]
    with pytest.raises(ValueError):
        pipeline._parse_dates(pd.Series(["04-30-22", "unknown"]))


@pytest.mark.parametrize("field,value", [("amount", True), ("date", 1234), ("date", "02/03/25")])
def test_ambiguous_fields_rejected(scenario, field, value):
    frame = pd.read_csv(scenario.csv)
    frame[field] = value
    assert not scenario.data.load_frame(frame)


def test_invalid_import_preserves_no_fabricated_values(scenario):
    from utils.data_ingestion import DataIngestionPipeline

    frame = pd.read_csv(scenario.csv)
    frame.loc[0, "amount"] = -1
    with pytest.raises(ValueError):
        DataIngestionPipeline()._data_quality_checks(frame)
    assert frame.loc[0, "amount"] == -1


def test_normalized_state_names_do_not_split_totals(scenario):
    frame = pd.read_csv(scenario.csv)
    frame["state"] = ["  Tamil   Nadu ", "TAMIL NADU"]
    assert scenario.data.load_frame(frame)
    assert scenario.data.get_summary_stats()["top_states"] == [
        {"state": "TAMIL NADU", "orders": 2, "revenue": 300}
    ]


def test_report_discloses_returned_revenue_without_subtracting_it(scenario):
    from agents.orchestrator import snapshot_report

    frame = pd.read_csv(scenario.csv)
    frame.loc[0, "status"] = "Shipped - Returned to Seller"
    assert scenario.data.load_frame(frame)
    totals = scenario.data.get_summary_stats()["overall"]
    assert (totals["returned_lines"], totals["returned_revenue"], totals["total_revenue"]) == (
        1,
        100,
        300,
    )
    report = snapshot_report(scenario.data)
    assert "includes INR 100.00" in report and "Reported revenue (INR): 300.00" in report
