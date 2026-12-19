"""Command-line smoke check for a real local snapshot. No LLM calls."""

from utils.data_layer import DataLayer


def main():
    with DataLayer() as data:
        stats = data.get_summary_stats()
        if not stats:
            raise SystemExit("Snapshot unavailable. Check DATA_PATH and the required columns.")
        totals = stats["overall"]
        print(
            f"Loaded {totals['rows']:,} lines, {totals['total_orders']:,} orders, "
            f"{data.excluded_rows:,} excluded international lines."
        )
        print(f"Date range: {totals['date_range']}")
        print(f"Revenue: INR {totals['total_revenue']:,.2f}")


if __name__ == "__main__":
    main()
