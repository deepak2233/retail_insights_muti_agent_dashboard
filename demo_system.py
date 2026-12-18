"""Show the actual dashboard report and reference queries without a model key."""

from agents.orchestrator import snapshot_report
from utils.data_layer import DataLayer
from utils.evaluation import QueryEvaluator


def main():
    with DataLayer() as data:
        if not data.version:
            raise SystemExit("Set DATA_PATH to a valid snapshot.")
        print(snapshot_report(data))
        for case in QueryEvaluator.test_cases:
            print(case.question)
            print(data.execute_query(case.reference_sql).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
