"""Run example questions with the configured provider. This can incur API costs."""

from agents.orchestrator import get_orchestrator
from utils.data_layer import DataLayer


def run_demo():
    with DataLayer() as data:
        if not data.version:
            raise SystemExit("Set DATA_PATH to a valid snapshot.")
        orchestrator = get_orchestrator(data)
        for question in (
            "What is the total revenue?",
            "Top 5 states by revenue",
            "What is the cancellation rate?",
        ):
            print(question)
            print(orchestrator.process_query(question))


if __name__ == "__main__":
    run_demo()
