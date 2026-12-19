"""Live diagnostics and answer-key evaluation have separate denominators."""

import re
from collections import deque
from dataclasses import dataclass

import pandas as pd

from utils.hallucination_prevention import numeric_claims, supported_numbers


@dataclass(frozen=True)
class TestCase:
    question: str
    reference_sql: str


class QueryEvaluator:
    test_cases = (
        TestCase("What is the total revenue?", "SELECT SUM(revenue) AS revenue FROM sales"),
        TestCase(
            "Top 5 states by revenue",
            """SELECT state, SUM(revenue) AS revenue
                 FROM sales GROUP BY state ORDER BY revenue DESC, state LIMIT 5""",
        ),
        TestCase(
            "Monthly revenue trend",
            """SELECT year, month, SUM(revenue) AS revenue
                 FROM sales GROUP BY year, month ORDER BY year, month""",
        ),
        TestCase(
            "Compare B2B and B2C sales",
            """SELECT is_b2b, SUM(revenue) AS revenue
                 FROM sales GROUP BY is_b2b ORDER BY is_b2b""",
        ),
        TestCase(
            "What is the cancellation rate?",
            """SELECT 100.0 *
                 COUNT(DISTINCT CASE WHEN is_cancelled THEN order_id END) /
                 NULLIF(COUNT(DISTINCT order_id), 0) AS cancellation_rate FROM sales""",
        ),
        TestCase(
            "Top categories by profit",
            """SELECT category, SUM(estimated_profit) AS estimated_profit
                 FROM sales GROUP BY category ORDER BY estimated_profit DESC, category""",
        ),
    )


class EvaluationFramework:
    def __init__(self):
        self.query_evaluator = QueryEvaluator()
        self.evaluation_history = deque(maxlen=200)

    def _find_matching_test_case(self, question):
        def normalize(value):
            return re.sub(r"\s+", " ", value.lower().strip().rstrip("?!."))

        return next(
            (
                c
                for c in self.query_evaluator.test_cases
                if normalize(c.question) == normalize(question)
            ),
            None,
        )

    def evaluate_response(self, question, sql, result_df, response, facts):
        # Result previews and report metadata must not improve narrative scores.
        text = response.split("\n\nDatabase result", 1)[0]
        has_claims = bool(numeric_claims(text))
        supported = supported_numbers(text, facts) if has_claims else None
        row = {
            "rows": len(result_df),
            "numeric_support": supported,
            "reference_available": self._find_matching_test_case(question) is not None,
        }
        self.evaluation_history.append(row)
        return row

    def get_average_scores(self):
        checked = [
            r["numeric_support"] for r in self.evaluation_history if r["numeric_support"] is not None
        ]
        return {
            "total_evaluations": len(self.evaluation_history),
            "numeric_evaluations": len(checked),
            "numeric_support": sum(checked) / len(checked) if checked else None,
        }

    def run_benchmark(self, agent_func, data_layer=None):
        """Score execution equivalence on independently defined queries.

        Without a reference database or generated result frame an answer is
        unverified. A non-throwing callback alone can never pass.
        """
        results = []
        for case in self.query_evaluator.test_cases:
            passed = False
            reason = "missing reference or result"
            try:
                actual = agent_func(case.question)
                if data_layer is not None and isinstance(actual, pd.DataFrame):
                    expected = data_layer.execute_query(case.reference_sql)
                    pd.testing.assert_frame_equal(
                        actual.reset_index(drop=True),
                        expected.reset_index(drop=True),
                        check_dtype=False,
                        rtol=0,
                        atol=1e-6,
                        check_exact=False,
                    )
                    passed, reason = True, "matched"
            except AssertionError:
                reason = "different result"
            except Exception as exc:
                reason = type(exc).__name__
            results.append({"question": case.question, "passed": passed, "reason": reason})
        total = len(results)
        passed = sum(r["passed"] for r in results)
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total else 0,
            "details": results,
        }


def get_evaluation_framework():
    return EvaluationFramework()
