# Verification and release checks

Run the following commands from a Python 3.12 environment. The pytest suite uses temporary in-memory databases, synthetic sales and local model doubles. No paid provider calls are needed.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
python test_data_only.py
python demo_system.py
```

The last two commands read the configured snapshot. Test output changes with the snapshot and the checked-out revision. Record both identifiers with release results.

## Bundled snapshot

The following baseline applies to CSV Git blob `ee2f76ce3e0ff8b0fd82f4c1f2cb901f6d7fd19b`. Run `python test_data_only.py` and `python demo_system.py` with the default data path to reproduce the summary. The date range covers 31 March through 29 June 2022.

| Check | Expected |
| --- | ---: |
| Source lines | 120,379 |
| Excluded international lines | 1 |
| Included lines and distinct orders | 120,378 each |
| Orders with cancellations | 17,185 |
| Cancellation rate | 14.276% |
| Gross order amount | ₹73,410,501.40 |
| Gross average order value | ₹609.83 |
| Reported revenue | ₹66,997,478.00 |
| Revenue on 1,851 returned lines, already included above | ₹1,205,590.00 |

These totals reconcile to the recorded fields in this file. Refunds, alternate state names and any upstream loss of order lines require source-system reconciliation. The application normalizes case and whitespace in state names and leaves spelling variants and abbreviations distinct.

## Regression coverage

| Surface | Expected behavior | Tests |
| --- | --- | --- |
| Session isolation | Another browser cannot reuse the first browser's conversation, connection or upload | [Release regressions](../tests/test_retail_production.py), [data](../tests/test_data.py) |
| Analytics | Multiple lines on one order preserve revenue and count as one order. README totals match the importer and dashboard | [Data](../tests/test_data.py) |
| Uploads | CSV, XLSX and JSON records load. Bad dates, amounts, unsupported currencies and incompatible replacements leave existing data intact | [Data](../tests/test_data.py) |
| Planning and execution | SQL is checked on the first attempt. Invalid plans stop within the retry budget. A timeout never triggers an unrelated query | [Workflow](../tests/test_workflow.py), [agents](../tests/test_agents.py) |
| Answers | Unsupported numbers are withheld. Changing the report, year or dataset prevents stale answers | [Workflow](../tests/test_workflow.py) |
| User interface | Streamlit pages, reset, no-key operation and two independent sessions run through AppTest | [Workflow](../tests/test_workflow.py), [release regressions](../tests/test_retail_production.py) |

## Measuring model behavior

[EvaluationFramework](../utils/evaluation.py) compares the candidate's pandas DataFrame with the output of a reference SQL query for each of six questions. Match column names, row order and values on the same frozen dataset. Numeric comparison uses an absolute tolerance of `0.000001`. An exception, missing result or text-only answer fails that case.

The offline tests check the evaluator itself with matching and deliberately wrong results. They do not measure a live model's accuracy. Before changing providers, run a separate evaluation with approved data across the retail team's actual question mix. Include empty results, multi-line orders, returns, mixed statuses, dates, regional filters and follow-ups.

The **Evaluation** page shows the share of displayed numeric narratives supported by result cells. Withheld narratives, database-only responses and responses with no numeric claims do not count in that denominator. Track fallback frequency independently. A high support rate can coexist with poor SQL.

## Before a shared release

1. Build the image and check the mounted snapshot and HTTP server separately using the [operations guide](SETUP_GUIDE.md#containers-and-recovery).
2. Complete a real OIDC round trip with viewer, uploader and denied accounts.
3. Reconcile totals and cancellation definitions with the data owner. Compare candidate SQL results against reference results using a pinned model, prompt revision and dataset version.
4. Exercise simultaneous sessions, provider delay and rate limits. Record peak memory, query latency, fallback rate and cost per answered question.
5. Restore the previous image and snapshot in staging. Verify that login, charts, downloads and sample queries recover.
