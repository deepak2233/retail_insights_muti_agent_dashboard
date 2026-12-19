# Retail Insights

**Explore INR sales, investigate cancellations and check the SQL behind each analytical answer.**

[Quick start](#quick-start) · [Data contract](#data-contract) · [Architecture](#architecture) · [Testing](docs/TEST_RESULTS.md) · [Deployment guide](docs/SETUP_GUIDE.md)

Retail Insights runs a Streamlit dashboard over a DuckDB sales snapshot. Analysts can browse trends and download a report without a model key. Optional chat uses LangGraph to route a question, propose SQL, check the result and explain it alongside the database values.

**Deployment scope** • Local analysis or a controlled pilot for one group with access to the same data. Each browser session holds its own copy in memory. Store-level permissions, shared quotas and production capacity have yet to be established. See [deployment limits](docs/SCALABILITY.md).

## Quick start

Use Python 3.12. The repository includes a sales snapshot.

```bash
git clone https://github.com/deepak2233/retail_insights_muti_agent_dashboard.git
cd retail_insights_muti_agent_dashboard
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python test_data_only.py
python -m streamlit run app.py --server.address 127.0.0.1
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. For Docker, run `docker compose up --build` from the repository root.

Open [localhost:8501](http://localhost:8501). The **Analytics** landing page has date, category and region filters, responsive charts and reporting tables. Filters apply to the overview only. Choose **AI Assistant** for full-snapshot questions or **Reports** to download a full-snapshot summary. Compare the order count and revenue with the command-line check.

### Enable chat

Copy [`.env.example`](.env.example) to `.env`, set the selected provider's key on the server and restart Streamlit. See [provider settings](docs/SETUP_GUIDE.md#model-providers) or [OpenRouter](OPENROUTER_SETUP.md).

| Try asking | Check in the SQL panel |
| --- | --- |
| What is the total revenue? | `SUM(revenue)` over the active snapshot |
| Top 5 states by revenue | Group by state, rank by revenue and limit to five |
| Monthly revenue trend | Group by both year and month |
| What is the cancellation rate? | Distinct orders with a cancellation divided by all distinct orders |

Questions, recent follow-up context, aggregate results and attached report text may be sent to the selected provider. Keep chat disabled until the provider and data are approved for this use. Treat model explanations as suggestions. A valid query can still answer the wrong question.

## Data contract

Each row represents a sales line. Use a CSV, XLSX workbook or JSON array of records in **Data Upload**. For a persistent starting snapshot, set `DATA_PATH` to a server-side CSV or Parquet file. A failed upload leaves the current snapshot active.

```csv
order_id,date,status,category,state,quantity,amount,revenue,currency
A1,2025-04-01,Shipped,Shirts,Maharashtra,1,600,600,INR
A1,2025-04-01,Shipped,Bags,Maharashtra,1,400,400,INR
B2,2025-04-02,Cancelled,Shirts,Karnataka,0,200,0,INR
```

The first eight columns are required. Supply ISO dates and nonnegative amounts and quantities. Use INR throughout. A cancelled line must have zero revenue. The application excludes lines marked `International` in `data_source` and discloses the count because the bundled extract lacks reliable identifiers and currency for that source.

| Metric | Definition | Example result |
| --- | --- | ---: |
| Orders | Distinct `order_id` values across all statuses | 2 |
| Revenue | Sum of the supplied `revenue` values | ₹1,000 |
| Gross average order value | Sum of `amount` divided by distinct orders | ₹600 |
| Cancellation rate | Orders with at least one cancelled line divided by all orders | 50% |
| Estimated profit | Revenue multiplied by an assumed 30% margin | ₹300 |

The margin is an illustration. State names are normalized for case and spacing. Separate category counts can overlap when one order contains several categories.

> **Reported revenue includes returns.** In the [bundled snapshot](docs/TEST_RESULTS.md#bundled-snapshot), 1,851 lines marked “Shipped - Returned to Seller” contribute ₹1,205,590 to the source revenue. The app discloses this amount and preserves the source figures. Check the refund ledger before reporting net sales.

## Architecture

```mermaid
flowchart TD
    A["Analyst"] --> UI["Streamlit session"]
    UI -->|Dashboard or report| DB[("Session DuckDB")]
    UI -->|Question| R["Preprocess and route"]
    R -->|Clarify or repeat| UI
    R -->|Analytics| P["Model proposes SQL"]
    P --> G["SQL policy"]
    G -->|Allowed| DB
    G -->|Correct within budget| P
    G -->|Budget exhausted| E["Explain failure"]
    DB -->|Chat result| V["Validate result and extract facts"]
    V --> N["Check narrative numbers"]
    N -->|Supported| S["Narrative and result"]
    N -->|Unavailable or unsupported| T["Database result only"]
```

- [The workflow](agents/orchestrator.py) allows one initial SQL plan and at most two corrections. A planning outage stops the request. It never substitutes a different sales question.
- [The SQL policy](utils/sql_policy.py) parses and re-emits a restricted aggregate `SELECT` over `sales`. The [data layer](utils/data_layer.py) checks it again, disables external access and rejects results above 500 rows.
- [The response agent](agents/response_agent.py) shows up to 20 result rows. Its numeric check can catch invented figures. It cannot prove that a figure belongs to the named category or that the filters are correct.
- [Conversation memory](utils/memory.py) stays in the session. Replacing data or changing a report clears earlier context. Resetting the session discards uploads and reloads the configured snapshot.

## Development

```bash
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
python demo_system.py
```

The tests use small synthetic datasets and controlled model responses. The demo runs six reference queries against the configured snapshot. To refresh the runtime dependency lock, edit [`requirements.in`](requirements.in) and run the following command.

```bash
uv pip compile --python-version 3.12 --universal requirements.in --no-annotate --no-header -o requirements.txt
```

| Engineering guide | Contents |
| --- | --- |
| [Setup and operations](docs/SETUP_GUIDE.md) | Local run, OIDC, server secrets, container health and recovery |
| [Workflow and data boundaries](docs/PROJECT_SUMMARY.md) | Session ownership, prompts, query budget and failure handling |
| [Verification](docs/TEST_RESULTS.md) | Regression tests, reference comparisons and release checks |
| [Capacity planning](docs/SCALABILITY.md) | What to measure before adding users or replicas |

Maintained by [Deepak Yadav](https://github.com/deepak2233) · MIT License
