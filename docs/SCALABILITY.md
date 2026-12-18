# Capacity planning

## Current architecture

Streamlit runs the workflow, loads a pandas frame for each new session and copies the reporting columns into an in-memory DuckDB database. A session reuses that database for charts and chat. An upload temporarily keeps both old and replacement data in memory.

Each database is configured for two DuckDB threads and a 512 MB engine memory limit. These settings do not cap Python, uploaded files, query results or the total process. A new replica also starts with empty session state. The repository makes no measured claim about supported dataset size or concurrent users.

## Measure before scaling

Use the same snapshot version, model and question mix for every comparison. Measure peak resident memory during simultaneous sign-ins and replacements as well as during steady-state queries.

| Measurement | How to use it |
| --- | --- |
| Process baseline, added bytes per session and peak import overhead | Reserve headroom for the largest expected burst before setting a session limit |
| Dashboard and chat p50, p95 and p99 latency | Separate provider time from SQL and rendering time |
| Actual model calls and tokens per completed question | Count retries, optional routing, explanation calls, failures and cache hits |
| Throttles, query interrupts and fallback rate | Identify provider saturation and distinguish it from data or query errors |
| Reconciled answers by question type | Check filtered and grouped results independently of narrative fluency |

For a first estimate, divide available process memory after baseline, reserve and peak import overhead by the measured incremental memory per active session. Round down. Verify that estimate under load.

For a single provider quota, estimate sustainable questions per minute using the smaller of the request and token budgets.

```text
request ceiling = requests per minute / observed provider calls per question
token ceiling   = tokens per minute / observed quota tokens per question
```

Use a representative traffic mix, account for other applications sharing the quota and keep headroom for bursts. Per-session throttling cannot protect a shared account from many concurrent users.

## When the pilot grows

| Trigger | Next change | Evidence to collect |
| --- | --- | --- |
| The same snapshot dominates memory per browser | Move read-only analytics to a governed shared warehouse with curated views | Memory per session and query latency before and after |
| Users require different store access | Bind verified identities to access rules at the data source and scope any caches accordingly | Cross-store denial tests covering SQL, charts, downloads and context |
| Ingestion disrupts interactive use | Validate files asynchronously and publish immutable snapshots with rollback | Load latency and behavior on partial failures |
| More than one replica is needed | Support WebSocket affinity and store required session state outside the replicas with expiry | Restart and reconnect tests |
| Provider quotas are shared | Add central rate and cost limits, backpressure and redacted monitoring | Burst behavior, queue time and cost per answered question |

Keep dashboards and downloadable summaries independent of model availability. A distributed backend should preserve that behavior and the [metric contract](../README.md#data-contract).
