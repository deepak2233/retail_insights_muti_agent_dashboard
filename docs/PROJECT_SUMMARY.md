# Workflow and data boundaries

The Streamlit process owns the UI and runs a LangGraph workflow in process. A browser session owns one DuckDB connection, one workflow, the selected report, a short conversation and its cache. The database and report remain usable when chat is unavailable.

## Request path

| Stage | Input and output | Failure behavior |
| --- | --- | --- |
| [Access](../utils/access.py) | OIDC claims and server allowlists become an identity and upload permission | A denied identity cannot initialize a dashboard |
| [Snapshot](../utils/data_layer.py) | Validated sales lines become an in-memory `sales` table | A failed read or replacement keeps the previous table |
| [Preprocessing](../utils/query_preprocessor.py) | The question is normalized before routing | Oversized input and common instruction overrides stop early |
| [Routing](../agents/router_agent.py) | Local rules or a model choose an intent | Greeting, clarification and unrelated requests skip SQL |
| [Planning](../agents/query_agent.py) | Question, reporting schema, available years and optional recent context become a typed SQL proposal | A malformed proposal can be corrected within the attempt budget |
| [Policy](../utils/sql_policy.py) | SQLGlot parses the proposal and emits a restricted DuckDB statement | Reject extra statements, unknown columns, unsupported operations, joins and nested queries |
| [Execution](../agents/extraction_agent.py) | Approved SQL becomes a pandas result frame | An interrupt timer bounds query work and a 501st row triggers rejection |
| [Validation](../agents/validation_agent.py) | Check the frame for shape and value errors | Empty results receive a direct no-match response |
| [Explanation](../agents/response_agent.py) | A preview and optional business context become a short narrative | If the provider fails or a number fails the cell check, keep the result and withhold the narrative |

## What leaves the application

Dashboard queries and report downloads run locally. With chat enabled, the router can receive the question. Planning can include the schema, year range, correction messages and up to three recent turns for a follow-up. The explanation model receives the question, up to 20 result rows and any attached report. Aggregates and dimension labels can still be sensitive, particularly for small groups.

The reporting schema omits fields such as customer names, postal codes and promotions. Order IDs can be counted. The model has no direct database connection. A structural SQL check cannot enforce a store-level identity policy, minimum cohort size or the correct interpretation of a business metric.

## Retry and state rules

- [LangGraph](../agents/orchestrator.py) permits at most three planning attempts. The graph has a 20-step recursion limit and stops starting new plans after 60 seconds. A call already in progress can finish after that point.
- Three consecutive planning-provider failures pause planning in that session for 60 seconds. Routing and explanation use separate calls. SDK retry settings are disabled by the client configuration.
- The question handler limits each session to 15 requests in a sliding minute. Reconnecting starts a new session. Add shared rate limits at ingress for a hosted service.
- A standalone question can reuse the immediately preceding successful answer for up to five minutes. Changing the current snapshot or attached report invalidates the conversational context. Follow-ups bypass the cache.
- Server logs record error types for workflow failures. The UI exposes generated SQL to authorized analysts. Keep provider traces and external telemetry disabled unless their contents are approved.

## Further reading

[Data definitions](../README.md#data-contract) · [Verification](TEST_RESULTS.md) · [Capacity planning](SCALABILITY.md)
