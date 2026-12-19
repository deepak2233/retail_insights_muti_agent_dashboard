# Setup and operations

Use the [quick start](../README.md#quick-start) for a first local run. Run commands from the repository root. Use Python 3.12 and an isolated environment. `requirements.txt` installs the runtime. `requirements-dev.txt` includes the runtime, pytest and Ruff.

## Local data

The server reads `data/processed_sales_data.csv` by default. To try synthetic records in a local environment, run the following commands.

```bash
python data/generate_data.py
export DATA_PATH="$PWD/data/sales_data.csv"
python test_data_only.py
python demo_system.py
python -m streamlit run app.py --server.address 127.0.0.1
```

Use `$env:DATA_PATH = "$PWD\data\sales_data.csv"` in PowerShell. The synthetic generator includes simulated costs. The dashboard always labels its profit estimate using a fixed 30% assumption.

Uploads replace only the active session's snapshot. To change the initial snapshot for everyone, publish a validated CSV or Parquet file to the server, change `DATA_PATH` and restart the process. Keep a versioned last-known-good copy outside this repository. Never commit business data, credentials or exported conversations.

## Model providers

Select one provider. Plain environment variables take precedence over values loaded from the local `.env` file. Provider settings also support Streamlit secrets. Keep credentials in server-side configuration. Restart after changes.

| `LLM_PROVIDER` | Key | Model selector | Endpoint |
| --- | --- | --- | --- |
| `openrouter` | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL` | Fixed OpenRouter HTTPS endpoint |
| `google` | `GOOGLE_API_KEY` | `GEMINI_MODEL` | Google Gemini |
| `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL` | `OPENAI_BASE_URL`, defaulting to the OpenAI API |
| `groq` | `GROQ_API_KEY` | `GROQ_MODEL` | Groq's OpenAI-compatible endpoint |

For an OpenAI-compatible deployment, confirm the base URL is approved to receive both the API key and prompt data. See [OpenRouter setup](../OPENROUTER_SETUP.md). The application does not automatically switch providers.

With a key configured, `python demo.py` submits three example questions and can incur provider charges. Review the resulting SQL and compare the figures with `python demo_system.py`. A missing key leaves charts, uploads and downloads available.

## Shared access

The sample `.env` and local Compose file allow direct local access. **Do not expose those defaults to other users.** Before sharing a pilot, configure the following controls.

1. Serve the app over HTTPS through an approved proxy with WebSocket support. Restrict direct access to the application port.
2. Register the exact `https://<host>/oauth2callback` redirect URI with your OpenID Connect provider. The provider must return `sub`, `email`, a boolean `email_verified` and a future `exp` claim.
3. Use [the secrets template](../.streamlit/secrets.toml.example) to create an untracked `.streamlit/secrets.toml` with the provider metadata URL, client ID, client secret and a random cookie secret. Use a secret mount or the host's secret manager.
4. Set `AUTH_REQUIRED=true` in the deployed environment. Remove any local `AUTH_REQUIRED=false` override. Configure comma-separated `ALLOWED_EMAILS` and a smaller `UPLOAD_EMAILS` list. Users must belong to both lists to upload sales data or attach reports.
5. Test anonymous, denied, expired, viewer and uploader accounts before admitting analysts. Test sign-out and identity changes in the same browser. Keep `ENABLE_RAW_PREVIEW=false` unless uploaders are approved to see individual reporting lines.

All allowed users can query the same initial dataset. If two users need different store or tenant access, enforce that boundary in the data service before onboarding them. See [Streamlit authentication](https://docs.streamlit.io/develop/concepts/connections/authentication).

## Limits

| Setting | Default | Scope |
| --- | ---: | --- |
| `MAX_UPLOAD_MB` | 20 | Application file limit in MiB. Streamlit also sets a 20 MiB limit in `config.toml` |
| `MAX_CONTEXT_LENGTH` | 4,000 | Characters in one UTF-8 report |
| `MODEL_TIMEOUT_SECONDS` | 20 | Timeout supplied to each model client |
| `MAX_TOKENS` | 1,600 | Output token budget per model call |
| `SQL_TIMEOUT_SECONDS` | 8 | DuckDB interrupt timer for generated SQL |

Web uploads accept up to 200,000 rows and 100 columns. XLSX archives have an additional 80 MiB expanded-size check. File parsers and temporary frames can use more memory than the input size. Use process limits and restrict upload access.

## Containers and recovery

```bash
docker compose config --quiet
docker compose up --build -d
docker compose exec retail-insights python -c 'from utils.data_layer import DataLayer; assert DataLayer().get_summary_stats()["overall"]["total_orders"] > 0'
curl --fail http://127.0.0.1:8501/_stcore/health
docker compose down
```

Use a recent Docker Compose v2 with support for optional `env_file` entries. Local Compose binds only to loopback and mounts a CSV read-only. Set `SALES_FILE` to override the host path. The standalone image runs as UID 10001 with authentication enabled by default. Mount readable data and secrets separately at `/app/data/processed_sales_data.csv` and `/app/.streamlit/secrets.toml` for a shared environment.

| Symptom | First check |
| --- | --- |
| Server is healthy but charts are empty | Run the data check inside the same environment. Inspect file permissions, required fields, dates and currency. |
| An upload is rejected | Start with the downloadable CSV example. Check the header, cancelled-line revenue and size limits. |
| No chat input appears | Check provider selection, credentials and model configuration. Restart the server. |
| Login loops or access is denied | Compare the redirect URI, verified email, expiry and allowlists. Use a consistent cookie secret. |
| A release regresses | Restore the previous image and snapshot together, restart, then repeat both the data and HTTP checks. |

A healthy HTTP endpoint confirms the server is running. Test data loading and login independently. An application restart discards in-memory sessions.
