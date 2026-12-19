"""A private in-memory sales snapshot for one conversation owner."""

import logging
from io import BytesIO
from pathlib import Path
from threading import RLock, Timer
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from config import settings
from utils.sql_policy import COLUMNS, MAX_ROWS, checked_sql

logger = logging.getLogger(__name__)
REQUIRED = {"order_id", "date", "amount", "revenue", "status", "state", "category", "quantity"}
MAX_UPLOAD_ROWS = 200_000
PROFIT_RATE = 0.30


def read_upload(content: bytes, suffix: str) -> pd.DataFrame:
    """Decode user uploads in memory. Source paths never come from a browser."""
    if not 0 < len(content) <= settings.max_upload_mb * 1024**2:
        raise ValueError("Invalid upload size.")
    source = BytesIO(content)
    if suffix == ".csv":
        frame = pd.read_csv(source, dtype={"order_id": str}, nrows=MAX_UPLOAD_ROWS + 1)
    elif suffix == ".xlsx":
        with ZipFile(source) as workbook:
            if sum(i.file_size for i in workbook.infolist()) > 80 * 1024**2:
                raise ValueError("Workbook is too large.")
        source.seek(0)
        frame = pd.read_excel(source, dtype={"order_id": str}, nrows=MAX_UPLOAD_ROWS + 1)
    elif suffix == ".json":
        frame = pd.read_json(source, orient="records", dtype={"order_id": str})
    else:
        raise ValueError("Unsupported file format.")
    if not 0 < len(frame) <= MAX_UPLOAD_ROWS or len(frame.columns) > 100:
        raise ValueError("Invalid row or column count.")
    return frame


def reporting_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize the public reporting schema and discard all other columns."""
    if frame.empty or not frame.columns.is_unique or REQUIRED - set(frame.columns):
        raise ValueError("Missing sales fields or empty dataset.")
    if "currency" in frame and not frame.currency.dropna().astype(str).str.upper().eq("INR").all():
        raise ValueError("Only INR datasets are supported.")
    df = frame.loc[:, frame.columns.isin(COLUMNS)].copy()
    if pd.api.types.is_numeric_dtype(df["date"]):
        raise ValueError("Expected calendar dates.")
    df["date"] = pd.to_datetime(df["date"], errors="raise", format="ISO8601")
    if isinstance(df["date"].dtype, pd.DatetimeTZDtype):
        raise ValueError("Expected local calendar dates.")
    if df.date.isna().any() or df.order_id.isna().any():
        raise ValueError("Missing date or order identifier.")
    for name in ("amount", "quantity", "revenue"):
        if pd.api.types.is_bool_dtype(df[name]):
            raise ValueError("A boolean cannot represent a sales measure.")
        values = pd.to_numeric(df[name], errors="raise")
        if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid sales amounts or quantities.")
        df[name] = values
    for col in (
        "state",
        "category",
        "status",
        "order_id",
        "sku",
        "size",
        "city",
        "fulfilment",
        "sales_channel",
    ):
        values = (
            df[col].astype("string").str.strip()
            if col in df
            else pd.Series(pd.NA, index=df.index, dtype="string")
        )
        if values.str.len().gt(200).any() or (col == "order_id" and values.eq("").any()):
            raise ValueError("Invalid identifier or label length.")
        df[col] = values.fillna("Unknown").replace("", "Unknown")
    # Combine spelling variants caused only by case or spacing. Mapping aliases
    # such as state abbreviations requires an approved geographic reference.
    df["state"] = df["state"].str.replace(r"\s+", " ", regex=True).str.upper()
    df["year"], df["month"], df["quarter"] = df.date.dt.year, df.date.dt.month, df.date.dt.quarter
    df["month_name"] = df.date.dt.month_name()
    df["quarter_name"] = "Q" + df.quarter.astype(str)
    df["is_cancelled"] = df.status.str.contains("cancel", case=False)
    df["is_shipped"] = df.status.str.contains("shipped", case=False)
    if (df.is_cancelled & df.revenue.ne(0)).any():
        raise ValueError("Cancelled lines must have zero revenue.")
    if "is_b2b" in df:
        raw = df.is_b2b.astype("string").str.lower().str.strip()
        flag = raw.map({"true": True, "false": False, "1": True, "0": False})
        if (raw.notna() & flag.isna()).any():
            raise ValueError("Invalid B2B flag.")
        df["is_b2b"] = flag.astype("boolean")
    else:
        df["is_b2b"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df["estimated_profit"] = df.revenue * PROFIT_RATE
    df["unit_price"] = df.amount / df.quantity.where(df.quantity > 0)
    return df


class DataLayer:
    """Trusted ingest and dashboard queries are separate from the model SQL path."""

    def __init__(self, csv_path=None, db_path=None):
        if db_path not in (None, ":memory:"):
            raise ValueError("A session database must be in memory.")
        self.csv_path = str(csv_path or settings.data_path)
        self._lock = RLock()
        self.conn = duckdb.connect(
            ":memory:",
            config={
                "enable_external_access": False,
                "allow_unsigned_extensions": False,
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
                "python_enable_replacements": False,
                "threads": 2,
                "memory_limit": "512MB",
            },
        )
        self.version = 0
        self.excluded_rows = 0
        self._stats = None
        self.year_range = None
        self.schema_info = pd.DataFrame()
        self.load_file(self.csv_path)

    def load_file(self, file_path):
        """Server-side paths only. Failed reads leave the active snapshot untouched."""
        try:
            path = Path(file_path)
            if path.suffix.lower() == ".parquet":
                frame = pd.read_parquet(path)
            elif path.suffix.lower() == ".csv":
                frame = pd.read_csv(path, dtype={"order_id": str}, low_memory=False)
            else:
                frame = read_upload(path.read_bytes(), path.suffix.lower())
            return self.load_frame(frame)
        except Exception as exc:
            logger.warning("Dataset read failed (%s)", type(exc).__name__)
            return False

    def load_frame(self, frame):
        try:
            excluded = 0
            if "data_source" in frame:
                # The published mixed extract includes an unidentified international
                # line. Never assume its currency or invent a unique order ID.
                outside = (
                    frame.data_source.astype("string")
                    .str.strip()
                    .str.casefold()
                    .eq("international")
                    .fillna(False)
                )
                excluded = int(outside.sum())
                frame = frame.loc[~outside]
            clean = reporting_frame(frame)
            with self._lock:
                self.conn.register("staged_sales", clean)
                try:
                    self.conn.execute("BEGIN TRANSACTION")
                    self.conn.execute("CREATE OR REPLACE TABLE sales AS SELECT * FROM staged_sales")
                    schema = self.conn.execute("DESCRIBE sales").fetchdf()
                    years = self.conn.execute("SELECT min(year), max(year) FROM sales").fetchone()
                    self.conn.execute("COMMIT")
                except Exception:
                    self.conn.execute("ROLLBACK")
                    raise
                finally:
                    self.conn.unregister("staged_sales")
                self.schema_info, self.year_range = schema, years
                self._stats = None
                self.excluded_rows = excluded
                self.version += 1
            return True
        except Exception as exc:
            logger.warning("Snapshot rejected (%s)", type(exc).__name__)
            return False

    def execute_query(self, query: str) -> pd.DataFrame:
        """The sole execution path for generated SQL. Limit before materialization."""
        sql = checked_sql(query)
        with self._lock:
            timer = Timer(settings.sql_timeout_seconds, self.conn.interrupt)
            timer.daemon = True
            timer.start()
            try:
                result = self.conn.execute(
                    f"SELECT * FROM ({sql}) AS report LIMIT {MAX_ROWS + 1}"
                ).fetchdf()
                if len(result) > MAX_ROWS:
                    raise ValueError("Narrow the result before displaying it.")
                return result
            finally:
                timer.cancel()
                timer.join()

    def get_raw_data(self, limit=500):
        with self._lock:
            return self.conn.execute(
                "SELECT * EXCLUDE (order_id) FROM sales LIMIT ?", [max(0, min(500, int(limit)))]
            ).fetchdf()

    def dashboard_filter_options(self):
        """Enumerate dimensions from the active session snapshot."""
        with self._lock:
            dates = self.conn.execute("SELECT MIN(date), MAX(date) FROM sales").fetchone()
            return {
                "dates": [d.date().isoformat() for d in dates],
                "categories": [
                    row[0]
                    for row in self.conn.execute(
                        "SELECT DISTINCT category FROM sales ORDER BY category"
                    ).fetchall()
                ],
                "states": [
                    row[0]
                    for row in self.conn.execute(
                        "SELECT DISTINCT state FROM sales ORDER BY state"
                    ).fetchall()
                ],
            }

    def get_summary_stats(self, *, start_date=None, end_date=None, category=None, state=None):
        """Dashboard totals and ratios use distinct orders, including multi-line orders."""
        clauses, params = [], []
        for predicate, value in (
            ("CAST(date AS DATE) >= ?", start_date),
            ("CAST(date AS DATE) <= ?", end_date),
            ("category = ?", category),
            ("state = ?", state),
        ):
            if value is not None:
                clauses.append(predicate)
                params.append(value)
        scope = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            if not scope and self._stats is not None:
                return self._stats
            if not self.version:
                return {}
            row = self.conn.execute(
                """
                SELECT COUNT(DISTINCT order_id), SUM(revenue), SUM(estimated_profit),
                       SUM(amount) / COUNT(DISTINCT order_id), MIN(date), MAX(date),
                       COUNT(DISTINCT CASE WHEN is_cancelled THEN order_id END), COUNT(*),
                       COUNT(*) FILTER (WHERE status ILIKE '%returned%'),
                       COALESCE(SUM(revenue) FILTER (WHERE status ILIKE '%returned%'), 0)
                FROM sales
            """
                + scope,
                params,
            ).fetchone()
            stats = {
                "overall": {
                    "total_orders": row[0],
                    "total_revenue": round(row[1] or 0, 2),
                    "total_profit": round(row[2] or 0, 2),
                    "avg_order_value": round(row[3] or 0, 2),
                    "date_range": f"{row[4]:%Y-%m-%d} to {row[5]:%Y-%m-%d}"
                    if row[4]
                    else "No matching dates",
                    "cancelled_orders": row[6],
                    "rows": row[7],
                    "returned_lines": row[8],
                    "returned_revenue": round(row[9], 2),
                }
            }
            queries = {
                "top_states": """SELECT state, SUM(revenue) AS revenue, COUNT(DISTINCT order_id) AS orders
                                 FROM sales GROUP BY state ORDER BY revenue DESC, state LIMIT 10""",
                "by_category": """SELECT category, SUM(revenue) AS revenue, COUNT(DISTINCT order_id) AS orders
                                  FROM sales GROUP BY category ORDER BY revenue DESC, category LIMIT 100""",
                "monthly_trend": """SELECT year, month, SUM(revenue) AS revenue, SUM(estimated_profit) AS profit,
                                    COUNT(DISTINCT order_id) AS orders FROM sales GROUP BY year, month
                                    ORDER BY year, month""",
                "by_status": """SELECT status, COUNT(DISTINCT order_id) AS orders FROM sales
                                GROUP BY status ORDER BY orders DESC LIMIT 100""",
                "by_fulfillment": """SELECT CASE WHEN is_b2b THEN 'B2B' WHEN NOT is_b2b THEN 'B2C'
                                     ELSE 'Unknown' END AS method, SUM(revenue) AS revenue
                                     FROM sales GROUP BY method""",
            }
            for key, sql in queries.items():
                stats[key] = (
                    self.conn.execute(sql.replace("FROM sales", "FROM sales" + scope), params)
                    .fetchdf()
                    .to_dict("records")
                )
            if not scope:
                self._stats = stats
            return stats

    def get_schema_context(self):
        return "sales: " + ", ".join(sorted(COLUMNS))

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def revenue_note(totals):
    """Surface the source's treatment of returns without inventing a refund policy."""
    if not totals.get("returned_revenue"):
        return ""
    return (
        f"Reported revenue includes INR {totals['returned_revenue']:,.2f} across "
        f"{totals['returned_lines']:,} lines with a returned status. "
        "Confirm refunds with the source system before using this as net revenue."
    )


def get_data_layer():
    """The caller owns the connection. Never share it across Streamlit sessions."""
    return DataLayer()
