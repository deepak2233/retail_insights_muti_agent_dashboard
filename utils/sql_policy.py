"""Allow a small, bounded DuckDB reporting dialect. Default to rejection."""

import re

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

MAX_ROWS = 500
MAX_SQL_CHARS = 4096
# Raw customer, postal and promotion fields never enter the reporting relation.
COLUMNS = frozenset(
    """
    order_id date year month quarter status fulfilment sales_channel category sku
    quantity amount state city is_b2b is_cancelled revenue estimated_profit
    is_shipped month_name quarter_name unit_price size
""".split()
)
NODES = frozenset(
    """
    select from table column identifier literal boolean null star alias distinct
    where group having order ordered limit paren eq neq gt gte lt lte between
    in like ilike is and or not neg add sub mul div mod case if coalesce nullif
    sum avg min max count round lower upper
""".split()
)
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,63}")


class QueryPolicyError(ValueError):
    """Safe, fixed messages may be sent back to the query planner."""


def checked_sql(sql: str) -> str:
    """Parse and re-emit only approved syntax, never the original text."""
    if not isinstance(sql, str) or not sql.strip() or len(sql) > MAX_SQL_CHARS:
        raise QueryPolicyError("Missing or oversized SQL.")
    try:
        statements = parse(sql, read="duckdb")
    except (SqlglotError, RecursionError, ValueError) as exc:
        raise QueryPolicyError("Invalid SQL syntax.") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise QueryPolicyError("Expected one SELECT statement.")
    query = statements[0]
    nodes = list(query.walk())
    if (
        len(nodes) > 200
        or len(query.expressions) > 12
        or any(node.key not in NODES or node.comments for node in nodes)
    ):
        raise QueryPolicyError("Unsupported SQL operation or query complexity.")
    tables = list(query.find_all(exp.Table))
    if (
        len(tables) != 1
        or not isinstance(tables[0].this, exp.Identifier)
        or tables[0].name.lower() != "sales"
        or tables[0].db
        or tables[0].catalog
        or len(list(query.find_all(exp.Select))) != 1
    ):
        raise QueryPolicyError("Use only the sales table without joins or subqueries.")
    if not any(projection.find(exp.AggFunc) for projection in query.expressions):
        raise QueryPolicyError("A reporting aggregate is required.")
    for projection in query.expressions:
        value = projection.this if isinstance(projection, exp.Alias) else projection
        if not isinstance(value, exp.Column) and not value.find(exp.AggFunc):
            raise QueryPolicyError("Select grouping columns or aggregate expressions.")
    for node in nodes:
        if isinstance(node, exp.Identifier) and not IDENTIFIER.fullmatch(node.name):
            raise QueryPolicyError("Use short alphanumeric identifiers.")
        if isinstance(node, exp.Star) and not isinstance(node.parent, exp.Count):
            raise QueryPolicyError("Only COUNT(*) may use a wildcard.")
        if isinstance(node, exp.Literal) and len(node.this) > 128:
            raise QueryPolicyError("Filter literal too long.")
    aliases = {field.alias.lower() for field in query.expressions if field.alias}
    for field in query.find_all(exp.Column):
        name = field.name.lower()
        if field.table and field.table.lower() != "sales":
            raise QueryPolicyError("Unexpected column qualifier.")
        if name not in COLUMNS and not (name in aliases and field.find_ancestor(exp.Order)):
            raise QueryPolicyError("Unknown column. Use the supplied reporting schema.")
        if name == "order_id" and not field.find_ancestor(exp.Count):
            raise QueryPolicyError("Order IDs may only be counted.")
    limit = query.args.get("limit")
    if limit is not None:
        value = limit.expression
        if (
            not isinstance(value, exp.Literal)
            or not value.is_int
            or not 1 <= int(value.this) <= MAX_ROWS
        ):
            raise QueryPolicyError(f"LIMIT must be an integer between 1 and {MAX_ROWS}.")
    return query.sql(dialect="duckdb", comments=False)
