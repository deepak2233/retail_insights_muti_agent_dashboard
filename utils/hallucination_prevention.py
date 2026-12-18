"""Check numeric claims against cells, without deriving new facts from grouped rows."""

import re
from decimal import Decimal, InvalidOperation

_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class FactExtractor:
    def extract_facts(self, df, query_intent=None):
        facts = []
        for col in df.select_dtypes(include="number"):
            for value in df[col].dropna().unique():
                facts.append({"column": col, "value": str(value)})
        return facts


def _without_labels(text):
    return re.sub(r"\bB2[BC]\b", "", text, flags=re.I)


def numeric_claims(text):
    text = _without_labels(text)
    values = []
    for match in _NUMBER.finditer(text):
        try:
            values.append(Decimal(match.group().rstrip(".,").replace(",", "")))
        except InvalidOperation:
            return [Decimal("NaN")]
    return values


def supported_numbers(text, facts):
    """Permit exact values and two-decimal display rounding, never a relative tolerance."""
    text = _without_labels(text)
    if re.search(r"\d\s*(?:k|m|b|cr|crores?|lakhs?|thousand|million|billion|bn)\b", text, re.I):
        return False
    allowed = {Decimal(str(f["value"])) for f in facts}
    allowed.update(Decimal(f"{v:.2f}") for v in tuple(allowed))
    return all(v in allowed for v in numeric_claims(text))
