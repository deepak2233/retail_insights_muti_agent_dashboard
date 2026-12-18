"""Application-level access policy for a single authorized group."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Access:
    subject: str
    can_upload: bool


def authorize(claims, allowed_emails, upload_emails):
    """Fail closed. A valid identity still needs a verified, allowed email."""

    def addresses(value):
        return {item.strip().casefold() for item in value.split(",") if item.strip()}

    email = str(claims.get("email", "")).strip().casefold()
    try:
        expires = float(claims.get("exp", 0))
    except (TypeError, ValueError):
        return None
    if not (
        claims.get("sub")
        and claims.get("email_verified") is True
        and math.isfinite(expires)
        and expires > time.time()
        and email in addresses(allowed_emails)
    ):
        return None
    return Access(str(claims["sub"]), email in addresses(upload_emails))
