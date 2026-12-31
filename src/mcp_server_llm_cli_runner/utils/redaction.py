"""Redaction of personal data (email addresses) from text that leaves the server."""

import re

# No brackets: a redacted path inside "- [path:line]" must still parse.
REDACTED_EMAIL = "redacted-email"

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)+"
)


def redact_emails(text: str) -> str:
    """Replace every email address in ``text`` with ``[redacted-email]``."""
    return _EMAIL_RE.sub(REDACTED_EMAIL, text)
