"""Versioned and intentionally narrow generated-SQL preprocessing."""

import re

import sqlglot

from project01.sql_safety import UnsafeSQL, validate_readonly_sql

POLICY_ID = "single-fence-v1"
_FENCE = re.compile(r"\A```(?:sqlite|sql)?[ \t]*\r?\n(?P<sql>.*?)\r?\n```[ \t]*\Z",
                    re.IGNORECASE | re.DOTALL)


def normalize_prediction(output: str) -> tuple[str, bool]:
    """Return validated SQL and whether the original format was bare SQL.

    Only one complete Markdown fence is allowed. The returned SQL still passes
    the existing read-only validator. No prose extraction or SQL repair occurs.
    """
    if not isinstance(output, str):
        raise UnsafeSQL("prediction must be text")
    text = output.strip()
    if text.startswith("```"):
        match = _FENCE.fullmatch(text)
        if not match:
            raise UnsafeSQL("output is not one complete SQL fence")
        candidate, bare = match.group("sql").strip(), False
    else:
        candidate, bare = text, True
    if not candidate or "```" in candidate or candidate.lower().startswith("sql:"):
        raise UnsafeSQL("empty, nested, mixed, or prefixed output")
    try:
        tokens = sqlglot.Tokenizer(dialect="sqlite").tokenize(candidate)
        if any(token.comments for token in tokens):
            raise UnsafeSQL("SQL comments are outside the output policy")
    except sqlglot.errors.SqlglotError as exc:
        raise UnsafeSQL("cannot tokenize SQL") from exc
    return validate_readonly_sql(candidate), bare
