import pytest

from project01.prediction_format import normalize_prediction
from project01.sql_safety import UnsafeSQL


@pytest.mark.parametrize("text", [
    "SELECT 1", " SELECT 1; \n", "```\nSELECT 1\n```",
    "```sql\nSELECT 1\n```", "```sqlite\nSELECT 1\n```", "```SQLITE\r\nSELECT 1\r\n```",
])
def test_bare_or_exact_single_fence(text):
    sql, raw = normalize_prediction(text)
    assert sql == "SELECT 1"
    assert raw == (not text.strip().startswith("```"))


@pytest.mark.parametrize("text", [
    "Here is SQL:\n```sql\nSELECT 1\n```", "```sql\nSELECT 1\n```\nDone.",
    "```python\nSELECT 1\n```", "```sqlite\nSELECT 1", "SELECT 1\n```",
    "```sqlite\nSELECT 1\n```\n```sql\nSELECT 2\n```",
    "```sql\n```sqlite\nSELECT 1\n```\n```", "```sql\nSELECT 1; SELECT 2\n```",
    "SELECT 1; DROP TABLE t", "SQL: SELECT 1", "SELECT 1 -- commentary",
    "/* commentary */ SELECT 1", "```sql\nSELECT 1 /* explanation */\n```", "",
])
def test_reject_ambiguous_unsafe_and_commentary(text):
    with pytest.raises(UnsafeSQL):
        normalize_prediction(text)


def test_comment_markers_in_a_string_remain_sql():
    assert normalize_prediction("SELECT '-- is data'") == ("SELECT '-- is data'", True)
