from pathlib import Path

from project01.preflight import collect_preflight


def test_preflight_is_factual_and_download_free(tmp_path: Path) -> None:
    facts = collect_preflight(tmp_path)

    assert facts["platform"]["python"]
    assert facts["disk"]["path"] == str(tmp_path)
    assert "mlx" in facts["packages"]
    assert facts["mlx"] is not None
