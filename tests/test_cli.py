from hengseng.cli import _format_hit_rate


def test_hit_rate_formats_missing_naive_value_as_not_available() -> None:
    assert _format_hit_rate(None) == "n/a"
    assert _format_hit_rate(53.456) == "53.46%"
