from recsys.serving import assemble


def test_assemble_filters_before_cutoff_and_backfills() -> None:
    assert assemble(
        ["seen", "missing", "B", "B"],
        ["B", "C", "D"],
        catalog={"seen", "B", "C", "D"},
        seen={"seen"},
        k=2,
    ) == ["B", "C"]
