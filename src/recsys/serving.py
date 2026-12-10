"""Shared serving policy: eligibility, seen exclusion, deduplication and fallback."""

from collections.abc import Container, Iterable
from itertools import chain


def assemble(
    primary: Iterable[str],
    fallback: Iterable[str],
    *,
    catalog: Container[str],
    seen: Container[str],
    k: int,
) -> list[str]:
    if k < 0:
        raise ValueError("k must be non-negative")
    chosen: dict[str, None] = {}
    if k:
        for item in chain(primary, fallback):
            if item in catalog and item not in seen:
                chosen[item] = None
                if len(chosen) == k:
                    break
    return list(chosen)
