"""Deletes the bot resolved itself, as opposed to words the user named."""

from contextvars import ContextVar
from typing import FrozenSet, Tuple

# (word, code) rows the bot found by code, e.g. the occupant in 「顶替 hzhr为豪横」.
bot_resolved_deletes: ContextVar[FrozenSet[Tuple[str, str]]] = ContextVar(
    "bot_resolved_deletes", default=frozenset(),
)
