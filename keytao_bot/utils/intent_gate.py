"""One policy point for the intent-guessing rules of the 2026-12-09 audit (G1–G13).

Each rule still computes its own verdict where it always did and hands it to
``intent_gate``. Today the gate applies that verdict unchanged and records
``[rule_usage] rule=<id> outcome=<veto|rewrite|pass>`` (never message text or
user ids, once per rule and outcome per turn). Later batches change policy here,
for example deferring a veto to a validated model result, instead of at every
rule site.

Write-safety guards (W1–W8) are deliberately never routed through this gate;
``WRITE_SAFETY_GUARDS`` only names them so the two families stay apart.
"""

from __future__ import annotations

import logging
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

from .observability import current_turn_id

try:
    from nonebot.log import logger as _logger
except Exception:  # pragma: no cover - plain-python tooling without NoneBot
    _logger = logging.getLogger(__name__)


INTENT_RULES = {
    "G1": "pending assent phrase judged a question, negation, framing, other action or extra content",
    "G2": "pending assent rejection reply",
    "G3": "a quote or question mark abandons a closed parse",
    "G4": "quoted spans blanked from the trusted mutation source",
    "G5": "lexical authorization decides whether the message commands a write",
    "G6": "tool policy requires a lexical execution verb",
    "G7": "multi-operation messages short-circuit before the model plan",
    "G8": "a released ticket forbids writes for the rest of the turn, unless a new write command voids it",
    "G9": "a deterministic fast-path answer outranks the model",
    "G10": "pre-model whitespace/和 word split becomes a word query",
    "G11": "a bare lexical sentence becomes a word query",
    "G12": "recode clause grammar vetoes a model replace result",
    "G13": "a model ticket answer must be restated by the regex parser",
}

RULE_IDS = frozenset({
    "G1.question", "G1.negation", "G1.framed", "G1.other_action", "G1.extra_content",
    "G2.assent_rejection",
    "G3.explicit_order_reorder", "G3.word_list_reorder", "G3.code_list_reorder",
    "G3.numbered_eviction", "G3.add_word_selector", "G3.multi_word_selection",
    "G3.quoted_draft_selection", "G3.pronunciation_correction", "G3.assent_quote",
    "G3.candidate_selection", "G3.positional_add", "G3.whole_entry_command",
    "G3.front_preference",
    "G4.trusted_mutation_source",
    "G5.message_authorizes_mutation", "G5.mutation_grammar_gap", "G5.interrogative",
    "G5.negative_modal",
    "G6.execution_verb", "G6.bridge_grammar_gap", "G6.orchestrator_verb",
    "G7.mixed_operations_early", "G7.mixed_operations",
    "G8.released_ticket_no_writes", "G8.new_write_replaces_ticket",
    "G9.fast_path_answer",
    "G10.split_word_query",
    "G11.bare_lexical_query",
    "G12.recode_clause", "G12.numbered_replacement",
    "G13.understood_answer_restated",
})

WRITE_SAFETY_GUARDS = {
    "W1": "sender owns the ticket and no write is in flight",
    "W2": "reply binds to this ticket's card (digest / message ids)",
    "W3": "codes and candidates come from the server snapshot",
    "W4": "preview, plan digest and CAS before every write",
    "W5": "pre-write snapshot for undo",
    "W6": "untrusted context (image, writes_allowed) forbids writes",
    "W7": "model words and codes must be grounded",
    "W8": "low commonness never displaces automatically",
}

OUTCOMES = frozenset({"veto", "rewrite", "pass"})


@dataclass(frozen=True)
class Decision:
    rule: str
    outcome: str

    @property
    def vetoed(self) -> bool:
        return self.outcome == "veto"

    @property
    def rewritten(self) -> bool:
        return self.outcome == "rewrite"


def intent_gate(message: Any, ticket: Any, llm_result: Any, *, rule: str, outcome: str) -> Decision:
    """Apply one G-rule verdict. ``message``, ``ticket`` and ``llm_result`` are the
    inputs later policy needs; today the rule's own ``outcome`` always stands."""
    if rule not in RULE_IDS or outcome not in OUTCOMES:
        raise ValueError(f"unregistered intent rule or outcome: {rule}/{outcome}")
    _record(rule, outcome)
    return Decision(rule, outcome)


def veto_on_match(rule: str, pattern: str, text: Any, *, ticket: Any = None, llm_result: Any = None) -> bool:
    """``re.search(pattern, text)`` as a gated veto; truthiness matches the bare search."""
    hit = re.search(pattern, text) is not None
    return intent_gate(text, ticket, llm_result, rule=rule, outcome="veto" if hit else "pass").vetoed


class GatedPattern:
    """A compiled regex whose ``search``/``match`` hits are gated vetoes.

    Returns the real match object (or None) exactly as the bare pattern would;
    every other attribute (``pattern``, ``flags``...) is the compiled pattern's.
    """

    def __init__(self, rule: str, compiled: "re.Pattern[str]") -> None:
        if rule not in RULE_IDS:
            raise ValueError(f"unregistered intent rule: {rule}")
        self._rule = rule
        self._compiled = compiled

    def _gated(self, string: Any, match: Optional["re.Match[str]"]) -> Optional["re.Match[str]"]:
        decision = intent_gate(string, None, None, rule=self._rule, outcome="veto" if match else "pass")
        return match if decision.vetoed else None

    def search(self, string: Any, *args: Any) -> Optional["re.Match[str]"]:
        return self._gated(string, self._compiled.search(string, *args))

    def match(self, string: Any, *args: Any) -> Optional["re.Match[str]"]:
        return self._gated(string, self._compiled.match(string, *args))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._compiled, name)


_SEEN_BY_TURN: "OrderedDict[str, set]" = OrderedDict()


def _record(rule: str, outcome: str) -> None:
    try:
        commands = sys.modules.get("keytao_bot.plugins.chat_commands")
        direct = getattr(commands, "_semantic_direct_words", None)
        if direct is not None and direct.get() is not None:
            return  # canonical model-command round trip, not the user's phrasing
        turn = current_turn_id()
        if turn != "-":
            seen = _SEEN_BY_TURN.get(turn)
            if seen is None:
                seen = _SEEN_BY_TURN[turn] = set()
                while len(_SEEN_BY_TURN) > 256:
                    _SEEN_BY_TURN.popitem(last=False)
            if (rule, outcome) in seen:
                return
            seen.add((rule, outcome))
        _logger.info(f"[rule_usage] rule={rule} outcome={outcome}")
    except Exception:
        pass


__all__ = [
    "Decision", "GatedPattern", "INTENT_RULES", "OUTCOMES", "RULE_IDS", "WRITE_SAFETY_GUARDS",
    "intent_gate", "veto_on_match",
]
