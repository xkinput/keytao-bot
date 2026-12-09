"""Schema v2 operation plans and the ticket-fact validator (B1: shadow mode only).

v2 is a superset of the v1 semantic-parse object: one model call returns the v1
fields existing routing reads plus ``speech_act``, ``operations`` and
``needs_confirmation``. In B1 nothing executes from v2; ``decide`` only reports
what v2 + ``validate_against_ticket`` would do so it can be compared with the
real turn. W1–W8 stay where they are; G8 stays a fixed veto here too.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

SPEECH_ACTS = ("direct_instruction", "question", "negated", "reported_or_quoted", "chat")
DISPLACE = ("shift", "replace", "none")
# semantic_parser.OP_ENUM without "other": v2 lists every operation instead.
PLAN_OPS = (
    "query", "chat", "help", "add", "select_candidate", "confirm", "cancel", "pending_recode",
    "swap", "delete", "recode", "reorder", "move", "batch_replace", "draft_view", "draft_submit",
    "draft_recall", "draft_clear", "draft_keep_only", "operation_recall", "clear_history",
)
WRITE_OPS = frozenset({
    "add", "select_candidate", "confirm", "pending_recode", "swap", "delete", "recode", "reorder",
    "move", "batch_replace", "draft_submit", "draft_recall", "draft_clear", "draft_keep_only",
})
TICKET_OPS = frozenset({"select_candidate", "confirm", "pending_recode", "cancel"})
V2_KEYS = ("speech_act", "operations", "needs_confirmation")
_FRAME_OF_SPEECH_ACT = {
    "direct_instruction": "direct", "question": "question", "negated": "negated",
    "reported_or_quoted": "reported", "chat": "none",
}
_CODE_RE = re.compile(r"[a-z]{1,12}")
_CHINESE_NUMERALS = "一二三四五六七八九十"
MAX_OPERATIONS = 20

PROMPT_ADDENDUM = """
Report the object by calling report_interpretation; its arguments are this one JSON object.
Besides the fields above, always fill speech_act, operations and needs_confirmation. They never change the fields above.
speech_act: direct_instruction (the sender asks the bot to act now), question, negated,
reported_or_quoted (the sender relays someone else's words or forwards a command), or chat.
Quote marks that only delimit a literal word do not make a message reported_or_quoted.
operations: every requested operation in the user's order, one item per operation, [] for chat or help with no task.
Each item: op (one of the op values, never other); word (the literal word it acts on, else null);
code (a lowercase code the user wrote, else null); candidate_index (the 1-based card number the user said, else null;
never compute it); displace (shift for 顺延/往后挪, replace for 顶替/挤掉, else none); displaced_word (the current
occupant the user named, else null); submit_after (true only for an explicit 并提交).
For an answer to the sender's OWN live ticket, word may be the ticket word, and code stays null when candidate_index names it.
For swap, word and displaced_word are the two entries.
Example on the ticket for 秋雨: 加入2，顺延“春风” -> speech_act direct_instruction, refers_to_pending true, operations
[{"op":"select_candidate","word":"秋雨","code":null,"candidate_index":2,"displace":"shift","displaced_word":"春风","submit_after":false}].
Example: 先删词“甲壳”，然后加词“乙烯” -> operations [{"op":"delete","word":"甲壳",...}, {"op":"add","word":"乙烯",...}].
needs_confirmation: true when the plan should be shown to the user before any write.
"""


def interpretation_schema(op_enum: Sequence[str], frame_enum: Sequence[str]) -> Dict[str, Any]:
    """JSON schema of the whole v2 object: the v1 fields plus the v2 fields."""
    nullable_string = {"type": ["string", "null"]}
    operation = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": list(PLAN_OPS)},
            "word": nullable_string,
            "code": nullable_string,
            "candidate_index": {"type": ["integer", "null"], "minimum": 1},
            "displace": {"type": "string", "enum": list(DISPLACE)},
            "displaced_word": nullable_string,
            "submit_after": {"type": "boolean"},
        },
        "required": ["op", "word", "code", "candidate_index", "displace", "displaced_word", "submit_after"],
        "additionalProperties": False,
    }
    properties = {
        "op": {"type": "string", "enum": sorted(op_enum)},
        "operands": {"type": "array", "items": {"type": "string"}},
        "codes": {"type": "array", "items": {"type": "string"}},
        "code_selector": {"type": "string"},
        "submit_after": {"type": "boolean"},
        "refers_to_pending": {"type": "boolean"},
        "frame": {"type": "string", "enum": sorted(frame_enum)},
        "confidence": {"type": "string", "enum": ["high", "low"]},
        "note": {"type": "string"},
        "relation": {"type": "string"},
        "speech_act": {"type": "string", "enum": list(SPEECH_ACTS)},
        "operations": {"type": "array", "items": operation, "maxItems": MAX_OPERATIONS},
        "needs_confirmation": {"type": "boolean"},
    }
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


@dataclass(frozen=True)
class PlanOp:
    op: str
    word: Optional[str] = None
    code: Optional[str] = None
    candidate_index: Optional[int] = None
    displace: str = "none"
    displaced_word: Optional[str] = None
    submit_after: bool = False


@dataclass(frozen=True)
class IntentPlan:
    speech_act: str
    refers_to_pending: bool
    needs_confirmation: bool
    operations: Tuple[PlanOp, ...]


def _optional_text(value: Any) -> Tuple[bool, Optional[str]]:
    if value is None:
        return True, None
    if isinstance(value, str) and value.strip():
        return True, value.strip()
    return False, None


def plan_from_raw(raw: Any) -> Tuple[Optional[IntentPlan], str]:
    """Strictly read the v2 fields; any shape error rejects the whole plan."""
    if not isinstance(raw, Mapping):
        return None, "not_object"
    missing = [key for key in (*V2_KEYS, "refers_to_pending") if key not in raw]
    if missing:
        return None, "missing:" + ",".join(missing)
    if raw["speech_act"] not in SPEECH_ACTS:
        return None, "invalid_speech_act"
    if not isinstance(raw["refers_to_pending"], bool) or not isinstance(raw["needs_confirmation"], bool):
        return None, "invalid_boolean"
    items = raw["operations"]
    if not isinstance(items, list) or len(items) > MAX_OPERATIONS:
        return None, "invalid_operations"
    operations = []
    for item in items:
        if not isinstance(item, Mapping) or item.get("op") not in PLAN_OPS:
            return None, "invalid_operation"
        ok_word, word = _optional_text(item.get("word"))
        ok_displaced, displaced = _optional_text(item.get("displaced_word"))
        ok_code, code = _optional_text(item.get("code"))
        index = item.get("candidate_index")
        displace = item.get("displace", "none")
        submit_after = item.get("submit_after", False)
        if not (ok_word and ok_displaced and ok_code):
            return None, "invalid_operation_text"
        if code is not None:
            code = code.lower()
            if not _CODE_RE.fullmatch(code):
                return None, "invalid_code"
        if index is not None and (isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= 99):
            return None, "invalid_candidate_index"
        if displace not in DISPLACE or not isinstance(submit_after, bool):
            return None, "invalid_operation_field"
        operations.append(PlanOp(item["op"], word, code, index, displace, displaced, submit_after))
    return IntentPlan(raw["speech_act"], raw["refers_to_pending"], raw["needs_confirmation"], tuple(operations)), ""


def v1_from_plan(plan: IntentPlan) -> Dict[str, Any]:
    """Derive v1 fields when the model returned only the v2 part."""
    ops = plan.operations
    op = ops[0].op if len(ops) == 1 else ("other" if ops else "chat")
    frame = "none" if op in {"query", "chat", "help"} else _FRAME_OF_SPEECH_ACT[plan.speech_act]
    return {
        "op": op,
        "operands": [item.word for item in ops if item.word],
        "codes": [item.code for item in ops if item.code],
        "code_selector": "",
        "submit_after": any(item.submit_after for item in ops),
        "refers_to_pending": plan.refers_to_pending,
        "frame": frame,
        "confidence": "low",
        "note": "derived_from_v2",
        "relation": "",
    }


def split_v2_object(full: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[IntentPlan], str]:
    """One model object -> (v1 object for existing routing, v2 plan, plan error).

    Routing sees exactly what a v1 reply would carry: every key except the v2 ones,
    including the ``{"answer": {...}}`` wrapper the v1 path already accepts.
    """
    inner = full.get("answer") if set(full) - {"_model"} == {"answer"} else full
    plan, error = plan_from_raw(inner)
    v1 = {key: value for key, value in full.items() if key not in V2_KEYS}
    if isinstance(inner, Mapping) and inner is not full:
        v1["answer"] = {key: value for key, value in inner.items() if key not in V2_KEYS}
    elif "op" not in v1 and plan is not None:
        v1.update(v1_from_plan(plan))
    return v1, plan, error


# --- ticket facts and the validator -------------------------------------------------


@dataclass(frozen=True)
class TicketFacts:
    words: frozenset
    codes: frozenset
    candidates: Tuple[str, ...] = ()
    occupants: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    recommended: Optional[str] = None


def ticket_facts(state: Any) -> Optional[TicketFacts]:
    """Structured facts of a live ticket; display prose is never a fact."""
    if state is None:
        return None
    from .semantic_parser import _pending_values

    words, codes = _pending_values(state)

    def codes_of(values):
        return [
            value[0] for value in values or ()
            if isinstance(value, (list, tuple)) and value
            and isinstance(value[0], str) and _CODE_RE.fullmatch(value[0])
        ]

    # Card numbers are positions in the displayed list; they are a fact only when the
    # structured server snapshot backs that exact list (same rule as positional adds).
    candidates = codes_of(getattr(state, "server_candidates", None))
    if candidates != codes_of(getattr(state, "candidates", None)):
        candidates = []
    raw_occupants = getattr(state, "server_occupied_words", None) or {}
    occupants = {
        code: tuple(word for word in holders if isinstance(word, str))
        for code, holders in raw_occupants.items()
        if isinstance(code, str) and isinstance(holders, (list, tuple))
    } if isinstance(raw_occupants, Mapping) else {}
    recommended = getattr(state, "recommended_code", None)
    return TicketFacts(
        words=frozenset(words), codes=frozenset(codes),
        candidates=tuple(candidates), occupants=occupants,
        recommended=recommended if isinstance(recommended, str) else None,
    )


@dataclass(frozen=True)
class ResolvedOp:
    op: str
    word: Optional[str]
    code: Optional[str]
    displace: str
    displaced_word: Optional[str]
    submit_after: bool


@dataclass(frozen=True)
class TicketCheck:
    ok: bool
    reason: str = ""
    ops: Tuple[ResolvedOp, ...] = ()


def _code_in_message(code: str, message: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(code)}(?![a-z])", message.lower()) is not None


def _number_in_message(index: int, message: str) -> bool:
    if re.search(rf"(?<!\d){index}(?!\d)", message):
        return True
    return index <= len(_CHINESE_NUMERALS) and _CHINESE_NUMERALS[index - 1] in message


def validate_against_ticket(ops: Sequence[PlanOp], ticket: Any, message: str) -> TicketCheck:
    """Every word and code must be literal in the message or equal a ticket fact.

    Ticket facts: the ticket's own words and codes, the code at a candidate index the
    message names, and the code whose current occupant is the displaced word.
    """
    facts = ticket_facts(ticket)

    def fail(reason: str) -> TicketCheck:
        return TicketCheck(False, reason)

    resolved = []
    for item in ops:
        if item.op in TICKET_OPS and facts is None:
            return fail("no_ticket")
        word = item.word
        if word is None and item.op in TICKET_OPS and facts is not None and len(facts.words) == 1:
            word = next(iter(facts.words))
        if item.op in TICKET_OPS and word is not None and word not in facts.words:
            return fail("word_not_on_ticket")
        if word is not None and word not in message and not (facts is not None and word in facts.words):
            return fail("word_not_grounded")
        index_code = None
        if item.candidate_index is not None:
            if facts is None or not facts.candidates:
                return fail("index_without_candidates")
            if not item.candidate_index <= len(facts.candidates):
                return fail("index_out_of_range")
            if not _number_in_message(item.candidate_index, message):
                return fail("index_not_in_message")
            index_code = facts.candidates[item.candidate_index - 1]
        if item.code is not None and index_code is not None and item.code != index_code:
            return fail("index_code_mismatch")
        code = item.code or index_code
        occupant_code = None
        displaced = item.displaced_word
        if item.displace != "none" and displaced is None:
            return fail("displace_without_word")
        if displaced is not None:
            if facts is not None and facts.occupants:
                holders = [held for held, words in facts.occupants.items() if displaced in words]
                if code is None and len(holders) == 1:
                    code = occupant_code = holders[0]
                elif code in holders:
                    occupant_code = code
                else:
                    return fail("displaced_word_not_occupant")
            elif displaced not in message:
                return fail("word_not_grounded")
        if code is not None and not (
            _code_in_message(code, message)
            or code == index_code
            or code == occupant_code
            # Plain assent takes the card's recommendation; confirm takes the staged code.
            or (item.op in {"select_candidate", "confirm"} and facts is not None and code == facts.recommended)
            or (item.op == "confirm" and facts is not None and code in facts.codes)
        ):
            return fail("code_not_grounded")
        resolved.append(ResolvedOp(item.op, word, code, item.displace, displaced, item.submit_after))
    return TicketCheck(True, "", tuple(resolved))


# --- shadow decision ----------------------------------------------------------------

CATEGORIES = ("write", "reject", "cancel", "answer", "unavailable", "unparsed")


@dataclass(frozen=True)
class ShadowDecision:
    category: str
    reason: str = ""
    ops: Tuple[ResolvedOp, ...] = ()


def decide(
    plan: Optional[IntentPlan], *, ticket: Any, message: str,
    sender_is_owner: bool, reply_bound: bool, ticket_released: bool, plan_error: str = "",
) -> ShadowDecision:
    """What v2 + the validator would do with this turn; nothing here executes."""
    if plan is None:
        return ShadowDecision("unparsed", plan_error or "no_plan")
    ops = plan.operations
    writes = [item for item in ops if item.op in WRITE_OPS]
    uses_ticket = plan.refers_to_pending or any(item.op in TICKET_OPS for item in ops)
    if uses_ticket and (writes or any(item.op == "cancel" for item in ops)):
        if ticket is None:
            return ShadowDecision("reject", "no_ticket")
        if not sender_is_owner:  # W1
            return ShadowDecision("reject", "not_owner")
        if not reply_bound:  # W2
            return ShadowDecision("reject", "unbound_reply")
    if not writes:
        if any(item.op == "cancel" for item in ops) and plan.speech_act == "direct_instruction":
            return ShadowDecision("cancel")
        return ShadowDecision("answer")
    if plan.speech_act != "direct_instruction":
        return ShadowDecision("reject", f"speech_act:{plan.speech_act}")
    if ticket_released:  # G8: a released ticket keeps the whole turn write-free
        return ShadowDecision("reject", "released_ticket")
    check = validate_against_ticket(ops, ticket if uses_ticket else None, message)
    if not check.ok:
        return ShadowDecision("reject", check.reason)
    return ShadowDecision("write", "", check.ops)


def shadow_log_line(decision: ShadowDecision, actual: str) -> str:
    """Categories and fixed reason tokens only: never message text or user ids."""
    line = (
        f"[intent_v2_shadow] agree={int(decision.category == actual)} "
        f"v2={decision.category} actual={actual}"
    )
    return line + (f" reason={decision.reason}" if decision.reason else "")
