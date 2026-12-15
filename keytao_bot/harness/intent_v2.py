"""Schema v2 operation plans and the ticket-fact validator (B1/B2: shadow mode only).

v2 is a superset of the v1 semantic-parse object: one model call returns the v1
fields existing routing reads plus ``speech_act`` and (for write/ticket turns)
``operations``. Nothing executes from v2 yet; ``decide`` only reports what v2 +
``validate_against_ticket`` would do so it can be compared with the real turn.
W1–W8 stay where they are; G8 stays a fixed veto here too.
"""

import re
import unicodedata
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
QUERY_MODES = ("", "lookup", "discovery", "explain")
WRITE_OPS = frozenset({
    "add", "select_candidate", "confirm", "pending_recode", "swap", "delete", "recode", "reorder",
    "move", "batch_replace", "draft_submit", "draft_recall", "draft_clear", "draft_keep_only",
})
TICKET_OPS = frozenset({"select_candidate", "confirm", "pending_recode", "cancel"})
V2_KEYS = ("speech_act", "operations")
_V2_STRIP_KEYS = ("speech_act", "operations", "needs_confirmation")
_READ_ONLY_OPS = frozenset({"query", "chat", "help", "draft_view", "operation_recall", "clear_history"})
_FRAME_OF_SPEECH_ACT = {
    "direct_instruction": "direct", "question": "question", "negated": "negated",
    "reported_or_quoted": "reported", "chat": "none",
}
_CODE_RE = re.compile(r"[a-z]{1,12}")
MAX_OPERATIONS = 20
# Every value a write acts on is grounded by a message substring the model cites, or by a ticket fact.
EVIDENCE_KEYS = ("word", "code", "candidate_index", "displaced_word")
# Operands each write needs, as alternatives (any one complete group suffices); unlisted ops act
# on the live ticket or draft and need none.
REQUIRED_OPERANDS = {
    "add": (("word",),),
    "delete": (("word",),),
    "batch_replace": (("word",),),
    "draft_keep_only": (("word",),),
    "recode": (("word", "code"), ("word", "displaced_word")),
    "move": (("word", "code"),),
    "swap": (("word", "displaced_word"),),
    "reorder": (("word",), ("code",)),
    "select_candidate": (("word",), ("code",), ("candidate_index",)),
    "pending_recode": (("code",),),
}
# Standalone card-number expressions only: 第N(个), 选/换/加入 + digits, N号. A bare number counts
# only when it is the whole message. Numerals inside words (一下, 二手, 第一次) never match.
_CARD_NUMBER = r"[1-9][0-9]?|[一二两三四五六七八九十]"
_CARD_UNITS = ("个", "号", "项", "条", "位")
_MINUS_SIGNS = ("-", "－", "−")
_TRAILING_PARTICLES = "吧啊呀哈"
_ORDINAL_EVIDENCE_RE = re.compile(
    rf"(?:选|换|加入|要)?\s*第\s*(?P<nth>{_CARD_NUMBER})\s*(?P<nth_unit>{'|'.join(_CARD_UNITS)})?"
    rf"|(?:选|换|加入|要)\s*(?P<verb>[1-9][0-9]?)\s*号?"
    rf"|(?P<numbered>{_CARD_NUMBER})\s*号"
)
_QUOTE_PAIRS = {
    "「": "」",
    "“": "”",
    '"': '"',
    "'": "'",
    "『": "』",
    "‘": "’",
    "【": "】",
    "《": "》",
}
_OPEN_QUOTE_CHARS = "".join(_QUOTE_PAIRS)

PROMPT_ADDENDUM = """
Call report_interpretation with one JSON object.
Keep v1 fields per rules above (query/chat/help: frame="none"; select/confirm: frame="direct").
Add speech_act (direct_instruction|question|negated|reported_or_quoted|chat; literal word quotes != reported_or_quoted).
Output operations only for write/ticket ops (omit for query/chat/help).
Item: op (!=other), non-null word, code, candidate_index (explicit 1-based number; never invent), displace (shift|replace|none), displaced_word, submit_after, evidence (non-null exact message substrings only).
No-number 加入 -> select_candidate, candidate_index=null, code=null.
Recode: code=new code; evidence.code=new code token only.
Swap: word & displaced_word are the two words.
Ex (ticket 秋雨, "加入2，顺延“春风”"): [{"op":"select_candidate","word":"秋雨","candidate_index":2,"displace":"shift","displaced_word":"春风","evidence":{"candidate_index":"加入2","displaced_word":"春风"}}]
"""


def interpretation_schema(op_enum: Sequence[str], frame_enum: Sequence[str]) -> Dict[str, Any]:
    """JSON schema of the whole v2 object: the v1 fields plus compact v2 fields."""
    from .family_order import EDIT_ARITY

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
            "evidence": {
                "type": "object", "properties": {key: nullable_string for key in EVIDENCE_KEYS},
                "additionalProperties": False,
            },
        },
        "required": ["op"],
        "additionalProperties": False,
    }
    properties = {
        "op": {"type": "string", "enum": sorted(op_enum)},
        "operands": {"type": "array", "items": {"type": "string"}},
        "removed_words": {"type": "array", "items": {"type": "string"}},
        "edits": {"type": "array", "maxItems": 20, "items": {
            "type": "object", "required": ["action", "refs", "text"], "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(EDIT_ARITY)},
                "refs": {"type": "array", "items": {"type": "string"}},
                "text": {"type": "string"},
                "cue": {"type": "string"},
            },
        }},
        "codes": {"type": "array", "items": {"type": "string"}},
        "code_selector": {"type": "string"},
        "code_scope": {"type": "string", "enum": ["", "prefix", "extensions"]},
        "scope_text": {"type": "string"},
        "target_ref": {"type": "string", "enum": ["", "previous_entry", "unclear"]},
        "query_mode": {"type": "string", "enum": list(QUERY_MODES)},
        "submit_after": {"type": "boolean"},
        "refers_to_pending": {"type": "boolean"},
        "frame": {"type": "string", "enum": sorted(frame_enum)},
        "confidence": {"type": "string", "enum": ["high", "low"]},
        "note": {"type": "string"},
        "relation": {"type": "string"},
        "speech_act": {"type": "string", "enum": list(SPEECH_ACTS)},
        "operations": {"type": "array", "items": operation, "maxItems": MAX_OPERATIONS},
    }
    required = [key for key in properties if key != "operations"]
    return {
        "type": "object", "properties": properties,
        "required": required, "additionalProperties": False,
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
    # Message substrings the model cites, keyed by EVIDENCE_KEYS; absent means "not cited".
    evidence: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class IntentPlan:
    speech_act: str
    refers_to_pending: bool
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
    missing = [key for key in ("speech_act", "refers_to_pending") if key not in raw]
    read_only_omission = raw.get("op") in _READ_ONLY_OPS
    if "operations" not in raw and not read_only_omission:
        missing.append("operations")
    if missing:
        return None, "missing:" + ",".join(missing)
    if raw["speech_act"] not in SPEECH_ACTS:
        return None, "invalid_speech_act"
    if not isinstance(raw["refers_to_pending"], bool):
        return None, "invalid_boolean"
    if "needs_confirmation" in raw and not isinstance(raw["needs_confirmation"], bool):
        return None, "invalid_boolean"
    items = raw.get("operations", [])
    if items is None:
        if read_only_omission:
            items = []
        else:
            return None, "invalid_operations"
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
        cited = item.get("evidence") or {}
        if not isinstance(cited, Mapping) or any(
            not (cited.get(key) is None or isinstance(cited.get(key), str)) for key in EVIDENCE_KEYS
        ):
            return None, "invalid_evidence"
        evidence = {key: cited[key] for key in EVIDENCE_KEYS if isinstance(cited.get(key), str) and cited[key].strip()}
        operations.append(PlanOp(item["op"], word, code, index, displace, displaced, submit_after, evidence))
    return IntentPlan(raw["speech_act"], raw["refers_to_pending"], tuple(operations)), ""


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
    v1 = {key: value for key, value in full.items() if key not in _V2_STRIP_KEYS}
    if isinstance(inner, Mapping) and inner is not full:
        v1["answer"] = {key: value for key, value in inner.items() if key not in _V2_STRIP_KEYS}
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
    is_candidate_card: bool = False
    authorizes_write: bool = False
    snapshot_consistent: bool = True


def ticket_facts(state: Any) -> Optional[TicketFacts]:
    """Structured facts of a live ticket; display prose is never a fact."""
    if state is None:
        return None
    from .semantic_parser import _pending_values
    from .state import (
        PendingAddWord,
        PendingAdvertisedWordSets,
        PendingToolConfirm,
        PendingTrustedWordRecord,
        pending_duplicate_confirmation_is_complete,
        server_warning_ticket_is_complete,
    )

    words, codes = _pending_values(state)

    def candidate_entries(values, *, require_bool: bool):
        if not isinstance(values, (list, tuple)):
            return None
        entries = []
        seen = set()
        for value in values:
            if not isinstance(value, (list, tuple)) or not value:
                return None
            code = value[0]
            if not isinstance(code, str) or not _CODE_RE.fullmatch(code) or code in seen:
                return None
            if require_bool or len(value) >= 2:
                if len(value) != 2 or not isinstance(value[1], bool):
                    return None
                occupied = value[1]
            else:
                occupied = None
            seen.add(code)
            entries.append((code, occupied))
        return tuple(entries)

    is_non_authorizing = (
        isinstance(state, (PendingTrustedWordRecord, PendingAdvertisedWordSets))
        or hasattr(state, "record_digest")
        or hasattr(state, "snapshots")
    )
    fn_name = getattr(state, "function_name", None)
    state_args = getattr(state, "args", None)
    is_tool_confirm = (
        not is_non_authorizing
        and (
            isinstance(state, PendingToolConfirm)
            or (isinstance(fn_name, str) and bool(fn_name.strip()) and isinstance(state_args, dict))
        )
    )
    is_candidate_card = (
        not is_non_authorizing
        and not is_tool_confirm
        and (
            isinstance(state, PendingAddWord)
            or any(hasattr(state, attr) for attr in ("candidates", "server_candidates", "recommended_code"))
        )
    )

    candidates: Tuple[str, ...] = ()
    recommended: Optional[str] = None
    snapshot_consistent = True
    authorizes_write = False

    if is_candidate_card:
        # Card identity, candidate occupancy flags, and server snapshot must match state.py rules.
        card_word = getattr(state, "word", None)
        require_bool = isinstance(state, PendingAddWord)
        raw_displayed = getattr(state, "candidates", None)
        raw_server = getattr(state, "server_candidates", None)
        displayed = candidate_entries(raw_displayed if raw_displayed is not None else (), require_bool=require_bool)
        server = candidate_entries(raw_server if raw_server is not None else (), require_bool=require_bool)
        snapshot_consistent = (
            isinstance(card_word, str)
            and bool(card_word.strip())
            and displayed is not None
            and server is not None
            and displayed == server
        )
        candidates = tuple(code for code, _occupied in server) if snapshot_consistent and server is not None else ()
        raw_recommended = getattr(state, "recommended_code", None)
        if raw_recommended in (None, ""):
            recommended = None
        elif (
            snapshot_consistent
            and isinstance(raw_recommended, str)
            and _CODE_RE.fullmatch(raw_recommended)
            and raw_recommended in candidates
        ):
            recommended = raw_recommended
        else:
            snapshot_consistent = False
            recommended = None
        authorizes_write = snapshot_consistent and bool(candidates)
    elif is_tool_confirm:
        source = getattr(state, "confirmation_source", "local_preview")
        if (
            not isinstance(fn_name, str)
            or not fn_name.strip()
            or not isinstance(state_args, dict)
            or source not in {"local_preview", "server_warning"}
        ):
            snapshot_consistent = False
            authorizes_write = False
        else:
            confirm_state = (
                state
                if isinstance(state, PendingToolConfirm)
                else PendingToolConfirm(function_name=fn_name, args=state_args, confirmation_source=source)
            )
            if source == "server_warning":
                snapshot_consistent = server_warning_ticket_is_complete(confirm_state)
                authorizes_write = snapshot_consistent
            elif state_args.get("_pending_submitted_confirmed") is True:
                snapshot_consistent = pending_duplicate_confirmation_is_complete(confirm_state)
                authorizes_write = snapshot_consistent
            else:
                snapshot_consistent = True
                authorizes_write = True

    raw_occupants = getattr(state, "server_occupied_words", None) or {}
    occupants = (
        {
            code: tuple(word for word in holders if isinstance(word, str))
            for code, holders in raw_occupants.items()
            if isinstance(code, str) and isinstance(holders, (list, tuple))
        }
        if snapshot_consistent and authorizes_write and isinstance(raw_occupants, Mapping)
        else {}
    )
    return TicketFacts(
        words=frozenset(words), codes=frozenset(codes),
        candidates=candidates, occupants=occupants, recommended=recommended,
        is_candidate_card=is_candidate_card,
        authorizes_write=authorizes_write,
        snapshot_consistent=snapshot_consistent,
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


_FULLWIDTH_TABLE = str.maketrans(
    {code: chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)} | {0x3000: " "}
)
_OTHER_MENTION_RE = re.compile(r"^\s*@\s*\S+")
_EXTRA_NEGATION_RE = re.compile(r"(?:甭|勿|没|未|跳过|排除|放弃)")
_ABORT_EXTRA_RE = re.compile(r"(?:放弃)")
_CLAUSE_SPLIT_RE = re.compile(r"[，,。.!！?？;；\n]+")
_NO_DISPLACE_CLAUSE_RE = re.compile(
    r"^(?:先|暂|暂时)?(?:不用|不要|别|无需|不必)顺延"
    r"(?:(?:其他|原|已有|现有|后面|后续)(?:的)?词?|它)?[了吧啊呀哈]*$"
)
_REJECTED_NUMBER_CLAUSE_RE = re.compile(
    rf"^(?:先|暂|暂时)?(?:不要|别|不选|不用)\s*(?:选|换|加入|要)?\s*(?:第\s*)?(?P<num>{_CARD_NUMBER})\s*(?:{'|'.join(_CARD_UNITS)})?$"
)
_PRAISE_CLAUSE_RE = re.compile(r"^不错[啊呀吧哈]*$")


def _normalize_fullwidth(text: str) -> str:
    """Convert fullwidth ASCII/space only; never fold superscripts, subscripts or fractions."""
    return text.translate(_FULLWIDTH_TABLE)


def _bot_self_mention_names() -> Tuple[str, ...]:
    """Complete bot trigger/nickname strings reused from chat_routing config."""
    from ..plugins.chat_routing import (
        GROUP_TRIGGER_KEYWORD_ANY,
        GROUP_TRIGGER_KEYWORD_START,
        config,
    )

    nicknames = getattr(config, "nickname", ()) or ()
    if isinstance(nicknames, str):
        nicknames = (nicknames,)
    names = {GROUP_TRIGGER_KEYWORD_ANY, GROUP_TRIGGER_KEYWORD_START}
    names.update(_normalize_fullwidth(str(name)).strip() for name in nicknames if str(name).strip())
    return tuple(sorted(names, key=len, reverse=True))


def _normalize_message(message: str) -> str:
    """Fullwidth-normalize and strip only complete bot self-mentions with explicit boundaries."""
    from ..plugins.chat_routing import GROUP_TRIGGER_KEYWORD_ANY

    text = _normalize_fullwidth(message).strip()
    pattern = "|".join(re.escape(name) for name in _bot_self_mention_names())
    mention_re = re.compile(rf"^(?:\s*@\s*(?:{pattern})(?:[\s:,，：]+|$))+")
    bare_re = re.compile(rf"^(?:\s*{re.escape(GROUP_TRIGGER_KEYWORD_ANY)}[\s:,，：]+)+")
    while text:
        updated = mention_re.sub("", text).strip()
        updated = bare_re.sub("", updated).strip()
        if updated == text:
            break
        text = updated
    return text


def _normalize_evidence(evidence: Optional[str]) -> Optional[str]:
    return _normalize_fullwidth(evidence) if isinstance(evidence, str) else None


def _has_other_user_mention(norm_message: str) -> bool:
    return _OTHER_MENTION_RE.match(norm_message) is not None


def _clause_at(message: str, start: int, end: int) -> str:
    left = max((message.rfind(sep, 0, start) for sep in "，,。.!！?？;；\n"), default=-1) + 1
    right_hits = [pos for sep in "，,。.!！?？;；\n" if (pos := message.find(sep, end)) != -1]
    right = min(right_hits) if right_hits else len(message)
    return message[left:right]


def _has_abort(text: str) -> bool:
    from .authorization_grammar import _ABORT_RE

    return _ABORT_RE.search(text) is not None or _ABORT_EXTRA_RE.search(text) is not None


def _has_negative_modal(text: str) -> bool:
    from .authorization_grammar import _NEGATIVE_MODAL_RE

    return (
        _NEGATIVE_MODAL_RE.search(text) is not None
        or _has_abort(text)
        or _EXTRA_NEGATION_RE.search(text) is not None
    )


def _mask_grounded_spans(message: str, spans: Sequence[Tuple[int, int]]) -> str:
    chars = list(message)
    for start, end in spans:
        for idx in range(max(0, start), min(len(chars), end)):
            chars[idx] = " "
    return "".join(chars)


def _clause_spans(text: str) -> Tuple[Tuple[int, int], ...]:
    """Return clause (start, end) offsets split by _CLAUSE_SPLIT_RE, including the trailing segment."""
    spans = []
    pos = 0
    for match in _CLAUSE_SPLIT_RE.finditer(text):
        spans.append((pos, match.start()))
        pos = match.end()
    spans.append((pos, len(text)))
    return tuple(spans)


def _is_benign_negated_clause(
    clause: str, resolved: Sequence[ResolvedOp], grounded_indexes: Sequence[int],
) -> bool:
    from ..plugins.pending_card_helpers import _parse_small_card_number

    stripped = clause.strip()
    if _NO_DISPLACE_CLAUSE_RE.fullmatch(stripped):
        return all(op.displace == "none" for op in resolved)
    if _PRAISE_CLAUSE_RE.fullmatch(stripped):
        return bool(grounded_indexes)
    rejected = _REJECTED_NUMBER_CLAUSE_RE.fullmatch(stripped)
    if rejected and grounded_indexes:
        num = _parse_small_card_number(rejected.group("num"))
        return num is not None and num not in grounded_indexes
    return False


def _cited(evidence: Optional[str], message: str) -> bool:
    norm_evidence = _normalize_evidence(evidence)
    return bool(norm_evidence) and norm_evidence in _normalize_fullwidth(message)


def _is_quoted_evidence(text: Optional[str]) -> bool:
    """True only when ``text`` is explicitly wrapped in a matched quote pair (never spaces/tabs)."""
    if not text:
        return False
    stripped = text.strip(" \t")
    return len(stripped) >= 2 and _QUOTE_PAIRS.get(stripped[0]) == stripped[-1]


def _strip_matched_quotes(text: str) -> str:
    """Strip token whitespace and, only when wrapped in a matched quote pair, those outer quotes."""
    stripped = text.strip(" \t")
    if len(stripped) >= 2 and _QUOTE_PAIRS.get(stripped[0]) == stripped[-1]:
        return stripped[1:-1]
    return stripped


def _cites_text(value: str, evidence: Optional[str], message: str) -> bool:
    """The cited substring is in the message and, without matched quote marks, is exactly the value."""
    norm_evidence = _normalize_evidence(evidence)
    norm_value = _normalize_fullwidth(value)
    return _cited(norm_evidence, message) and _strip_matched_quotes(norm_evidence) == norm_value


def _cites_code(code: str, evidence: Optional[str], message: str) -> bool:
    """The cited code is in the message as a whole token (case-insensitive for ASCII codes)."""
    norm_evidence = _normalize_evidence(evidence)
    norm_message = _normalize_fullwidth(message)
    if not norm_evidence:
        return False
    lower_evidence = norm_evidence.lower()
    lower_message = norm_message.lower()
    if lower_evidence not in lower_message or _strip_matched_quotes(lower_evidence) != code:
        return False
    return re.search(rf"(?<![a-z]){re.escape(code)}(?![a-z])", lower_message) is not None


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def _cited_card_number(evidence: Optional[str], message: str) -> Optional[int]:
    """The card number a cited standalone ordinal expression states, else None.

    The cited number must end where the message, whitespace, sentence-final particle (吧/啊/呀/哈)
    or punctuation does (one card unit such as 号 may follow): 第1次, 第2个字, 选1下, 2号线,
    加入1.5, -1, @别人 1, and negated/aborted clauses state no card number.
    """
    from ..plugins.pending_card_helpers import _parse_small_card_number

    norm_message = _normalize_message(message)
    if _has_other_user_mention(norm_message) or _has_abort(norm_message):
        return None
    norm_evidence = _normalize_evidence(evidence)
    if not _cited(norm_evidence, norm_message):
        return None
    text = norm_evidence.strip()
    bare_text = text
    while bare_text and (_is_punctuation(bare_text[-1]) or bare_text[-1] in _TRAILING_PARTICLES):
        bare_text = bare_text[:-1].rstrip()
    if re.fullmatch(_CARD_NUMBER, bare_text):
        if _has_negative_modal(norm_message):
            return None
        # A bare number is a card number only when it is the whole message (trailing particle/punct allowed).
        core = norm_message.strip()
        while core and (_is_punctuation(core[-1]) or core[-1] in _TRAILING_PARTICLES):
            core = core[:-1].rstrip()
        return _parse_small_card_number(bare_text) if core == bare_text else None
    match = _ORDINAL_EVIDENCE_RE.fullmatch(text)
    if match is None:
        return None
    for found in re.finditer(re.escape(norm_evidence), norm_message):
        before = norm_message[found.start() - 1:found.start()]
        if before.isdigit() or before in _MINUS_SIGNS:
            continue
        if _has_negative_modal(_clause_at(norm_message, found.start(), found.end())):
            continue
        rest = norm_message[found.end():]
        if text[-1] not in _CARD_UNITS and rest[:1] in _CARD_UNITS:
            if match.group("verb") and rest[0] != "号":
                continue  # 选2个 is a count, not card 2
            rest = rest[1:]
        rest = rest.lstrip(_TRAILING_PARTICLES)
        if rest and not (rest[0].isspace() or (_is_punctuation(rest[0]) and not rest[1:2].isdigit())):
            continue  # 第1次, 第2个字, 2号线; 加入1.5 is a decimal
        return _parse_small_card_number(match.group("nth") or match.group("verb") or match.group("numbered"))
    return None


def _word_grounded_spans(word: str, message: str) -> Tuple[Tuple[int, int], ...]:
    """Return whole-word spans of ``word`` in ``message`` (empty when not maximal)."""
    from .authorization_grammar import DISPLACEMENT_VERBS, _WORD_RIGHT_SUFFIXES, _exact_target_spans
    from .semantic_parser import _FRAME_MUTATION_RE

    norm_message = _normalize_message(message)
    norm_word = _normalize_fullwidth(word)
    spans = list(_exact_target_spans(norm_message, norm_word))
    if spans:
        return tuple(spans)
    verb_before = re.compile(rf"(?:{_FRAME_MUTATION_RE.pattern}|{'|'.join(sorted(DISPLACEMENT_VERBS))})\s*\Z")
    for found in re.finditer(re.escape(norm_word), norm_message):
        after = norm_message[found.end():]
        trimmed = after.lstrip(_TRAILING_PARTICLES)
        particle_boundary = (
            len(norm_word) >= 2
            and len(trimmed) < len(after)
            and (not trimmed or not trimmed[0].isalnum())
        )
        if verb_before.search(norm_message[:found.start()]) and (
            not after[:1].isalnum() or after.startswith(_WORD_RIGHT_SUFFIXES) or particle_boundary
        ):
            spans.append(found.span())
    return tuple(spans)


def _is_whole_word(word: str, message: str) -> bool:
    """Some occurrence of the word is not cut out of a longer word (想 is not cited by 删除想按)."""
    return bool(_word_grounded_spans(word, message))


def _maskable_word_spans(word: str, evidence: Optional[str], message: str) -> Tuple[Tuple[int, int], ...]:
    """Only spans after an un-negated positive verb or explicitly cited inside matched quotes can be masked."""
    from .authorization_grammar import DISPLACEMENT_VERBS
    from .semantic_parser import _FRAME_MUTATION_RE

    verb_before = re.compile(
        rf"(?:{_FRAME_MUTATION_RE.pattern}|{'|'.join(sorted(DISPLACEMENT_VERBS))})"
        rf"\s*[{re.escape(_OPEN_QUOTE_CHARS)}]?\Z"
    )
    norm_evidence = _normalize_evidence(evidence)
    cited_quotes = None
    if _is_quoted_evidence(norm_evidence):
        stripped = norm_evidence.strip(" \t")
        cited_quotes = (stripped[0], stripped[-1])
    abort_word = _has_abort(word)
    maskable = []
    for start, end in _word_grounded_spans(word, message):
        before = message[:start]
        explicitly_quoted = (
            cited_quotes is not None
            and start > 0
            and end < len(message)
            and message[start - 1] == cited_quotes[0]
            and message[end] == cited_quotes[1]
        )
        if explicitly_quoted:
            maskable.append((start, end))
            continue
        if abort_word or not verb_before.search(before):
            continue
        clause_start = max((message.rfind(sep, 0, start) for sep in "，,。.!！?？;；\n"), default=-1) + 1
        if not _has_negative_modal(message[clause_start:start]):
            maskable.append((start, end))
    return tuple(maskable)


def _word_check(word: str, evidence: Optional[str], message: str) -> str:
    """Empty when the cited evidence grounds the word, else the refusal reason."""
    if not _cites_text(word, evidence, message):
        return "word_not_grounded"
    return "" if _is_whole_word(word, message) else "word_not_maximal"


def _has_operands(item: PlanOp) -> bool:
    groups = REQUIRED_OPERANDS.get(item.op)
    return groups is None or any(all(getattr(item, name) is not None for name in group) for group in groups)


def validate_against_ticket(ops: Sequence[PlanOp], ticket: Any, message: str) -> TicketCheck:
    """Every value must be cited from the message or equal a ticket fact.

    Cited: the model names the message substring (``evidence``) and that substring
    deterministically yields the value. Ticket facts: the ticket's own words, the code at a
    cited card number, the code the displaced word currently occupies, and for assent or
    confirm the recommended or staged code. Missing evidence never grounds anything.
    """
    norm_message = _normalize_message(message)
    facts = ticket_facts(ticket)
    is_candidate_card = facts is not None and facts.is_candidate_card
    has_candidates = is_candidate_card and bool(facts.candidates)
    has_recommended = has_candidates and bool(facts.recommended)

    def fail(reason: str) -> TicketCheck:
        return TicketCheck(False, reason)

    if not ops:
        return fail("no_operations")
    if any(item.op in WRITE_OPS for item in ops) and facts is not None:
        if not facts.snapshot_consistent:
            return fail("ticket_snapshot_mismatch")
        if not facts.authorizes_write:
            return fail("ticket_not_authorizing")
    resolved = []
    mask_spans = []
    grounded_indexes = []
    all_writes_explicitly_grounded = True
    for item in ops:
        op = item.op
        if op in TICKET_OPS and facts is None:
            return fail("no_ticket")
        if op == "confirm" and item.candidate_index is None and item.code is None and is_candidate_card:
            if not has_recommended:
                return fail("missing_operand")
            op = "select_candidate"
        if op == "select_candidate" and not has_candidates:
            return fail("missing_operand")
        word = item.word
        if word is None and op in TICKET_OPS and facts is not None and len(facts.words) == 1:
            word = next(iter(facts.words))
        effective = PlanOp(
            op, word, item.code, item.candidate_index, item.displace,
            item.displaced_word, item.submit_after, item.evidence,
        )
        if not _has_operands(effective):
            return fail("missing_operand")
        cited = item.evidence
        op_has_message_grounding = False
        if op in TICKET_OPS and word is not None and word not in facts.words:
            return fail("word_not_on_ticket")
        if word is not None and not (facts is not None and word in facts.words):
            reason = _word_check(word, cited.get("word"), norm_message)
            if reason:
                return fail(reason)
            mask_spans.extend(_maskable_word_spans(word, cited.get("word"), norm_message))
            op_has_message_grounding = True
        index_code = None
        if item.candidate_index is not None:
            if isinstance(item.candidate_index, bool) or not isinstance(item.candidate_index, int):
                return fail("invalid_candidate_index")
            if not has_candidates:
                return fail("index_without_candidates")
            if not 1 <= item.candidate_index <= len(facts.candidates):
                return fail("index_out_of_range")
            stated = _cited_card_number(cited.get("candidate_index"), norm_message)
            if stated is None:
                return fail("index_not_grounded")
            if stated != item.candidate_index:
                return fail("index_evidence_mismatch")
            index_code = facts.candidates[item.candidate_index - 1]
            grounded_indexes.append(item.candidate_index)
            op_has_message_grounding = True
        if item.code is not None and index_code is not None and item.code != index_code:
            return fail("index_code_mismatch")
        code = item.code or index_code
        occupant_code = None
        displaced = item.displaced_word
        if item.displace != "none" and displaced is None:
            return fail("displace_without_word")
        if displaced is not None:
            reason = _word_check(displaced, cited.get("displaced_word"), norm_message)
            if reason:
                return fail(reason)
            mask_spans.extend(_maskable_word_spans(displaced, cited.get("displaced_word"), norm_message))
            op_has_message_grounding = True
            if facts is not None and facts.occupants:
                holders = [held for held, words in facts.occupants.items() if displaced in words]
                if code is None and len(holders) == 1:
                    code = occupant_code = holders[0]
                elif code in holders:
                    occupant_code = code
                else:
                    return fail("displaced_word_not_occupant")
        if op == "select_candidate" and item.candidate_index is None and code is None and has_recommended:
            code = facts.recommended
        if op == "select_candidate" and code is None:
            return fail("missing_operand")
        if code is not None:
            code_cited = _cites_code(code, cited.get("code"), norm_message)
            if code_cited:
                op_has_message_grounding = True
            if not (
                code_cited
                or code == index_code
                or code == occupant_code
                # Plain assent takes the card's recommendation; confirm on non-candidate tickets takes the staged code.
                or (op in {"select_candidate", "confirm"} and has_recommended and code == facts.recommended)
                or (op == "confirm" and not is_candidate_card and facts is not None and code in facts.codes)
            ):
                return fail("code_not_grounded")
        if op in WRITE_OPS and not op_has_message_grounding:
            all_writes_explicitly_grounded = False
        resolved.append(ResolvedOp(op, word, code, item.displace, displaced, item.submit_after))
    if any(item.op in WRITE_OPS for item in resolved):
        if _has_other_user_mention(norm_message):
            return fail("other_user_mention")
        masked = _mask_grounded_spans(norm_message, mask_spans)
        if _has_abort(masked):
            return fail("negated_message")
        for start, end in _clause_spans(masked):
            raw_clause = norm_message[start:end]
            masked_clause = masked[start:end]
            if not masked_clause.strip() or not _has_negative_modal(masked_clause):
                continue
            if all_writes_explicitly_grounded and _is_benign_negated_clause(raw_clause, resolved, grounded_indexes):
                continue
            return fail("negated_message")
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
