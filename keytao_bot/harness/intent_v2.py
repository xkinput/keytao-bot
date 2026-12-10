"""Schema v2 operation plans and the ticket-fact validator (B1: shadow mode only).

v2 is a superset of the v1 semantic-parse object: one model call returns the v1
fields existing routing reads plus ``speech_act``, ``operations`` and
``needs_confirmation``. In B1 nothing executes from v2; ``decide`` only reports
what v2 + ``validate_against_ticket`` would do so it can be compared with the
real turn. W1–W8 stay where they are; G8 stays a fixed veto here too.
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
_QUOTE_CHARS = "「」“”\"'『』‘’【】《》 \t"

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
occupant the user named, else null); submit_after (true only for an explicit 并提交);
evidence: for word, code, candidate_index and displaced_word, the exact substring of the message that states the
value, copied verbatim (for candidate_index the whole card-number expression such as 加入1, 第一个, 选2 or 2号, or
the message itself when it is only a number); null when the value is null or only comes from the ticket.
For an answer to the sender's OWN live ticket, word may be the ticket word, and code stays null when candidate_index names it.
For swap, word and displaced_word are the two entries.
Example on the ticket for 秋雨: 加入2，顺延“春风” -> speech_act direct_instruction, refers_to_pending true, operations
[{"op":"select_candidate","word":"秋雨","code":null,"candidate_index":2,"displace":"shift","displaced_word":"春风",
"submit_after":false,"evidence":{"word":null,"code":null,"candidate_index":"加入2","displaced_word":"春风"}}].
Example: 先删词“甲壳”，然后加词“乙烯” -> operations [{"op":"delete","word":"甲壳",...,"evidence":{"word":"甲壳",...}},
{"op":"add","word":"乙烯",...,"evidence":{"word":"乙烯",...}}].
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
            "evidence": {
                "type": "object", "properties": {key: nullable_string for key in EVIDENCE_KEYS},
                "required": list(EVIDENCE_KEYS), "additionalProperties": False,
            },
        },
        "required": ["op", "word", "code", "candidate_index", "displace", "displaced_word", "submit_after",
                     "evidence"],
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
    # Message substrings the model cites, keyed by EVIDENCE_KEYS; absent means "not cited".
    evidence: Mapping[str, str] = field(default_factory=dict)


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
        cited = item.get("evidence") or {}
        if not isinstance(cited, Mapping) or any(
            not (cited.get(key) is None or isinstance(cited.get(key), str)) for key in EVIDENCE_KEYS
        ):
            return None, "invalid_evidence"
        evidence = {key: cited[key] for key in EVIDENCE_KEYS if isinstance(cited.get(key), str) and cited[key].strip()}
        operations.append(PlanOp(item["op"], word, code, index, displace, displaced, submit_after, evidence))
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


def _normalize_message(message: str) -> str:
    """NFKC-normalize and strip bot address/command prefixes identically to the parser."""
    from ..plugins.chat_routing import _strip_command_message_prefixes

    return _strip_command_message_prefixes(unicodedata.normalize("NFKC", message))


def _normalize_evidence(evidence: Optional[str]) -> Optional[str]:
    return unicodedata.normalize("NFKC", evidence) if isinstance(evidence, str) else None


def _clause_at(message: str, start: int, end: int) -> str:
    left = max((message.rfind(sep, 0, start) for sep in "，,。.!！?？;；\n"), default=-1) + 1
    right_hits = [pos for sep in "，,。.!！?？;；\n" if (pos := message.find(sep, end)) != -1]
    right = min(right_hits) if right_hits else len(message)
    return message[left:right]


def _has_negative_modal(text: str) -> bool:
    from .authorization_grammar import _NEGATIVE_MODAL_RE

    return _NEGATIVE_MODAL_RE.search(text) is not None


def _strip_cited_literals(message: str, literal_words: Sequence[str]) -> str:
    from .semantic_parser import _FRAME_QUOTE_RE

    text = _FRAME_QUOTE_RE.sub(" ", message)
    for word in sorted(set(literal_words), key=len, reverse=True):
        if len(word) >= 2:
            text = text.replace(word, " ")
    return text


def _cited(evidence: Optional[str], message: str) -> bool:
    norm_evidence = _normalize_evidence(evidence)
    return bool(norm_evidence) and norm_evidence in unicodedata.normalize("NFKC", message)


def _cites_text(value: str, evidence: Optional[str], message: str) -> bool:
    """The cited substring is in the message and, without quote marks, is exactly the value."""
    norm_evidence = _normalize_evidence(evidence)
    norm_value = unicodedata.normalize("NFKC", value)
    return _cited(norm_evidence, message) and norm_evidence.strip(_QUOTE_CHARS) == norm_value


def _cites_code(code: str, evidence: Optional[str], message: str) -> bool:
    """The cited code is in the message as a whole token, not inside a longer code."""
    norm_evidence = _normalize_evidence(evidence)
    norm_message = unicodedata.normalize("NFKC", message)
    if not norm_evidence or norm_evidence not in norm_message or norm_evidence.strip(_QUOTE_CHARS).lower() != code:
        return False
    return re.search(rf"(?<![a-z]){re.escape(code)}(?![a-z])", norm_message.lower()) is not None


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def _cited_card_number(evidence: Optional[str], message: str) -> Optional[int]:
    """The card number a cited standalone ordinal expression states, else None.

    The cited number must end where the message, whitespace, sentence-final particle (吧/啊/呀/哈)
    or punctuation does (one card unit such as 号 may follow): 第1次, 第2个字, 选1下, 2号线,
    加入1.5, -1 and negated clauses (别选1, 不要选1) state no card number.
    """
    from ..plugins.pending_card_helpers import _parse_small_card_number

    norm_message = _normalize_message(message)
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


def _is_whole_word(word: str, message: str) -> bool:
    """Some occurrence of the word is not cut out of a longer word (想 is not cited by 删除想按).

    Either the parser's own exact-target rule finds it, or it directly follows a parser command
    verb (删, 加, 换, 顶替 ...) and ends where a non-word, sentence-final particle, or one of
    the parser's right-of-word suffixes (和, 删了, 的编码 ...), begins.
    """
    from .authorization_grammar import DISPLACEMENT_VERBS, _WORD_RIGHT_SUFFIXES, _exact_target_spans
    from .semantic_parser import _FRAME_MUTATION_RE

    norm_message = _normalize_message(message)
    norm_word = unicodedata.normalize("NFKC", word)
    if _exact_target_spans(norm_message, norm_word):
        return True
    verb_before = re.compile(rf"(?:{_FRAME_MUTATION_RE.pattern}|{'|'.join(sorted(DISPLACEMENT_VERBS))})\s*\Z")
    for found in re.finditer(re.escape(norm_word), norm_message):
        after = norm_message[found.end():]
        trimmed = after.lstrip(_TRAILING_PARTICLES)
        particle_boundary = len(trimmed) < len(after) and (not trimmed or not trimmed[0].isalnum())
        if verb_before.search(norm_message[:found.start()]) and (
            not after[:1].isalnum() or after.startswith(_WORD_RIGHT_SUFFIXES) or particle_boundary
        ):
            return True
    return False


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

    def fail(reason: str) -> TicketCheck:
        return TicketCheck(False, reason)

    if not ops:
        return fail("no_operations")
    resolved = []
    literal_words = []
    for item in ops:
        op = item.op
        if op in TICKET_OPS and facts is None:
            return fail("no_ticket")
        if (
            op == "confirm"
            and item.candidate_index is None
            and item.code is None
            and facts is not None
            and (facts.candidates or facts.recommended)
        ):
            op = "select_candidate"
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
        if op in TICKET_OPS and word is not None and word not in facts.words:
            return fail("word_not_on_ticket")
        if word is not None and not (facts is not None and word in facts.words):
            reason = _word_check(word, cited.get("word"), norm_message)
            if reason:
                return fail(reason)
        if word is not None:
            literal_words.append(unicodedata.normalize("NFKC", word))
        index_code = None
        if item.candidate_index is not None:
            if isinstance(item.candidate_index, bool) or not isinstance(item.candidate_index, int):
                return fail("invalid_candidate_index")
            if facts is None or not facts.candidates:
                return fail("index_without_candidates")
            if not 1 <= item.candidate_index <= len(facts.candidates):
                return fail("index_out_of_range")
            stated = _cited_card_number(cited.get("candidate_index"), norm_message)
            if stated is None:
                return fail("index_not_grounded")
            if stated != item.candidate_index:
                return fail("index_evidence_mismatch")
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
            else:
                reason = _word_check(displaced, cited.get("displaced_word"), norm_message)
                if reason:
                    return fail(reason)
            literal_words.append(unicodedata.normalize("NFKC", displaced))
        if (
            op == "select_candidate"
            and item.candidate_index is None
            and code is None
            and facts is not None
            and facts.recommended
        ):
            code = facts.recommended
        if code is not None and not (
            _cites_code(code, cited.get("code"), norm_message)
            or code == index_code
            or code == occupant_code
            # Plain assent takes the card's recommendation; confirm takes the staged code.
            or (op in {"select_candidate", "confirm"} and facts is not None and code == facts.recommended)
            or (op == "confirm" and facts is not None and code in facts.codes)
        ):
            return fail("code_not_grounded")
        resolved.append(ResolvedOp(op, word, code, item.displace, displaced, item.submit_after))
    if any(item.op in WRITE_OPS for item in resolved):
        if _has_negative_modal(_strip_cited_literals(norm_message, literal_words)):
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
