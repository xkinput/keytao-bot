"""Bind each explicit destination and each named displacement to a single request."""

import re
from dataclasses import dataclass

from .authorization_grammar import (
    _EXISTING_ENTRY_MOVE_VERB_PATTERN,
    _unquoted_shift_word_is_literal,
    normalize_mutation_command_source,
    parse_entry_move_plan,
    parse_existing_entry_move,
    parse_standalone_shift,
    trusted_mutation_source,
)


CLARIFY = "没能逐项核对整组改码和顺延。请写明每个词的目标编码，以及需要顺延的词。本次未写入。"
_MOVE = rf"(?:改为|改成|调整为|调整成|迁到|换为|使用|占|改用|设为|填到|→|->|{_EXISTING_ENTRY_MOVE_VERB_PATTERN})"
_GIVE = r"(?:留给|分给|让给|给|由)"
_SHIFT = r"顺延|后移|往后(?:挪|移)|向后(?:挪|移)"
_WORD = r'[\u3400-\u9fff]{1,32}?'
_ENTRY = rf'(?:「{_WORD}」|“{_WORD}”|"{_WORD}"|『{_WORD}』|{_WORD})'
_TARGET = re.compile(
    rf'(?:(?:把|将|让)(?=\s|[「“『"]))?\s*'
    rf"(?P<word>{_ENTRY})\s*(?:(?:的)?(?:编码|码))?\s*(?:就|直接)?{_MOVE}\s*(?P<code>[a-zA-Z]{{1,12}})"
)
_SEPARATOR = re.compile(r"\s*(?:[，,、；;。\n]+|(?<=[a-zA-Z])(?:然后|并且|再把|并把))\s*")
_PARALLEL = re.compile(
    rf"(?:把|将)?(?P<words>.{{3,700}}?)分别{_MOVE}"
    r"(?P<codes>[a-zA-Z]{1,12}(?:[和与、][a-zA-Z]{1,12})+)"
)


@dataclass(frozen=True)
class Recodes:
    targets: tuple[tuple[str, str], ...]
    shifts: tuple[str, ...]
    ambiguous_literals: tuple[str, ...] = ()

    @property
    def words(self):
        return tuple(word for word, _ in self.targets) + self.shifts

    def valid(self):
        return (
            bool(self.targets) and 2 <= len(self.words) <= 20
            and len(set(self.words)) == len(self.words)
            and len({code for _, code in self.targets}) == len(self.targets)
            and all(re.fullmatch(_WORD, word) for word in self.words)
            and all(re.fullmatch("[a-z]{1,12}", code) for _, code in self.targets)
        )

    def arguments(self):
        return {
            "word": self.words[0], "target_code": self.targets[0][1],
            "ordered_words": list(self.words),
            "_recode_edit": {
                "targets": [list(pair) for pair in self.targets], "shifts": list(self.shifts),
                "ambiguous_literals": list(self.ambiguous_literals),
            },
        }

    @classmethod
    def from_edit(cls, edit):
        if not isinstance(edit, dict):
            return None
        targets, shifts = edit.get("targets"), edit.get("shifts")
        literals = edit.get("ambiguous_literals", [])
        if (not isinstance(targets, list) or not isinstance(shifts, list)
                or not isinstance(literals, list) or len(literals) > 20
                or not all(isinstance(s, str) and re.fullmatch(_WORD, s) for s in literals)
                or not all(isinstance(p, list) and len(p) == 2 and all(isinstance(s, str) for s in p) for p in targets)
                or not all(isinstance(s, str) for s in shifts)):
            return None
        plan = cls(tuple((w, c) for w, c in targets), tuple(shifts), tuple(literals))
        return plan if plan.valid() else None


def pending_recodes(state):
    """Accept only a sealed, complete set of same-word recodes, never displayed prose."""
    from .state import PendingToolConfirm, server_warning_ticket_is_complete

    if not isinstance(state, PendingToolConfirm) or not server_warning_ticket_is_complete(state):
        return None
    args = state.args
    if args.get("_submit_after") or args.get("submit_after") or args.get("_continuation_command"):
        return None
    if state.function_name == "keytao_shift_phrase_code":
        plan = Recodes.from_edit(args.get("_recode_edit"))
        if plan and not plan.shifts and all(args.get(k) == v for k, v in plan.arguments().items()):
            return plan
    if state.function_name != "keytao_batch_add_to_draft" or not isinstance(args.get("items"), list):
        return None
    original, targets = {}, {}
    for item in args["items"]:
        if not isinstance(item, dict) or item.get("type") != "Phrase":
            return None
        group = {"Delete": original, "Create": targets}.get(item.get("action"))
        word, code = item.get("word"), item.get("code")
        if group is None or not isinstance(word, str) or word in group or not isinstance(code, str):
            return None
        group[word] = code
    plan = Recodes(tuple(targets.items()), ())
    if plan.valid() and original.keys() == targets.keys() and all(
        re.fullmatch("[a-z]{1,12}", original[w]) and original[w] != code for w, code in plan.targets
    ):
        return plan
    return None


def needs_recode_plan(message: str) -> bool:
    """Reserve mixed instructions before a single-action tool can consume a subset."""
    if not re.search("[a-zA-Z]", message):
        return False
    moves = re.findall(rf"{_MOVE}\s*(?=[a-zA-Z])|[a-zA-Z]+\s*(?:就|直接)?{_GIVE}", message)
    shift = re.search(_SHIFT, message)
    code_count = len(re.findall("[a-zA-Z]+", message))
    if not ((shift and (moves or "改码" in message or code_count > 1))
            or (code_count >= 2 and (len(moves) >= 2 or "分别" in message))):
        return False
    source = normalize_mutation_command_source(message)
    if re.match(r"^(?:确认(?:执行)?|执行)顺延", source):
        return False
    if not shift and parse_entry_move_plan(message) is not None:
        return False
    if code_count == 1 and parse_existing_entry_move(message) is not None:
        return False
    return True


def direct_clauses(message):
    from .semantic_parser import _backstop_frame
    source = normalize_mutation_command_source(message)
    # In a parallel assignment, the last character of 分别 is not a negative imperative.
    if trusted_mutation_source(message).strip() != source or _backstop_frame(message.replace("分别", "逐一"), "recode") != "direct":
        return ()
    source = re.sub(r"^(?:请帮我|请你|麻烦你|麻烦|请|帮我)\s*(?=把|将|让|改码|修改编码)", "", source)
    source, header = re.subn(r"^(?:修改编码|改码)\s*[:：]?\s*", "", source)
    if "分别" in source:
        parts = []
        for clause in re.split("[，,；;。\n]", source.rstrip("。.!！")):
            if "分别" not in clause:
                parts.append(clause.strip())
                continue
            match = _PARALLEL.fullmatch(re.sub(r"\s+", "", clause))
            if not match:
                return ()
            words, codes = (re.split("[和与、]", match[k]) for k in ("words", "codes"))
            if len(words) != len(codes) or any(not re.fullmatch(_ENTRY, word) for word in words):
                return ()
            parts.extend(w + "改为" + c for w, c in zip(words, codes))
        source = "，".join(parts)
    if header:
        source = re.sub(rf"(^|[，,、；;。\n])\s*({_ENTRY})\s+([a-zA-Z]{{1,12}})(?=\s*(?:[，,、；;。\n]|$))",
                        r"\1\2改为\3", source)
    source = re.sub(r'(?<=[a-zA-Z])\s+(?=(?:[「“『"]|[\u3400-\u9fff])(?!(?:留给|让给|分给|给|由)))', "，", source)
    parts = tuple(
        re.sub(r'^(?:然后|同时|并且|并|再|另外)(?=\s|[「“『"]|把|将|顺延)\s*', "", part).removesuffix("吧").strip()
        for part in _SEPARATOR.split(source.rstrip("。.!！"))
    )
    if not 2 <= len(parts) <= 20 or any(not p or _backstop_frame(p, "recode") != "direct" for p in parts):
        return ()
    return parts


def parse_recodes(clauses) -> Recodes | None:
    """Consume every clause. A partial match is never a usable plan."""
    targets, shifts, literals = [], [], []
    for clause in clauses:
        match = _TARGET.fullmatch(clause)
        if match:
            raw = match["word"]
            word = raw.strip('「」“”"『』')
            if word == raw and not _unquoted_shift_word_is_literal(word):
                return None
            if word == raw and len(word) >= 3 and word.startswith(("把", "将", "让")):
                literals.append(word)
                word = word[1:]
            targets.append((word, match["code"].lower()))
            continue
        shift = parse_standalone_shift(clause, allow_unbound_word=True)
        if not shift or shift.target_code:
            return None
        shifts.append(shift.word)
    plan = Recodes(tuple(targets), tuple(shifts), tuple(literals))
    return plan if plan.valid() else None


def ground_model_recodes(clauses, raw):
    """The model identifies the spans. Every step must consume its full source clause."""
    if (not isinstance(raw, dict) or raw.get("op") != "recode" or raw.get("frame") != "direct"
            or raw.get("confidence") != "high" or raw.get("refers_to_pending") is not False
            or raw.get("submit_after") is not False or raw.get("relation") or raw.get("removed_words")):
        return None
    words, codes, shifts = (raw.get(k) for k in ("operands", "codes", "shifted_words"))
    if (not all(isinstance(values, list) and all(isinstance(v, str) for v in values)
                for values in (words, codes, shifts))
            or len(words) != len(codes) or len(words) + len(shifts) != len(clauses)):
        return None
    plan = Recodes(tuple(zip(words, codes)), tuple(shifts))
    if not plan.valid():
        return None
    moves, displaced = iter(plan.targets), iter(shifts)
    for part in clauses:
        text = re.sub(r"\s+", "", part)
        is_shift = not re.search("[a-zA-Z]", text)
        word, code = (next(displaced, ""), "") if is_shift else next(moves, ("", ""))
        if not word or text.count(word) != 1:
            return None
        quoted = next((a + word + b for a, b in ("「」", "“”", '""', "『』") if a + word + b in text), "")
        if not quoted and not _unquoted_shift_word_is_literal(word):
            return None
        text = text.replace(quoted or word, "#")
        if is_shift:
            if not re.fullmatch(rf"(?:(?:把|让|将)?#(?:就|也)?(?:{_SHIFT})|顺延#)(?:一位|一下|一格)?", text):
                return None
        elif not re.fullmatch(
            rf"(?:(?:把|将|让)?#(?:的?编?码)?(?:就|直接)?{_MOVE}{code}"
            rf"|(?:把|将)?{code}(?:就|直接)?{_GIVE}#(?:用|来用|占用)?)", text,
        ):
            return None
    return plan
