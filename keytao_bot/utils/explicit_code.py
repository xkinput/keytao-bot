"""Validate user-supplied codes against a persisted reviewed pronunciation."""

from dataclasses import dataclass
import re
from types import SimpleNamespace
import unicodedata

from ..harness.authorization_grammar import HAN_CHAR_CLASS
from .candidate_inventory import CandidateInventory, select_candidate_inventory
from .keytao_encoding import build_phrase_code_chain, pinyin_to_phonetic_code, scheme_phonetic_bases
from .pending_confirmation import ADD_OPERATION_VERB_PATTERN
from .pinyin_reference import PinyinReferenceUnavailable, query_reference_readings


_HAN_WORD = rf"[{HAN_CHAR_CLASS}]{{1,32}}"
_CODE_LETTERS_RE = re.compile(r"[a-z]+")
_MAX_CODE_LENGTH = 6
_GLUED_ADD_CODE_RE = re.compile(
    rf"(?P<verb>{ADD_OPERATION_VERB_PATTERN})(?P<space>[ \t]*)"
    rf"(?!{_HAN_WORD}(?:的)?编码(?:改为|[为是])[a-zA-Z])"
    rf"(?:(?P<label>编码)[ \t]*|(?P<word>{_HAN_WORD}))?"
    r"(?P<code>[a-zA-Z][a-zA-Z0-9]*)(?P<submit>\s*并提交)?"
)


@dataclass(frozen=True)
class ExplicitCodeRequest:
    code: str
    submit_after: bool = False
    pinyin: str = ""
    force: bool = False


@dataclass(frozen=True)
class ExplicitEntryCodeRequest:
    word: str
    code: str
    submit_after: bool = False
    pinyin: str = ""
    force: bool = False


def normalize_glued_add_code(source: str) -> str | None:
    """Normalize spaced commands and keep unresolved operands out of mutation parsing."""
    match = _GLUED_ADD_CODE_RE.fullmatch(source)
    if match is None:
        return source
    _, space, label, word, code, submit = match.groups()
    if label or not space:
        return None
    if not word:
        return source
    return f"加词 {word} {code}{submit or ''}"


def glued_add_code_operands(source: str) -> tuple[str, str, str, str] | None:
    """Return both interpretations of an unseparated add verb and word."""
    text = unicodedata.normalize("NFKC", source).strip().rstrip("。.!！").strip()
    match = _GLUED_ADD_CODE_RE.fullmatch(text)
    if match is None:
        return None
    verb, space, _, word, code, submit = match.groups()
    if space or not word or not _CODE_LETTERS_RE.fullmatch(code) or len(code) > _MAX_CODE_LENGTH:
        return None
    full_word = verb + word
    try:
        if query_reference_readings(full_word):
            return None
    except PinyinReferenceUnavailable:
        pass
    return full_word, word, code, submit or ""


def parse_explicit_entry_code_request(message: str):
    """Bind a complete add-code command to its explicitly named item."""
    from ..harness.authorization_grammar import (
        DISPLACEMENT_VERBS, EXPLICIT_ADD_FILLER_WORDS, _NEGATIVE_MODAL_RE,
        _POSITIONAL_REPORTED_CONTEXT_RE,
        has_add_command_force_modifier,
        looks_like_explicit_lexical_review_target,
        strip_add_command_modifier,
    )

    forced = has_add_command_force_modifier(message)
    source = unicodedata.normalize("NFKC", message).strip().rstrip("。.!！").strip()
    source = normalize_glued_add_code(strip_add_command_modifier(source))
    if source is None or re.fullmatch(
        r"(?:加入|添加|新增|补充|追加|加词|加|再\s*加)\s*(?:一个\s*)?(?:编码\s*)?"
        r"[a-zA-Z0-9]+(?:\s*并提交)?",
        source,
    ):
        return None
    word = _HAN_WORD
    code = r'[^\s，,、；;。？?：:「」『』“”\"\']+?'

    def operand(pattern):
        return rf'(?:{pattern}|"\s*{pattern}\s*"|“\s*{pattern}\s*”|「\s*{pattern}\s*」|『\s*{pattern}\s*』)'

    word_operand = operand(word)
    quoted_word = rf'(?:"\s*{word}\s*"|“\s*{word}\s*”|「\s*{word}\s*」|『\s*{word}\s*』)'
    code_operand = operand(code)
    action = r'(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加入草稿|加到草稿|写入草稿|加入|添加到草稿|添加草稿|添加|新增|补充|追加|加词)(?P<submit>并提交)?'
    separator = r'(?:\s*[,，、；;]\s*|\s+)'
    reading = r'(?:(?P<pinyin>[A-Za-z\u00c0-\u024f\u1e00-\u1eff0-5]+(?:\s+[A-Za-z\u00c0-\u024f\u1e00-\u1eff0-5]+)*)\s*:\s*)?'
    pair = rf'(?P<word>{word_operand})\s+{reading}(?P<code>{code_operand})'
    combined = re.fullmatch(pair + separator + action, source)
    if combined is None:
        combined = re.fullmatch(action + separator + pair, source)
    if combined is not None:
        selected_word = combined.group("word").strip(' "“”「」『』')
        selected_code = combined.group("code").strip(' "“”「」『』')
        if (
            re.search(r"[A-Za-z]", selected_code) is None
            or combined.group("word") in DISPLACEMENT_VERBS
            or selected_word in EXPLICIT_ADD_FILLER_WORDS
            or not looks_like_explicit_lexical_review_target(selected_word)
            or re.match(r"^(?:请)?(?:先|暂时|暂)?" + _NEGATIVE_MODAL_RE.pattern, selected_word)
            or _POSITIONAL_REPORTED_CONTEXT_RE.match(selected_word)
        ):
            return None
        return ExplicitEntryCodeRequest(
            selected_word,
            selected_code,
            bool(combined.group("submit")),
            str(combined.group("pinyin") or "").strip(),
            force=forced or bool(combined.group("force_action")),
        )
    literal_code_operand = operand(r'[a-zA-Z][a-zA-Z0-9]*')
    patterns = (
        rf'(?:给\s*)?(?P<word>{operand(word + "?")})\s*(?:(?P<force_action>强制|强行|硬加)\s*)?(?:添加|新增|补充|追加|加)'
        rf'\s*(?:编码\s*)?(?P<code>{literal_code_operand})',
        rf'(?P<word>{word_operand})\s+(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加入|添加|补充|追加)\s*编码\s*(?P<code>[a-zA-Z][a-zA-Z0-9]*)',
        rf'(?P<word>{quoted_word})\s*(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加入|添加|补充|追加)\s*编码\s*(?P<code>[a-zA-Z][a-zA-Z0-9]*)',
        rf'给\s*(?P<word>{word_operand})\s*(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加入|添加|补充|追加)\s*编码\s*(?P<code>[a-zA-Z][a-zA-Z0-9]*)',
        rf'(?:添加|新增|补充|追加|加入|加词)\s*[:：]?\s*(?P<word>{quoted_word})\s*(?P<code>{code_operand})',
        rf'(?:添加|新增|补充|追加|加入|加词)\s*[:：]?\s*(?P<type>单字|词组|词条)?\s*(?P<word>{word_operand})'
        rf'\s*[,，]?\s*的编码\s*(?=改为|[为是:：])(?:改为|为|是)?\s*[:：]?\s*(?P<code>{code_operand})',
        rf'(?:添加|新增|补充|追加|加入|加词)\s*[:：]?\s*(?P<type>单字|词组|词条)?\s*(?P<word>{word_operand})'
        rf'(?:\s*[,，]?\s*(?:的)?编码\s*(?:改为|为|是)?\s*[:：]?\s*|\s+)(?P<code>{code_operand})',
        rf'给\s*(?P<word>{word_operand})\s*(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加|补|添)(?:一个|个)?\s*(?:编码|码)\s*(?P<code>{code_operand})',
        rf'把\s*(?P<word>{word_operand})\s*(?:(?P<force_action>强制|强行|硬加)\s*)?(?:加入|加到|添加到)\s*(?:编码\s*)?(?P<code>{code_operand})',
        rf'(?P<word>{word_operand})\s*也放到\s*(?P<code>{code_operand})',
    )
    for pattern in patterns:
        match = re.fullmatch(pattern + r'\s*(?P<submit>并提交)?', source)
        if match is None:
            continue
        selected_word = match.group("word").strip(' "“”「」『』')
        selected_code = match.group("code").strip(' "“”「」『』')
        if (
            re.search(r"[A-Za-z]", selected_code) is None
            or match.group("word") in DISPLACEMENT_VERBS
            or selected_word in EXPLICIT_ADD_FILLER_WORDS
            or re.match(r"^(?:请)?(?:先|暂时|暂)?" + _NEGATIVE_MODAL_RE.pattern, selected_word)
            or _POSITIONAL_REPORTED_CONTEXT_RE.match(selected_word)
        ):
            return None
        if match.groupdict().get("type") == "单字" and len(selected_word) != 1:
            return None
        return ExplicitEntryCodeRequest(
            selected_word,
            selected_code,
            bool(match.group("submit")),
            force=forced or bool(match.groupdict().get("force_action")),
        )
    return None


@dataclass(frozen=True)
class ExplicitCodeValidation:
    code: str
    pinyin: str = ""
    reason: str = ""
    manual_reason: str = ""
    known_candidate: bool = False
    forced_mismatch: bool = False

    @property
    def valid(self) -> bool:
        return bool((self.pinyin or self.known_candidate) and not self.reason)


def parse_explicit_code_request(message: str, word: str):
    """Consume one direct command; never discard an extra target or clause."""
    from ..harness.authorization_grammar import (
        has_add_command_force_modifier,
        strip_add_command_modifier,
    )

    raw_message = message.strip()
    forced = has_add_command_force_modifier(raw_message)
    entry = parse_explicit_entry_code_request(raw_message)
    if entry is not None:
        return (
            ExplicitCodeRequest(
                entry.code,
                entry.submit_after,
                entry.pinyin,
                force=entry.force or forced,
            )
            if entry.word == word else None
        )
    message = strip_add_command_modifier(raw_message)
    match = re.fullmatch(
        rf"(?:(?:加入|添加|新增|补充|追加|加)\s*编码\s*|再\s*加\s*(?:一个\s*)?|"
        rf"(?:加入|添加|新增|补充|追加)\s+|添加\s+{re.escape(word)}\s+|用\s+)"
        r"(?P<code>[^\s，,；;。？?「」“”]+?)(?:\s*(?P<submit>并提交))?",
        message.strip(),
    )
    if match is None:
        return None
    code = match.group("code")
    if (
        re.search(rf"[{HAN_CHAR_CLASS}]", code) is not None
        or re.search(r"[A-Za-z0-9]", code) is None
    ):
        return None
    if code.isdigit() and not re.match(
        rf"(?:(?:加入|添加|新增|补充|追加|加)\s*编码|再\s*加\s*(?:一个\s*)?|添加\s+{re.escape(word)}\s+)",
        message.strip(),
    ):
        return None
    return ExplicitCodeRequest(code, bool(match.group("submit")), force=forced)


def readings_match(left: str, right: str) -> bool:
    """Compare syllable sequences without letting tone marks change identity."""
    def normalized(value):
        value = value.lower().replace("u:", "v").translate(str.maketrans("üǖǘǚǜ", "vvvvv"))
        return tuple(re.sub(r"[1-5]$", "", "".join(
            char for char in unicodedata.normalize("NFD", syllable)
            if unicodedata.category(char) != "Mn"
        )) for syllable in value.split())
    return bool(left.strip() and right.strip() and normalized(left) == normalized(right))


def _confirmed_single_without_shape(review) -> bool:
    chars = review.get("chars")
    return (
        review.get("type") == "Single"
        and review.get("encodeServiceConfirmed") is True
        and isinstance(chars, list) and len(chars) == 1
        and isinstance(chars[0], dict) and chars[0].get("char") == review["word"]
        and "shapeCode" in chars[0] and chars[0]["shapeCode"] is None
    )


def _merge_forced_inventories(inventories):
    """Combine reviewed groups for forced mismatch hints while keeping primary order."""
    candidates = []
    statuses = []
    readings = {}
    seen = set()
    for _reading, inventory in inventories:
        for (code, occupied), status in zip(inventory.candidates, inventory.statuses):
            if code in seen:
                continue
            seen.add(code)
            candidates.append((code, occupied))
            statuses.append(status)
            readings[code] = inventory.readings[code]
    return CandidateInventory(
        candidates=tuple(candidates),
        statuses=tuple(statuses),
        readings=readings,
        group_recommended_code=inventories[0][1].group_recommended_code,
    )


def select_explicit_candidate_inventory(review, code: str, pinyin: str = "", *, force: bool = False):
    """Bind the requested code to one reviewed reading."""
    matches = []
    unlisted_matches = []
    forced_inventories = []
    fallback_inventories = []
    failures = []
    valid_unlisted_code = False
    groups = review.get("pronunciations") or []
    for group in groups:
        if not isinstance(group, dict):
            continue
        statuses = group.get("candidateStatuses")
        codes = group.get("codes") or ([
            status.get("code") for status in statuses if isinstance(status, dict)
        ] if isinstance(statuses, list) else [])
        if not isinstance(codes, list):
            continue
        reading = str(group.get("pinyin") or "").strip()
        pinyin_mismatch = bool(pinyin and not readings_match(pinyin, reading))
        if pinyin_mismatch and not force:
            continue
        if not reading:
            if code in codes:
                return None, f"编码 {code} 缺少可核验的读音候选"
            continue
        if statuses is None:
            statuses = [
                status for status in review.get("candidateStatuses") or []
                if isinstance(status, dict) and status.get("code") in codes
            ]
        inventory = select_candidate_inventory({
            "pronunciations": [{**group, "candidateStatuses": statuses}],
        })
        if inventory is None or (code in codes and code not in inventory.readings):
            if code in codes:
                return None, f"编码 {code} 缺少可核验的读音候选"
            continue
        state = SimpleNamespace(
            word=review["word"], phrase_type=review.get("type") or "Phrase",
            candidates=list(inventory.candidates), server_candidates=list(inventory.candidates),
            pronunciation_codes=dict(inventory.readings),
        )
        validation = validate_explicit_code(state, code, pinyin, force=force)
        if not validation.valid:
            failures.append(validation.reason)
            continue
        if pinyin_mismatch:
            fallback_inventories.append((reading, inventory))
            continue
        if code not in codes:
            # Leave the unlisted code out of the inventory so binding marks it for manual review.
            if len(groups) == 1 and validation.manual_reason and _confirmed_single_without_shape(review):
                return inventory, ""
            if force:
                if validation.forced_mismatch:
                    forced_inventories.append((reading, inventory))
                else:
                    unlisted_matches.append((reading, inventory))
                continue
            valid_unlisted_code = True
            continue
        matches.append((reading, inventory))
    if pinyin:
        exact_matches = [(reading, inventory) for reading, inventory in matches if reading == pinyin.strip()]
        matches = exact_matches or matches
    if matches:
        return matches[0][1], ""
    if force and unlisted_matches:
        return unlisted_matches[0][1], ""
    if force and (forced_inventories or fallback_inventories):
        return _merge_forced_inventories(forced_inventories or fallback_inventories), ""
    if failures and not valid_unlisted_code:
        return None, failures[0]
    return None, (
        f"指定读音 {pinyin} 与编码 {code} 不在同一已审候选读音组中"
        if pinyin else f"编码 {code} 不在已审读音候选组中"
    )


def validate_explicit_code(state, code: str, pinyin: str = "", *, force: bool = False) -> ExplicitCodeValidation:
    """A shape suffix absent from the review is unknown, not an invalid code."""
    fail = lambda reason: ExplicitCodeValidation(code, reason=reason)
    if not state.server_candidates or state.server_candidates != state.candidates:
        return fail("当前没有已核验的候选记录，请先查询该词")
    if _CODE_LETTERS_RE.fullmatch(code) is None:
        return fail(f"编码 {code} 只能包含小写字母 a-z")
    if len(code) > _MAX_CODE_LENGTH:
        return fail(f"编码 {code} 有 {len(code)} 位；单字和词组最多 {_MAX_CODE_LENGTH} 位")
    if state.phrase_type not in {"Single", "Phrase"}:
        return fail("当前词条类型不支持按读音核验指定编码")
    inventory = dict(state.server_candidates)
    pinyin_unmatched = bool(
        pinyin and not any(readings_match(pinyin, reading) for reading in state.pronunciation_codes.values())
    )
    if pinyin_unmatched and not force:
        return fail(f"指定读音 {pinyin} 不在可核验的候选读音中")
    if code in inventory:
        # Existing inventory membership remains its own reviewed capability;
        # legacy records without a reading cannot authorize any new suffix.
        reading = state.pronunciation_codes.get(code) or ""
        if not pinyin or readings_match(pinyin, reading):
            return ExplicitCodeValidation(code, pinyin=reading, known_candidate=True)
    readings = list(dict.fromkeys(
        str(state.pronunciation_codes.get(candidate) or "").strip()
        for candidate in inventory
        if str(state.pronunciation_codes.get(candidate) or "").strip()
        and (not pinyin or readings_match(pinyin, state.pronunciation_codes[candidate]))
    ))
    if not readings and force:
        readings = list(dict.fromkeys(
            str(state.pronunciation_codes.get(candidate) or "").strip()
            for candidate in inventory
            if str(state.pronunciation_codes.get(candidate) or "").strip()
        ))
    valid_readings = []
    matches = []
    bases = []
    for reading in readings:
        syllables = reading.split()
        if len(syllables) != len(state.word):
            continue
        phonetics = [pinyin_to_phonetic_code(syllable) for syllable in syllables]
        if not all(phonetics):
            continue
        chain = build_phrase_code_chain(
            [{"char": char, "phoneticCode": phonetic, "shapeCode": ""} for char, phonetic in zip(state.word, phonetics)],
            phonetics,
        )
        if not chain:
            continue
        valid_readings.append(reading)
        base_length = len(chain[0])
        reviewed_bases = list(dict.fromkeys(
            candidate[:base_length] for candidate in inventory
            if state.pronunciation_codes.get(candidate) == reading and len(candidate) >= base_length
        ))
        # Inventory absence is not scheme invalidity. Bind all allowed bases
        # to this exact reviewed reading; an unknown shape remains sealed.
        reviewed_bases = list(dict.fromkeys([*reviewed_bases, *scheme_phonetic_bases(syllables)]))
        bases.extend(reviewed_bases)
        matches.extend((reading, base) for base in reviewed_bases if code.startswith(base))
    bases = list(dict.fromkeys(bases))
    if not matches or pinyin_unmatched:
        if force and valid_readings:
            if pinyin_unmatched:
                reason = (
                    f"编码 {code} 及指定读音 {pinyin} 可能与已审读音不符"
                    f"（已审读音对应 {' / '.join(bases)}），需管理员审核"
                    if bases else f"编码 {code} 及指定读音 {pinyin} 可能与已审读音不符，需管理员审核"
                )
            else:
                reason = (
                    f"编码 {code} 的音码前缀可能不符（已审读音对应 {' / '.join(bases)}），需管理员审核"
                    if bases else f"编码 {code} 可能与已审读音不符，需管理员审核"
                )
            return ExplicitCodeValidation(
                code,
                pinyin=valid_readings[0],
                manual_reason=reason,
                forced_mismatch=True,
            )
        return fail(
            f"编码 {code} 的音码前缀不符；已审读音对应 {' / '.join(bases)}"
            if bases else "当前记录缺少可核验的读音，未能核验该编码，请先重新查询"
        )
    matched_pinyin, base = matches[0]
    suffix = code[len(base):]
    return ExplicitCodeValidation(
        code, pinyin=matched_pinyin,
        manual_reason=f"形码 {suffix} 未能核验，需管理员复核" if suffix else "指定音码需管理员复核",
    )
