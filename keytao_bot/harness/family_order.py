"""Compile grounded dictionary edits into a complete, reviewable code assignment."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class FamilyOrder:
    root: str
    ordered: tuple[str, ...]
    removed: tuple[str, ...]
    members: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class FamilyEdits:
    root: str
    message: str
    edits: list
    can_remove: bool


CLARIFY_ORDER = "请引用刚才的完整编码列表，写清保留顺序和要删除的词，例如「词甲 > 词乙，删除词丙」。本次未写入。"
CLARIFY_EDIT = "没能把全部操作和列表逐一对应。请注明要调整的词、位置和需要删除的词，未提到的词会保留。本次未写入。"
EDIT_ARITY = {"first": 1, "last": 1, "before": 2, "after": 2, "swap": 2, "at": 2, "remove": None}
_REMOVE = r"(?:删除|删掉|删去|移除|去掉|删)"
_SEPARATOR = r"(?:->|→|[>＞])"
_PRIORITY = re.compile(r"排序|重排|优先|排在|排到|[放排摆移挪].{0,35}[前后]|在.{1,35}[前后]面|排第[一二三]")
_HEADER = re.compile(r"编码 ([a-z]{2,6}) 范围内共 (\d+) 条，常用度证据(?:不足|冲突)，还不能确定顺序。")
_LIST_HEADER = re.compile(r"编码 ([a-z]{2,6}) 系列共 (\d+) 条。")
_ROW = re.compile(r"([\u3400-\u9fff]{1,30})→([a-z]{2,12})（权重 (\d{1,8})，词库）")
_ORDINAL = re.compile(r"(第|倒数第?|最后)([一二三四五六七八九十两]+|[1-9]\d?)?(?:个|条|项|位|行)")
_NAMED_SCOPE = re.compile(r"(?<![a-z])([a-z]{2,6})\s*(?:的|这个)?(?:系列|开头的?词条?|前缀|这组|\*)", re.I | re.ASCII)
_NUMBERS = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
            "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十")


def references_members(message, previous):
    return bool(previous and previous.get("members") and (
        _ORDINAL.search(message) or any(row[0] in message for row in previous["members"])
    ))


def names_family(message):
    return bool(_NAMED_SCOPE.search(message))


def unbound_list_edit(reply, previous):
    """A quote may veto a write, never supply a trusted list on its own."""
    return bool(
        reply.is_reply and not (previous and previous.get("members"))
        and re.search(r"编码 [a-z]{2,6} (?:范围内|系列)共 \d+ 条", reply.text or "")
    )


def _position(ref, size):
    match = _ORDINAL.fullmatch(ref)
    if not match or match[1] == "最后" and match[2] not in (None, "一", "1"):
        return None
    number = (match[2] or ("一" if match[1] == "最后" else "")).replace("两", "二")
    index = int(number) if number.isdecimal() else _NUMBERS.index(number) if number in _NUMBERS else 0
    if 1 <= index <= size:
        return index - 1 if match[1] == "第" else size - index
    return None


def _resolve_ref(ref, words):
    if ref in words:
        return None if _ORDINAL.fullmatch(ref) else ref
    index = _position(ref, len(words))
    return words[index] if index is not None else None


_FRONT = re.compile(r"置顶|优先|最前|第一|开头|头一个|头位|头名|首位|首选|打头阵?|领头|排头|顶上|顶到")
_BACK = re.compile(r"放后|最后|末尾|末位|末端|垫底|压轴|殿后|收尾|置底|沉底|最尾|队尾|最末|最底")
_SWAP = re.compile(r"互换|交换|对调|调换|换(?:个|一下)?(?:位置|顺序|位子)|互调")
_RELATIVE = re.compile(r"前|后|优先于|先于|紧跟|跟在|接在")
# Only grammatical glue may remain after accounting for the references and actions.
_FILLER = re.compile(
    r"[\s，,。！!、；;：:「」“”]|请|麻烦|帮我|顺手|顺便|把|将|给我|给|先|再|也|一起|同时|然后|并且|并"
    r"|和|跟|以及|还有|这个词条|这个词|这条|这个|这项|一下|了|吧|掉|从词库里|从列表里"
)
_MOVEMENT = re.compile(
    r"我习惯|我想|我要|希望|让|就|都|直接|稍微|往后|往前|在|到|去|放置|放|排|挪|移|提|摆|调|占|跑|换|紧挨着|挨着|"
    r"作为|当作|设为|的|面|边|位|上|头|最|第"
)


def _agrees(action, refs, text, tokens):
    """Reject truncated references, reversed roles and unexplained parts of a clause."""
    matches = list(tokens.finditer(text))
    if action in {"first", "last"} and len(matches) == 2 and matches[0][0] == refs[0]:
        destination = matches[1]
        if destination[0] not in ({"第一位", "第一个", "第1位", "第1个"} if action == "first"
                                  else {"最后一位", "最后一个"}):
            return False
        text = text[:destination.start()] + ("置顶" if action == "first" else "置底") + text[destination.end():]
        matches.pop()
    if sorted(m[0] for m in matches) != sorted(refs):
        return False
    rest = tokens.sub(" ", text)
    if action == "remove":
        residue, count = re.subn(_REMOVE, "", rest)
        return count == 1 and not _FILLER.sub("", residue)
    if action in {"first", "last", "swap"}:
        cue = {"first": _FRONT, "last": _BACK, "swap": _SWAP}[action]
        rest, count = cue.subn("", rest)
        if not count:
            return False
    elif action in {"before", "after"} and len(refs) == 2:
        # In "在甲前面放乙", 甲 is the anchor, while in "乙放在甲前面" it is second.
        anchor_first = text[:matches[0].start()].rstrip().endswith("在")
        if matches[int(anchor_first)][0] != refs[0]:
            return False
        directions = _RELATIVE.findall(rest)
        if not directions or any((d in {"前", "优先于", "先于"}) != (action == "before") for d in directions):
            return False
        rest = _RELATIVE.sub("", rest)
    elif action == "at" and len(refs) == 2 and _ORDINAL.fullmatch(refs[1]):
        if matches[0][0] != refs[0] or not _MOVEMENT.search(rest):
            return False
    else:
        return False
    if any(_ORDINAL.fullmatch(ref) for ref in refs):
        rest = rest.replace(" 词条", " ").replace(" 词", " ")
    return not _FILLER.sub("", _MOVEMENT.sub("", rest))


def _ground_position_cue(action, ref, text, cue, tokens):
    """Allow a novel model interpretation only for a bounded, reversible preview."""
    if action not in {"first", "last"} or not isinstance(cue, str) or not re.fullmatch(r"[\u3400-\u9fff]{2,16}", cue):
        return False
    if (
        tokens.search(cue) or _SWAP.search(cue) or re.search(_REMOVE, cue)
        or re.search(r"不|别|勿|没|取消|撤|暂|留|提交|清空|增|加|换|改|替换|覆盖|吗|么|或|并|再|同时|然后", cue)
        or (action == "first" and (_BACK.search(cue) or "后" in cue))
        or (action == "last" and (_FRONT.search(cue) or "前" in cue))
    ):
        return False
    literal = re.escape(ref)
    subject = literal if _ORDINAL.fullmatch(ref) else rf"(?:「{literal}」|“{literal}”)"
    return bool(re.fullmatch(rf"(?:请|帮我|麻烦)?(?:让|把|将|给)\s*{subject}\s*{cue}(?:吧)?", text))


def _ground_steps(message, edits, words):
    """Require ordered evidence for every action. Never execute a partial plan."""
    if not isinstance(edits, list) or not 1 <= len(edits) <= 20:
        return None
    tokens = re.compile(_ORDINAL.pattern + "|" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))))
    steps = []
    offset = 0
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) - {"cue"} != {"action", "refs", "text"}:
            return None
        cue = edit.get("cue", "")
        action, refs, text = edit["action"], edit["refs"], edit["text"]
        if (
            not isinstance(text, str) or not text.strip() or not isinstance(action, str)
            or not isinstance(refs, list) or not 1 <= len(refs) <= len(words)
            or action not in EDIT_ARITY or EDIT_ARITY[action] not in (None, len(refs))
            or any(not isinstance(ref, str) or ref not in text for ref in refs)
        ):
            return None
        resolved = [_resolve_ref(ref, words) for ref in (refs[:1] if action == "at" else refs)]
        if None in resolved or len(set(resolved)) != len(resolved):
            return None
        start = message.find(text, offset)
        if start < 0 or not _connective(message[offset:start]):
            return None
        offset = start + len(text)
        if cue:
            if len(edits) != 1 or not _ground_position_cue(action, refs[0], text, cue, tokens):
                return None
        elif not _agrees(action, refs, text, tokens):
            return None
        steps.append((action, resolved, refs[1] if action == "at" else None))
    return steps if _connective(message[offset:]) else None


def _connective(text):
    return re.fullmatch(
        r"(?:[\s，,。！!、；;：:]|然后|接着|顺便|另外|顺手|最后|先|并且|并|再|同时|请|帮我|麻烦|吧|了"
        r"|(?:其他|其它|剩下|其余)的?(?:照旧|不动|不变|保持原样|保持原顺序))*", text,
    )


def plan_edits(message, request, decision, previous, routes, blocked):
    """Compile user-grounded steps against a snapshot, never against model-authored rows."""
    if (
        blocked or "reorder" not in routes or request.op != "reorder" or request.frame != "direct"
        or request.target_ref or request.relation or request.code_selector
        or decision.get("confidence") != "high" or decision.get("submit_after") is not False
        or decision.get("refers_to_pending") is not False or decision.get("operands") != []
        or decision.get("removed_words", []) != []
    ):
        return CLARIFY_EDIT
    if request.codes or request.code_scope:
        scope = decision.get("scope_text")
        match = _NAMED_SCOPE.fullmatch(scope) if isinstance(scope, str) else None
        if (
            not match or request.code_scope != "prefix" or request.codes != (match[1].lower(),)
            or message.count(scope) != 1 or re.search(r"[a-z]", message.replace(scope, ""), re.I)
        ):
            return CLARIFY_EDIT
        return FamilyEdits(request.codes[0], message.replace(scope, ""), decision["edits"], "delete" in routes)
    if not previous or not previous.get("members"):
        return CLARIFY_EDIT
    program = FamilyEdits(previous["code"], message, decision["edits"], "delete" in routes)
    return compile_edits(program, tuple(previous["members"]))


def compile_edits(program, members):
    if not 2 <= len(members) <= 20 or len({row[0] for row in members}) != len(members):
        return CLARIFY_EDIT
    order = [row[0] for row in members]
    steps = _ground_steps(program.message, program.edits, order)
    if not steps:
        return CLARIFY_EDIT
    removed = [word for action, refs, _ in steps if action == "remove" for word in refs]
    if (removed and not program.can_remove) or len(removed) != len(set(removed)):
        return CLARIFY_EDIT
    order = [word for word in order if word not in removed]
    if len(order) < 2:
        return CLARIFY_EDIT
    moved = set()
    positions = {}
    neighbors = []
    for action, refs, destination in steps:
        if action == "remove":
            continue
        if any(word not in order for word in refs):
            return CLARIFY_EDIT
        if action in {"first", "last", "at"}:
            word = refs[0]
            if word in moved:
                return CLARIFY_EDIT
            moved.add(word)
            index = 0 if action == "first" else -1
            if action == "at":
                index = _position(destination, len(order))
                if index is None:
                    return CLARIFY_EDIT
            positions[word] = index
            order.remove(word)
            order.insert(len(order) if index == -1 else index, word)
        elif action in {"before", "after"} and len(refs) == 2:
            word, anchor = refs
            if word in moved:
                return CLARIFY_EDIT
            moved.add(word)
            order.remove(word)
            order.insert(order.index(anchor) + (action == "after"), word)
            neighbors.append((word, anchor) if action == "before" else (anchor, word))
        elif action == "swap" and len(refs) == 2:
            if moved.intersection(refs):
                return CLARIFY_EDIT
            moved.update(refs)
            left, right = map(order.index, refs)
            order[left], order[right] = order[right], order[left]
        else:
            return CLARIFY_EDIT
    if not moved:
        return CLARIFY_EDIT
    if any(index >= len(order) or order[index] != word for word, index in positions.items()):
        return CLARIFY_EDIT
    if any(a not in order or b not in order or order.index(a) + 1 != order.index(b) for a, b in neighbors):
        return CLARIFY_EDIT
    if order == [row[0] for row in members]:
        return "词条已经是这个顺序，无需调整。本次未写入。"
    return FamilyOrder(program.root, tuple(order), tuple(removed), members)


def order_and_removal(message: str) -> bool:
    return bool(re.search(_REMOVE, message) and (
        re.search(_SEPARATOR, message) or _PRIORITY.search(message)
        or _FRONT.search(message) or _BACK.search(message) or _SWAP.search(message)
    ))


def standalone_list_edit(message, previous, request, decision, routes, blocked):
    """Only a complete standalone command may replace a missing multi-step plan."""
    from dataclasses import replace

    referenced = references_members(message, previous)
    if not referenced and not names_family(message):
        return None
    if (
        referenced and not blocked and request.op in routes and request.frame == "direct"
        and not (request.codes or request.target_ref or request.code_scope or request.code_selector)
        and isinstance(decision, dict) and decision.get("confidence") == "high"
        and decision.get("refers_to_pending") is False and decision.get("submit_after") is False
    ):
        members = tuple(previous["members"])
        codes = {word: code for word, code, _ in members}
        if request.op == "delete" and len(request.operands) == 1:
            word = request.operands[0]
            if word in codes and re.fullmatch(rf"(?:请)?{_REMOVE}\s*{re.escape(word)}[。！]?", message.strip()):
                return replace(request, codes=(codes[word],), source="verified_previous_entry")
        if (
            request.op == "reorder" and request.relation == "explicit_order"
            and len(request.operands) == len(codes) and set(request.operands) == set(codes)
        ):
            order = rf"\s*{_SEPARATOR}\s*".join(map(re.escape, request.operands))
            if re.fullmatch(rf"(?:请)?(?:重新排序为|重排为|排序为|顺序改为)?\s*{order}[。！]?", message.strip()):
                return FamilyOrder(previous["code"], request.operands, (), members)
    if re.search(_REMOVE, message):
        return CLARIFY_EDIT
    if request.op in {"query", "chat", "help"}:
        return None
    if request.op == "reorder" and (request.code_scope or names_family(message)) and not request.operands:
        return None  # Check named members against the fetched scope before any automatic ranking.
    return CLARIFY_EDIT


def mentions_entry(message, entries):
    return bool(_ORDINAL.search(message) or any(row["word"] in message for row in entries))


def receipt_members(content: str) -> list[tuple[str, str, int]] | None:
    """Recognize only the complete server-rendered live family, never a draft projection."""
    lines = content.splitlines()
    if len(lines) == 2:
        header = _LIST_HEADER.fullmatch(lines[0])
    elif len(lines) == 3 and lines[2].startswith("请用实际词条写出希望的顺序"):
        header = _HEADER.fullmatch(lines[0])
    else:
        return None
    if not header:
        return None
    rows = []
    for part in lines[1].split("；"):
        match = _ROW.fullmatch(part)
        if not match or not match[2].startswith(header[1]):
            return None
        rows.append((match[1], match[2], int(match[3])))
    if not 2 <= len(rows) <= 20 or str(len(rows)) != header[2] or len({r[0] for r in rows}) != len(rows):
        return None
    return rows


def _spoken_order(source, tokens, request, decision):
    """Adapt legacy explicit_order predictions to the same step evidence checks."""
    if (
        request.op != "reorder" or request.frame != "direct" or decision.get("confidence") != "high"
        or request.relation != "explicit_order" or len(request.operands) != 2
    ):
        return None
    clauses = re.split(r"\s*(?:[,，;；。]|然后|再把|同时)\s*", source)
    if len(clauses) != 2:
        return None
    for deletion, priority in (clauses, reversed(clauses)):
        removed = tuple(m[0] for m in tokens.finditer(deletion))
        if not removed or decision.get("removed_words") != list(removed):
            continue
        if _agrees("remove", removed, deletion, tokens) and (
            _agrees("before", request.operands, priority, tokens)
            or _agrees("after", request.operands[::-1], priority, tokens)
        ):
            return request.operands, removed
    return None


def resolve_family_order(message, request, decision, previous, routes, busy, violations):
    """A partial single-op interpretation cannot authorize either half on its own."""
    if (
        busy or not {"reorder", "delete"} <= routes or not previous or not previous.get("members")
        or not isinstance(decision, dict)
        or decision.get("submit_after") is not False or decision.get("refers_to_pending") is not False
        or request.frame not in {"direct", "none"} or request.op not in {"reorder", "delete", "other"}
        or request.codes or request.target_ref or request.relation not in {"", "explicit_order"}
        or violations
    ):
        return CLARIFY_ORDER
    members = tuple(previous["members"])
    known = {row[0] for row in members}
    # Explicit delimiters and exact known words disambiguate lexical 不 and a final modal 吧.
    word = "(?:" + "|".join(re.escape(w) for w in sorted(known, key=len, reverse=True)) + ")"
    order = rf"(?:重新排序为|重排为|排序为|顺序改为)?\s*(?P<order>{word}(?:\s*{_SEPARATOR}\s*{word})+)"
    tokens = re.compile(word)
    source = message.strip().rstrip("。！!")
    match = re.search(order, source)
    if match:
        ordered = tuple(re.split(rf"\s*{_SEPARATOR}\s*", match["order"]))
        left, right = source[:match.start()], source[match.end():]
        deletion, other = (left, right) if re.search(_REMOVE, left) else (right, left)
        removed = tuple(m[0] for m in tokens.finditer(deletion))
        if not removed or not _connective(other) or not _agrees("remove", removed, deletion, tokens):
            return CLARIFY_ORDER
        if decision.get("removed_words") and decision["removed_words"] != list(removed):
            return CLARIFY_ORDER
    else:
        spoken = _spoken_order(source, tokens, request, decision)
        if spoken is None:
            return CLARIFY_ORDER
        ordered, removed = spoken
    if len(ordered + removed) != len(known) or set(ordered + removed) != known:
        return CLARIFY_ORDER
    return FamilyOrder(previous["code"], ordered, removed, members)
