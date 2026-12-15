"""Bind an explicit order and removals to a single previous dictionary result."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class FamilyOrder:
    root: str
    ordered: tuple[str, ...]
    removed: tuple[str, ...]
    members: tuple[tuple[str, str, int], ...]


CLARIFY_ORDER = "请引用刚才的完整编码列表，写清保留顺序和要删除的词，例如「词甲 > 词乙，删除词丙」。本次未写入。"
_REMOVE = r"(?:删除|删掉|删去|移除|去掉|删)"
_SEPARATOR = r"(?:->|→|[>＞])"
_PRIORITY = re.compile(r"排序|重排|优先|排在|排到|[放排摆移挪].{0,35}[前后]|在.{1,35}[前后]面|排第[一二三]")
_HEADER = re.compile(r"编码 ([a-z]{2,6}) 范围内共 (\d+) 条，常用度证据(?:不足|冲突)，还不能确定顺序。")
_ROW = re.compile(r"([\u3400-\u9fff]{1,30})→([a-z]{2,12})（权重 (\d{1,8})，词库）")


def order_and_removal(message: str) -> bool:
    return bool(re.search(_REMOVE, message) and (re.search(_SEPARATOR, message) or _PRIORITY.search(message)))


def receipt_members(content: str) -> list[tuple[str, str, int]] | None:
    """Recognize only the complete server-rendered live family, never a draft projection."""
    lines = content.splitlines()
    if len(lines) != 3 or not lines[2].startswith("请用实际词条写出希望的顺序"):
        return None
    header = _HEADER.fullmatch(lines[0])
    if not header:
        return None
    rows = []
    for part in lines[1].split("；"):
        match = _ROW.fullmatch(part)
        if not match or not match[2].startswith(header[1]):
            return None
        rows.append((match[1], match[2], int(match[3])))
    if not 3 <= len(rows) <= 20 or str(len(rows)) != header[2] or len({r[0] for r in rows}) != len(rows):
        return None
    return rows


def _spoken_order(source, word, request, decision):
    """Let the model interpret relative position, never the authority to remove a row."""
    if (
        request.op != "reorder" or request.frame != "direct" or decision.get("confidence") != "high"
        or request.relation != "explicit_order" or re.search(_SEPARATOR, source)
    ):
        return None
    clauses = re.split(r"\s*(?:[,，;；]|然后|再把|同时)\s*", source)
    if len(clauses) != 2:
        return None
    for deletion, priority in (clauses, reversed(clauses)):
        match = re.fullmatch(rf"(?:{_REMOVE}\s*({word})|(?:把|将)?\s*({word})\s*{_REMOVE})(?:了|吧)?", deletion)
        if not match or not _PRIORITY.search(priority):
            continue
        removed = match[1] or match[2]
        if decision.get("removed_words") != [removed] or len(request.operands) != 2:
            return None
        first, second = map(re.escape, request.operands)
        verb = r"(?:就|先)?(?:放|排|摆|挪|移)?(?:在|到)"
        before = rf"{first}(?:{verb}{second}(?:的)?前(?:面|边)?|优先于{second})"
        after = rf"{second}{verb}{first}(?:的)?后(?:面|边)?"
        if re.fullmatch(rf"(?:把|将)?(?:{before}|{after})(?:吧|就好)?", priority.replace(" ", "")):
            return request.operands, (removed,)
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
    remove = rf"{_REMOVE}\s*(?P<remove>{word}(?:\s*、\s*{word})*)"
    join = r"[\s,，;；]*(?:并且|同时|并|再|然后)?\s*"
    source = re.sub(r"^(?:请帮我|帮我|请)\s*", "", re.sub(r"\s+", " ", message.strip().rstrip("。！!")))
    match = re.fullmatch(order + join + remove + r"吧?", source) or re.fullmatch(remove + join + order + r"吧?", source)
    if match:
        ordered = tuple(re.split(rf"\s*{_SEPARATOR}\s*", match["order"]))
        removed = tuple(re.split(r"\s*、\s*", match["remove"]))
        if decision.get("removed_words") and decision["removed_words"] != list(removed):
            return CLARIFY_ORDER
    else:
        spoken = _spoken_order(source, word, request, decision)
        if spoken is None:
            return CLARIFY_ORDER
        ordered, removed = spoken
    if len(ordered + removed) != len(known) or set(ordered + removed) != known:
        return CLARIFY_ORDER
    return FamilyOrder(previous["code"], ordered, removed, members)
