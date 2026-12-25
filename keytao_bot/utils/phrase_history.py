"""Read public phrase history and current dictionary rows for one exact target."""

import asyncio
from collections.abc import Callable
import re
from urllib.parse import urlencode

from .dictionary_status import _BATCH_ID, _public_json, _timestamp
from .http_client import DEFAULT_KEYTAO_API_BASE
from .pending_confirmation import ServerBackedQueryReply, advertised_single_word_lookup_word


_HISTORY_LIMIT = 4
_CURRENT_LIMIT = 5
_CODE_PATTERN = r"(?:;{1,2}|;?[A-Za-z]{1,20})"
_QUOTE_PAIRS = {"「": "」", "『": "』", "“": "”", '"': '"'}
_WORD_PATTERN = (
    r'「[^「」\r\n]{1,50}」|『[^『』\r\n]{1,50}』|“[^“”\r\n]{1,50}”|"[^"\r\n]{1,50}"'
    r'|[\u3400-\u9fff]{1,20}?|[A-Za-z][A-Za-z0-9-]{0,49}?'
)
_WORD_REFERENCE = {"这个词", "这个词条", "该词", "该词条"}
_NON_WORD_TARGETS = {"词库", "键道词库", "系统", "上次", "上批", "批次"}
_TARGET_PATTERN = rf"(?P<target>(?:(?:编码|码位)\s*[:：]?\s*{_CODE_PATTERN}|(?:词条\s*[:：]?\s*)?(?:{_WORD_PATTERN})))"
_REQUEST_PREFIX = r"(?:(?:请|麻烦|帮我)\s*)*(?:(?:查(?:看|询|一下|下)?|看看|看下)\s*)?"
_HISTORY_TITLE = r"词条(?:履历|历史|修改记录)|(?:改码|修改|变更|收录|审核|同步)(?:历史|记录|进度|状态)"
_HISTORY_REQUESTS = (
    re.compile(rf"{_REQUEST_PREFIX}(?:{_HISTORY_TITLE})\s*[:：]?\s*{_TARGET_PATTERN}"),
    re.compile(rf"{_REQUEST_PREFIX}{_TARGET_PATTERN}\s*(?:的\s*)?(?:{_HISTORY_TITLE})"),
    re.compile(
        rf"{_REQUEST_PREFIX}{_TARGET_PATTERN}\s*(?:(?:现在)?(?:怎么|如何)打\s*[,，、]\s*)?"
        r"(?:(?:以前|原来|之前)(?:是(?:不是)?(?:什么|哪个|另一个)码|的编码是什么|怎么打|有?改过(?:码)?(?:吗|么)?|用了什么码)"
        r"|(?:是)?(?:何时|什么时候)(?:收录|加入词库|改码|同步|被收录)(?:的|了)?"
        r"|(?:已经|现在|上次)?(?:改码|同步|收录|审核通过)了(?:吗|么))"
    ),
)
_ACTIONS = {"Create": "新增", "Change": "修改", "Delete": "删除"}


def _clean_text(value: object) -> str:
    if isinstance(value, str) and value.isprintable() and len(value.encode("utf-16-le")) <= 100:
        return value.strip()
    return ""


def _is_code(value: str) -> bool:
    return len(value) <= 20 and re.fullmatch(_CODE_PATTERN, value) is not None


def parse_phrase_history_query(message: str) -> tuple[str, str] | None:
    """Return the explicit search field and operand for a standalone history question."""
    source = message.strip().rstrip("。！!？?～~ ")
    if len(source) > 140 or not re.search(r"履历|历史|记录|以前|原来|之前|何时|什么时候|改码|同步|收录|审核通过", source):
        return None
    if re.match(r"(?:他说|她说|有人说|据说|转发|转述|引用|不要|别查|我(?:的|提交)|你的)", source):
        return None
    match = next((found for pattern in _HISTORY_REQUESTS if (found := pattern.fullmatch(source))), None)
    if match is None:
        return None
    from ..harness.authorization_grammar import message_authorizes_mutation

    if message_authorizes_mutation(message):
        return None
    target = match["target"]
    code_prefix = re.match(r"(?:编码|码位)\s*[:：]?\s*", target)
    if code_prefix:
        code = target[code_prefix.end():]
        return ("code", code) if _is_code(code) else None
    word = re.sub(r"^词条\s*[:：]?\s*", "", target)
    if word and _QUOTE_PAIRS.get(word[0]) == word[-1]:
        word = word[1:-1]
    elif word in _WORD_REFERENCE:
        return "reference", ""
    elif word in _NON_WORD_TARGETS or re.match(r"把|将|我的|我提交|他提交|她提交|自己的|查看草稿|加词|删词|提交", word):
        return None
    return ("word", clean) if (clean := _clean_text(word)) else None


def _entry_status(status: object, batch: dict) -> str:
    if status == "Rejected":
        return "词条已拒绝"
    if batch.get("status") == "Rejected":
        return "词条已通过，批次已退回" if status == "Approved" else "批次已退回"
    if status == "Pending":
        return "待审核"
    if status != "Approved":
        return "审核状态待核实"
    if batch.get("status") == "Submitted":
        return "词条已通过，批次待审核"
    if batch.get("status") == "Approved" and batch.get("published") is True:
        synced = _timestamp(batch.get("syncedAt"))
        return f"已通过，Git 同步完成于 {synced:%Y-%m-%d %H:%M}" if synced else "已通过，Git 同步已完成"
    if batch.get("status") == "Approved" and batch.get("published") is False:
        return "已通过，Git 同步尚未完成"
    return "词条已通过，Git 同步状态待核实"


def _history_line(entry: object, field: str, query: str) -> str:
    if not isinstance(entry, dict) or not isinstance(entry.get("batch"), dict):
        return ""
    batch = entry["batch"]
    action = entry.get("action")
    if not isinstance(action, str) or action not in _ACTIONS or batch.get("status") not in (
        "Submitted", "Approved", "Rejected",
    ):
        return ""
    word = _clean_text(entry.get("word"))
    old_word = _clean_text(entry.get("oldWord"))
    code = _clean_text(entry.get("code"))
    if not (word or old_word) or (field == "word" and query not in (word, old_word)) or (field == "code" and code != query):
        return ""
    label = f"「{word or old_word}」"
    if action == "Change" and word and old_word and word != old_word:
        label = f"「{old_word}」→「{word}」"
    if _is_code(code):
        label += f" {code}"
    created = _timestamp(entry.get("createAt"))
    when = f"{created:%Y-%m-%d %H:%M} 提案，" if created else ""
    line = f"{when}{_ACTIONS[action]} {label} · {_entry_status(entry.get('status'), batch)}"
    batch_id = batch.get("id")
    if isinstance(batch_id, str) and _BATCH_ID.fullmatch(batch_id):
        line += f"\n批次 {DEFAULT_KEYTAO_API_BASE}/batch/{batch_id}"
    return line


def _current_line(data: dict, field: str, query: str) -> str:
    rows = data.get("phrases" if field == "word" else "at")
    if not isinstance(rows, list):
        return "暂时查不到当前词库记录。"
    values = []
    for row in rows[:_CURRENT_LIMIT]:
        word = _clean_text(row.get("word")) if isinstance(row, dict) else ""
        code = _clean_text(row.get("code")) if isinstance(row, dict) else ""
        if not word or not _is_code(code) or (word if field == "word" else code) != query:
            return "暂时无法核实当前词库记录。"
        values.append(code if field == "word" else f"「{word}」")
    if not values:
        return "当前词库未查到对应条目。"
    total = len(rows)
    pagination = data.get("pagination")
    if isinstance(pagination, dict) and type(pagination.get("total")) is int:
        total = pagination["total"]
    kind = "编码" if field == "word" else "词条"
    suffix = "（节选）" if total > _CURRENT_LIMIT else ""
    return f"当前词库{kind}{suffix}：{'、'.join(dict.fromkeys(values))}。"


async def keytao_phrase_history(search_by: str, query: str) -> dict:
    """Return bounded, source-linked history without author or review-note text."""
    target = _clean_text(query)
    if search_by not in ("word", "code") or not target or (search_by == "code" and not _is_code(target)):
        raise ValueError("Expected one valid phrase or exact code")
    params = {search_by: target}
    current_request = (
        _public_json("/api/phrases/by-word", **params)
        if search_by == "word" else _public_json("/api/phrases/context", code=target, count=1)
    )
    history, current = await asyncio.gather(_public_json("/api/phrases/history", **params), current_request)
    heading = f"「{target}」的词条履历" if search_by == "word" else f"编码 {target} 的词条履历"
    lines = [heading, _current_line(current, search_by, target)]
    entries = history.get("entries")
    if not isinstance(entries, list):
        lines.append("暂时查不到公开变更记录。")
    elif not entries:
        lines.append("公开变更记录中没有查到对应提案。")
    else:
        rendered = [line for entry in entries[:_HISTORY_LIMIT] if (line := _history_line(entry, search_by, target))]
        if rendered:
            lines.append(f"最近可核实的公开变更（UTC+8，最多 {_HISTORY_LIMIT} 条）")
            lines.extend(rendered)
        else:
            lines.append("暂时无法核实这次查询的公开变更记录。")
    lines.append(f"词条修改历史 {DEFAULT_KEYTAO_API_BASE}/phrases/history?{urlencode(params)}")
    return {"summary": "\n".join(lines)}


async def phrase_history_reply(
    message: str, *, reference: Callable[[], str] | None = None,
) -> ServerBackedQueryReply | None:
    target = parse_phrase_history_query(message)
    if target is None:
        return None
    if target[0] == "reference":
        text = reference() if reference else ""
        words = set(re.findall(
            r"(?m)^「([^「」\r\n]{1,50})」(?:已在词库(?:（[^）\r\n]+）。|[：:]|有)|在词库|的词条履历)",
            text,
        ))
        candidate = advertised_single_word_lookup_word(text)
        if candidate:
            words.add(candidate)
        if len(words) != 1 or not (word := _clean_text(next(iter(words)))):
            return ServerBackedQueryReply("想查哪个词的履历？可以发「词条履历 吃席」或「编码 jjes 的修改记录」。")
        target = "word", word
    result = await keytao_phrase_history(*target)
    return ServerBackedQueryReply(result["summary"])
