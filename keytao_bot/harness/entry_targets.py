"""Resolve typed targets. Context can select a read or preview, never a write."""

import re
from dataclasses import dataclass, replace

from .operation_request import OperationRequest
from .family_order import (
    CLARIFY_ORDER, FamilyEdits, FamilyOrder, names_family, order_and_removal,
    plan_edits, receipt_members, resolve_family_order, standalone_list_edit,
)


@dataclass(frozen=True)
class CodeScope:
    action: str
    root: str
    extensions_only: bool = False

    def includes(self, code: str) -> bool:
        return code.startswith(self.root) and (not self.extensions_only or code != self.root)


CLARIFY = "请明确要查询还是重排，以及目标编码范围，例如「重排 abcd 系列」或「只查 abcd 的长码」。本次未写入。"
ASK_ENTRY = "请写明要操作的词条、编码和具体动作。本次未写入。"
_REFERENCE = re.compile(
    r"(?:^|把|将|查|删|删除|掉|\s)它(?=的|改|换|删|移|调|[。！？\s]|$)"
    r"|这(?:个|条|一条|一项)|那(?:个|条|一条)|刚才|上(?:面|一条|一个)|该词"
)
_CODE = re.compile(r"[a-z]+", re.I | re.ASCII)
_FAMILY = re.compile(r"系列|前缀|开头|起始|延伸码|扩展码|长码|更长.{0,8}码|[a-z]\*", re.I)
_CONTINUE = re.compile(r"还有|还要|也要|一起|全部|都要|包括|算上|只[看查要排]|继续|上面|刚才|那些|这些|这组|那组")
_GROUP = re.compile(r"这组|那组|这一组|那一组|上面这[些组]|刚才那[些组]")
_ORDER = re.compile(r"排|调序|优先|调.{0,3}顺序")
_ONLY_LONGER = re.compile(r"只(?:看|要|查|排|重排|算|含)?[^，。]{0,8}(?:更长|长码|扩展码|延伸码)|不含(?:本码|短码|原码)")
_EXCLUDES_FAMILY = re.compile(
    r"(?:不含|不包括|排除|去掉|不要|不算|不查|不排).{0,8}(?:长码|更长|扩展|延伸|系列|前缀)"
    r"|(?:仅|只|单独|精确).{0,10}(?:本码|短码|这个编码|原码)"
)
_PREVIOUS = re.compile(r"^编码 ([a-z]{2,6}) (顺序不变[。：]|的词条有 |系列共 |的长码共 |范围内不足|范围内共 )")


def previous_result(history, reply, message: str = "") -> dict | None:
    """Use only the last result from the server's actor-and-space-specific history."""
    if not history or history[-1].get("role") != "assistant":
        return None
    content = str(history[-1].get("content") or "").strip()
    if (
        reply.is_reply and reply.is_to_bot and len(history) >= 3
        and history[-2].get("role") == "user" and history[-2].get("content") == message
        and history[-3].get("role") == "assistant" and history[-3].get("content") == reply.text.strip()
        and "本次未写入" in content and order_and_removal(message) and receipt_members(reply.text.strip())
    ):
        # An identical retry can cite the original list across one rejected turn.
        content = reply.text.strip()
    if reply.is_reply and (not reply.is_to_bot or reply.text.strip() != content):
        return None
    # Read-only lookups deliberately leave no ticket. Accept only the precise single-row
    # receipt paired with the author's literal lookup, never a free-form historical quote.
    entry = re.fullmatch(r"「([\u3400-\u9fff]{1,20})」已在词库（([a-z]{1,6})）。", content)
    if entry and len(history) >= 2 and history[-2].get("role") == "user":
        source = str(history[-2].get("content") or "").strip()
        if re.fullmatch(r"(?:查词|查询词条|查询|查)\s*[：:]?\s*" + re.escape(entry[1]), source):
            return {"op": "query", "word": entry[1], "code": entry[2]}
    match = _PREVIOUS.match(content)
    if not match:
        return None
    if match[2] in {"系列共 ", "的长码共 "}:
        result = {"op": "query", "code": match[1], "code_scope": "prefix" if match[2] == "系列共 " else "extensions"}
        members = receipt_members(content)
        if members:
            result["members"] = members
        return result
    members = receipt_members(content)
    if members:
        return {"op": "reorder", "code": match[1], "members": members}
    action = "reorder" if match[2].startswith(("顺序不变", "范围内")) else "query"
    return {"op": action, "code": match[1]}


def is_scope_followup(message: str) -> bool:
    """An omitted target with a range instruction is not a stand-alone dictionary word."""
    return bool(not _CODE.search(message) and (
        _FAMILY.search(message) and _CONTINUE.search(message)
        or _GROUP.search(message) and _ORDER.search(message)
    ))


def needs_previous_result(message: str) -> bool:
    return bool(order_and_removal(message) or _REFERENCE.search(message) or _CONTINUE.search(message) or _FAMILY.search(message) or _GROUP.search(message))


def needs_target_resolution(message: str) -> bool:
    """Protect references and families from earlier literal-word command parsers."""
    return bool(
        order_and_removal(message) or is_scope_followup(message) or names_family(message)
        or _CODE.search(message) and _FAMILY.search(message) and re.search(r"查|排|调序|优先|编码|列出|删|移|改|添加", message)
        or _REFERENCE.search(message) and (
            re.search(r"改到|改成|改码|换码|移到|调到|删(?:除|掉)?\s*(?:它|这|那|该词|刚才|上面|上一)", message)
            or re.search(r"(?:把|将|^)(?:它|这个词|那个词|这条|那条|该词).{0,5}删", message)
            or not _CODE.search(message) and re.search(r"查.{0,6}(?:它|这个|那个|这条|那条|该词)|(?:它|这[个条]|那[个条]|该词)(?:词条?)?的?编码", message)
        )
    )


def resolve_entry_target(
    message: str, request: OperationRequest, *, decision, violations, routes,
    busy: bool, mixed: bool, previous: dict | None,
) -> CodeScope | FamilyEdits | FamilyOrder | OperationRequest | str | None:
    """None defers to exact commands. An unresolved range must never become an exact write."""
    if isinstance(decision, dict) and decision.get("edits", []) != []:
        return plan_edits(message, request, decision, previous, routes, busy or mixed or violations)
    if order_and_removal(message) or isinstance(decision, dict) and decision.get("removed_words"):
        if mixed:
            return CLARIFY_ORDER
        return resolve_family_order(message, request, decision, previous, routes, busy, violations)
    standalone = standalone_list_edit(message, previous, request, decision, routes, busy or mixed or violations)
    if standalone is not None:
        return standalone
    codes = tuple(token.lower() for token in _CODE.findall(message))
    scope = request.code_scope
    expands = _FAMILY.search(message)
    continuation = is_scope_followup(message)
    if not scope and not request.target_ref and not continuation:
        if not (codes and expands and request.op in {"query", "reorder"}):
            return ASK_ENTRY if needs_target_resolution(message) else None
    if (
        request.op not in routes or violations or mixed or request.operands or request.relation or request.code_selector
        or request.submit_after or not isinstance(decision, dict) or decision.get("confidence") != "high"
        or decision.get("refers_to_pending") is not False or decision.get("submit_after") is not False
        or request.frame not in ({"none", "direct", "question"} if request.op == "query" else {"direct"})
        or request.op != "query" and re.search(r"提交|不要|别排|取消|暂不|先不|先别|不用|无需", message)
    ):
        return ASK_ENTRY if request.target_ref else CLARIFY
    if request.target_ref:
        if (
            request.target_ref != "previous_entry" or scope or not previous or "word" not in previous
            or not _REFERENCE.search(message) or request.op not in {"query", "delete", "recode"}
            or request.op == "delete" and not re.search(r"删|移除|去掉|拿掉|清掉|不要了", message)
            or request.op == "recode" and not re.search(r"改|换|移|调|挪", message)
            or codes != request.codes or len(codes) != (1 if request.op == "recode" else 0)
            or previous["code"] in codes or request.query_mode == "explain"
        ):
            return ASK_ENTRY
        return replace(
            request, operands=(previous["word"],), codes=(previous["code"], *codes),
            target_ref="", source="verified_previous_entry",
        )
    evidence = decision.get("scope_text", "")
    if not isinstance(evidence, str) or evidence and evidence not in message:
        return CLARIFY
    if _EXCLUDES_FAMILY.search(message):
        return CLARIFY
    reuse_group = bool(
        not codes and previous and previous.get("code_scope") and _GROUP.search(message)
        and request.op == "reorder" and _ORDER.search(message)
    )
    if not expands and not reuse_group and (
        len(evidence.strip()) < 2 or re.search(r"仅|只|单独|本码|精确", message)
        or re.fullmatch(r"[\sa-z]*(?:重排|重新排序|排序|查询|查看|编码|优先级|词条)?[\sa-z]*", evidence, re.I)
    ):
        return CLARIFY
    if not codes:
        if not previous or not (scope or continuation) or request.codes:
            return CLARIFY
        if reuse_group:
            if scope and scope != previous["code_scope"]:
                return CLARIFY
            scope = previous["code_scope"]
        elif request.op != previous["op"]:
            return CLARIFY
        codes = (previous["code"],)
    elif codes != request.codes:
        return CLARIFY
    if (
        scope == "invalid" or request.op not in {"query", "reorder"}
        or len(codes) != 1 or not 2 <= len(codes[0]) <= 6
    ):
        return CLARIFY
    if request.op == "reorder" and busy:
        return "已有待确认或正在执行的操作，请先处理完再重排。原操作保留，本次未写入。"
    return CodeScope(request.op, codes[0], scope == "extensions" or bool(_ONLY_LONGER.search(message)))
