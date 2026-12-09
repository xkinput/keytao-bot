"""Durable, actor-scoped undo of one completed draft operation.

The capability is a before/after server snapshot, never assistant prose.
Dictionary moves are draft Create/Delete rows and revert in one CAS deletion.
"""

import hashlib
import json
import re
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from nonebot.log import logger

from .draft_mutation_store import get_default_draft_mutation_claim_store
from .draft_reminder import record_draft_write
from . import http_client
from .observability import observe_tool_call
from .pending_confirmation import render_remediation_reply
from .url_format import render_platform_public_links

UNDO_WINDOW_SECONDS = 600
_UNDO_WORDS = {"取消", "撤销", "撤回", "回滚"}
_YES_WORDS = {"是", "是的", "确认", "确认撤销", "确定", "好", "好的"}
_NO_WORDS = {"否", "不是", "不撤销", "不撤回", "不用了"}
# The existing strict batch API rejects either delimiter anywhere in remark.
_SERVER_REVIEW_DELIMITERS = ("--- miao-review:start ---", "--- miao-review:end ---")
_MUTATION_TOOLS = {
    "keytao_create_phrase", "keytao_batch_add_to_draft", "keytao_shift_phrase_code",
    "keytao_update_draft_item_weight", "keytao_remove_draft_item",
    "keytao_batch_remove_draft_items", "keytao_recall_batch", "keytao_submit_batch",
}
_FIELDS = ("id", "word", "code", "type", "action", "oldWord", "weight", "remark", "needsManualReview")


@dataclass
class OperationCapture:
    scope: str
    platform: str
    actor: str
    operation_id: str
    previous_turn: str
    before: Optional[Dict] = None
    payload: Optional[Dict] = None


current_operation_capture: ContextVar[Optional[OperationCapture]] = ContextVar("completed_draft_operation", default=None)


def conversation_scope(key: Any) -> str:
    return json.dumps([key.platform, key.space_type, key.space_id, key.actor_id], separators=(",", ":"))


def start_operation_turn(key: Any) -> OperationCapture:
    scope = conversation_scope(key)
    turn_id = uuid.uuid4().hex
    previous = get_default_draft_mutation_claim_store().note_operation_turn(scope, turn_id)
    capture = OperationCapture(scope, key.platform, key.actor_id, turn_id, previous)
    current_operation_capture.set(capture)
    return capture


def note_completed_operation_reply(deliveries: list, memory_context: Any = None) -> None:
    """Associate the last delivered reply with this conversation's write receipt."""
    capture = current_operation_capture.get()
    if capture is None and memory_context is None:
        return
    scope = conversation_scope(memory_context.conversation_address) if memory_context is not None else capture.scope
    store = get_default_draft_mutation_claim_store()
    record = store.completed_operation(scope)
    if not record or record.get("status") != "ready":
        return
    own_write = capture is not None and capture.scope == scope and any(
        item.get("operationKind") in {"draft_write", "draft_submit"}
        and item.get("platform") == capture.platform and item.get("platformId") == capture.actor
        for item in deliveries
    )
    record["lastReplyOperationId"] = capture.operation_id if own_write and record["operationId"] == capture.operation_id else ""
    store.update_completed_operation(scope, record["operationId"], "ready", "ready", record)


def _record_reminder_write(store: Any, scope: str, identity: Dict, batch_id: str,
                           snapshot: Optional[Dict], batch_url: str = "") -> None:
    """Track undo writes without extending the original undo capability's lifetime."""
    with store._lock, store._connect() as connection:
        record_draft_write(connection, scope, identity["platform"], identity["platform_id"], {
            "completedAt": time.time(), "batchId": batch_id, "batchUrl": batch_url,
            "after": snapshot, "submitted": False,
        })


def _listing_problem(data: Any, expected_batch: str = "") -> str:
    """Name the first reason a listing cannot be an exact snapshot ("" when it can)."""
    if not isinstance(data, dict) or data.get("success") is not True:
        return "list_failed"
    version, items = data.get("contentVersion"), data.get("items")
    if expected_batch and str(data.get("batchId") or "") != expected_batch:
        return "batch_mismatch"
    if not isinstance(version, int) or isinstance(version, bool) or version < 0:
        return "invalid_content_version"
    if not isinstance(items, list) or data.get("itemsTruncationNotice") or data.get("count", len(items)) != len(items):
        return "incomplete_items"
    for item in items:
        if not isinstance(item, dict) or not str(item.get("id", "")).isdigit() or int(item["id"]) <= 0:
            return "invalid_row_id"
        missing = next((field for field in ("word", "code", "type", "action") if not str(item.get(field) or "")), "")
        if missing:
            return f"row_field_missing:{missing}"
    if len({int(item["id"]) for item in items}) != len(items):
        return "duplicate_row_id"
    return ""


def _snapshot(data: Any, expected_batch: str = "") -> Optional[Dict]:
    if _listing_problem(data, expected_batch):
        return None
    normalized = [{field: int(item[field]) if field == "id" else item.get(field) for field in _FIELDS}
                  for item in data["items"]]
    return {"batchId": str(data.get("batchId") or ""), "contentVersion": data["contentVersion"],
            "items": sorted(normalized, key=lambda item: item["id"]), "batchUrl": str(data.get("batchUrl") or "")}


def _row_contract_problem(batch_status: Any, item: Dict) -> str:
    """Undo restores persisted rows, so the listing must carry them (keytao-next ec5e9a4)."""
    if batch_status not in ("Draft", "Rejected"):
        return f"batch_status:{str(batch_status)[:20]}"
    missing = next((field for field in ("persistedWeight", "targetPhraseId", "targetFingerprint") if field not in item), "")
    if missing:
        return f"row_field_missing:{missing}"
    if item["persistedWeight"] is not None and type(item["persistedWeight"]) is not int:
        return "invalid_persisted_weight"
    return ""


def _unavailable(reason: str, batch_id: str) -> None:
    # Reason code only: listings carry user words and remarks.
    logger.warning(f"[draft_snapshot] unavailable reason={reason} batch={batch_id or '-'}")
    return None


def _snapshot_unavailable_result(name: str, batch_id: str) -> Dict:
    """Fail closed, saying exactly what did not happen and one way to retry."""
    if name == "keytao_submit_batch":
        message = render_remediation_reply("提交前没能读取完整草稿，本次没有提交，草稿内容保持不变", command="提交")
    else:
        message = render_remediation_reply("改动前没能读取完整草稿，本次未写入")
    return {"success": False, "message": message, **({"batchId": batch_id} if batch_id else {})}


def _will_write(name: str, args: Dict) -> bool:
    if name in {"keytao_create_phrase", "keytao_batch_add_to_draft", "keytao_submit_batch"}:
        return args.get("confirmed") is True and args.get("preview_only") is not True
    if name == "keytao_shift_phrase_code":
        return bool(args.get("confirmed_plan_digest"))
    if name in {"keytao_remove_draft_item", "keytao_batch_remove_draft_items"}:
        return bool(args.get("expected_target_digest"))
    if name == "keytao_recall_batch":
        return bool(args.get("batch_id")) and args.get("expected_content_version") is not None
    return name == "keytao_update_draft_item_weight"


@observe_tool_call
async def _read_snapshot(listed: Callable, identity: Dict, batch_id: str = "", *, allow_absence: bool = False) -> Optional[Dict]:
    data = await listed(**identity, **({"batch_id": batch_id} if batch_id else {}))
    absence = bool(
        allow_absence and isinstance(data, dict) and data.get("success") is True
        and data.get("batchId") in (None, "") and data.get("contentVersion") == 0
        and not isinstance(data.get("contentVersion"), bool) and data.get("items") == []
    )
    expected = "" if absence else batch_id
    snapshot = _snapshot(data, expected)
    if snapshot is None:
        return _unavailable(_listing_problem(data, expected), batch_id)
    if not snapshot["batchId"]:
        return _unavailable("batch_missing", batch_id) if snapshot["items"] else snapshot
    batch_status = data.get("batchStatus")
    rows_by_id = {int(item["id"]): item for item in data["items"]}
    rows = []
    for row in snapshot["items"]:
        item = rows_by_id[row["id"]]
        problem = _row_contract_problem(batch_status, item)
        if problem:
            return _unavailable(problem, batch_id)
        rows.append({
            **row,
            "weight": item["persistedWeight"],
            "_targetPhraseId": item["targetPhraseId"],
            "_targetFingerprint": item["targetFingerprint"],
        })
    if rows:
        checked = await listed(**identity, batch_id=snapshot["batchId"])
        verify = _snapshot(checked, snapshot["batchId"])
        if verify is None:
            return _unavailable("verify_" + _listing_problem(checked, snapshot["batchId"]), batch_id)
        if (
            verify["contentVersion"] != snapshot["contentVersion"]
            or checked.get("batchStatus") != batch_status
            or [row["id"] for row in verify["items"]] != [row["id"] for row in rows]
        ):
            return _unavailable("changed_between_reads", batch_id)
    return {**snapshot, "items": rows, "batchStatus": batch_status}


def _requested_receipt_items(name: str, args: Dict, result: Dict) -> list:
    """Keep requested rows only as labels; they are never proof of a write."""
    if name == "keytao_shift_phrase_code":
        plan = result.get("shiftPlan") or {}
        rows = (plan.get("plannedItems") or plan.get("items")) if isinstance(plan, dict) else None
        if not isinstance(rows, list) or not rows:
            rows = [{"word": args.get("word"), "code": args.get("target_code"), "action": "Create",
                     **({"type": args["target_type"]} if args.get("target_type") else {})},
                    *(args.get("additional_items") or []), *(args.get("additional_shift_items") or [])]
    elif name == "keytao_batch_add_to_draft":
        rows = args.get("items") or []
    elif name in {"keytao_create_phrase", "keytao_update_draft_item_weight"}:
        rows = [args]
    else:
        rows = []
    requested = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("word"):
            continue
        item = {field: row[field] for field in _FIELDS if field in row}
        for source, target in (("old_word", "oldWord"), ("needs_manual_review", "needsManualReview")):
            if source in row:
                item[target] = row[source]
        requested.append(item)
    return requested


def _receipt_delta_is_bound(name: str, args: Dict, result: Dict, before: Dict, after: Dict, written: list, updated: list) -> bool:
    """Bind snapshot changes to the acknowledged mutation, not a later batch view."""
    batch_id = result.get("batchId")
    if not isinstance(batch_id, str) or not batch_id or after.get("batchId") != batch_id:
        return False
    absence = (before.get("batchId") in (None, "") and before.get("items") == []
               and type(before.get("contentVersion")) is int and before["contentVersion"] == 0)
    if before.get("batchId") != batch_id and not absence:
        return False
    version = result.get("contentVersion")
    version_known = type(version) is int and version >= 0
    if version_known and after.get("contentVersion") != version:
        return False
    count = result.get("pullRequestCount")
    count_known = type(count) is int and count >= 0
    if count_known and count != len(written):
        return False
    if not version_known and not count_known:
        return False

    requested = _requested_receipt_items(name, args, result)
    for row in written:
        match = next((index for index, item in enumerate(requested) if (
            all(row.get(field) == item.get(field) for field in ("word", "code", "oldWord"))
            and row.get("action") == (item.get("action") or "Create")
            and (item.get("type") is None or row.get("type") == item["type"])
            and (version_known or item.get("weight") is None or row.get("weight") == item["weight"])
        )), None)
        if match is None:
            return False
        requested.pop(match)

    old = {row["id"]: row for row in before["items"]}
    new = {row["id"]: row for row in after["items"]}
    # A row count cannot authenticate intervening updates or removals.
    if not version_known and (updated or any(item_id not in new for item_id in old)):
        return False
    plan = result.get("shiftPlan") or {}
    updates = list(plan.get("draftUpdates") or []) if isinstance(plan, dict) else []
    if name == "keytao_update_draft_item_weight":
        updates = [{"word": args.get("word"), "code": args.get("code"), "toWeight": args.get("weight")}]
    for row in updated:
        previous = old[row["id"]]
        if any(previous.get(field) != row.get(field) for field in _FIELDS if field != "weight"):
            return False
        match = next((index for index, item in enumerate(updates) if (
            isinstance(item, dict) and item.get("word") == row.get("word")
            and item.get("code") == row.get("code") and item.get("toWeight") == row.get("weight")
            and ("fromWeight" not in item or item["fromWeight"] == previous.get("weight"))
        )), None)
        if match is None:
            return False
        updates.pop(match)
    return True


def _attach_receipt_delta(name: str, args: Dict, result: Dict, before: Optional[Dict], after: Optional[Dict]) -> Dict:
    """Project this invocation's verified PR delta, independently of the undo turn."""
    if name in {"keytao_remove_draft_item", "keytao_batch_remove_draft_items", "keytao_recall_batch"}:
        return dict(result)
    receipt = {**result, "requestedItems": _requested_receipt_items(name, args, result),
               "writtenItems": [], "updatedItems": []}
    receipt.pop("receiptItemsUnavailable", None)
    if (name == "keytao_submit_batch"
            or any(result.get(flag) for flag in ("noWrite", "alreadyApplied", "replayedResolvedMutation"))):
        return receipt
    if before is None or after is None:
        receipt["receiptItemsUnavailable"] = True
        return receipt
    old = {row["id"]: row for row in before["items"]}
    for row in after["items"]:
        item = {field: row.get(field) for field in _FIELDS}
        previous = old.get(row["id"])
        if previous is None:
            receipt["writtenItems"].append(item)
        elif any(previous.get(field) != row.get(field) for field in _FIELDS):
            if previous.get("weight") != row.get("weight"):
                item["previousWeight"] = previous.get("weight")
            receipt["updatedItems"].append(item)
    if not _receipt_delta_is_bound(name, args, result, before, after, receipt["writtenItems"], receipt["updatedItems"]):
        receipt.update(writtenItems=[], updatedItems=[], receiptItemsUnavailable=True)
    return receipt


def _has_normalized_tool_delta(result: Dict) -> bool:
    """Only an actual tool result can supply an already verified delta without capture."""
    if result.get("receiptItemsUnavailable") or not any(field in result for field in ("writtenItems", "updatedItems")):
        return False
    seen = set()
    for field in ("writtenItems", "updatedItems"):
        rows = result.get(field, [])
        if not isinstance(rows, list):
            return False
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] <= 0
                    or row["id"] in seen or row.get("action") not in {"Create", "Delete", "Change"}
                    or any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("word", "code", "type"))):
                return False
            seen.add(row["id"])
    return True


async def invoke_with_operation_journal(name: str, args: Dict, invoke: Callable, get_tool: Callable) -> Any:
    """Wrap the single effective-tool boundary, including model ticket replays."""
    capture = current_operation_capture.get()
    if name not in _MUTATION_TOOLS:
        return await invoke(**args)
    if capture is None:
        result = await invoke(**args)
        if isinstance(result, dict) and (
            any(result.get(flag) for flag in ("noWrite", "alreadyApplied", "replayedResolvedMutation"))
            or (_will_write(name, args) and (result.get("success") is True or result.get("partialWrite")))
        ) and result.get("requiresConfirmation") is not True:
            if (not any(result.get(flag) for flag in ("noWrite", "alreadyApplied", "replayedResolvedMutation"))
                    and _has_normalized_tool_delta(result)):
                return {**result,
                        "requestedItems": result.get("requestedItems", _requested_receipt_items(name, args, result)),
                        "writtenItems": [dict(row) for row in result.get("writtenItems", [])],
                        "updatedItems": [dict(row) for row in result.get("updatedItems", [])]}
            return _attach_receipt_delta(name, args, result, None, None)
        return result
    store = get_default_draft_mutation_claim_store()
    if store.actor_has_running_undo(capture.platform, capture.actor):
        return {"success": False, "message": "上一笔撤销仍在核验中，本次未写入；请先完成原撤销。"}
    if not _will_write(name, args):
        result = await invoke(**args)
        if isinstance(result, dict) and any(
            result.get(flag) for flag in ("noWrite", "alreadyApplied", "replayedResolvedMutation")
        ):
            return _attach_receipt_delta(name, args, result, None, None)
        return result
    listed = get_tool("keytao_list_draft_items")
    identity = {"platform": capture.platform, "platform_id": capture.actor}
    batch_id = str(args.get("batch_id") or "")
    # Submit/recall change status; no post-submit list or current-batch lookup.
    before = None
    if name != "keytao_recall_batch":
        before = await _read_snapshot(
            listed, identity, batch_id,
            allow_absence=(args.get("expected_content_version") == 0 and not isinstance(args.get("expected_content_version"), bool)),
        )
        if before is None:
            return _snapshot_unavailable_result(name, batch_id)
    result = await invoke(**args)
    if (not isinstance(result, dict) or result.get("requiresConfirmation") is True
            or (result.get("success") is not True and not result.get("partialWrite"))):
        return result
    if result.get("replayedResolvedMutation") or result.get("alreadyApplied") or result.get("noWrite"):
        return _attach_receipt_delta(name, args, result, before, before)
    batch_id = str(result.get("batchId") or batch_id or "")
    if result.get("partialWrite"):
        _record_reminder_write(store, capture.scope, identity, batch_id, None, str(result.get("batchUrl") or ""))
    if name == "keytao_submit_batch":
        after = dict(before or {})
        version = result.get("contentVersion")
        if isinstance(version, int) and not isinstance(version, bool):
            after["contentVersion"] = version
    else:
        after = await _read_snapshot(listed, identity, batch_id) if batch_id else None
    result = _attach_receipt_delta(name, args, result, before, after)
    if result.get("success") is not True:
        _record_reminder_write(store, capture.scope, identity, batch_id, after, str(result.get("batchUrl") or ""))
        return result
    if capture.before is None:
        capture.before = before
    prior = capture.payload or {}
    payload = {
        "operationId": capture.operation_id, "completedAt": time.time(),
        "before": capture.before, "after": after,
        "batchId": batch_id, "batchUrl": str(result.get("batchUrl") or (after or {}).get("batchUrl") or prior.get("batchUrl") or ""),
        "submitted": name == "keytao_submit_batch" or bool(prior.get("submitted")),
        "tools": list(dict.fromkeys([*prior.get("tools", []), name])),
    }
    capture.payload = payload
    store.save_completed_operation(capture.scope, capture.platform, capture.actor, payload)
    return result


def _clean_command(message: str) -> str:
    return re.sub(r"[\s。！!，,]+$", "", str(message or "").strip())


def _operation_rows(record: Dict) -> Optional[list]:
    before, after = record.get("before"), record.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    old = {row["id"]: row for row in before["items"]}
    return [row for row in after["items"] if old.get(row["id"]) != row]


def _restore_rows(record: Dict) -> list:
    before, after = record.get("before") or {}, record.get("after") or {}
    current = {row["id"]: row for row in after.get("items", [])}
    return [row for row in before.get("items", []) if current.get(row["id"]) != row]


def _semantic_rows(rows: list) -> list:
    return sorted(
        (json.dumps({key: row.get(key) for key in (*_FIELDS[1:], "_targetPhraseId", "_targetFingerprint")}, ensure_ascii=False, sort_keys=True) for row in rows),
    )


async def _restore_targets_unchanged(rows: list) -> bool:
    """Never refresh an old Change/Delete capability onto a changed live target."""
    for row in rows:
        if row["action"] not in {"Change", "Delete"}:
            continue
        target_id, fingerprint = row.get("_targetPhraseId"), row.get("_targetFingerprint")
        if not isinstance(target_id, int) or not isinstance(fingerprint, str):
            return False
        word = row.get("oldWord") if row["action"] == "Change" else row["word"]
        matched = False
        for page in range(1, 33):
            data = await http_client.keytao_json("GET", "/api/phrases/by-word", params={"word": word, "page": page}, timeout=10.0)
            for phrase in data.get("phrases", []):
                if phrase.get("id") != target_id:
                    continue
                target = {key: phrase.get(key) for key in ("id", "word", "code", "type", "weight", "remark")}
                target.update(status="Finish", userId=(phrase.get("user") or {}).get("id"))
                digest = hashlib.sha256(json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                matched = digest == fingerprint
            if matched or page >= (data.get("pagination") or {}).get("totalPages", 0):
                break
        if not matched:
            return False
    return True


@observe_tool_call
async def _restore_request(identity: Dict, batch_id: str, items: list, **ticket: Any) -> Dict:
    """Restore a persisted exact set through the existing strict batch CAS API."""
    return await http_client.keytao_json(
        "POST", "/api/bot/pull-requests/batch",
        platform=identity["platform"], platform_id=identity["platform_id"],
        json_body={"platform": identity["platform"], "platformId": identity["platform_id"], "batchId": batch_id, "items": items, **ticket},
        allow_status={400, 409}, timeout=30.0, retries=0,
        idempotent=ticket.get("confirmed") is not True,
    )


def operation_description(record: Dict) -> str:
    rows = _operation_rows(record)
    if rows is None:
        rows = (record.get("after") or {}).get("items", [])
    parts = []
    for row in rows:
        prefix = {"Create": "新增", "Delete": "删除", "Change": "修改"}.get(row.get("action"), "变更")
        parts.append(f"{prefix} {row['word']}@{row['code']}")
    for row in _restore_rows(record):
        parts.append(f"原草稿 {row['word']}@{row['code']}")
    return "、".join(parts) or ("提交草稿" if record.get("submitted") else "最近草稿操作")


def _confirmation(record: Dict, reason: str) -> str:
    url = str(record.get("batchUrl") or "").strip()
    url_part = f"；{url} " if url else ""
    return f"{reason}；最近操作：{operation_description(record)}{url_part}；是否整笔撤销？请引用本条回复「是」或「否」。"


def _confirmation_prompt_matches(reply_reference: Any, stored_prompt: str, platform: str) -> bool:
    if not stored_prompt or not getattr(reply_reference, "is_to_bot", False):
        return False
    quoted_text = str(getattr(reply_reference, "text", "") or "").strip()
    expected = str(stored_prompt).strip()
    if not quoted_text:
        return False
    if quoted_text == expected:
        return True
    normalized_quoted = re.sub(
        r"\s+",
        " ",
        render_platform_public_links(quoted_text, platform).strip(),
    )
    normalized_expected = re.sub(
        r"\s+",
        " ",
        render_platform_public_links(expected, platform).strip(),
    )
    return normalized_quoted == normalized_expected


def has_pending_completed_undo_action(key: Any, message: str, reply_reference: Any) -> bool:
    """Return True when a bare undo/cancel/quote reply belongs to completed_draft_undo or draft_recall."""
    command = _clean_command(message)
    if not command:
        return False
    if command in {"撤销", "撤回", "回滚"}:
        return True
    scope = conversation_scope(key)
    record = get_default_draft_mutation_claim_store().completed_operation(scope)
    if not record or record.get("status") not in {"ready", "undoing"}:
        return False
    if _confirmation_prompt_matches(
        reply_reference,
        str(record.get("confirmationPrompt") or ""),
        str(getattr(key, "platform", "") or ""),
    ):
        return command in _YES_WORDS | _NO_WORDS
    if command == "取消":
        if record.get("status") == "undoing":
            return True
        completed_at = record.get("completedAt")
        return bool(
            record.get("latestActorWrite") == record.get("operationId")
            and isinstance(completed_at, (int, float))
            and 0 <= time.time() - completed_at <= UNDO_WINDOW_SECONDS
        )
    return False


async def handle_completed_undo(key: Any, message: str, reply_reference: Any, get_tool: Callable) -> Optional[str]:
    """Resolve a literal undo, or a native quote-confirm, before any model call."""
    command = _clean_command(message)
    scope = conversation_scope(key)
    store = get_default_draft_mutation_claim_store()
    record = store.completed_operation(scope)
    quoted = bool(
        record
        and _confirmation_prompt_matches(
            reply_reference,
            str(record.get("confirmationPrompt") or ""),
            str(getattr(key, "platform", "") or ""),
        )
    )
    if command not in _UNDO_WORDS and not (quoted and command in _YES_WORDS | _NO_WORDS):
        if re.fullmatch(r"(?:取消|撤销|撤回|回滚)[？?]+", command):
            return "这条消息是在询问撤销，尚未执行。"
        return None
    if record is None:
        if command in {"撤回", "撤销"}:
            return None
        return "当前对话没有可核验的已完成写入，未执行撤销。"
    link = str(record.get("batchUrl") or "")
    if quoted and command in _NO_WORDS:
        record.pop("confirmationPrompt", None)
        store.update_completed_operation(scope, record["operationId"], record["status"], record["status"], record)
        return f"已保留这笔操作。草稿地址：{link}"
    if record["status"] == "undone":
        return str(record.get("undoReceipt") or f"这笔操作此前已撤销。草稿地址：{link}")
    rows = _operation_rows(record)
    restoring = _restore_rows(record)
    submit_only = rows == [] and record.get("tools") == ["keytao_submit_batch"]
    if rows is None or (not rows and not restoring and not submit_only):
        return f"最近操作：{operation_description(record)}；其原草稿条目已被修改或移除，当前接口无法完整恢复，未执行撤销。草稿地址：{link}"
    if record["status"] == "ready" and any(
        marker in str(row.get("remark") or "")
        for row in restoring for marker in _SERVER_REVIEW_DELIMITERS
    ):
        return f"原草稿备注含服务端审核记录，当前接口不允许原样恢复；本次未撤销任何条目。草稿地址：{link}"
    if restoring and record["status"] == "ready":
        try:
            targets_unchanged = await _restore_targets_unchanged(restoring)
        except Exception:
            targets_unchanged = False
        if not targets_unchanged:
            return f"原草稿修改或删除所绑定的词库条目已变化或未能核验，未执行撤销。草稿地址：{link}"
    identity = {"platform": key.platform, "platform_id": key.actor_id}
    capture = current_operation_capture.get()
    immediate = bool(
        capture and capture.scope == scope and capture.previous_turn == record["operationId"]
        and 0 <= time.time() - record["completedAt"] <= UNDO_WINDOW_SECONDS
        and record.get("latestActorWrite") == record["operationId"]
    )
    @observe_tool_call
    async def call(name: str, **arguments: Any) -> Dict:
        try:
            result = await get_tool(name)(**identity, **arguments)
        except Exception:
            if _will_write(name, arguments):
                _record_reminder_write(store, scope, identity, record["batchId"], None, link)
            raise
        if (
            _will_write(name, arguments) and isinstance(result, dict)
            and (result.get("success") is True or result.get("partialWrite"))
            and not any(result.get(flag) for flag in ("noWrite", "alreadyApplied", "replayedResolvedMutation"))
        ):
            _record_reminder_write(store, scope, identity, record["batchId"], None, link)
        return result if isinstance(result, dict) else {"success": False, "message": "工具返回格式不完整"}

    async def ask(reason: str, snapshot: Optional[Dict] = None) -> str:
        prompt = _confirmation(record, reason)
        record["confirmationPrompt"] = prompt
        record["confirmationVersion"] = (snapshot or record.get("after") or {}).get("contentVersion")
        store.update_completed_operation(scope, record["operationId"], record["status"], record["status"], record)
        return prompt

    if record["status"] == "ready" and not immediate and not (quoted and command in _YES_WORDS):
        return await ask("距离上次写入已有一段时间或其后有其他操作")
    batch_id = record["batchId"]
    if record.get("submitted") and not record.get("recalled"):
        if record.get("recallStarted"):
            claim = store.get(key.platform, key.actor_id) or {}
            payload = claim.get("payload") or {}
            original_version = record.get("recallVersion", record["after"]["contentVersion"])
            if (
                claim.get("operationKind") == "recall" and claim.get("status") == "inflight"
                and payload.get("batchId") == batch_id and payload.get("contentVersion") == original_version
            ):
                recovered = await _read_snapshot(get_tool("keytao_list_draft_items"), identity, batch_id)
                if (
                    recovered is not None and recovered.get("batchStatus") == "Draft"
                    and recovered["contentVersion"] == original_version + 1
                    and recovered["items"] == record["after"]["items"]
                ):
                    store.resolve(key.platform, key.actor_id, "recall", claim["fingerprint"], {
                        "success": True, "alreadyApplied": True, "batchId": batch_id,
                        "contentVersion": recovered["contentVersion"], "batchUrl": link,
                        "message": "已核验原批次撤回生效",
                    })
        preview = await call("keytao_recall_batch")
        expected_recall_version = record.get("confirmationVersion") if quoted else record["after"]["contentVersion"]
        recovered_recall = False
        if record.get("recallStarted") and preview.get("success") is True and (
            preview.get("alreadyApplied") is True or preview.get("replayedResolvedMutation") is True
        ):
            claim = store.get(key.platform, key.actor_id) or {}
            payload, result = claim.get("payload") or {}, claim.get("result") or {}
            original_version = record.get("recallVersion", record["after"]["contentVersion"])
            recovered_recall = bool(
                claim.get("operationKind") == "recall" and claim.get("status") == "resolved"
                and payload.get("batchId") == batch_id and payload.get("contentVersion") == original_version
                and result.get("success") is True and result.get("batchId") == batch_id
                and preview.get("batchId") == batch_id and preview.get("contentVersion") == original_version + 1
            )
        if (
            (preview.get("requiresConfirmation") is not True and not recovered_recall)
            or preview.get("batchId") != batch_id
        ):
            return f"原批次提审状态已变化，未撤回或撤销。草稿地址：{link}"
        if not recovered_recall and preview.get("contentVersion") != expected_recall_version:
            return await ask("原批次提审后又有变化", {"contentVersion": preview.get("contentVersion")})
        if record["status"] == "ready":
            if not store.update_completed_operation(scope, record["operationId"], "ready", "undoing", record):
                return f"这笔撤销已由另一请求接手。草稿地址：{link}"
            record["status"] = "undoing"
        record["recallStarted"] = True
        record["recallVersion"] = record.get("recallVersion", preview["contentVersion"])
        store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
        recalled = preview if recovered_recall else await call("keytao_recall_batch", batch_id=batch_id, expected_content_version=preview["contentVersion"])
        if recalled.get("success") is not True or recalled.get("batchId") != batch_id:
            if (
                recalled.get("success") is False
                and not recalled.get("uncertain")
                and not recalled.get("transportError")
                and not record.get("recalled")
            ):
                record.pop("recallStarted", None)
                record.pop("recallVersion", None)
                if store.update_completed_operation(scope, record["operationId"], "undoing", "ready", record):
                    record["status"] = "ready"
            return f"撤回提审未确认完成，尚未撤销条目：{recalled.get('message', '结果不确定')}。草稿地址：{link}"
        record["recalled"] = True
        store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    if submit_only and record.get("recalled"):
        snapshot = await _read_snapshot(get_tool("keytao_list_draft_items"), identity, batch_id)
        if snapshot is None or snapshot["items"] != record["before"]["items"]:
            return f"已撤回提审，但草稿条目仍待核验。草稿地址：{link}"
        _record_reminder_write(store, scope, identity, batch_id, snapshot, link)
        receipt = f"✅ 已撤销本次提审，原草稿条目已保留。草稿地址：{link}"
        record["undoReceipt"] = receipt
        store.update_completed_operation(scope, record["operationId"], "undoing", "undone", record)
        return receipt
    snapshot = await _read_snapshot(get_tool("keytao_list_draft_items"), identity, batch_id)
    if snapshot is None:
        return f"未能核验原批次的完整草稿，尚未撤销条目。草稿地址：{link}"
    current = {row["id"]: row for row in snapshot["items"]}
    if record["status"] == "undoing" and record.get("deleteStarted") and all(row["id"] not in current for row in rows):
        result = record.get("deleteResult") or {}
        if result.get("success") is not True:
            claim = store.get(key.platform, key.actor_id)
            payload = (claim or {}).get("payload") or {}
            if (
                (claim or {}).get("operationKind") != "delete"
                or payload.get("batchId") != batch_id
                or payload.get("ids") != [row["id"] for row in rows]
            ):
                return f"原条目当前已不存在，但没有本次撤销的成功回执，无法确认由本次撤销完成。草稿地址：{link}"
            result = await call("keytao_batch_remove_draft_items", ids=payload["ids"], batch_id=batch_id)
        if result.get("success") is not True or result.get("batchId") != batch_id or result.get("successCount") != len(rows):
            return f"原条目已不存在，但本次撤销结果仍未确认。草稿地址：{link}"
        deleted = True
    else:
        deleted = False
        if any(current.get(row["id"]) != row for row in rows):
            return f"原操作的条目已变化，未继续撤销。草稿地址：{link}"
        expected = record.get("confirmationVersion") if quoted else record["after"]["contentVersion"]
        if record["status"] == "ready" and snapshot["contentVersion"] != expected:
            return await ask("写入后草稿又有变化", snapshot)
        if record["status"] == "ready":
            if not store.update_completed_operation(scope, record["operationId"], "ready", "undoing", record):
                return f"这笔撤销已由另一请求接手。草稿地址：{link}"
            record["status"] = "undoing"
        ids = [row["id"] for row in rows]
        if not ids:
            record["deleteStarted"] = True
            record["deleteResult"] = {"success": True, "batchId": batch_id, "successCount": 0}
            record["undoRemaining"] = snapshot["items"]
            store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
            deleted = True
        else:
            result = await _delete_operation_rows(call, store, scope, record, snapshot, rows)
            if result is not None:
                return result
            deleted = True
    verified = await _read_snapshot(get_tool("keytao_list_draft_items"), identity, batch_id)
    if not deleted or verified is None or any(row["id"] in {item["id"] for item in verified["items"]} for row in rows):
        return f"删除请求已返回，但尚未核验整笔撤销完成。草稿地址：{link}"
    verified_by_id = {item["id"]: item for item in verified["items"]}
    if any(verified_by_id.get(item["id"]) != item for item in record.get("undoRemaining", [])):
        return f"本次操作的条目已撤销，但其余草稿又有变化，尚未确认完整恢复。草稿地址：{link}"
    _record_reminder_write(store, scope, identity, batch_id, verified, link)
    if restoring:
        restore_error = await _restore_original_rows(store, scope, record, verified, restoring, identity, get_tool)
        if restore_error:
            return restore_error
    receipt = f"✅ {'已先撤回提审，并' if record.get('recalled') else '已'}撤销整笔操作：{operation_description(record)}。草稿地址：{link}"
    record["undoReceipt"] = receipt
    store.update_completed_operation(scope, record["operationId"], "undoing", "undone", record)
    return receipt


async def _delete_operation_rows(call: Callable, store: Any, scope: str, record: Dict, snapshot: Dict, rows: list) -> Optional[str]:
    batch_id, link = record["batchId"], record["batchUrl"]
    ids = [row["id"] for row in rows]
    targets = [{field: row[field] for field in ("id", "word", "code", "action", "type")} for row in rows]
    try:
        preview = await call("keytao_batch_remove_draft_items", ids=ids, batch_id=batch_id)
    except Exception:
        _release_unstarted_undo(store, scope, record)
        return f"撤销检查未完成，尚未撤销条目。草稿地址：{link}"
    if (
        preview.get("requiresConfirmation") is not True or preview.get("batchId") != batch_id
        or preview.get("contentVersion") != snapshot["contentVersion"] or preview.get("targets") != targets
        or not re.fullmatch(r"[0-9a-f]{64}", str(preview.get("targetDigest") or ""))
    ):
        _release_unstarted_undo(store, scope, record)
        return f"撤销检查的条目或版本不一致，尚未撤销条目。草稿地址：{link}"
    record["deleteStarted"] = True
    record["undoRemaining"] = [row for row in snapshot["items"] if row["id"] not in ids]
    store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    result = await call(
        "keytao_batch_remove_draft_items", ids=ids, batch_id=batch_id,
        expected_content_version=preview["contentVersion"], expected_target_digest=preview["targetDigest"], expected_targets=targets,
    )
    if result.get("success") is not True or result.get("batchId") != batch_id or result.get("successCount") != len(ids):
        return f"撤销尚未确认全部完成：{result.get('message', '结果不完整')}。草稿地址：{link}"
    record["deleteResult"] = result
    store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    return None


def _release_unstarted_undo(store: Any, scope: str, record: Dict) -> None:
    """A rejected read-only preview must not leave a permanent actor fence."""
    if record.get("recallStarted") or record.get("restoreStarted") or (
        record.get("deleteStarted") and _operation_rows(record)
    ):
        return
    for field in ("deleteStarted", "deleteResult", "undoRemaining"):
        record.pop(field, None)
    if store.update_completed_operation(scope, record["operationId"], "undoing", "ready", record):
        record["status"] = "ready"


async def _restore_original_rows(store: Any, scope: str, record: Dict, snapshot: Dict, restoring: list, identity: Dict, get_tool: Callable) -> Optional[str]:
    batch_id, link = record["batchId"], record["batchUrl"]
    remaining_ids = {row["id"] for row in record["undoRemaining"]}

    def is_restored(current: Dict) -> bool:
        restored = [row for row in current["items"] if row["id"] not in remaining_ids]
        remaining = [row for row in current["items"] if row["id"] in remaining_ids]
        return (
            _semantic_rows(restored) == _semantic_rows(restoring)
            and remaining == record["undoRemaining"]
            and current["contentVersion"] == record["restoreVersion"] + 1
        )

    if record.get("restoreStarted"):
        if is_restored(snapshot):
            _record_reminder_write(store, scope, identity, batch_id, snapshot, link)
            record["restoreVerified"] = True
            store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
            return None
        return f"本次新条目已移除，恢复原草稿的请求仍待核验；已保留原操作记录，未重复写入。草稿地址：{link}"
    if snapshot["items"] != record["undoRemaining"]:
        return f"本次新条目已移除，但恢复前草稿又有变化，尚未恢复原条目。草稿地址：{link}"
    items = [{field: row[field] for field in _FIELDS[1:] if row.get(field) is not None} for row in restoring]
    try:
        preview = await _restore_request(identity, batch_id, items, confirmed=False, previewOnly=True)
    except Exception:
        _release_unstarted_undo(store, scope, record)
        return f"本次新条目已移除，原草稿恢复检查失败，尚未恢复原条目。草稿地址：{link}"
    if (
        preview.get("requiresConfirmation") is not True or preview.get("batchId") != batch_id
        or preview.get("contentVersion") != snapshot["contentVersion"]
        or not re.fullmatch(r"[0-9a-f]{64}", str(preview.get("warningDigest") or ""))
    ):
        _release_unstarted_undo(store, scope, record)
        return f"本次新条目已移除，原草稿尚未恢复：{preview.get('message', '恢复检查的批次或版本不一致')}。草稿地址：{link}"
    try:
        targets_unchanged = await _restore_targets_unchanged(restoring)
    except Exception:
        targets_unchanged = False
    if not targets_unchanged:
        _release_unstarted_undo(store, scope, record)
        return f"原草稿的修改或删除目标在恢复检查期间发生变化，尚未恢复原条目。草稿地址：{link}"
    record["restoreStarted"] = True
    record["restoreVersion"] = snapshot["contentVersion"]
    record["restoreItems"] = items
    record["restoreWarningDigest"] = preview["warningDigest"]
    store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    try:
        result = await _restore_request(
            identity, batch_id, items, confirmed=True,
            expectedContentVersion=record["restoreVersion"], expectedWarningDigest=record["restoreWarningDigest"],
        )
    except Exception:
        _record_reminder_write(store, scope, identity, batch_id, None, link)
        return f"本次新条目已移除，恢复原草稿的结果不确定；已锁定原操作，未重复写入。草稿地址：{link}"
    if result.get("success") is True or result.get("partialWrite"):
        _record_reminder_write(store, scope, identity, batch_id, None, link)
    record["restoreResult"] = result
    if result.get("success") is False:
        record["restoreStarted"] = False
    store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    if result.get("success") is not True or result.get("batchId") != batch_id or result.get("pullRequestCount") != len(items):
        return f"本次新条目已移除，原草稿恢复尚未全部确认：{result.get('message', '返回结果不完整')}。草稿地址：{link}"
    verified = await _read_snapshot(get_tool("keytao_list_draft_items"), identity, batch_id)
    if verified is None or not is_restored(verified):
        return f"原草稿恢复请求已返回，但编码、权重、审词标记或备注仍未全部核验。草稿地址：{link}"
    _record_reminder_write(store, scope, identity, batch_id, verified, link)
    record["restoreVerified"] = True
    store.update_completed_operation(scope, record["operationId"], "undoing", "undoing", record)
    return None
