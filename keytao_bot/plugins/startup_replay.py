"""Replay recent unanswered OneBot group messages after reconnect."""

from __future__ import annotations

import math
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from nonebot import get_driver
from nonebot.adapters import Bot
from nonebot.exception import FinishedException
from nonebot.log import logger

from ..harness.state import SQLiteConversationStateStore


def _bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


STARTUP_REPLAY_MAX_AGE_MINUTES = _bounded_env_int(
    "KEYTAO_STARTUP_REPLAY_MAX_AGE_MINUTES",
    60,
    1,
    60,
)
STARTUP_REPLAY_HISTORY_COUNT = _bounded_env_int(
    "KEYTAO_STARTUP_REPLAY_HISTORY_COUNT",
    100,
    1,
    200,
)
_TURN_TRACKER_RETENTION_SECONDS = 7200.0
_TURN_TRACKER_MAX_RECENT_PER_GROUP = 500

_CQ_REPLY_RE = re.compile(r"\[CQ:reply,[^\]]*?\bid=(-?\d+)[^\]]*\]")
_CQ_AT_RE = re.compile(r"\[CQ:at,[^\]]*?\bqq=([0-9]+|all)[^\]]*\]")
_CQ_ANY_RE = re.compile(r"\[CQ:[^\]]+\]")
_LEADING_BOT_ADDRESS_RE = re.compile(r"^(?:\s*@?喵喵[\s,:：，、]*)+")
_TRAILING_PUNCT_RE = re.compile(r"[\s?.!。？！~～…]+$")
_PERSONAL_OR_CONTEXTUAL_RE = re.compile(
    r"(?:^/|草稿|提交|提审|撤回|清空|绑定|/bind|/clear|确认|取消|加入|换码|顺延|"
    r"重排|排序|删除|删词|删掉|加词|添加|新增|改码|改到|改为|改成|换成|替换|顶替|"
    r"^[0-9]+$|^(?:这|那|它|他|她|刚才|刚刚|上面|前面|你有什么办法|怎么办|怎么解决|有办法吗|你怎么看))"
)


@dataclass
class StartupReplayCounts:
    fetched: int = 0
    replayed: int = 0
    skipped_answered: int = 0
    skipped_not_addressed: int = 0
    skipped_before_marker: int = 0
    skipped_too_old: int = 0
    skipped_invalid: int = 0
    skipped_duplicate: int = 0
    skipped_in_flight: int = 0
    failed: int = 0

    def add(self, other: "StartupReplayCounts") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass(frozen=True)
class GroupTurnRecord:
    group_id: str
    message_id: str
    identity: tuple[float, int]
    user_id: str
    normalized_question: str
    recorded_at: float


class GroupTurnTracker:
    """Track live in-flight and recently answered group turns for dedup."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._in_flight: dict[str, GroupTurnRecord] = {}
        self._recently_answered: dict[str, list[GroupTurnRecord]] = {}

    def begin(
        self,
        group_id: object,
        message_id: object,
        user_id: object,
        message_timestamp: object,
        normalized_question: str,
    ) -> Optional[str]:
        gid = str(group_id or "").strip()
        mid = str(message_id or "").strip()
        uid = str(user_id or "").strip()
        try:
            ts = float(message_timestamp)
            mid_int = int(mid)
        except (TypeError, ValueError):
            return None
        if not gid or not mid or not uid or not math.isfinite(ts) or ts <= 0:
            return None
        token = uuid.uuid4().hex
        self._in_flight[token] = GroupTurnRecord(
            group_id=gid,
            message_id=mid,
            identity=(ts, mid_int),
            user_id=uid,
            normalized_question=normalized_question,
            recorded_at=float(self._clock()),
        )
        return token

    def finish(self, token: Optional[str], *, answered: bool) -> None:
        if not token:
            return
        record = self._in_flight.pop(token, None)
        if record is None or not answered:
            return
        now = float(self._clock())
        finished = GroupTurnRecord(
            group_id=record.group_id,
            message_id=record.message_id,
            identity=record.identity,
            user_id=record.user_id,
            normalized_question=record.normalized_question,
            recorded_at=now,
        )
        bucket = self._recently_answered.setdefault(record.group_id, [])
        bucket.append(finished)
        self._prune_bucket(record.group_id, now)

    def _prune_bucket(self, group_id: str, now: Optional[float] = None) -> None:
        bucket = self._recently_answered.get(group_id)
        if not bucket:
            return
        cutoff = float(self._clock() if now is None else now) - _TURN_TRACKER_RETENTION_SECONDS
        kept = [item for item in bucket if item.recorded_at >= cutoff]
        if len(kept) > _TURN_TRACKER_MAX_RECENT_PER_GROUP:
            kept = kept[-_TURN_TRACKER_MAX_RECENT_PER_GROUP:]
        if kept:
            self._recently_answered[group_id] = kept
        else:
            self._recently_answered.pop(group_id, None)

    def is_message_in_flight(self, group_id: str, message_id: str) -> bool:
        return any(
            record.group_id == group_id and record.message_id == message_id
            for record in self._in_flight.values()
        )

    def is_message_answered(self, group_id: str, message_id: str) -> bool:
        self._prune_bucket(group_id)
        return any(
            record.message_id == message_id
            for record in self._recently_answered.get(group_id, ())
        )

    def has_later_same_question(
        self,
        group_id: str,
        *,
        after_identity: tuple[float, int],
        user_id: str,
        normalized_question: str,
        allow_cross_user: bool = False,
    ) -> bool:
        if not normalized_question:
            return False
        self._prune_bucket(group_id)
        candidates = [
            *(
                record
                for record in self._in_flight.values()
                if record.group_id == group_id
            ),
            *self._recently_answered.get(group_id, ()),
        ]
        for record in candidates:
            if record.identity <= after_identity:
                continue
            if record.normalized_question != normalized_question:
                continue
            if record.user_id == user_id or allow_cross_user:
                return True
        return False


group_turn_tracker = GroupTurnTracker()
_active_replay_bots: set[str] = set()


def _message_identity(row: object) -> Optional[tuple[float, int]]:
    if not isinstance(row, dict):
        return None
    try:
        timestamp = float(row.get("time"))
        message_id = int(str(row.get("message_id")))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(timestamp) or timestamp <= 0:
        return None
    return timestamp, message_id


def _row_user_id(row: object) -> str:
    if not isinstance(row, dict):
        return ""
    sender = row.get("sender")
    sender_id = sender.get("user_id") if isinstance(sender, dict) else ""
    return str(row.get("user_id") or sender_id or "").strip()


def _extract_row_segments_info(row: object) -> tuple[set[str], set[str], str]:
    """Extract (reply_ids, at_user_ids, plain_text) from one history row."""
    reply_ids: set[str] = set()
    at_user_ids: set[str] = set()
    text_parts: list[str] = []
    if not isinstance(row, dict):
        return reply_ids, at_user_ids, ""

    message = row.get("message")
    if isinstance(message, list):
        for segment in message:
            if isinstance(segment, dict):
                seg_type = str(segment.get("type") or "").strip()
                data = segment.get("data") or {}
            else:
                seg_type = str(getattr(segment, "type", "") or "").strip()
                data = getattr(segment, "data", None) or {}
            if not isinstance(data, dict):
                continue
            if seg_type == "reply":
                rid = str(data.get("id") or data.get("message_id") or "").strip()
                if rid:
                    reply_ids.add(rid)
            elif seg_type == "at":
                qq = str(data.get("qq") or data.get("user_id") or "").strip()
                if qq and qq.lower() != "all":
                    at_user_ids.add(qq)
            elif seg_type == "text":
                piece = str(data.get("text") or "")
                if piece:
                    text_parts.append(piece)

    raw_text = ""
    if isinstance(message, str) and message:
        raw_text = message
    elif isinstance(row.get("raw_message"), str) and row.get("raw_message"):
        raw_text = str(row["raw_message"])

    if raw_text:
        for match in _CQ_REPLY_RE.finditer(raw_text):
            reply_ids.add(match.group(1))
        for match in _CQ_AT_RE.finditer(raw_text):
            if match.group(1).lower() != "all":
                at_user_ids.add(match.group(1))
        if not text_parts:
            text_parts.append(_CQ_ANY_RE.sub("", raw_text))

    if not text_parts and isinstance(row.get("text"), str):
        text_parts.append(str(row["text"]))

    return reply_ids, at_user_ids, "".join(text_parts)


def normalize_replay_question(source: object) -> str:
    """Normalize a group message's question text for duplicate suppression."""
    if isinstance(source, str):
        plain = _CQ_ANY_RE.sub("", source)
    elif isinstance(source, dict):
        _, _, plain = _extract_row_segments_info(source)
    else:
        getter = getattr(source, "get_plaintext", None)
        plain = str(getter() if callable(getter) else "")
    normalized = unicodedata.normalize("NFKC", plain)
    normalized = _LEADING_BOT_ADDRESS_RE.sub("", normalized).strip()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = _TRAILING_PUNCT_RE.sub("", normalized).strip()
    return normalized.lower()


def _is_slash_command(plain_text: str) -> bool:
    stripped = _LEADING_BOT_ADDRESS_RE.sub("", plain_text or "").strip()
    return stripped.startswith("/")


def _allows_cross_user_dedup(normalized_question: str) -> bool:
    """Allow cross-user dedup only for self-contained, non-personal queries."""
    if len(normalized_question) < 4:
        return False
    if _PERSONAL_OR_CONTEXTUAL_RE.search(normalized_question):
        return False
    return True


def begin_group_turn(
    event: object,
    *,
    tracker: Optional[GroupTurnTracker] = None,
) -> Optional[str]:
    """Register a live group message as currently in-flight."""
    group_id = str(getattr(event, "group_id", "") or "").strip()
    message_id = str(getattr(event, "message_id", "") or "").strip()
    message_timestamp = getattr(event, "time", None)
    user_getter = getattr(event, "get_user_id", None)
    user_id = str(
        user_getter() if callable(user_getter) else getattr(event, "user_id", "")
    ).strip()
    if not group_id or not message_id or not user_id or message_timestamp is None:
        return None
    active_tracker = tracker or group_turn_tracker
    return active_tracker.begin(
        group_id,
        message_id,
        user_id,
        message_timestamp,
        normalize_replay_question(event),
    )


def finish_group_turn(
    token: Optional[str],
    *,
    answered: bool,
    tracker: Optional[GroupTurnTracker] = None,
) -> None:
    """Mark a live group turn finished (answered or failed)."""
    active_tracker = tracker or group_turn_tracker
    active_tracker.finish(token, answered=answered)


def _history_group_event(
    bot: object,
    group_id: str,
    row: dict[str, Any],
    *,
    bot_message_ids: frozenset[str] = frozenset(),
) -> object:
    from nonebot.adapters.onebot.v11.event import GroupMessageEvent

    bot_id = str(getattr(bot, "self_id", "") or "").strip()
    reply_ids, at_user_ids, _ = _extract_row_segments_info(row)
    payload = dict(row)
    payload.update({
        "time": int(float(row["time"])),
        "self_id": int(bot_id),
        "post_type": "message",
        "message_type": "group",
        "sub_type": str(row.get("sub_type") or "normal"),
        "message_id": int(str(row["message_id"])),
        "user_id": int(_row_user_id(row)),
        "group_id": int(group_id),
        "font": int(row.get("font") or 0),
        "sender": row.get("sender") or {"user_id": int(_row_user_id(row))},
    })
    payload.setdefault("message", row.get("raw_message") or "")
    payload.setdefault("raw_message", str(row.get("raw_message") or ""))
    event = GroupMessageEvent.model_validate(payload)
    if (bot_id and bot_id in at_user_ids) or bool(reply_ids & bot_message_ids):
        event.to_me = True
    return event


@dataclass
class _WindowMessage:
    index: int
    identity: tuple[float, int]
    message_id: str
    user_id: str
    normalized_question: str
    already_processed: bool
    already_answered: bool
    in_flight: bool
    is_slash: bool
    addressed: bool
    row: dict[str, Any]
    event: object


async def replay_group_history(
    bot: object,
    group_id: str,
    *,
    state_store: Optional[SQLiteConversationStateStore] = None,
    turn_tracker: Optional[GroupTurnTracker] = None,
    history_count: int = STARTUP_REPLAY_HISTORY_COUNT,
    max_age_seconds: float = STARTUP_REPLAY_MAX_AGE_MINUTES * 60,
    now: Optional[float] = None,
    event_factory: Optional[Callable[[object, str, dict[str, Any]], object]] = None,
    is_addressed: Optional[Callable[[object, object], Awaitable[bool]]] = None,
    process_event: Optional[Callable[[object, object], Awaitable[None]]] = None,
) -> StartupReplayCounts:
    """Fetch recent group history and replay unanswered addressed messages within window."""
    if state_store is None or is_addressed is None or process_event is None:
        from .openai_chat import (
            conversation_state_store,
            handle_ai_chat,
            should_handle,
        )

        state_store = state_store or conversation_state_store
        is_addressed = is_addressed or should_handle
        process_event = process_event or handle_ai_chat

    tracker = turn_tracker or group_turn_tracker
    counts = StartupReplayCounts()
    try:
        response = await bot.get_group_msg_history(
            group_id=int(group_id),
            count=int(history_count),
        )
    except Exception as error:
        logger.warning(
            f"[startup_replay] history_failed group={group_id} "
            f"error={type(error).__name__}"
        )
        counts.failed = 1
        return counts
    rows = response.get("messages") if isinstance(response, dict) else None
    if not isinstance(rows, list):
        counts.failed = 1
        return counts
    counts.fetched = len(rows)
    ordered_rows = sorted(
        rows,
        key=lambda row: _message_identity(row) or (float("inf"), 0),
    )
    bot_id = str(getattr(bot, "self_id", "") or "").strip()

    # Build per-message answer index from bot replies in the fetched history.
    bot_message_ids: set[str] = set()
    replied_to_index: dict[str, int] = {}
    at_answered_max_index: dict[str, int] = {}
    untargeted_bot_max_index = -1

    for index, row in enumerate(ordered_rows):
        if not bot_id or _row_user_id(row) != bot_id:
            continue
        identity = _message_identity(row)
        if identity is not None:
            bot_message_ids.add(str(identity[1]))
        reply_ids, at_user_ids, _ = _extract_row_segments_info(row)
        if reply_ids:
            for rid in reply_ids:
                replied_to_index[rid] = max(replied_to_index.get(rid, -1), index)
        elif at_user_ids:
            for uid in at_user_ids:
                at_answered_max_index[uid] = max(at_answered_max_index.get(uid, -1), index)
        else:
            untargeted_bot_max_index = max(untargeted_bot_max_index, index)

    frozen_bot_message_ids = frozenset(bot_message_ids)
    current_time = float(time.time() if now is None else now)
    oldest_allowed = current_time - max(1.0, float(max_age_seconds))
    is_processed_fn = getattr(state_store, "is_group_message_processed", None)

    window_messages: list[_WindowMessage] = []
    for index, row in enumerate(ordered_rows):
        identity = _message_identity(row)
        if identity is None or not isinstance(row, dict):
            counts.skipped_invalid += 1
            continue
        row_user_id = _row_user_id(row)
        if re.fullmatch(r"[1-9][0-9]{0,19}", row_user_id) is None:
            counts.skipped_invalid += 1
            continue
        if bot_id and row_user_id == bot_id:
            continue
        if identity[0] < oldest_allowed:
            counts.skipped_too_old += 1
            continue

        msg_id_str = str(identity[1])
        already_processed = bool(
            callable(is_processed_fn) and is_processed_fn(group_id, msg_id_str)
        )
        answered_in_history = (
            replied_to_index.get(msg_id_str, -1) > index
            or at_answered_max_index.get(row_user_id, -1) > index
            or untargeted_bot_max_index > index
        )
        already_answered = answered_in_history or tracker.is_message_answered(group_id, msg_id_str)
        in_flight = tracker.is_message_in_flight(group_id, msg_id_str)

        _, _, plain_text = _extract_row_segments_info(row)
        is_slash = _is_slash_command(plain_text)

        event: object = row
        addressed = False
        if not already_processed and not already_answered and not in_flight and not is_slash:
            try:
                if event_factory is not None:
                    event = event_factory(bot, group_id, row)
                else:
                    event = _history_group_event(
                        bot,
                        group_id,
                        row,
                        bot_message_ids=frozen_bot_message_ids,
                    )
                addressed = bool(await is_addressed(bot, event))
            except Exception as error:
                logger.warning(
                    f"[startup_replay] inspect_failed group={group_id} "
                    f"message_id={msg_id_str} error={type(error).__name__}"
                )
                counts.skipped_invalid += 1
                continue

        normalized_question = normalize_replay_question(event if event is not row else row)
        window_messages.append(
            _WindowMessage(
                index=index,
                identity=identity,
                message_id=msg_id_str,
                user_id=row_user_id,
                normalized_question=normalized_question,
                already_processed=already_processed,
                already_answered=already_answered,
                in_flight=in_flight,
                is_slash=is_slash,
                addressed=addressed,
                row=row,
                event=event,
            )
        )

    for pos, candidate in enumerate(window_messages):
        if candidate.in_flight:
            counts.skipped_in_flight += 1
            continue
        if candidate.already_processed:
            counts.skipped_before_marker += 1
            continue
        if candidate.already_answered:
            counts.skipped_answered += 1
            continue
        if candidate.is_slash or not candidate.addressed:
            counts.skipped_not_addressed += 1
            continue

        # Skip if a later message asked the same question and is already answered,
        # currently in-flight, or is a later unanswered retry by the same user.
        if candidate.normalized_question:
            allow_cross_user = _allows_cross_user_dedup(candidate.normalized_question)
            superseded_in_history = False
            for later in window_messages[pos + 1:]:
                if later.normalized_question != candidate.normalized_question:
                    continue
                same_user = later.user_id == candidate.user_id
                later_handled_or_active = (
                    later.already_answered or later.already_processed or later.in_flight
                )
                if later_handled_or_active and (same_user or allow_cross_user):
                    superseded_in_history = True
                    break
                if same_user and later.addressed and not later.is_slash:
                    superseded_in_history = True
                    break
            if superseded_in_history:
                counts.skipped_duplicate += 1
                continue

        # Re-check live state right before replaying to handle concurrent arrivals.
        if tracker.is_message_in_flight(group_id, candidate.message_id):
            counts.skipped_in_flight += 1
            continue
        if (
            tracker.is_message_answered(group_id, candidate.message_id)
            or (callable(is_processed_fn) and is_processed_fn(group_id, candidate.message_id))
        ):
            counts.skipped_answered += 1
            continue
        if candidate.normalized_question and tracker.has_later_same_question(
            group_id,
            after_identity=candidate.identity,
            user_id=candidate.user_id,
            normalized_question=candidate.normalized_question,
            allow_cross_user=_allows_cross_user_dedup(candidate.normalized_question),
        ):
            counts.skipped_duplicate += 1
            continue

        try:
            await process_event(bot, candidate.event)
        except FinishedException:
            pass
        except Exception as error:
            logger.warning(
                f"[startup_replay] message_failed group={group_id} "
                f"message_id={candidate.message_id} "
                f"error={type(error).__name__}"
            )
            counts.failed += 1
            break
        counts.replayed += 1
    return counts


def _configured_group_ids() -> tuple[str, ...]:
    values = " ".join((
        os.getenv("KEYTAO_STARTUP_REPLAY_GROUP_IDS", ""),
        os.getenv("KEYTAO_SYNC_NOTIFY_GROUP_IDS", ""),
    ))
    return tuple(dict.fromkeys(
        token
        for token in re.split(r"[\s,;]+", values.strip())
        if re.fullmatch(r"[1-9][0-9]{4,19}", token)
    ))


async def run_startup_replay(bot: object) -> StartupReplayCounts:
    """Replay configured and previously served groups sequentially."""
    from .openai_chat import conversation_state_store

    bot_key = str(getattr(bot, "self_id", "") or id(bot))
    if bot_key in _active_replay_bots:
        logger.info(f"[startup_replay] skipped_concurrent bot={bot_key}")
        return StartupReplayCounts()
    _active_replay_bots.add(bot_key)
    try:
        group_ids = tuple(dict.fromkeys((
            *_configured_group_ids(),
            *conversation_state_store.served_group_ids(),
        )))
        total = StartupReplayCounts()
        for group_id in group_ids:
            total.add(await replay_group_history(bot, group_id))
        logger.info(
            "[startup_replay] complete "
            f"groups={len(group_ids)} history_calls={len(group_ids)} "
            f"fetched={total.fetched} replayed={total.replayed} "
            f"skipped_answered={total.skipped_answered} "
            f"skipped_duplicate={total.skipped_duplicate} "
            f"skipped_in_flight={total.skipped_in_flight} "
            f"skipped_not_addressed={total.skipped_not_addressed} "
            f"skipped_before_marker={total.skipped_before_marker} "
            f"skipped_too_old={total.skipped_too_old} "
            f"skipped_invalid={total.skipped_invalid} failed={total.failed}"
        )
        return total
    finally:
        _active_replay_bots.discard(bot_key)


async def _on_bot_connect(bot: Bot) -> None:
    try:
        from nonebot.adapters.onebot.v11 import Bot as OneBotV11Bot
    except ImportError:
        return
    if isinstance(bot, OneBotV11Bot):
        await run_startup_replay(bot)


driver = get_driver()
if hasattr(driver, "on_bot_connect"):
    driver.on_bot_connect(_on_bot_connect)
