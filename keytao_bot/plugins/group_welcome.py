"""Welcome newly joined group members and introduce Miaomiao's capabilities."""

from __future__ import annotations

import time
from typing import Dict, Iterable, Optional, Set, Tuple

from nonebot import on_notice
from nonebot.adapters import Bot, Event
from nonebot.adapters.onebot.v11 import (
    Bot as QQBot,
    GroupIncreaseNoticeEvent,
    Message,
    MessageSegment,
)
from nonebot.log import logger

from ..utils import http_client
from ..utils.url_format import public_base_for_platform

try:
    from nonebot.adapters.telegram import Bot as TelegramBot
    from nonebot.adapters.telegram.event import NewChatMemberEvent
except ImportError:  # pragma: no cover - optional adapter
    TelegramBot = None  # type: ignore[assignment]
    NewChatMemberEvent = None  # type: ignore[assignment]


_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_DEDUP_TTL_SECONDS = 120.0
_recent_welcomes: Dict[Tuple[str, str, str], float] = {}


def is_group_welcome_enabled() -> bool:
    """Return whether group welcome greetings are enabled."""
    raw = str(
        http_client.config_value(
            "keytao_group_welcome_enabled",
            "KEYTAO_GROUP_WELCOME_ENABLED",
            "true",
        )
        or "true"
    ).strip().lower()
    return raw not in _FALSE_VALUES


def allowed_welcome_group_ids() -> Set[str]:
    """Return optional comma-separated group ID allowlist (empty = all groups)."""
    raw = str(
        http_client.config_value(
            "keytao_group_welcome_group_ids",
            "KEYTAO_GROUP_WELCOME_GROUP_IDS",
            "",
        )
        or ""
    )
    return {token.strip() for token in raw.split(",") if token.strip()}


def is_welcome_group_allowed(group_id: object) -> bool:
    """Check whether welcome greetings are allowed in the given group."""
    if not is_group_welcome_enabled():
        return False
    allowed = allowed_welcome_group_ids()
    if not allowed:
        return True
    return str(group_id).strip() in allowed


def _claim_welcome_slot(
    platform: str,
    group_id: object,
    user_id: object,
    *,
    now: Optional[float] = None,
) -> bool:
    """Deduplicate repeated join notices for the same member within a short TTL."""
    current = time.monotonic() if now is None else now
    expired = [
        key
        for key, seen_at in _recent_welcomes.items()
        if current - seen_at >= _DEDUP_TTL_SECONDS
    ]
    for key in expired:
        _recent_welcomes.pop(key, None)
    slot = (platform, str(group_id).strip(), str(user_id).strip())
    if slot in _recent_welcomes:
        return False
    _recent_welcomes[slot] = current
    return True


def render_group_welcome_message(platform: str) -> str:
    """Render plain-text welcome copy introducing Miaomiao's core features."""
    public_base = public_base_for_platform(platform).rstrip("/")
    profile_url = f"{public_base}/profile"
    return (
        "欢迎进群！我是键道输入法助手「喵喵」~\n"
        "\n"
        "在群里 @我，或在消息里带上「喵喵」/ 开头说「键道」就能找我帮忙：\n"
        "• 查词与编码：查词库收录、编码拆分与同码排序（如：@喵喵 吃席）\n"
        "• 加词与调码：审词给候选、加词/改码/删词、顺延调码与提交草稿（如：@喵喵 加词 xxx）\n"
        "• 规则与动态：解答星空键道6方案规则，查「词库动态」「词条履历 xxx」\n"
        "• 绑定账号：需要加词或提交草稿时，请先登录 "
        f"{profile_url} 生成绑定码，再发 /bind 绑定码 完成绑定。\n"
        "\n"
        "平时有任何键道问题或想聊两句，随时叫我就好~"
    )


def _format_telegram_member_mentions(members: Iterable[object]) -> str:
    labels = []
    for member in members:
        username = str(getattr(member, "username", "") or "").strip()
        if username:
            labels.append(f"@{username}")
            continue
        first_name = str(getattr(member, "first_name", "") or "").strip()
        if first_name:
            labels.append(first_name)
    return "、".join(labels)


def _is_qq_group_increase(event: Event) -> bool:
    return isinstance(event, GroupIncreaseNoticeEvent)


qq_group_welcome = on_notice(rule=_is_qq_group_increase, priority=10, block=False)


@qq_group_welcome.handle()
async def handle_qq_group_welcome(bot: QQBot, event: GroupIncreaseNoticeEvent) -> None:
    """Greet new QQ group members and introduce Miaomiao's functions."""
    if str(event.user_id) == str(bot.self_id):
        return
    if not is_welcome_group_allowed(event.group_id):
        return
    if not _claim_welcome_slot("qq", event.group_id, event.user_id):
        return
    message = Message(
        MessageSegment.at(event.user_id)
        + MessageSegment.text(" " + render_group_welcome_message("qq"))
    )
    try:
        await bot.send(event, message)
        logger.info(
            f"[group_welcome] greeted qq user={event.user_id} group={event.group_id}"
        )
    except Exception as exc:
        logger.warning(
            f"[group_welcome] failed to greet qq user={event.user_id} "
            f"group={event.group_id}: {exc}"
        )


def _is_tg_new_member(event: Event) -> bool:
    return NewChatMemberEvent is not None and isinstance(event, NewChatMemberEvent)


tg_group_welcome = on_notice(rule=_is_tg_new_member, priority=10, block=False)


@tg_group_welcome.handle()
async def handle_tg_group_welcome(bot: Bot, event: Event) -> None:
    """Greet new Telegram group members and introduce Miaomiao's functions."""
    if TelegramBot is None or NewChatMemberEvent is None:
        return
    if not isinstance(bot, TelegramBot) or not isinstance(event, NewChatMemberEvent):
        return
    chat_id = event.chat.id
    if not is_welcome_group_allowed(chat_id):
        return
    newcomers = [
        member
        for member in (event.new_chat_members or ())
        if not getattr(member, "is_bot", False)
        and str(getattr(member, "id", "")) != str(bot.self_id)
        and _claim_welcome_slot("telegram", chat_id, getattr(member, "id", ""))
    ]
    if not newcomers:
        return
    mentions = _format_telegram_member_mentions(newcomers)
    body = render_group_welcome_message("telegram")
    text = f"{mentions} {body}" if mentions else body
    try:
        await bot.send(event, text)
        logger.info(
            f"[group_welcome] greeted telegram users="
            f"{[getattr(m, 'id', None) for m in newcomers]} chat={chat_id}"
        )
    except Exception as exc:
        logger.warning(
            f"[group_welcome] failed to greet telegram chat={chat_id}: {exc}"
        )
