"""Read-only QQ health status grounded in qq_watchdog's local heartbeat file."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .pending_confirmation import ServerBackedQueryReply


_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
# Matches keytao_bot/plugins/qq_watchdog.py STATUS_FILE without importing NoneBot driver.
STATUS_FILE = _DATA_DIR / "qq_status.json"
DEFAULT_MAX_HEARTBEAT_AGE_SECONDS = 180

_LEADING_ADDRESS_RE = re.compile(r"^(?:@\S+|喵喵)[\s:：，,、]+")
_QQ_MARKER_RE = re.compile(r"(?:qq|q群|扣扣)", re.IGNORECASE)
_QQ_BOT_TARGET_RE = re.compile(
    r"(?:(?:qq|q群|扣扣)[^\n]{0,8}(?:喵喵|机器人|bot)"
    r"|(?:喵喵|机器人|bot)[^\n]{0,8}(?:qq|q群|扣扣)"
    r"|(?:qq|q)群(?:里|内|中)?(?:的)?(?:喵喵|机器人|bot)?(?:是不是|是否|怎么|咋|还|现在|目前|好像|貌似|又|也|没|不|有)?)",
    re.IGNORECASE,
)
_QQ_GROUP_OR_BOT_EXPLICIT_RE = re.compile(r"(?:喵喵|机器人|bot|(?:qq|q)群)", re.IGNORECASE)
_HEALTH_STATUS_MARKER_RE = re.compile(
    r"(?:异常|坏了|没坏|掉线|离线|在线|挂了|死了|正常|好用|能用|"
    r"没反应|不回|活[着著]|出问题|故障|状态|怎么了|咋了)"
)
_EXCLUDED_CONTEXT_RE = re.compile(
    r"[「『“\"]|查词|查询|加词|添加|删词|删除|改码|编码|怎么打|如何打|拆分|提交|草稿|"
    r"绑定|解绑|/bind|怎么办|怎么解决|怎么修|怎么用|怎么设置|"
    r"(?:我|自己|个人|他|她)的?qq|"
    r"qq(?:音乐|邮箱|空间|浏览器|飞车|游戏|视频|阅读|秀|钱包|安全|群管)",
    re.IGNORECASE,
)


def parse_qq_health_question(message: str) -> Optional[Dict[str, bool]]:
    """Recognize standalone questions about QQ bot / QQ group availability."""
    raw = str(message or "").strip()
    while True:
        stripped = _LEADING_ADDRESS_RE.sub("", raw, count=1).strip()
        if stripped == raw:
            break
        raw = stripped
    text = re.sub(r"\s+", "", raw).strip().rstrip("。！!？?～~")
    if not text or _EXCLUDED_CONTEXT_RE.search(text):
        return None
    if not (
        _QQ_MARKER_RE.search(text)
        and _QQ_GROUP_OR_BOT_EXPLICIT_RE.search(text)
        and _QQ_BOT_TARGET_RE.search(text)
        and _HEALTH_STATUS_MARKER_RE.search(text)
    ):
        return None
    from ..harness.authorization_grammar import (
        looks_like_mutation_grammar_gap,
        message_authorizes_mutation,
    )

    if message_authorizes_mutation(message) or looks_like_mutation_grammar_gap(message):
        return None
    return {"asks_group": "群" in text}


def _finite_timestamp(value: object) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def read_qq_watchdog_status(
    *,
    status_file: Optional[Path] = None,
    now: Optional[float] = None,
    max_age_seconds: int = DEFAULT_MAX_HEARTBEAT_AGE_SECONDS,
) -> Dict[str, Any]:
    """Read local qq_status.json produced by qq_watchdog without any network call."""
    target = status_file if status_file is not None else STATUS_FILE
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "unavailable"}
    if not isinstance(data, dict):
        return {"state": "unavailable"}
    heartbeat_at = _finite_timestamp(data.get("heartbeat_at"))
    if heartbeat_at is None:
        return {"state": "unavailable"}
    current_now = time.time() if now is None else float(now)
    age = current_now - heartbeat_at
    if age < -30 or age > max_age_seconds:
        return {"state": "stale", "age_seconds": max(0, int(age))}

    age_seconds = max(0, int(age))
    online = data.get("online")
    if online is True:
        return {"state": "online", "age_seconds": age_seconds}
    if online is False:
        offline_since = _finite_timestamp(data.get("offline_since"))
        offline_minutes = (
            max(0, int((current_now - offline_since) // 60))
            if offline_since is not None and current_now >= offline_since
            else None
        )
        return {
            "state": "offline",
            "age_seconds": age_seconds,
            "offline_minutes": offline_minutes,
        }
    return {"state": "unknown", "age_seconds": age_seconds}


def qq_health_reply(
    message: str,
    *,
    status_file: Optional[Path] = None,
    now: Optional[float] = None,
) -> Optional[ServerBackedQueryReply]:
    """Return a scope-honest QQ health reply grounded solely in qq_watchdog data."""
    parsed = parse_qq_health_question(message)
    if parsed is None:
        return None
    snapshot = read_qq_watchdog_status(status_file=status_file, now=now)
    state = snapshot.get("state")
    age = snapshot.get("age_seconds")
    if state == "online":
        return ServerBackedQueryReply(
            f"根据本机最近一次 QQ 心跳记录（约 {age} 秒前），QQ 账号端心跳显示在线。"
            "不过这仅反映账号连接状态，无法直接确认具体 QQ 群内是否正常收发、被禁言或消息被拦截；"
            "如群里无响应，建议联系维护者排查。"
        )
    if state == "offline":
        offline_minutes = snapshot.get("offline_minutes")
        duration = (
            f"（已持续约 {offline_minutes} 分钟）"
            if isinstance(offline_minutes, int) and offline_minutes > 0
            else ""
        )
        return ServerBackedQueryReply(
            f"根据本机最近一次 QQ 心跳记录（约 {age} 秒前），QQ 账号端当前显示离线{duration}。"
            "具体恢复情况或单个 QQ 群内状态无法仅凭此判断，建议联系维护者处理。"
        )
    if state == "unknown":
        return ServerBackedQueryReply(
            f"根据本机最近一次 QQ 心跳记录（约 {age} 秒前），目前无法确认 QQ 账号在线状态，"
            "也无法判断具体 QQ 群是否正常，建议联系维护者排查。"
        )
    return ServerBackedQueryReply(
        "当前没有有效的近期 QQ 运行状态记录，无法确认 QQ 端或具体 QQ 群里的喵喵是否正常或掉线，"
        "建议联系维护者核实。"
    )
