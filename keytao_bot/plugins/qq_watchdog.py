"""
QQ bot disconnect watchdog
Sends a Telegram notification when the QQ (OneBot) bot goes offline unexpectedly.
Normal restarts that reconnect within 90s are silently ignored — unless the
QQ account fails login verification after reconnect (e.g. kicked offline).

Also runs a periodic heartbeat check to catch cases where NapCat keeps the
WebSocket alive but the QQ account is actually kicked/invalid, and alerts at
once when NapCat pushes a bot_offline notice.
"""
import asyncio
import json
import os
import time
import httpx
from datetime import datetime
from pathlib import Path

from nonebot import get_driver, get_bots, on_notice
from nonebot.adapters.onebot.v11 import Bot as QQBot
from nonebot.adapters.onebot.v11 import NoticeEvent
from nonebot.log import logger

driver = get_driver()
config = driver.config

TELEGRAM_TOKEN = None
NOTIFY_CHAT_ID = getattr(config, "notify_tg_chat_id", None)
RECONNECT_GRACE = 90   # seconds to wait before treating no-reconnect as real offline
LOGIN_VERIFY_DELAY = 5  # seconds after connect before checking status
HEARTBEAT_INTERVAL = 60  # seconds between status checks and failed alert retries
STATUS_TIMEOUT = 10
# A plain container restart re-runs NapCat's quick login (what fixed the 2026-12-02 outage).
RECOVERY_STEPS = (
    "恢复：在 aliyun 上执行 docker restart napcat，约 20 秒后会自动重新登录；"
    "仍未恢复再到 NapCat WebUI 扫码登录。"
)
# Contract with scripts/napcat_autorestart.py (host cron): we write the status file
# atomically every heartbeat, it writes one JSON file per alert event for us to send.
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
STATUS_FILE = _DATA_DIR / "qq_status.json"
AUTORESTART_EVENTS_DIR = _DATA_DIR / "napcat_autorestart" / "events"

_tg_bots = getattr(config, "telegram_bots", None)
if _tg_bots:
    try:
        import json
        bots = json.loads(_tg_bots) if isinstance(_tg_bots, str) else _tg_bots
        if bots:
            TELEGRAM_TOKEN = bots[0].get("token")
    except (ValueError, TypeError, AttributeError, IndexError, KeyError) as error:
        logger.warning(f"[watchdog] cannot read telegram_bots config, TG alerts disabled: {error}")

# pending tasks: bot_id -> asyncio.Task
_pending: dict[str, asyncio.Task] = {}
# Delivery is tracked per alert type until the account is confirmed online.
_reported: dict[str, set[str]] = {}
_checking: set[str] = set()
# Start of the current confirmed-offline outage (epoch seconds); survives bot restarts via STATUS_FILE.
_offline_since: float | None = None
_undeletable_events: set[str] = set()  # handled event files we could not delete; never resend them
# strong references to fire-and-forget tasks, so the event loop cannot collect
# them mid-flight (asyncio only keeps weak references to running tasks)
_background_tasks: set[asyncio.Task] = set()


def _spawn_task(coro) -> asyncio.Task:
    """Create a background task and keep a strong reference until it finishes."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def _send_tg(text: str) -> bool:
    if not TELEGRAM_TOKEN or not NOTIFY_CHAT_ID:
        logger.warning("[watchdog] TG token or chat_id not configured, cannot send notification")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json={"chat_id": NOTIFY_CHAT_ID, "text": text})
            if resp.status_code == 200 and resp.json().get("ok") is True:
                return True
            logger.warning(f"[watchdog] TG send failed: HTTP {resp.status_code}")
    except Exception as e:
        logger.error(f"[watchdog] TG send error: {type(e).__name__}")
    return False


async def _notify_once(bot_id: str, kind: str, title: str, detail: str, ts: str) -> bool:
    reported = _reported.setdefault(bot_id, set())
    if kind in reported:
        return True
    if not await _send_tg(f"⚠️ {title}\n账号：{bot_id}\n时间：{ts}\n\n{detail}"):
        return False
    reported.add(kind)
    logger.info(f"[watchdog] TG alert accepted for QQ bot {bot_id}: {kind}")
    return True


async def _delayed_notify(bot_id: str, ts: str):
    try:
        await asyncio.sleep(RECONNECT_GRACE)
        logger.warning(f"[watchdog] QQ bot {bot_id} still disconnected after {RECONNECT_GRACE}s, notifying")
        while not await _notify_once(
            bot_id, "transport_disconnected", "QQ Bot 与 NapCat 连接中断",
            f"连接超过 {RECONNECT_GRACE} 秒未恢复，暂时无法确认 QQ 账号在线状态。", ts,
        ):
            await asyncio.sleep(HEARTBEAT_INTERVAL)
    finally:
        if _pending.get(bot_id) is asyncio.current_task():
            _pending.pop(bot_id, None)


async def _verify_login_after_reconnect(bot: QQBot, bot_id: str):
    await asyncio.sleep(LOGIN_VERIFY_DELAY)
    await _check_qq_status(bot, bot_id)


async def _check_qq_status(bot: QQBot, bot_id: str) -> bool | None:
    """Alert on a confirmed or unknown offline state; return online (None when unknown)."""
    if bot_id in _checking or bot_id in _pending or get_bots().get(bot_id) is not bot:
        return None
    _checking.add(bot_id)
    try:
        try:
            status = await asyncio.wait_for(bot.get_status(), timeout=STATUS_TIMEOUT)
            online = status.get("online") if isinstance(status, dict) else None
            if not isinstance(online, bool):
                raise ValueError("invalid online status")
        except Exception as error:
            logger.warning(f"[watchdog] QQ status check failed for {bot_id}: {type(error).__name__}")
            online = None

        if bot_id in _pending or get_bots().get(bot_id) is not bot:
            return None
        if online is True:
            if _reported.pop(bot_id, None):
                logger.info(f"[watchdog] QQ bot {bot_id} recovered (heartbeat)")
            return True

        ts = datetime.now().strftime("%H:%M:%S")
        if online is False:
            await _notify_once(
                bot_id, "account_offline", "QQ 账号已掉线",
                f"NapCat 已确认账号离线。\n{RECOVERY_STEPS}", ts,
            )
        else:
            await _notify_once(
                bot_id, "status_unknown", "QQ 在线状态暂不可确认",
                "NapCat 未返回可用的在线状态，请检查账号和连接。", ts,
            )
        return online
    finally:
        _checking.discard(bot_id)


def _record_status(online: bool | None, now: float | None = None) -> None:
    """Atomically publish {online, offline_since, heartbeat_at} for the host autorestart cron."""
    global _offline_since
    now = time.time() if now is None else now
    if online is True:
        _offline_since = None
    elif online is False and _offline_since is None:
        _offline_since = now
    payload = {"online": online, "offline_since": _offline_since, "heartbeat_at": now}
    try:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_FILE.with_name(f".{STATUS_FILE.name}.tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, STATUS_FILE)
    except OSError as error:
        logger.warning(f"[watchdog] cannot write {STATUS_FILE.name}: {type(error).__name__}")


def _load_offline_since() -> float | None:
    """Keep the outage start across bot restarts, so one outage stays one outage for the cron."""
    try:
        data = json.loads(STATUS_FILE.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("online") is True:
        return None
    value = data.get("offline_since")
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _autorestart_alert(event: dict) -> str:
    kind, at, since = event["kind"], float(event["at"]), event.get("offline_since")
    minutes = int((at - since) // 60) if isinstance(since, (int, float)) else None
    offline = f"QQ 账号已离线 {minutes} 分钟。" if minutes is not None else ""
    if kind == "restarted":
        title = "QQ 掉线：已自动重启 napcat"
        detail = (f"{offline}已自动执行 docker restart napcat，约 20 秒后会自动重新登录"
                  f"（今天第 {event['restarts_today']}/{event['daily_limit']} 次）。10 分钟后仍离线会再告警。")
    elif kind == "budget_exhausted":
        title = "QQ 掉线：自动重启已达上限，需要人工处理"
        detail = (f"{offline}今天已自动重启 {event['restarts_today']} 次，达到每日上限"
                  f" {event['daily_limit']} 次，本次不再自动重启。\n{RECOVERY_STEPS}")
    elif kind == "still_offline":
        title = "QQ 自动重启后仍离线，需要人工处理"
        detail = "自动重启 napcat 已过 10 分钟，账号仍未恢复在线，可能需要扫码。请到 NapCat WebUI 扫码登录。"
    elif kind == "restart_failed":
        title = "QQ 掉线：自动重启 napcat 失败，需要人工处理"
        detail = f"{offline}docker restart napcat 执行失败（退出码 {event['exit_code']}）。\n{RECOVERY_STEPS}"
    else:
        raise KeyError(kind)
    account = os.getenv("ACCOUNT", "").strip() or "QQ"
    return f"⚠️ {title}\n账号：{account}\n时间：{datetime.fromtimestamp(at).strftime('%H:%M:%S')}\n\n{detail}"


def _discard_event(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        _undeletable_events.add(path.name)
        logger.warning(f"[watchdog] cannot delete autorestart event {path.name}: {type(error).__name__}")


async def _deliver_autorestart_events() -> None:
    """Send the host cron's alert events in order; keep a file until Telegram accepts it."""
    try:
        paths = sorted(AUTORESTART_EVENTS_DIR.glob("*.json"))
    except OSError:
        return
    for path in paths:
        if path.name in _undeletable_events:
            continue
        try:
            text = _autorestart_alert(json.loads(path.read_text()))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            logger.warning(f"[watchdog] dropping unreadable autorestart event {path.name}: {type(error).__name__}")
            _discard_event(path)
            continue
        if not await _send_tg(text):
            return  # retried on the next heartbeat
        _discard_event(path)
        logger.info(f"[watchdog] autorestart alert sent: {path.name}")


async def _heartbeat_loop():
    """
    Periodically check all connected QQ bots to detect cases where NapCat
    keeps the WebSocket alive but the QQ account is actually kicked/invalid,
    publish the status file, and send the host autorestart cron's alerts.
    """
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL)
        online = None
        for bot_id, bot in list(get_bots().items()):
            # ponytail: one status file for the one QQ account; per-account files if a second account is added
            if isinstance(bot, QQBot):
                online = await _check_qq_status(bot, bot_id)
        _record_status(online)
        await _deliver_autorestart_events()


def _is_bot_offline(event: NoticeEvent) -> bool:
    return event.notice_type == "bot_offline"


bot_offline_notice = on_notice(rule=_is_bot_offline, priority=1, block=False)


@bot_offline_notice.handle()
async def on_bot_offline(bot: QQBot, event: NoticeEvent):
    """NapCat pushes bot_offline when QQ drops the login; alert without waiting for the heartbeat."""
    reason = next(
        (text.strip() for text in (getattr(event, "message", None), getattr(event, "tag", None))
         if isinstance(text, str) and text.strip()),
        "登录已失效",
    )
    logger.warning(f"[watchdog] QQ bot {bot.self_id} bot_offline notice: {reason}")
    _record_status(False)
    await _notify_once(
        bot.self_id, "account_offline", "QQ 账号已掉线",
        f"原因：{reason}\n{RECOVERY_STEPS}", datetime.now().strftime("%H:%M:%S"),
    )


@driver.on_startup
async def start_heartbeat():
    global _offline_since
    _offline_since = _load_offline_since()
    _spawn_task(_heartbeat_loop())
    logger.info(f"[watchdog] heartbeat started, interval={HEARTBEAT_INTERVAL}s")
    account = os.getenv("ACCOUNT", "").strip()
    if account.isascii() and account.isdecimal() and not isinstance(get_bots().get(account), QQBot):
        _pending[account] = _spawn_task(_delayed_notify(account, datetime.now().strftime("%H:%M:%S")))


@driver.on_shutdown
async def stop_heartbeat():
    tasks = tuple(_background_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    _pending.clear()


@driver.on_bot_disconnect
async def on_qq_disconnect(bot: QQBot):
    if not isinstance(bot, QQBot):
        return
    bot_id = bot.self_id
    ts = datetime.now().strftime("%H:%M:%S")
    logger.warning(f"[watchdog] QQ bot {bot_id} disconnected, waiting {RECONNECT_GRACE}s before notify")
    # A previous grace-period task must be cancelled before it is replaced,
    # otherwise it keeps running and can fire a stale alert.
    previous = _pending.pop(bot_id, None)
    if previous and not previous.done():
        previous.cancel()
        logger.debug(f"[watchdog] cancelled stale pending notify task for {bot_id}")
    _pending[bot_id] = _spawn_task(_delayed_notify(bot_id, ts))


@driver.on_bot_connect
async def on_qq_connect(bot: QQBot):
    if not isinstance(bot, QQBot):
        return
    bot_id = bot.self_id
    task = _pending.pop(bot_id, None)
    if task:
        task.cancel()
        logger.info(f"[watchdog] QQ bot {bot_id} reconnected within grace period, verifying login...")
    _spawn_task(_verify_login_after_reconnect(bot, bot_id))
