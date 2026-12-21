"""Poll KeyTao Next for draft items that still need an automatic review."""

from asyncio import FIRST_COMPLETED, CancelledError, Event, Task, create_task, sleep, wait
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
from urllib.parse import quote
from zoneinfo import ZoneInfo

from nonebot import get_driver
from nonebot.log import logger

from keytao_bot.utils import http_client
from keytao_bot.utils.daily_scheduler import seconds_until_next_run


DB_PATH = Path(__file__).resolve().parents[2] / "data" / "auto_review_scheduler.db"
TIMEZONE = ZoneInfo("Asia/Shanghai")
QUEUE_LIMIT = 12
MAX_ATTEMPTS = 2
MIN_ACTIVE_INTERVAL = 20
DEFAULT_ACTIVE_INTERVAL = 60
# Serverless Postgres (Neon) auto-suspends after 5 minutes (300s) of inactivity.
# Keep idle polling strictly above 300s and back off exponentially when empty or failing.
MIN_IDLE_INTERVAL = 360
DEFAULT_IDLE_INTERVAL = 1800
DEFAULT_MAX_IDLE_INTERVAL = 7200
RATE_LIMIT_BACKOFF = 600
ERROR_BASE_BACKOFF = 300
ERROR_MAX_BACKOFF = 3600
WAKE_QUIET_DELAY_SECONDS = 95
LOG = "[auto_review_scheduler]"

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_chunks (
    day TEXT PRIMARY KEY,
    chunks INTEGER NOT NULL,
    cap_logged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS item_attempts (
    pr_id INTEGER NOT NULL,
    digest TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    PRIMARY KEY (pr_id, digest)
);
"""

driver = get_driver()
_scheduler_task: Task | None = None
_wake_event: Event | None = None
_pending_wake_delay: float | None = None
_disabled_logged = False


@dataclass
class _BackoffState:
    idle_streak: int = 0
    error_streak: int = 0
    exhausted_streak: int = 0

    def next_idle_delay(self, idle_base: int, idle_max: int, hint: int | None = None) -> int:
        delay = min(idle_max, idle_base * (2 ** min(self.idle_streak, 8)))
        if hint is not None:
            delay = min(idle_max, max(delay, hint))
        self.idle_streak += 1
        self.error_streak = 0
        self.exhausted_streak = 0
        return delay

    def next_error_delay(self, retry_after: int | None = None) -> int:
        delay = min(ERROR_MAX_BACKOFF, ERROR_BASE_BACKOFF * (2 ** min(self.error_streak, 8)))
        if retry_after is not None:
            delay = min(ERROR_MAX_BACKOFF, max(delay, retry_after))
        self.error_streak += 1
        self.idle_streak = 0
        return delay

    def next_exhausted_delay(self) -> int:
        delay = min(ERROR_MAX_BACKOFF, RATE_LIMIT_BACKOFF * (2 ** min(self.exhausted_streak, 8)))
        self.exhausted_streak += 1
        self.error_streak = 0
        return delay

    def reset_active(self) -> None:
        self.idle_streak = 0
        self.error_streak = 0
        self.exhausted_streak = 0


def _int_config(name: str, default: int) -> int:
    try:
        return int(str(http_client.config_value(name.lower(), name, default)))
    except (TypeError, ValueError):
        return default


def _parse_header_seconds(response, header_name: str) -> int | None:
    raw = response.headers.get(header_name) if hasattr(response, "headers") else None
    if raw is None:
        return None
    try:
        parsed = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _now() -> datetime:
    return datetime.now(TIMEZONE)


def wake_auto_review_scheduler(delay_seconds: float = WAKE_QUIET_DELAY_SECONDS) -> bool:
    """Wake an idle auto-review scheduler after draft activity.

    Safe to call from anywhere in-process; returns False when the scheduler is not running.
    """
    global _pending_wake_delay
    if _scheduler_task is None or _scheduler_task.done() or _wake_event is None:
        return False
    clamped = max(0.0, float(delay_seconds))
    if _pending_wake_delay is None or clamped < _pending_wake_delay:
        _pending_wake_delay = clamped
    _wake_event.set()
    return True


def _daily_count(db: sqlite3.Connection, day: str) -> int:
    row = db.execute("SELECT chunks FROM daily_chunks WHERE day = ?", (day,)).fetchone()
    return row[0] if row else 0


def _daily_pause(db: sqlite3.Connection, day: str, count: int) -> float:
    with db:
        marked = db.execute(
            "UPDATE daily_chunks SET cap_logged = 1 WHERE day = ? AND cap_logged = 0", (day,)
        ).rowcount
    if marked:
        logger.info(f"{LOG} daily cap reached day={day} daily_count={count}")
    now = _now()
    return seconds_until_next_run(now, 0, 0) if now.date().isoformat() == day else 0


def _reserve_chunk(
    db: sqlite3.Connection, day: str, daily_cap: int, items: dict[int, str]
) -> tuple[int, list[int]]:
    # Commit both limits before POST because a timeout or crash can hide a successful write.
    with db:
        db.execute("BEGIN IMMEDIATE")
        count = _daily_count(db, day)
        if count >= daily_cap:
            return count, []

        eligible = []
        for pr_id, digest in items.items():
            row = db.execute(
                "SELECT attempts FROM item_attempts WHERE pr_id = ? AND digest = ?", (pr_id, digest)
            ).fetchone()
            if row is None or row[0] < MAX_ATTEMPTS:
                eligible.append((pr_id, digest))
        if not eligible:
            return count, []

        db.executemany(
            "INSERT INTO item_attempts VALUES (?, ?, 1) "
            "ON CONFLICT(pr_id, digest) DO UPDATE SET attempts = attempts + 1",
            eligible,
        )
        db.execute(
            "INSERT INTO daily_chunks (day, chunks) VALUES (?, 1) "
            "ON CONFLICT(day) DO UPDATE SET chunks = chunks + 1",
            (day,),
        )
    return count + 1, [pr_id for pr_id, _ in eligible]


async def _post_chunk(
    batch_id: str, pr_ids: list[int], count: int, state: _BackoffState
) -> int:
    reviewed = skipped = None
    status = None
    retry_after: int | None = None
    try:
        response = await http_client.keytao_request(
            "POST", f"/api/bot/batches/{quote(batch_id, safe='')}/auto-review",
            json_body={"prIds": pr_ids}, timeout=180.0, retries=1,
        )
        status = response.status_code
        retry_after = _parse_header_seconds(response, "Retry-After")
        if status == 429:
            state.reset_active()
            return min(ERROR_MAX_BACKOFF, max(RATE_LIMIT_BACKOFF, retry_after or 0))
        if not 200 <= status < 300:
            raise ValueError("unsuccessful review HTTP status")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("invalid review payload")
        reviewed_ids, skipped_ids = data.get("reviewed"), data.get("skipped")
        reviewed = len(reviewed_ids) if isinstance(reviewed_ids, list) else None
        skipped = len(skipped_ids) if isinstance(skipped_ids, list) else None
        if data.get("rateLimited") is True:
            state.reset_active()
            return RATE_LIMIT_BACKOFF
        if data.get("success") is not True or reviewed is None or skipped is None:
            raise ValueError("invalid review result")
        state.reset_active()
        return 0
    except Exception as error:
        logger.warning(f"{LOG} review failed status={status} error={type(error).__name__}")
        return state.next_error_delay(retry_after)
    finally:
        logger.info(
            f"{LOG} batchId={batch_id!r} sent={len(pr_ids)} reviewed={reviewed} "
            f"skipped={skipped} daily_count={count}"
        )


async def _poll_once(
    db: sqlite3.Connection,
    daily_cap: int,
    active_interval: int,
    idle_base: int,
    idle_max: int,
    state: _BackoffState,
) -> float:
    day = _now().date().isoformat()
    count = _daily_count(db, day)
    if count >= daily_cap:
        state.reset_active()
        return _daily_pause(db, day, count)

    response = await http_client.keytao_request(
        "GET", "/api/bot/auto-review/queue", params={"limit": QUEUE_LIMIT}, retries=1,
    )
    retry_after = _parse_header_seconds(response, "Retry-After")
    if response.status_code == 429:
        state.reset_active()
        return min(ERROR_MAX_BACKOFF, max(RATE_LIMIT_BACKOFF, retry_after or 0))
    if not 200 <= response.status_code < 300:
        logger.warning(f"{LOG} queue failed status={response.status_code}")
        return state.next_error_delay(retry_after)
    data = response.json()
    if not isinstance(data, dict) or data.get("success") is not True or "batchId" not in data:
        raise ValueError("invalid queue response")
    server_hint = _parse_header_seconds(response, "X-Next-Poll-Seconds")
    batch_id = data["batchId"]
    if batch_id is None:
        return state.next_idle_delay(idle_base, idle_max, server_hint)
    if not isinstance(batch_id, str) or batch_id in {"", ".", ".."}:
        raise ValueError("invalid queue batch ID")

    raw_items = data.get("items")
    if not isinstance(raw_items, list) or len(raw_items) > QUEUE_LIMIT:
        raise ValueError("invalid queue items")
    items = {}
    for item in raw_items:
        pr_id, digest = item["prId"], item["digest"]
        if type(pr_id) is not int or not isinstance(digest, str) or pr_id in items:
            raise ValueError("invalid queue item")
        items[pr_id] = digest
    if not items:
        return state.next_idle_delay(idle_base, idle_max, server_hint)

    day = _now().date().isoformat()
    count, pr_ids = _reserve_chunk(db, day, daily_cap, items)
    if not pr_ids:
        if count >= daily_cap:
            state.reset_active()
            return _daily_pause(db, day, count)
        logger.debug(f"{LOG} queue exhausted batchId={batch_id!r}")
        return state.next_exhausted_delay()

    backoff = await _post_chunk(batch_id, pr_ids, count, state)
    if count >= daily_cap:
        return max(backoff, _daily_pause(db, day, count))
    return backoff or active_interval


async def _wait_for_next_poll(delay: float, state: _BackoffState) -> None:
    global _pending_wake_delay
    if delay <= 0:
        return
    wake_event = _wake_event
    if wake_event is None:
        await sleep(delay)
        return

    sleep_task = create_task(sleep(delay))
    wake_task = create_task(wake_event.wait())
    try:
        done, pending = await wait({sleep_task, wake_task}, return_when=FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in pending:
            with suppress(CancelledError):
                await task
        if sleep_task in done:
            sleep_task.result()
            return
    except CancelledError:
        sleep_task.cancel()
        wake_task.cancel()
        with suppress(CancelledError):
            await sleep_task
        with suppress(CancelledError):
            await wake_task
        raise

    wake_event.clear()
    wake_delay = _pending_wake_delay
    _pending_wake_delay = None
    state.idle_streak = 0
    state.exhausted_streak = 0
    if wake_delay is not None and wake_delay > 0:
        await sleep(min(delay, wake_delay))


async def _scheduler_loop(
    daily_cap: int, active_interval: int, idle_base: int, idle_max: int
) -> None:
    logger.info(
        f"{LOG} scheduler started daily_cap={daily_cap} active_interval_seconds={active_interval} "
        f"idle_interval_seconds={idle_base} max_idle_seconds={idle_max}"
    )
    state = _BackoffState()
    while True:
        try:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(DB_PATH, timeout=0.25)) as db:
                db.executescript(SCHEMA)
                while True:
                    delay = await _poll_once(db, daily_cap, active_interval, idle_base, idle_max, state)
                    await _wait_for_next_poll(delay, state)
        except CancelledError:
            raise
        except Exception as error:
            logger.warning(f"{LOG} poll failed error={type(error).__name__}")
            await _wait_for_next_poll(state.next_error_delay(), state)


@driver.on_startup
async def start_auto_review_scheduler() -> None:
    global _scheduler_task, _wake_event, _pending_wake_delay, _disabled_logged
    if _scheduler_task and not _scheduler_task.done():
        return
    daily_cap = _int_config("KEYTAO_AUTO_REVIEW_DAILY_CHUNKS", 0)
    if daily_cap <= 0:
        if not _disabled_logged:
            logger.info(f"{LOG} scheduler disabled")
            _disabled_logged = True
        return
    active_interval = max(
        MIN_ACTIVE_INTERVAL, _int_config("KEYTAO_AUTO_REVIEW_INTERVAL_SECONDS", DEFAULT_ACTIVE_INTERVAL)
    )
    idle_base = max(
        MIN_IDLE_INTERVAL,
        _int_config("KEYTAO_AUTO_REVIEW_IDLE_INTERVAL_SECONDS", DEFAULT_IDLE_INTERVAL),
    )
    idle_max = max(
        idle_base,
        _int_config("KEYTAO_AUTO_REVIEW_MAX_IDLE_SECONDS", DEFAULT_MAX_IDLE_INTERVAL),
    )
    _wake_event = Event()
    _pending_wake_delay = None
    _scheduler_task = create_task(_scheduler_loop(daily_cap, active_interval, idle_base, idle_max))


@driver.on_shutdown
async def stop_auto_review_scheduler() -> None:
    global _scheduler_task, _wake_event, _pending_wake_delay
    if _scheduler_task:
        _scheduler_task.cancel()
        with suppress(CancelledError):
            await _scheduler_task
        _scheduler_task = None
    _wake_event = None
    _pending_wake_delay = None
