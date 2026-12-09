import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


# Legacy suites leave spec-less nonebot/httpx stubs in sys.modules for their own tests.
# Import real copies for this suite, then restore sys.modules exactly for the others.
_saved_families = {}
for _top in ("nonebot", "httpx"):
    _family = [name for name in sys.modules if name.split(".")[0] == _top]
    if any(getattr(sys.modules[name], "__spec__", None) is None for name in _family):
        _saved_families[_top] = {name: sys.modules.pop(name) for name in _family}
try:
    import httpx
    import nonebot

    with patch("nonebot.config.dotenv_values", return_value={}):
        nonebot.init()

    from keytao_bot.plugins import qq_watchdog as watchdog
    from nonebot.adapters.onebot.v11 import Adapter as OneBotAdapter
    from nonebot.adapters.onebot.v11 import Bot as OneBotBot
    from nonebot.matcher import matchers
finally:
    for _top, _family in _saved_families.items():
        for name in [name for name in sys.modules if name.split(".")[0] == _top]:
            del sys.modules[name]
        sys.modules.update(_family)

# NapCat 4.17.25 pushed exactly this notice in prod at 2026-12-01 19:06:12 UTC.
BOT_OFFLINE_NOTICE = {
    "time": 1796151972, "self_id": 3785773770, "post_type": "notice",
    "notice_type": "bot_offline", "user_id": 3785773770,
    "tag": "下线通知", "message": "你的账号当前登录已失效，请重新登录。",
}


async def _dispatch_to_watchdog(bot, event) -> None:
    """Run the watchdog's own matchers the way nonebot's dispatcher would."""
    for matcher in [m for group in matchers.values() for m in group]:
        if matcher.module_name != watchdog.__name__:
            continue
        if matcher.type and matcher.type != event.get_type():
            continue
        if await matcher.check_perm(bot, event) and await matcher.check_rule(bot, event, {}):
            await matcher().simple_run(bot, event, {})


_spec = importlib.util.spec_from_file_location(
    "napcat_autorestart", Path(__file__).resolve().parents[1] / "scripts" / "napcat_autorestart.py")
autorestart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(autorestart)


class QQWatchdogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        data_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cron = autorestart.Config(data_dir, data_dir / "host-state", "docker")
        states = patch.multiple(
            watchdog, _reported={}, _pending={}, _checking=set(),
            _background_tasks=set(), _offline_since=None, _undeletable_events=set(),
            STATUS_FILE=self.cron.status_file, AUTORESTART_EVENTS_DIR=self.cron.events_dir,
        )
        states.start()
        self.addCleanup(states.stop)

    async def test_reconnect_detects_offline_account_with_cached_login_info(self):
        bot = SimpleNamespace(
            get_login_info=AsyncMock(return_value={"user_id": 123}),
            get_status=AsyncMock(return_value={"online": False, "good": True}),
        )
        with (
            patch.object(watchdog.asyncio, "sleep", new_callable=AsyncMock),
            patch.object(watchdog, "get_bots", return_value={"123": bot}),
            patch.object(watchdog, "_send_tg", new_callable=AsyncMock, return_value=True) as send,
        ):
            await watchdog._verify_login_after_reconnect(bot, "123")

        send.assert_awaited_once()
        self.assertIn("QQ 账号已掉线", send.await_args.args[0])
        bot.get_login_info.assert_not_awaited()

    async def test_heartbeat_retries_delivery_and_resets_dedup_after_recovery(self):
        bot = SimpleNamespace(get_status=AsyncMock(side_effect=[
            {"online": False}, {"online": False}, {"online": False},
            {"online": True}, {"online": False},
        ]))
        with (
            patch.object(watchdog, "QQBot", SimpleNamespace),
            patch.object(watchdog, "get_bots", return_value={"123": bot}),
            patch.object(watchdog.asyncio, "sleep", side_effect=[None] * 5 + [asyncio.CancelledError()]),
            patch.object(watchdog, "_send_tg", side_effect=[False, True, True]) as send,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await watchdog._heartbeat_loop()

        self.assertEqual(bot.get_status.await_count, 5)
        self.assertEqual(send.await_count, 3)
        self.assertTrue(all("QQ 账号已掉线" in sent.args[0] for sent in send.await_args_list))

    async def test_unavailable_status_is_distinct_from_confirmed_offline(self):
        bot = SimpleNamespace(get_status=AsyncMock(side_effect=[
            asyncio.TimeoutError(), {"online": "false"}, {"online": False},
        ]))
        with (
            patch.object(watchdog, "get_bots", return_value={"123": bot}),
            patch.object(watchdog, "_send_tg", return_value=True) as send,
        ):
            for _ in range(3):
                await watchdog._check_qq_status(bot, "123")

        self.assertEqual(send.await_count, 2)
        self.assertIn("QQ 在线状态暂不可确认", send.await_args_list[0].args[0])
        self.assertIn("QQ 账号已掉线", send.await_args_list[1].args[0])

    async def test_transport_alert_waits_for_grace_and_retries(self):
        with (
            patch.object(watchdog.asyncio, "sleep", new_callable=AsyncMock) as sleep,
            patch.object(watchdog, "_send_tg", side_effect=[False, True]) as send,
        ):
            await watchdog._delayed_notify("123", "12:53:11")

        self.assertEqual([call.args for call in sleep.await_args_list], [
            (watchdog.RECONNECT_GRACE,), (watchdog.HEARTBEAT_INTERVAL,),
        ])
        self.assertEqual(send.await_count, 2)
        self.assertTrue(all("QQ Bot 与 NapCat 连接中断" in sent.args[0] for sent in send.await_args_list))

    async def test_only_telegram_acknowledgement_marks_delivery_successful(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.side_effect = [
            httpx.Response(200, json={"ok": False}),
            httpx.Response(429, json={"ok": False}),
            httpx.Response(200, json={"ok": True}),
        ]
        with (
            patch.multiple(watchdog, TELEGRAM_TOKEN="fixture-token", NOTIFY_CHAT_ID="fixture-chat"),
            patch.object(watchdog.httpx, "AsyncClient", return_value=client),
        ):
            self.assertFalse(await watchdog._send_tg("Fixture alert"))
            self.assertFalse(await watchdog._send_tg("Fixture alert"))
            self.assertTrue(await watchdog._send_tg("Fixture alert"))

    async def test_startup_watch_cancels_transport_alert_if_qq_connects_in_grace(self):
        bot = SimpleNamespace(self_id="123", get_status=AsyncMock(return_value={"online": True}))
        with (
            patch.dict(watchdog.os.environ, {"ACCOUNT": "123"}),
            patch.object(watchdog, "QQBot", SimpleNamespace),
            patch.object(watchdog, "get_bots", side_effect=[{}, {"123": bot}, {"123": bot}]),
            patch.object(watchdog, "_heartbeat_loop", side_effect=asyncio.Event().wait),
            patch.object(watchdog.asyncio, "sleep", new_callable=AsyncMock),
            patch.object(watchdog, "_send_tg", return_value=True) as send,
        ):
            try:
                await watchdog.start_heartbeat()
                pending = watchdog._pending["123"]
                before_connect = set(watchdog._background_tasks)
                await watchdog.on_qq_connect(bot)
                await asyncio.gather(*watchdog._background_tasks.difference(before_connect))
                self.assertTrue(pending.cancelled())
            finally:
                await watchdog.stop_heartbeat()

        bot.get_status.assert_awaited_once()
        send.assert_not_awaited()

    async def test_bot_offline_notice_alerts_at_once_with_recovery_steps(self):
        event = OneBotAdapter.json_to_event(BOT_OFFLINE_NOTICE)
        bot = OneBotBot(OneBotAdapter(nonebot.get_driver()), "3785773770")
        status_bot = SimpleNamespace(get_status=AsyncMock(return_value={"online": False}))
        with (
            patch.object(watchdog, "get_bots", return_value={"3785773770": status_bot}),
            patch.object(watchdog, "_send_tg", new_callable=AsyncMock, return_value=True) as send,
        ):
            await _dispatch_to_watchdog(bot, event)
            send.assert_awaited_once()
            # The next heartbeat sees the same outage and must not alert twice.
            await watchdog._check_qq_status(status_bot, "3785773770")

        send.assert_awaited_once()
        text = send.await_args.args[0]
        self.assertIn("登录已失效", text)
        self.assertIn("aliyun", text)
        self.assertIn("docker restart napcat", text)
        self.assertNotIn("WebUI 重新登录", text)

    async def test_status_file_feeds_the_host_cron_and_keeps_outage_start(self):
        watchdog._record_status(False, now=1000.0)
        watchdog._record_status(None, now=1600.0)  # NapCat link down: outage start must not move
        self.assertEqual(json.loads(self.cron.status_file.read_text()),
                         {"online": None, "offline_since": 1000.0, "heartbeat_at": 1600.0})
        watchdog._record_status(False, now=1660.0)
        with patch.object(watchdog, "_offline_since", None):  # keytao-bot restarted mid-outage
            self.assertEqual(watchdog._load_offline_since(), 1000.0)

        with patch.object(autorestart, "_docker_restart", return_value=0) as restart:
            autorestart.run_once(self.cron, now=1660.0)
        restart.assert_called_once()

        watchdog._record_status(True, now=1720.0)
        self.assertIsNone(json.loads(self.cron.status_file.read_text())["offline_since"])

    async def test_host_cron_events_become_distinct_alerts_and_are_consumed(self):
        events = [
            ("restarted", {"offline_since": 0.0, "restarts_today": 1, "daily_limit": 2}),
            ("budget_exhausted", {"offline_since": 0.0, "restarts_today": 2, "daily_limit": 2}),
            ("still_offline", {"offline_since": 0.0}),
            ("restart_failed", {"offline_since": 0.0, "exit_code": 1}),
        ]
        for offset, (kind, fields) in enumerate(events):
            autorestart._emit(self.cron, 660.0 + offset, kind, **fields)
        with patch.object(watchdog, "_send_tg", new_callable=AsyncMock,
                          side_effect=[True, False, True, True, True]) as send:
            await watchdog._deliver_autorestart_events()  # Telegram refuses the second one
            self.assertEqual(len(list(self.cron.events_dir.glob("*.json"))), 3)
            await watchdog._deliver_autorestart_events()

        texts = [call.args[0] for call in send.await_args_list]
        self.assertEqual(texts[1], texts[2])  # the refused alert is retried, not lost
        restarted, budget, still, failed = texts[0], texts[2], texts[3], texts[4]
        self.assertIn("已自动重启", restarted)
        self.assertIn("已达上限", budget)
        self.assertIn("需要人工处理", budget)
        self.assertIn("仍离线", still)
        self.assertIn("需要人工处理", still)
        self.assertIn("需要人工处理", failed)
        self.assertNotIn("需要人工处理", restarted)
        self.assertEqual(list(self.cron.events_dir.glob("*.json")), [])

    async def test_undeletable_or_odd_event_neither_kills_heartbeat_nor_repeats(self):
        self.cron.events_dir.mkdir(parents=True)
        for name, event in (
            ("660000-restarted.json", {"kind": "restarted", "at": 660.0, "offline_since": 0.0,
                                       "restarts_today": 1, "daily_limit": 2}),
            ("661000-still_offline.json", {"kind": "still_offline", "at": 1e300}),  # OverflowError
            ("662000-restart_failed.json", {"kind": "restart_failed", "at": 662.0, "exit_code": 1}),
        ):
            (self.cron.events_dir / name).write_text(json.dumps(event))
        with (
            patch.object(watchdog, "get_bots", return_value={}),
            patch.object(watchdog.asyncio, "sleep", side_effect=[None, None, asyncio.CancelledError()]),
            patch.object(watchdog, "_send_tg", new_callable=AsyncMock, return_value=True) as send,
            patch.object(Path, "unlink", side_effect=PermissionError),  # e.g. root-owned event files
        ):
            with self.assertRaises(asyncio.CancelledError):  # only the shutdown cancel ends the loop
                await watchdog._heartbeat_loop()
        self.assertEqual(send.await_count, 2)  # both real alerts once, never resent every minute
        self.assertTrue(json.loads(self.cron.status_file.read_text())["heartbeat_at"])
