"""Focused unit tests for startup unanswered-message replay."""

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace

import nonebot

nonebot.init()

from nonebot.exception import FinishedException

from keytao_bot.harness.state import SQLiteConversationStateStore
from keytao_bot.plugins.startup_replay import (
    STARTUP_REPLAY_MAX_AGE_MINUTES,
    GroupTurnTracker,
    _history_group_event,
    normalize_replay_question,
    replay_group_history,
    run_startup_replay,
)


BOT_ID = "3785773770"
GROUP_ID = "865189947"


def _make_user_row(
    message_id: int,
    timestamp: float,
    user_id: int,
    text: str,
    *,
    mention_bot: bool = True,
    reply_id: int | None = None,
) -> dict:
    segments = []
    raw_parts = []
    if reply_id is not None:
        segments.append({"type": "reply", "data": {"id": str(reply_id)}})
        raw_parts.append(f"[CQ:reply,id={reply_id}]")
    if mention_bot:
        segments.append({"type": "at", "data": {"qq": BOT_ID}})
        raw_parts.append(f"[CQ:at,qq={BOT_ID}]")
    segments.append({"type": "text", "data": {"text": f" {text}" if mention_bot else text}})
    raw_parts.append(f" {text}" if mention_bot else text)
    return {
        "message_id": message_id,
        "time": int(timestamp),
        "user_id": user_id,
        "message": segments,
        "raw_message": "".join(raw_parts),
    }


def _make_bot_reply_row(
    message_id: int,
    timestamp: float,
    text: str,
    *,
    reply_id: int | None = None,
    at_user_id: int | None = None,
) -> dict:
    segments = []
    raw_parts = []
    if reply_id is not None:
        segments.append({"type": "reply", "data": {"id": str(reply_id)}})
        raw_parts.append(f"[CQ:reply,id={reply_id}]")
    if at_user_id is not None:
        segments.append({"type": "at", "data": {"qq": str(at_user_id)}})
        raw_parts.append(f"[CQ:at,qq={at_user_id}]")
    segments.append({"type": "text", "data": {"text": f" {text}"}})
    raw_parts.append(f" {text}")
    return {
        "message_id": message_id,
        "time": int(timestamp),
        "user_id": int(BOT_ID),
        "message": segments,
        "raw_message": "".join(raw_parts),
    }


class _FakeHistoryBot:
    self_id = BOT_ID

    def __init__(self, messages: list[dict]) -> None:
        self.messages = list(messages)
        self.calls: list[dict] = []

    async def get_group_msg_history(self, **kwargs):
        self.calls.append(dict(kwargs))
        return {"messages": list(self.messages)}


class StartupReplayFeatureTests(unittest.IsolatedAsyncioTestCase):
    def test_default_lookback_window_is_one_hour(self) -> None:
        self.assertEqual(STARTUP_REPLAY_MAX_AGE_MINUTES, 60)

    def test_history_group_event_sets_to_me_for_at_and_reply(self) -> None:
        bot = SimpleNamespace(self_id=BOT_ID)
        at_row = _make_user_row(101, 10_000, 1001, "你有什么办法吗", mention_bot=True)
        at_event = _history_group_event(bot, GROUP_ID, at_row)
        self.assertTrue(at_event.to_me)

        reply_row = _make_user_row(102, 10_010, 1001, "继续说说", mention_bot=False, reply_id=99)
        reply_event = _history_group_event(bot, GROUP_ID, reply_row, bot_message_ids=frozenset({"99"}))
        self.assertTrue(reply_event.to_me)

        plain_row = _make_user_row(103, 10_020, 1001, "普通群聊消息", mention_bot=False)
        plain_event = _history_group_event(bot, GROUP_ID, plain_row, bot_message_ids=frozenset({"99"}))
        self.assertFalse(plain_event.to_me)

    def test_normalize_replay_question_ignores_prefix_whitespace_and_trailing_punct(self) -> None:
        self.assertEqual(
            normalize_replay_question("喵喵  查词 苹果？"),
            normalize_replay_question("@喵喵 查词 苹果"),
        )
        self.assertEqual(normalize_replay_question("[CQ:at,qq=3785773770] 你有什么办法吗？"), "你有什么办法吗")

    async def test_replays_earlier_unanswered_message_within_one_hour_even_after_later_reply_to_other_user(
        self,
    ) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(
                os.path.join(temp_dir, "state.db"),
                clock=lambda: now,
            )
            # Later message 205 was already processed (advancing watermark), while 200 (55 min ago) was missed.
            store.mark_group_message_processed(GROUP_ID, "205", now - 300)
            messages = [
                _make_user_row(199, now - 3900, 1001, "查词 太旧了"),  # 65 min ago -> too old
                _make_user_row(200, now - 3300, 1001, "查词 苹果"),  # 55 min ago -> unanswered!
                _make_user_row(205, now - 300, 1002, "查词 香蕉"),   # 5 min ago -> answered
                _make_bot_reply_row(206, now - 295, "「香蕉」...", reply_id=205, at_user_id=1002),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)
                store.mark_group_message_processed(GROUP_ID, str(event.message_id), float(event.time))

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [200])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.skipped_too_old, 1)
            self.assertEqual(counts.skipped_before_marker, 1)

            # Second restart does not replay 200 again.
            second = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [200])
            self.assertEqual(second.replayed, 0)

    async def test_skips_unanswered_message_when_later_same_question_is_already_answered(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            messages = [
                _make_user_row(300, now - 1200, 1001, "查词 苹果"),
                _make_user_row(305, now - 600, 1001, "喵喵 查词 苹果？", mention_bot=False),
                _make_bot_reply_row(306, now - 595, "「苹果」...", reply_id=305, at_user_id=1001),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False)) or "喵喵" in event.get_plaintext()

            async def process(_bot, event):
                replayed_ids.append(event.message_id)

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [])
            self.assertEqual(counts.replayed, 0)
            self.assertEqual(counts.skipped_duplicate, 1)
            self.assertEqual(counts.skipped_answered, 1)

    async def test_skips_unanswered_message_when_later_same_question_is_in_flight(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            tracker = GroupTurnTracker(clock=lambda: now)
            # Live message 420 arrived right after restart and is currently in-flight!
            token = tracker.begin(GROUP_ID, "420", "1001", now - 2, "查词 苹果")
            self.assertIsNotNone(token)
            messages = [
                _make_user_row(400, now - 900, 1001, "查词 苹果"),
                _make_user_row(401, now - 800, 1002, "查词 橘子"),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=tracker,
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [401])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.skipped_duplicate, 1)

    async def test_collapses_multiple_unanswered_identical_retries_to_latest_only(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            messages = [
                _make_user_row(500, now - 900, 1001, "你有什么办法吗"),
                _make_user_row(501, now - 600, 1001, "你有什么办法吗？"),
                _make_user_row(502, now - 300, 1001, "你有什么办法吗"),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [502])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.skipped_duplicate, 2)

    async def test_cross_user_dedup_applies_to_public_queries_but_not_personal_commands(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            messages = [
                # Public query asked by 1001 (missed), later asked by 1002 and answered -> skip 600
                _make_user_row(600, now - 1000, 1001, "键道最新版本是多少"),
                _make_user_row(601, now - 900, 1002, "键道最新版本是多少"),
                _make_bot_reply_row(602, now - 895, "最新版本是...", reply_id=601, at_user_id=1002),
                # Personal draft command asked by 1001 (missed), later asked by 1002 and answered -> MUST still replay 610!
                _make_user_row(610, now - 800, 1001, "查看草稿"),
                _make_user_row(611, now - 700, 1002, "查看草稿"),
                _make_bot_reply_row(612, now - 695, "你的草稿...", reply_id=611, at_user_id=1002),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [610])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.skipped_duplicate, 1)

    async def test_slash_commands_are_skipped_and_finished_exception_counts_as_replayed(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            messages = [
                _make_user_row(700, now - 300, 1001, "/bind 123456"),
                _make_user_row(701, now - 200, 1001, "查词 苹果"),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)
                raise FinishedException()

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=GroupTurnTracker(clock=lambda: now),
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [701])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.failed, 0)
            self.assertEqual(counts.skipped_not_addressed, 1)

    async def test_live_in_flight_arrival_during_replay_suppresses_later_duplicate_in_queue(self) -> None:
        now = 20_000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SQLiteConversationStateStore(os.path.join(temp_dir, "state.db"), clock=lambda: now)
            tracker = GroupTurnTracker(clock=lambda: now)
            messages = [
                _make_user_row(800, now - 600, 1001, "查词 香蕉"),
                _make_user_row(801, now - 500, 1002, "查词 苹果"),
            ]
            replayed_ids: list[int] = []

            async def addressed(_bot, event):
                return bool(getattr(event, "to_me", False))

            async def process(_bot, event):
                replayed_ids.append(event.message_id)
                if event.message_id == 800:
                    # While 800 is being replayed, user 1002 sends live message 850 asking the same question as 801.
                    tracker.begin(GROUP_ID, "850", "1002", now - 1, "查词 苹果")

            counts = await replay_group_history(
                _FakeHistoryBot(messages),
                GROUP_ID,
                state_store=store,
                turn_tracker=tracker,
                max_age_seconds=3600,
                now=now,
                is_addressed=addressed,
                process_event=process,
            )
            self.assertEqual(replayed_ids, [800])
            self.assertEqual(counts.replayed, 1)
            self.assertEqual(counts.skipped_duplicate, 1)

    async def test_run_startup_replay_guards_against_concurrent_reconnects(self) -> None:
        from unittest.mock import patch

        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def slow_replay(bot, group_id):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            from keytao_bot.plugins.startup_replay import StartupReplayCounts

            return StartupReplayCounts(replayed=1)

        bot = SimpleNamespace(self_id=BOT_ID)
        with (
            patch("keytao_bot.plugins.startup_replay._configured_group_ids", return_value=(GROUP_ID,)),
            patch("keytao_bot.plugins.startup_replay.replay_group_history", side_effect=slow_replay),
            patch("keytao_bot.plugins.openai_chat.conversation_state_store.served_group_ids", return_value=()),
        ):
            first = asyncio.create_task(run_startup_replay(bot))
            await asyncio.wait_for(started.wait(), 1.0)
            second_counts = await run_startup_replay(bot)
            release.set()
            first_counts = await first

        self.assertEqual(calls, 1)
        self.assertEqual(first_counts.replayed, 1)
        self.assertEqual(second_counts.replayed, 0)


if __name__ == "__main__":
    unittest.main()
