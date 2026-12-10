"""B2 batch A: every overwrite of the author's live card is recorded once, exempt cards never."""

import unittest
from unittest.mock import patch

from tests import test_state_machine as harness

from keytao_bot.harness.state import (
    MemoryConversationStateStore,
    PendingAddWord,
    PendingToolConfirm,
    create_pending_trusted_word_record,
)

CALLER = "test_card_replace_funnel"


def add_card(word="盖亚"):
    return PendingAddWord(word, "ghys", [("ghys", False), ("ghyso", False)])


def submit_card(**extra):
    return PendingToolConfirm("keytao_submit_batch", {"batch_id": "b1", **extra})


class CardReplaceFunnelTests(unittest.TestCase):
    def setUp(self):
        self.chat = harness.openai_chat_module
        self.commands = harness.chat_commands_module
        self.store = MemoryConversationStateStore()
        self.memory = harness.ChatMemoryContext(
            platform="qq", user_id="342076716", space_type="group",
            space_id="10001", speaker_name="测试用户",
        )
        self.author = self.memory.conversation_address
        token = self.commands.current_memory_context.set(self.memory)
        self.addCleanup(self.commands.current_memory_context.reset, token)
        for context in (
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.commands, "conversation_state_store", self.store),
        ):
            context.start()
            self.addCleanup(context.stop)
        logger = patch.object(self.chat, "logger")
        self.logger = logger.start()
        self.addCleanup(logger.stop)

    def lines(self):
        return [entry.args[0] for entry in self.logger.info.call_args_list
                if str(entry.args[0]).startswith("[card_replace]")]

    def test_overwriting_the_authors_live_card_is_recorded_once(self):
        self.store.set(self.author, add_card(), owner_label="测试用户")
        self.assertEqual(self.lines(), [])  # a card in an empty slot replaces nothing
        self.store.set(self.author, add_card("示例"), owner_label="测试用户")
        self.assertEqual(self.lines(), [
            f"[card_replace] caller={CALLER}.test_overwriting_the_authors_live_card_is_recorded_once "
            "announced=0 card=PendingAddWord",
        ])

    def test_restores_and_exempt_cards_are_never_recorded(self):
        other = harness.ChatMemoryContext(
            platform="qq", user_id="other-user", space_type="group", space_id="10001", speaker_name="别人",
        ).conversation_address
        trusted = create_pending_trusted_word_record("盖亚", "ghys", "Phrase", context_only=True)
        self.assertIsNotNone(trusted)

        def put_back():
            self.store.set(self.author, add_card(), owner_label="测试用户")
            record = self.store.get_record(self.author)
            self.store.delete(self.author)
            self.assertTrue(self.store.put_back(record))

        def other_users_card():
            self.store.set(other, add_card(), owner_label="别人")
            self.store.set(other, add_card("示例"), owner_label="别人")

        def executing():
            self.store.set(self.author, add_card(), owner_label="测试用户")
            self.assertTrue(self.store.begin_execution(self.store.get_record(self.author)))
            self.store.set(self.author, add_card("示例"), owner_label="测试用户")

        def replaced(state):
            def run():
                self.store.set(self.author, state, owner_label="测试用户")
                self.store.set(self.author, add_card("示例"), owner_label="测试用户")
            return run

        cases = (
            ("put_back restore", put_back),
            ("another user's card", other_users_card),
            ("executing card", executing),
            ("submit ticket", replaced(submit_card())),
            ("recent-write pointer", replaced(submit_card(_recent_own_write=True))),
            ("context record", replaced(trusted)),
        )
        for name, run in cases:
            with self.subTest(case=name):
                self.store = MemoryConversationStateStore()
                self.logger.reset_mock()
                run()
                self.assertEqual(self.lines(), [])

    def test_void_path_records_the_command_and_whether_the_notice_was_delivered(self):
        # Direct execution begins executing the card it then voids; that replacement still counts.
        for claims, announced, executing in (([], 1, False), (None, 0, False), ([], 1, True)):
            with self.subTest(announced=announced, executing=executing):
                self.logger.reset_mock()
                self.store.set(self.author, add_card(), owner_label="测试用户")
                record = self.store.get_record(self.author)
                if executing:
                    self.assertTrue(self.store.begin_execution(record))
                token = self.chat.current_draft_delivery_claims.set(claims)
                try:
                    self.assertTrue(self.chat._void_replaced_ticket("加词 示例 sl", record, []))
                finally:
                    self.chat.current_draft_delivery_claims.reset(token)
                self.assertIsNone(self.store.get_record(self.author))
                self.assertEqual(self.lines(), [
                    f"[card_replace] caller={CALLER}.test_void_path_records_the_command_and_whether_the_notice_was_delivered "
                    f"announced={announced} card=PendingAddWord",
                ])


if __name__ == "__main__":
    unittest.main()
