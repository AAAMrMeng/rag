import json
import unittest
from types import SimpleNamespace

from feishu_longconn_bot.utils import (
    format_message_debug,
    get_message_text,
    strip_bot_mention_keys,
)


class MessageUtilsTests(unittest.TestCase):
    def test_formats_complete_nested_message_for_debugging(self) -> None:
        message = SimpleNamespace(
            content_text="@_user_1 请分析",
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        payload = json.loads(format_message_debug(message))
        self.assertEqual(payload["message"]["content_text"], "@_user_1 请分析")
        self.assertEqual(
            payload["message"]["mentions"][0]["name"],
            "8650 CE Robot",
        )

    def test_removes_key_and_preserves_adjacent_user_text(self) -> None:
        message = SimpleNamespace(
            content_text="@_user_11",
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "1",
        )

    def test_prefers_raw_text_over_expanded_content_text(self) -> None:
        message = SimpleNamespace(
            content=SimpleNamespace(raw={"text": "@_user_1"}),
            content_text="@8650 CE Robot",
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "",
        )

    def test_raw_text_preserves_text_adjacent_to_mention_key(self) -> None:
        message = SimpleNamespace(
            content=SimpleNamespace(raw={"text": "@_user_11"}),
            content_text="@8650 CE Robot1",
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "1",
        )

    def test_removes_all_occurrences_of_matched_key(self) -> None:
        self.assertEqual(
            strip_bot_mention_keys(
                "@_user_1 请检查 @_user_1",
                mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
                bot_name="8650 CE Robot",
            ),
            "请检查",
        )

    def test_preserves_other_mention_keys(self) -> None:
        message = SimpleNamespace(
            content_text="@_user_1 请问 @_user_2",
            mentions=[
                {"key": "@_user_1", "name": "8650 CE Robot"},
                {"key": "@_user_2", "name": "Yuki"},
            ],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "请问 @_user_2",
        )

    def test_preserves_visible_names(self) -> None:
        message = SimpleNamespace(
            content_text="@8650 CE Robot 正文中的 @8650 CE Robot",
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "@8650 CE Robot 正文中的 @8650 CE Robot",
        )

    def test_preserves_at_markup(self) -> None:
        message = SimpleNamespace(
            content_text='<at user_id="ou_bot">8650 CE Robot</at> 请检查',
            mentions=[{"key": "@_user_1", "name": "8650 CE Robot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            '<at user_id="ou_bot">8650 CE Robot</at> 请检查',
        )

    def test_requires_matching_bot_name(self) -> None:
        message = SimpleNamespace(
            content_text="@_user_1 请检查",
            mentions=[{"key": "@_user_1", "name": "Other Bot"}],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "@_user_1 请检查",
        )

    def test_accepts_sdk_mention_objects(self) -> None:
        message = SimpleNamespace(
            content_text="@_user_1 请检查",
            mentions=[SimpleNamespace(key="@_user_1", name="8650 CE Robot")],
        )
        self.assertEqual(
            get_message_text(message, bot_name="8650 CE Robot"),
            "请检查",
        )


if __name__ == "__main__":
    unittest.main()
