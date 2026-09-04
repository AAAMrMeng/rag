import tempfile
import unittest
from pathlib import Path

from feishu_longconn_bot.config import FeishuAppConfig, load_config


class FeishuConfigTests(unittest.TestCase):
    def test_requires_bot_name_when_group_mentions_are_required(self) -> None:
        config = FeishuAppConfig(
            app_id="app",
            app_secret="secret",
            require_mention=True,
        )
        with self.assertRaisesRegex(ValueError, "bot_name"):
            config.validate()

    def test_rejects_string_toml_boolean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(
                """[feishu]
app_id = "app"
app_secret = "secret"
bot_name = "bot"
require_mention = "false"
""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "TOML boolean"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
