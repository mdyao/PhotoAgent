"""observability.setup_logging_from_config wiring."""

import unittest
from unittest.mock import patch

from photoagent.sub_agents.observability import setup_logging_from_config


class TestObservabilityLogging(unittest.TestCase):
    @patch("photoagent.sub_agents.observability.configure_logging")
    def test_use_structlog_calls_configure(self, mock_cfg):
        setup_logging_from_config(
            {"observability": {"use_structlog": True, "json_console": True}},
        )
        mock_cfg.assert_called_once()

    @patch("photoagent.sub_agents.observability.configure_logging")
    def test_default_skips_structlog(self, mock_cfg):
        setup_logging_from_config({"observability": {}})
        mock_cfg.assert_not_called()


if __name__ == "__main__":
    unittest.main()
