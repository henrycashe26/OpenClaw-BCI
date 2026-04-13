"""Tests for the structured logging configuration."""

import json
import logging

import pytest

from src.logging_config import JsonFormatter, configure_logging


def _make_record(
    level: int = logging.INFO,
    msg: str = "test message",
    name: str = "test.logger",
    extra: dict | None = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name=name,
        level=level,
        pathname="/test/file.py",
        lineno=42,
        msg=msg,
        args=(),
        exc_info=None,
    )
    if extra:
        for k, v in extra.items():
            setattr(record, k, v)
    return record


class TestJsonFormatter:
    def test_outputs_valid_json(self):
        formatter = JsonFormatter()
        record = _make_record()
        output = formatter.format(record)
        parsed = json.loads(output)
        assert isinstance(parsed, dict)

    def test_includes_required_fields(self):
        formatter = JsonFormatter()
        record = _make_record(msg="hello world")
        parsed = json.loads(formatter.format(record))
        assert "timestamp" in parsed
        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "test.logger"
        assert parsed["message"] == "hello world"
        assert parsed["line"] == 42

    def test_timestamp_is_iso8601_utc(self):
        formatter = JsonFormatter()
        record = _make_record()
        parsed = json.loads(formatter.format(record))
        assert parsed["timestamp"].endswith("Z")
        assert "T" in parsed["timestamp"]

    def test_level_name_reflects_record(self):
        formatter = JsonFormatter()
        for level_name, level_value in [
            ("DEBUG", logging.DEBUG),
            ("WARNING", logging.WARNING),
            ("ERROR", logging.ERROR),
            ("CRITICAL", logging.CRITICAL),
        ]:
            record = _make_record(level=level_value)
            parsed = json.loads(formatter.format(record))
            assert parsed["level"] == level_name

    def test_extra_fields_are_preserved(self):
        formatter = JsonFormatter()
        record = _make_record(extra={"session_id": "abc123", "user_count": 5})
        parsed = json.loads(formatter.format(record))
        assert parsed["session_id"] == "abc123"
        assert parsed["user_count"] == 5

    def test_non_serializable_extra_is_stringified(self):
        formatter = JsonFormatter()

        class CustomObj:
            def __repr__(self):
                return "CustomObj(x=1)"

        record = _make_record(extra={"obj": CustomObj()})
        parsed = json.loads(formatter.format(record))
        assert "CustomObj" in parsed["obj"]

    def test_exception_info_included(self):
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys
            record = logging.LogRecord(
                name="test",
                level=logging.ERROR,
                pathname="/test.py",
                lineno=1,
                msg="failure",
                args=(),
                exc_info=sys.exc_info(),
            )
        parsed = json.loads(formatter.format(record))
        assert "exception" in parsed
        assert "ValueError" in parsed["exception"]
        assert "boom" in parsed["exception"]


class TestConfigureLogging:
    def teardown_method(self):
        # Reset to default state between tests
        root = logging.getLogger()
        for handler in list(root.handlers):
            root.removeHandler(handler)
        logging.basicConfig()

    def test_text_format_sets_plain_formatter(self):
        configure_logging(level="INFO", fmt="text")
        root = logging.getLogger()
        assert len(root.handlers) == 1
        handler = root.handlers[0]
        assert not isinstance(handler.formatter, JsonFormatter)

    def test_json_format_sets_json_formatter(self):
        configure_logging(level="INFO", fmt="json")
        root = logging.getLogger()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, JsonFormatter)

    def test_level_is_applied(self):
        configure_logging(level="WARNING", fmt="text")
        assert logging.getLogger().level == logging.WARNING

    def test_reconfiguring_replaces_handlers(self):
        configure_logging(level="INFO", fmt="text")
        configure_logging(level="INFO", fmt="json")
        root = logging.getLogger()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, JsonFormatter)
