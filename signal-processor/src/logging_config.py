"""Structured logging configuration for the signal processor.

Two modes are supported:
- Plain text (default): human-readable `asctime [LEVEL] module: message`
- JSON (opt-in): one JSON object per line, suitable for log aggregation

Enable JSON mode by setting BCI_LOG_FORMAT=json or passing --log-format=json.
"""

import json
import logging
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format log records as a single-line JSON object.

    Keys included:
    - timestamp: ISO 8601 UTC
    - level: log level name
    - logger: logger name
    - message: formatted message
    - module, line: code location
    - Any extra fields passed via logger.info(..., extra={...})
    """

    _RESERVED = {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }

        # Preserve any extra fields passed via logger.X(..., extra={...})
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                try:
                    json.dumps(value)
                    payload[key] = value
                except (TypeError, ValueError):
                    payload[key] = str(value)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, separators=(",", ":"))


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Configure the root logger for the signal processor.

    Args:
        level: Log level name ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").
        fmt: Output format: "text" (human-readable) or "json" (structured).
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Clear any existing handlers (e.g., from basicConfig in tests)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stderr)

    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            )
        )

    root.addHandler(handler)
