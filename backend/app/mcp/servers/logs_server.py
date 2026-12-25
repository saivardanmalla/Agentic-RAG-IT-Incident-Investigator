"""MCP tools for searching and investigating JSONL application logs."""

from __future__ import annotations

import heapq
import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

DEFAULT_LOG_FILE = (
    Path(__file__).resolve().parents[3] / "data" / "logs" / "application.jsonl"
)
LOG_FILE_ENV_VAR = "MCP_LOG_FILE"
ALLOWED_FILTER_LEVELS = frozenset({"INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_RECORD_LEVELS = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
MAX_OFFSET = 100_000
_SENSITIVE_KEY = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key|credential|authorization|"
    r"private[_-]?key|environment|env(?:ironment)?[_-]?vars?)",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|
       token|credential|authorization|private[_-]?key)\b
    (\s*[:=]\s*)
    ("[^"]*"|'[^']*'|Bearer\s+[^\s,;]+|[^\s,;]+)
    """
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")

mcp = FastMCP(
    "it-incident-logs",
    instructions=(
        "Search and filter configured JSONL application logs. "
        "Results redact secret-like values."
    ),
)


class LogFileError(RuntimeError):
    """Raised when a configured log file cannot be read safely."""


@dataclass(frozen=True)
class _ParsedLog:
    timestamp: datetime
    record: dict[str, Any]


def _parse_timestamp(value: object, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO 8601 timestamp")
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO 8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _redact_string(value: str) -> str:
    value = _BEARER_TOKEN.sub("Bearer [REDACTED]", value)
    return _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        value,
    )


def _sanitize(value: Any, key: str = "") -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(child_key): _sanitize(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    return value


def _validate_pagination(limit: int, offset: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("offset must be an integer")
    if not 0 <= offset <= MAX_OFFSET:
        raise ValueError(f"offset must be between 0 and {MAX_OFFSET}")


class JsonlLogReader:
    """Read, validate, filter, paginate, and redact configured JSONL logs."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def iter_logs(self) -> Iterator[_ParsedLog]:
        """Yield valid, sanitized records while safely skipping malformed rows."""
        try:
            with self.file_path.open("r", encoding="utf-8-sig") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw_record = json.loads(line)
                        parsed = self._parse_record(raw_record)
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        logger.warning(
                            "Skipping malformed log record at line %d: %s",
                            line_number,
                            self._safe_validation_error(exc),
                        )
                        continue
                    yield parsed
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Configured JSONL log file does not exist: {self.file_path}"
            ) from exc
        except OSError as exc:
            raise LogFileError(
                f"Could not read configured JSONL log file: {exc.strerror or exc}"
            ) from exc

    @staticmethod
    def _safe_validation_error(exc: Exception) -> str:
        if isinstance(exc, json.JSONDecodeError):
            return f"invalid JSON at column {exc.colno}"
        return str(exc)

    @staticmethod
    def _parse_record(raw_record: object) -> _ParsedLog:
        if not isinstance(raw_record, dict):
            raise ValueError("record must be a JSON object")
        for field in ("timestamp", "level", "service", "message"):
            value = raw_record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"record field {field!r} must be a non-empty string")

        timestamp = _parse_timestamp(raw_record["timestamp"], "timestamp")
        level = raw_record["level"].strip().upper()
        if level == "WARN":
            level = "WARNING"
        elif level == "FATAL":
            level = "CRITICAL"
        if level not in VALID_RECORD_LEVELS:
            raise ValueError("record field 'level' is not a supported log level")

        sanitized = _sanitize(raw_record)
        sanitized["timestamp"] = raw_record["timestamp"].strip()
        sanitized["level"] = level
        sanitized["service"] = _redact_string(raw_record["service"].strip())
        sanitized["message"] = _redact_string(raw_record["message"])
        return _ParsedLog(timestamp=timestamp, record=sanitized)

    @staticmethod
    def _page(
        records: Iterator[_ParsedLog],
        limit: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        return [
            item.record
            for item in islice(records, offset, offset + limit)
        ]

    def search_logs(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Search sanitized log fields for a case-insensitive text query."""
        _validate_pagination(limit, offset)
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        folded_query = query.casefold()
        matching = (
            item
            for item in self.iter_logs()
            if folded_query in json.dumps(
                item.record,
                ensure_ascii=False,
                sort_keys=True,
            ).casefold()
        )
        return self._page(matching, limit, offset)

    def get_recent_logs(
        self,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return the newest valid log records first."""
        _validate_pagination(limit, offset)
        latest = heapq.nlargest(
            offset + limit,
            enumerate(self.iter_logs()),
            key=lambda indexed: (indexed[1].timestamp, -indexed[0]),
        )
        return [entry.record for _, entry in latest[offset:]]

    def filter_logs_by_level(
        self,
        level: str,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return logs matching INFO, WARNING, ERROR, or CRITICAL."""
        _validate_pagination(limit, offset)
        if not isinstance(level, str):
            raise TypeError("level must be a string")
        normalized_level = level.strip().upper()
        if normalized_level not in ALLOWED_FILTER_LEVELS:
            allowed = ", ".join(sorted(ALLOWED_FILTER_LEVELS))
            raise ValueError(f"level must be one of: {allowed}")
        matching = (
            item
            for item in self.iter_logs()
            if item.record["level"] == normalized_level
        )
        return self._page(matching, limit, offset)

    def get_logs_by_service(
        self,
        service: str,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return logs whose service matches exactly, ignoring case."""
        _validate_pagination(limit, offset)
        if not isinstance(service, str):
            raise TypeError("service must be a string")
        if not service.strip():
            raise ValueError("service must not be empty")
        normalized_service = service.strip().casefold()
        matching = (
            item
            for item in self.iter_logs()
            if item.record["service"].casefold() == normalized_service
        )
        return self._page(matching, limit, offset)

    def get_logs_by_time_range(
        self,
        start_time: str,
        end_time: str,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return logs in an inclusive timezone-aware ISO 8601 time range."""
        _validate_pagination(limit, offset)
        start = _parse_timestamp(start_time, "start_time")
        end = _parse_timestamp(end_time, "end_time")
        if start > end:
            raise ValueError("start_time must be earlier than or equal to end_time")
        matching = (
            item
            for item in self.iter_logs()
            if start <= item.timestamp <= end
        )
        ordered = sorted(matching, key=lambda item: item.timestamp)
        return self._page(iter(ordered), limit, offset)


def _reader() -> JsonlLogReader:
    configured_path = os.environ.get(LOG_FILE_ENV_VAR)
    return JsonlLogReader(configured_path or DEFAULT_LOG_FILE)


@mcp.tool()
def search_logs(
    query: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Search configured JSONL logs by text query."""
    return _reader().search_logs(query, limit=limit, offset=offset)


@mcp.tool()
def get_recent_logs(
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Retrieve the newest configured application logs."""
    return _reader().get_recent_logs(limit=limit, offset=offset)


@mcp.tool()
def filter_logs_by_level(
    level: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Filter configured logs by INFO, WARNING, ERROR, or CRITICAL level."""
    return _reader().filter_logs_by_level(level, limit=limit, offset=offset)


@mcp.tool()
def get_logs_by_service(
    service: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Retrieve configured logs for an exact service name."""
    return _reader().get_logs_by_service(service, limit=limit, offset=offset)


@mcp.tool()
def get_logs_by_time_range(
    start_time: str,
    end_time: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Retrieve configured logs within an inclusive ISO 8601 time range."""
    return _reader().get_logs_by_time_range(
        start_time,
        end_time,
        limit=limit,
        offset=offset,
    )


def main() -> None:
    """Run the MCP server over stdio for local MCP clients."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
