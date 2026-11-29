
import json
import logging
import sys
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):
    """Format log records as JSON."""

    def format(self, record):
        log_data = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include additional structured fields when provided.
        structured_fields = [
            "event",
            "model_version",
            "status",
        ]

        for field in structured_fields:
            if hasattr(record, field):
                log_data[field] = getattr(record, field)

        return json.dumps(log_data)


def configure_logging():
    """Configure application logging to write JSON to stdout."""

    logger = logging.getLogger("mp223")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Avoid adding duplicate handlers if called more than once.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    return logger


def log_prediction(model_version: str, status: str):
    """Record a prediction event without logging customer data."""

    logger = configure_logging()

    logger.info(
        "Prediction processed",
        extra={
            "event": "prediction_made",
            "model_version": model_version,
            "status": status,
        },
    )
