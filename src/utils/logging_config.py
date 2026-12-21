from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_FORMAT = (
    "%(asctime)s | "
    "%(levelname)s | "
    "%(name)s | "
    "%(message)s"
)


def configure_logging(
    level: int = logging.INFO,
    log_to_file: bool = False,
    log_dir: str | Path = "logs",
) -> None:
    """
    Configure application logging.

    Default:
        Console logging only (suitable for Docker).

    Optional:
        Rotating local log files for development.
    """

    root = logging.getLogger()

    if root.handlers:
        return

    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)

    root.setLevel(level)
    root.addHandler(console)

    if log_to_file:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            directory / "adc_project.log",
            maxBytes=5_000_000,
            backupCount=3,
            encoding="utf-8",
        )

        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


