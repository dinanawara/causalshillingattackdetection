"""
Logging utilities with colored output for pipeline execution.

Provides a simple colored logger for tracking pipeline progress.
"""

import logging
import sys
from typing import Optional, Union
from pathlib import Path

try:
    from colorama import Fore, Style, init

    COLORAMA_AVAILABLE = True
    init(autoreset=True)
except ImportError:
    COLORAMA_AVAILABLE = False
    # Fallback colors (ANSI codes)
    class Fore:
        RED = "\033[91m"
        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        BLUE = "\033[94m"
        MAGENTA = "\033[95m"
        CYAN = "\033[96m"
        RESET = "\033[0m"

    class Style:
        BRIGHT = "\033[1m"
        RESET_ALL = "\033[0m"


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output based on log level."""

    COLORS = {
        "DEBUG": Fore.CYAN if COLORAMA_AVAILABLE else "\033[96m",
        "INFO": Fore.GREEN if COLORAMA_AVAILABLE else "\033[92m",
        "WARNING": Fore.YELLOW if COLORAMA_AVAILABLE else "\033[93m",
        "ERROR": Fore.RED if COLORAMA_AVAILABLE else "\033[91m",
        "CRITICAL": Fore.RED + Style.BRIGHT if COLORAMA_AVAILABLE else "\033[91m\033[1m",
    }

    RESET = Fore.RESET if COLORAMA_AVAILABLE else "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with color."""
        log_color = self.COLORS.get(record.levelname, "")
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)


def setup_logger(
    name: str,
    level: str = "INFO",
    colored: bool = True,
    log_file: Optional[Union[str, Path]] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Set up a logger with optional colored output and file logging.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        colored: Whether to use colored output
        log_file: Optional path to log file
        format_string: Custom format string

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    logger.handlers.clear()

    # Default format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    if colored:
        console_handler.setFormatter(ColoredFormatter(format_string))
    else:
        console_handler.setFormatter(logging.Formatter(format_string))
    logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(format_string))
        logger.addHandler(file_handler)

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get or create a logger instance.

    Args:
        name: Logger name (defaults to root logger)

    Returns:
        Logger instance
    """
    if name is None:
        name = __name__

    logger = logging.getLogger(name)
    if not logger.handlers:
        # Set up default logger if not already configured
        logger = setup_logger(name)

    return logger

