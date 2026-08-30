"""
Logging utilities for the AI Coding Agent.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


# ANSI color codes
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors."""
    
    COLORS = {
        "DEBUG": Colors.CYAN,
        "INFO": Colors.GREEN,
        "WARNING": Colors.YELLOW,
        "ERROR": Colors.RED,
        "CRITICAL": Colors.RED + Colors.BOLD,
    }
    
    def format(self, record):
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{Colors.RESET}"
        return super().format(record)


def setup_logger(
    name: str = "ai_coding_agent",
    level: str = "INFO",
    log_file: Optional[Path] = None,
    colored: bool = True,
) -> logging.Logger:
    """
    Set up a logger with console and optional file output.
    
    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for logging
        colored: Use colored output for console
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    
    if colored and sys.stdout.isatty():
        console_format = ColoredFormatter(
            f"{Colors.CYAN}%(asctime)s{Colors.RESET} "
            f"%(levelname)s "
            f"{Colors.BOLD}%(name)s{Colors.RESET}: "
            "%(message)s",
            datefmt="%H:%M:%S"
        )
    else:
        console_format = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S"
        )
    
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        
        file_format = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s (%(filename)s:%(lineno)d): %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = "ai_coding_agent") -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)


class LogCapture:
    """Context manager to capture log output."""
    
    def __init__(self, logger_name: str = "ai_coding_agent"):
        self.logger = logging.getLogger(logger_name)
        self.handler = logging.StreamHandler()
        self.handler.setLevel(logging.DEBUG)
        self.logs = []
        
        # Simple formatter
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        
    def __enter__(self):
        self.logger.addHandler(self.handler)
        return self
    
    def __exit__(self, *args):
        self.logger.removeHandler(self.handler)
    
    @property
    def output(self) -> str:
        return "\n".join(self.logs)


class ProgressLogger:
    """Logger for tracking progress of long operations."""
    
    def __init__(
        self,
        logger: logging.Logger,
        operation: str,
        total_steps: int = 100,
    ):
        self.logger = logger
        self.operation = operation
        self.total_steps = total_steps
        self.current_step = 0
    
    def update(self, step: int = None, message: str = None):
        """Update progress."""
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1
        
        progress = (self.current_step / self.total_steps) * 100
        msg = message or f"{self.operation}... {progress:.0f}%"
        self.logger.info(msg)
    
    def complete(self, message: str = None):
        """Mark as complete."""
        msg = message or f"{self.operation} complete!"
        self.logger.info(msg)
