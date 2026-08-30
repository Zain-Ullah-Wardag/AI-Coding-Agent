"""
AI Coding Agent - Core Package
"""

__version__ = "1.0.0"
__author__ = "AI Coding Agent Team"

from src.config import Config
from src.workflow.orchestrator import WorkflowOrchestrator

__all__ = ["Config", "WorkflowOrchestrator"]
