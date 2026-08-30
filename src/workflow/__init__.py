"""
Workflow module - Orchestration and multi-agent workflows.
"""

from src.workflow.orchestrator import WorkflowOrchestrator, WorkflowState, WorkflowResult

# Try to import optional workflow implementations
try:
    from src.workflow.autogen_workflow import AutoGenWorkflow, check_autogen_available
except ImportError:
    AutoGenWorkflow = None
    check_autogen_available = lambda: False

try:
    from src.workflow.crewai_workflow import CrewAIWorkflow, check_crewai_available
except ImportError:
    CrewAIWorkflow = None
    check_crewai_available = lambda: False

__all__ = [
    "WorkflowOrchestrator",
    "WorkflowState",
    "WorkflowResult",
    "AutoGenWorkflow",
    "CrewAIWorkflow",
    "check_autogen_available",
    "check_crewai_available",
]
