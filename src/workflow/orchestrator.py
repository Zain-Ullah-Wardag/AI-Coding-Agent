"""
Main workflow orchestrator for the AI Coding Agent.
Coordinates all agents to complete tasks.
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from src.agents.base import AgentMessage, AgentResponse, AgentRole
from src.agents.planner import PlannerAgent, ImplementationPlan
from src.agents.coder import CoderAgent, CodeChange
from src.agents.file_manager import FileManagerAgent, FileOperation
from src.agents.tester import TesterAgent, TestCase, TestResult
from src.agents.debugger import DebuggerAgent, ErrorInfo, Fix
from src.agents.reviewer import ReviewerAgent, ReviewReport
from src.llm.provider import LLMProvider, create_provider
from src.config import Config, get_config


logger = logging.getLogger(__name__)


class WorkflowState(Enum):
    """Workflow execution states."""
    IDLE = "idle"
    PLANNING = "planning"
    IMPLEMENTING = "implementing"
    TESTING = "testing"
    DEBUGGING = "debugging"
    REVIEWING = "reviewing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowStep:
    """A step in the workflow."""
    step_number: int
    name: str
    state: WorkflowState
    agent: str
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    
    @property
    def duration(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


@dataclass
class WorkflowResult:
    """Result of a workflow execution."""
    success: bool
    state: WorkflowState
    plan: Optional[ImplementationPlan] = None
    code_changes: List[CodeChange] = field(default_factory=list)
    test_results: List[TestResult] = field(default_factory=list)
    review_report: Optional[ReviewReport] = None
    errors: List[ErrorInfo] = field(default_factory=list)
    fixes_applied: List[Fix] = field(default_factory=list)
    steps: List[WorkflowStep] = field(default_factory=list)
    total_duration: float = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "state": self.state.value,
            "plan": self.plan.to_dict() if self.plan else None,
            "code_changes": [c.to_dict() for c in self.code_changes],
            "test_results": [t.to_dict() for t in self.test_results],
            "review_report": self.review_report.to_dict() if self.review_report else None,
            "errors": [e.to_dict() for e in self.errors],
            "fixes_applied": len(self.fixes_applied),
            "step_count": len(self.steps),
            "total_duration": self.total_duration,
            "metadata": self.metadata,
            "error_message": self.error_message,
        }


class WorkflowOrchestrator:
    """
    Main orchestrator that coordinates all agents.
    
    The workflow:
    1. PLANNING: Planner creates implementation plan
    2. IMPLEMENTING: Coder generates code, FileManager writes files
    3. TESTING: Tester creates and runs tests
    4. DEBUGGING: Debugger fixes any issues
    5. REVIEWING: Reviewer evaluates the result
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        llm_provider: Optional[LLMProvider] = None,
    ):
        self.config = config or get_config()
        
        # Initialize LLM provider
        if llm_provider:
            self.llm = llm_provider
        else:
            llm_config = self.config.get_llm_config()
            self.llm = create_provider(llm_config)
        
        # Initialize agents
        self._init_agents()
        
        # Workflow state
        self.state = WorkflowState.IDLE
        self.current_plan: Optional[ImplementationPlan] = None
        self.steps: List[WorkflowStep] = []
        self.iteration_count = 0
        self.max_iterations = self.config.max_iterations
        
        logger.info("WorkflowOrchestrator initialized")
    
    def _init_agents(self):
        """Initialize all agents."""
        # Planner Agent
        self.planner = PlannerAgent(
            llm_provider=self.llm,
            max_iterations=self.config.max_iterations,
        )
        
        # Coder Agent
        self.coder = CoderAgent(
            llm_provider=self.llm,
            max_iterations=self.config.max_iterations,
        )
        
        # File Manager Agent
        self.file_manager = FileManagerAgent(
            llm_provider=self.llm,
            workspace_dir=self.config.workspace_dir,
            allow_destructive=self.config.allow_destructive,
            max_iterations=self.config.max_iterations,
        )
        
        # Tester Agent
        self.tester = TesterAgent(
            llm_provider=self.llm,
            workspace_dir=str(self.config.workspace_dir),
            max_iterations=self.config.max_iterations,
        )
        
        # Debugger Agent
        self.debugger = DebuggerAgent(
            llm_provider=self.llm,
            workspace_dir=str(self.config.workspace_dir),
            max_iterations=5,
        )
        
        # Reviewer Agent
        self.reviewer = ReviewerAgent(
            llm_provider=self.llm,
            workspace_dir=str(self.config.workspace_dir),
            max_iterations=3,
        )
        
        logger.info("All agents initialized")
    
    async def execute(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """
        Execute a complete workflow for the given request.
        
        Args:
            request: Natural language request
            context: Optional context information
            
        Returns:
            WorkflowResult with the outcome
        """
        import time
        start_time = time.time()
        
        result = WorkflowResult(
            success=False,
            state=WorkflowState.IDLE,
        )
        
        try:
            # Phase 1: Planning
            self.state = WorkflowState.PLANNING
            plan_step = await self._execute_planning(request, context)
            result.plan = self.current_plan
            
            if not self.current_plan:
                result.error_message = "Planning failed"
                result.state = self.state
                return result
            
            # Phase 2: Implementation
            self.state = WorkflowState.IMPLEMENTING
            impl_step = await self._execute_implementation(request, context)
            result.code_changes = self.coder.get_generated_changes()
            
            # Phase 3: Testing
            self.state = WorkflowState.TESTING
            test_step = await self._execute_testing(context)
            result.test_results = self.tester.get_test_history()
            
            # Phase 4: Debugging (if needed)
            if not all(r.passed for r in result.test_results):
                self.state = WorkflowState.DEBUGGING
                debug_result = await self._execute_debugging(context)
                result.errors = self.debugger.errors_found
                result.fixes_applied = self.debugger.fixes_applied
                
                # Re-test after debugging
                test_step2 = await self._execute_testing(context)
                result.test_results.extend(self.tester.get_test_history())
            
            # Phase 5: Review
            self.state = WorkflowState.REVIEWING
            review_step = await self._execute_review(request, context)
            result.review_report = self.reviewer.reports[-1] if self.reviewer.reports else None
            
            # Complete
            self.state = WorkflowState.COMPLETED
            result.success = True
            
        except Exception as e:
            logger.error(f"Workflow error: {e}")
            self.state = WorkflowState.FAILED
            result.error_message = str(e)
            result.success = False
        
        finally:
            result.state = self.state
            result.total_duration = time.time() - start_time
            result.steps = self.steps
        
        return result
    
    def execute_sync(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """Synchronous workflow execution."""
        return asyncio.run(self.execute(request, context))
    
    async def _execute_planning(
        self,
        request: str,
        context: Optional[Dict[str, Any]]
    ) -> WorkflowStep:
        """Execute the planning phase."""
        step = WorkflowStep(
            step_number=len(self.steps) + 1,
            name="Planning",
            state=WorkflowState.PLANNING,
            agent="Planner",
            input_data={"request": request},
        )
        step.started_at = datetime.now()
        
        try:
            message = AgentMessage(
                sender="orchestrator",
                recipient="planner",
                content=request,
            )
            
            response = await self.planner.process(message, context)
            
            if response.success and response.metadata.get("plan"):
                self.current_plan = ImplementationPlan(**response.metadata["plan"])
            
            step.output_data = {
                "response": response.content,
                "plan": response.metadata.get("plan"),
            }
            step.completed_at = datetime.now()
            
        except Exception as e:
            step.error = str(e)
            step.completed_at = datetime.now()
        
        self.steps.append(step)
        return step
    
    async def _execute_implementation(
        self,
        request: str,
        context: Optional[Dict[str, Any]]
    ) -> WorkflowStep:
        """Execute the implementation phase."""
        step = WorkflowStep(
            step_number=len(self.steps) + 1,
            name="Implementation",
            state=WorkflowState.IMPLEMENTING,
            agent="Coder",
            input_data={"request": request, "plan": self.current_plan},
        )
        step.started_at = datetime.now()
        
        try:
            # Generate code
            message = AgentMessage(
                sender="orchestrator",
                recipient="coder",
                content=request,
            )
            
            coder_response = await self.coder.process(message, context)
            
            if coder_response.success:
                # Write files through file manager
                for change in coder_response.metadata.get("changes", []):
                    if change.get("action") in ("create", "modify"):
                        file_op = FileOperation(
                            operation="write",
                            path=change.get("file_path", "unknown.py"),
                            content=change.get("content", ""),
                        )
                        self.file_manager.execute_operation_sync(file_op)
            
            step.output_data = {
                "code_changes": coder_response.metadata.get("changes", []),
            }
            step.completed_at = datetime.now()
            
        except Exception as e:
            step.error = str(e)
            step.completed_at = datetime.now()
        
        self.steps.append(step)
        return step
    
    async def _execute_testing(self, context: Optional[Dict[str, Any]]) -> WorkflowStep:
        """Execute the testing phase."""
        step = WorkflowStep(
            step_number=len(self.steps) + 1,
            name="Testing",
            state=WorkflowState.TESTING,
            agent="Tester",
        )
        step.started_at = datetime.now()
        
        try:
            message = AgentMessage(
                sender="orchestrator",
                recipient="tester",
                content="Run tests for the generated code",
            )
            
            response = await self.tester.process(message, context)
            
            step.output_data = {
                "test_results": response.metadata,
            }
            step.completed_at = datetime.now()
            
        except Exception as e:
            step.error = str(e)
            step.completed_at = datetime.now()
        
        self.steps.append(step)
        return step
    
    async def _execute_debugging(self, context: Optional[Dict[str, Any]]) -> WorkflowStep:
        """Execute the debugging phase."""
        step = WorkflowStep(
            step_number=len(self.steps) + 1,
            name="Debugging",
            state=WorkflowState.DEBUGGING,
            agent="Debugger",
        )
        step.started_at = datetime.now()
        
        try:
            # Get test errors
            test_errors = "\n".join(
                f"{r.test_name}: {r.error}"
                for r in self.tester.get_test_history()
                if not r.passed
            )
            
            if test_errors:
                message = AgentMessage(
                    sender="orchestrator",
                    recipient="debugger",
                    content=test_errors,
                )
                
                await self.debugger.process(message, context)
            
            step.output_data = {
                "errors_found": len(self.debugger.errors_found),
                "fixes_applied": len(self.debugger.fixes_applied),
            }
            step.completed_at = datetime.now()
            
        except Exception as e:
            step.error = str(e)
            step.completed_at = datetime.now()
        
        self.steps.append(step)
        return step
    
    async def _execute_review(
        self,
        request: str,
        context: Optional[Dict[str, Any]]
    ) -> WorkflowStep:
        """Execute the review phase."""
        step = WorkflowStep(
            step_number=len(self.steps) + 1,
            name="Review",
            state=WorkflowState.REVIEWING,
            agent="Reviewer",
        )
        step.started_at = datetime.now()
        
        try:
            message = AgentMessage(
                sender="orchestrator",
                recipient="reviewer",
                content=f"Review the implementation for: {request}",
            )
            
            response = await self.reviewer.process(message, context)
            
            step.output_data = {
                "review": response.content,
                "score": response.metadata.get("score"),
            }
            step.completed_at = datetime.now()
            
        except Exception as e:
            step.error = str(e)
            step.completed_at = datetime.now()
        
        self.steps.append(step)
        return step
    
    def get_agent_stats(self) -> Dict[str, Any]:
        """Get statistics from all agents."""
        return {
            "planner": self.planner.get_stats(),
            "coder": {
                "name": self.coder.name,
                "changes_generated": len(self.coder.generated_changes),
            },
            "file_manager": {
                "name": self.file_manager.name,
                "operations_logged": len(self.file_manager.get_operation_log()),
            },
            "tester": {
                "name": self.tester.name,
                "tests_run": len(self.tester.test_results),
            },
            "debugger": {
                "name": self.debugger.name,
                "errors_analyzed": len(self.debugger.errors_found),
                "fixes_applied": len(self.debugger.fixes_applied),
            },
            "reviewer": {
                "name": self.reviewer.name,
                "reviews_completed": len(self.reviewer.reports),
            },
        }
    
    def reset(self):
        """Reset the workflow state."""
        self.state = WorkflowState.IDLE
        self.current_plan = None
        self.steps = []
        self.iteration_count = 0
        
        # Reset all agents
        self.coder.clear_changes()
        self.file_manager.clear_operation_log()
        
        logger.info("Workflow reset")
