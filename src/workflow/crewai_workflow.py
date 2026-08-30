"""
CrewAI-based workflow implementation.
Uses CrewAI for role-based multi-agent workflows.
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

try:
    from crewai import Agent, Task, Crew, Process
    from crewai.tools import BaseTool
    from crewai.tools import tool
    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False
    BaseTool = object  # Placeholder for type hints
    Task = type('Task', (), {})  # Placeholder for type hints

from src.config import Config, get_config
from src.llm.provider import LLMProvider, create_provider
from src.workflow.orchestrator import WorkflowOrchestrator, WorkflowResult, WorkflowState

logger = logging.getLogger(__name__)


# Define CrewAI tools (only if CrewAI is available)
if CREWAI_AVAILABLE:
    class FileReadTool(BaseTool):
        """Tool for reading files."""
        name: str = "read_file"
        description: str = "Read contents of a file from the workspace"
        
        def _run(self, file_path: str) -> str:
            from src.tools.file_tools import FileTools
            config = get_config()
            ft = FileTools(config.workspace_dir)
            return ft.read_file(file_path)
    
    class FileWriteTool(BaseTool):
        """Tool for writing files."""
        name: str = "write_file"
        description: str = "Write content to a file in the workspace"
        
        def _run(self, file_path: str, content: str) -> str:
            from src.tools.file_tools import FileTools
            config = get_config()
            ft = FileTools(config.workspace_dir)
            ft.write_file(file_path, content)
            return f"Successfully wrote to {file_path}"
    
    class FileListTool(BaseTool):
        """Tool for listing files."""
        name: str = "list_files"
        description: str = "List files in a directory"
        
        def _run(self, directory: str = ".") -> str:
            from src.tools.file_tools import FileTools
            config = get_config()
            ft = FileTools(config.workspace_dir)
            files = ft.list_directory(directory)
            return "\n".join([f"{f.path.name} ({'file' if f.is_file else 'dir'})" for f in files])
    
    class CommandRunTool(BaseTool):
        """Tool for running commands."""
        name: str = "run_command"
        description: str = "Execute a shell command in the workspace"
        
        def _run(self, command: str, timeout: int = 60) -> str:
            from src.tools.terminal_tools import TerminalTools
            config = get_config()
            tt = TerminalTools(config.workspace_dir)
            result = tt.run(command, timeout=timeout)
            return result.output


class CrewAIWorkflow:
    """
    CrewAI-based multi-agent workflow.
    
    Uses CrewAI's role-based agent system for:
    - Specialized agents with specific roles
    - Task-oriented workflows
    - Sequential or hierarchical process execution
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        llm_config: Optional[Dict[str, Any]] = None,
    ):
        if not CREWAI_AVAILABLE:
            raise ImportError(
                "CrewAI is not installed. Install with: pip install crewai"
            )
        
        self.config = config or get_config()
        
        # Initialize LLM
        llm_provider_config = self.config.get_llm_config()
        self.llm = create_provider(llm_provider_config)
        
        # Initialize tools
        self._init_tools()
        
        # Initialize agents and crew
        self._init_agents()
        
        # Workflow state
        self.state = WorkflowState.IDLE
        self.tasks_output: List[Any] = []
        
        logger.info("CrewAIWorkflow initialized")
    
    def _init_tools(self):
        """Initialize CrewAI tools."""
        self.tools = [
            FileReadTool(),
            FileWriteTool(),
            FileListTool(),
            CommandRunTool(),
        ]
    
    def _init_agents(self):
        """Initialize CrewAI agents."""
        # Planner Agent
        self.planner_agent = Agent(
            role="Software Architect",
            goal="Create clear, actionable implementation plans",
            backstory="""You are an expert software architect with years of experience 
            designing systems. You excel at breaking down complex requirements into 
            manageable steps and selecting appropriate technologies.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
        )
        
        # Coder Agent
        self.coder_agent = Agent(
            role="Senior Developer",
            goal="Write high-quality, maintainable code",
            backstory="""You are a senior software developer specializing in clean code 
            and best practices. You write well-documented, modular code that follows 
            language-specific conventions.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
        )
        
        # Tester Agent
        self.tester_agent = Agent(
            role="QA Engineer",
            goal="Ensure code quality through comprehensive testing",
            backstory="""You are a quality assurance engineer focused on testing. 
            You write thorough unit and integration tests to verify functionality 
            and catch edge cases.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
        )
        
        # Debugger Agent
        self.debugger_agent = Agent(
            role="Debugging Expert",
            goal="Identify and fix code issues efficiently",
            backstory="""You are a debugging expert who excels at finding and fixing 
            bugs. You systematically analyze errors and apply targeted fixes.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
        )
        
        # Reviewer Agent
        self.reviewer_agent = Agent(
            role="Code Reviewer",
            goal="Provide constructive feedback on code quality",
            backstory="""You are a code reviewer who provides constructive feedback 
            on code quality, security, and best practices. You help teams improve 
            their code through thorough reviews.""",
            tools=self.tools,
            verbose=True,
            allow_delegation=False,
        )
        
        logger.info("CrewAI agents initialized")
    
    def _create_tasks(self, request: str) -> List[Task]:
        """Create tasks for the workflow."""
        # Planning Task
        planning_task = Task(
            description=f"""Analyze this request and create an implementation plan:

{request}

Create a detailed plan including:
- Project overview
- Required technologies
- Step-by-step implementation
- File structure""",
            agent=self.planner_agent,
            expected_output="A detailed implementation plan",
        )
        
        # Coding Task
        coding_task = Task(
            description=f"""Based on the plan, implement the code:

{request}

Generate complete, working code files.
Use proper file paths and include all necessary code.
Follow best practices for the chosen technology.""",
            agent=self.coder_agent,
            expected_output="Complete source code files",
            context=[planning_task],
        )
        
        # Testing Task
        testing_task = Task(
            description="""Create comprehensive tests for the implemented code.

Write unit tests using pytest (for Python).
Test both happy path and edge cases.
Ensure tests are well-documented.""",
            agent=self.tester_agent,
            expected_output="Test files with comprehensive coverage",
            context=[coding_task],
        )
        
        # Debugging Task
        debugging_task = Task(
            description="""Run the tests and fix any issues found.

Analyze test failures and error messages.
Apply fixes to resolve issues.
Re-run tests to verify fixes.""",
            agent=self.debugger_agent,
            expected_output="Fixed code and passing tests",
            context=[testing_task],
        )
        
        # Review Task
        review_task = Task(
            description=f"""Review the final implementation:

{request}

Evaluate:
- Code quality and organization
- Security considerations
- Performance aspects
- Documentation completeness
- Test coverage

Provide a summary with score and recommendations.""",
            agent=self.reviewer_agent,
            expected_output="Review report with score and recommendations",
            context=[coding_task, debugging_task],
        )
        
        return [planning_task, coding_task, testing_task, debugging_task, review_task]
    
    async def execute(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """
        Execute workflow using CrewAI.
        
        Args:
            request: User's coding request
            context: Optional context
            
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
            self.state = WorkflowState.PLANNING
            
            # Create tasks
            tasks = self._create_tasks(request)
            
            # Create crew with sequential process
            crew = Crew(
                agents=[
                    self.planner_agent,
                    self.coder_agent,
                    self.tester_agent,
                    self.debugger_agent,
                    self.reviewer_agent,
                ],
                tasks=tasks,
                process=Process.sequential,
                verbose=True,
            )
            
            # Execute crew
            self.state = WorkflowState.IMPLEMENTING
            
            crew_result = crew.kickoff()
            
            # Collect results
            self.tasks_output = [task.output for task in tasks]
            
            self.state = WorkflowState.COMPLETED
            result.success = True
            result.metadata = {
                "crew_output": str(crew_result)[:1000] if crew_result else "",
                "framework": "crewai",
                "tasks_completed": len([t for t in tasks if t.output]),
            }
            
        except Exception as e:
            logger.error(f"CrewAI workflow error: {e}")
            self.state = WorkflowState.FAILED
            result.error_message = str(e)
        
        finally:
            result.state = self.state
            result.total_duration = time.time() - start_time
        
        return result
    
    def execute_sync(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """Synchronous execution."""
        return asyncio.run(self.execute(request, context))
    
    def get_tasks_output(self) -> List[str]:
        """Get output from all tasks."""
        return [str(task.output) for task in self._create_tasks("")[:0]]  # Placeholder
    
    def reset(self):
        """Reset the workflow state."""
        self.state = WorkflowState.IDLE
        self.tasks_output = []
        logger.info("CrewAI workflow reset")


def check_crewai_available() -> bool:
    """Check if CrewAI is available."""
    return CREWAI_AVAILABLE
