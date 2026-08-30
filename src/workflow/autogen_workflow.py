"""
AutoGen-based workflow implementation.
Uses Microsoft's AutoGen for multi-agent collaboration.
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

# Try to import AutoGen - it's optional
try:
    from autogen import (
        AssistantAgent,
        UserProxyAgent,
        GroupChat,
        GroupChatManager,
        config_list_from_json,
    )
    from autogen.agentchat.contrib.img_utils import get_image_data
    AUTOGEN_AVAILABLE = True
except ImportError:
    AUTOGEN_AVAILABLE = False

from src.config import Config, get_config
from src.llm.provider import LLMProvider, create_provider
from src.workflow.orchestrator import WorkflowOrchestrator, WorkflowResult, WorkflowState

logger = logging.getLogger(__name__)


class AutoGenWorkflow:
    """
    AutoGen-based multi-agent workflow.
    
    Uses AutoGen's agent framework for:
    - Assistant agents for specialized tasks
    - User proxy for human-in-the-loop
    - Group chat for agent collaboration
    - Tool use through function calls
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        llm_config: Optional[Dict[str, Any]] = None,
    ):
        if not AUTOGEN_AVAILABLE:
            raise ImportError(
                "AutoGen is not installed. Install with: pip install autogen-agentchat"
            )
        
        self.config = config or get_config()
        
        # LLM configuration for AutoGen
        self.llm_config = llm_config or self._build_llm_config()
        
        # Initialize AutoGen agents
        self._init_agents()
        
        # Workflow state
        self.state = WorkflowState.IDLE
        self.messages: List[Dict[str, Any]] = []
        
        logger.info("AutoGenWorkflow initialized")


def check_autogen_available() -> bool:
    """Check if AutoGen is available."""
    return AUTOGEN_AVAILABLE
    
    def _build_llm_config(self) -> Dict[str, Any]:
        """Build LLM configuration for AutoGen."""
        llm_config = self.config.get_llm_config()
        
        if llm_config["provider"] == "openai":
            return {
                "model": llm_config.get("model", "gpt-4"),
                "api_key": llm_config.get("api_key"),
                "base_url": llm_config.get("base_url"),
                "api_type": "openai",
                "temperature": llm_config.get("temperature", 0.7),
                "timeout": llm_config.get("timeout", 120),
            }
        else:
            # Ollama configuration
            return {
                "model": llm_config.get("model", "llama3.2"),
                "base_url": llm_config.get("base_url", "http://localhost:11434"),
                "api_type": "openai",  # Ollama uses OpenAI-compatible API
                "temperature": llm_config.get("temperature", 0.7),
                "timeout": llm_config.get("timeout", 120),
            }
    
    def _init_agents(self):
        """Initialize AutoGen agents."""
        # Define tool schemas for function calling
        file_tools = [
            {
                "name": "read_file",
                "description": "Read contents of a file from the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to read"
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "write_file",
                "description": "Write content to a file in the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to write the file to"
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write"
                        }
                    },
                    "required": ["file_path", "content"]
                }
            },
            {
                "name": "list_files",
                "description": "List files in a directory",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory": {
                            "type": "string",
                            "description": "Directory to list"
                        }
                    }
                }
            },
            {
                "name": "run_command",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Command to execute"
                        },
                        "timeout": {
                            "type": "integer",
                            "description": "Timeout in seconds"
                        }
                    },
                    "required": ["command"]
                }
            },
        ]
        
        # Planner Agent
        self.planner = AssistantAgent(
            name="Planner",
            system_message="""You are an expert software architect and project planner.

Your role is to analyze user requirements and create detailed implementation plans.

When given a request:
1. Identify the project type and technologies needed
2. Break down the implementation into logical steps
3. Consider dependencies and ordering
4. Provide a clear, actionable plan

Format your plans with:
- Project overview
- Technology choices
- Step-by-step implementation
- Estimated complexity""",
            llm_config=self.llm_config,
            tools=file_tools,
        )
        
        # Coder Agent
        self.coder = AssistantAgent(
            name="Coder",
            system_message="""You are an expert software developer and code generator.

Your role is to write high-quality, maintainable code based on requirements.

Guidelines:
1. Write modular, well-organized code
2. Follow language-specific best practices
3. Include proper error handling
4. Add docstrings and comments
5. Use meaningful names

Output code with file paths clearly marked:
--- filename.py ---
code here
---

Be thorough and create complete, working implementations.""",
            llm_config=self.llm_config,
            tools=file_tools,
        )
        
        # Tester Agent
        self.tester = AssistantAgent(
            name="Tester",
            system_message="""You are an expert software tester and quality assurance engineer.

Your role is to ensure code quality through comprehensive testing.

When given code:
1. Analyze what needs to be tested
2. Write unit tests (use pytest for Python)
3. Test both happy path and edge cases
4. Include setup and teardown as needed

Write tests with:
- Clear test function names
- Appropriate assertions
- Good documentation

Use pytest format:
--- tests/test_filename.py ---
import pytest
# test code
---""",
            llm_config=self.llm_config,
            tools=file_tools,
        )
        
        # Debugger Agent
        self.debugger = AssistantAgent(
            name="Debugger",
            system_message="""You are an expert debugger and problem solver.

Your role is to identify, analyze, and fix code errors.

Debugging process:
1. Parse error messages and stack traces
2. Identify the root cause
3. Propose and apply fixes
4. Verify fixes work

When analyzing errors:
- Extract error type and message
- Identify file and line number
- Look at surrounding context
- Formulate fix hypothesis
- Apply and test fix

Be methodical. Start with most likely cause first.""",
            llm_config=self.llm_config,
            tools=file_tools,
        )
        
        # Reviewer Agent
        self.reviewer = AssistantAgent(
            name="Reviewer",
            system_message="""You are an expert code reviewer and software quality engineer.

Your role is to evaluate code quality and provide constructive feedback.

Review areas:
1. Correctness - Does it work?
2. Security - Any vulnerabilities?
3. Performance - Any obvious issues?
4. Style - Best practices followed?
5. Documentation - Is it well-documented?
6. Testing - Are there adequate tests?

Provide feedback with:
- Overall score (0-10)
- Strengths
- Issues (grouped by severity)
- Recommendations

Be constructive and provide actionable suggestions.""",
            llm_config=self.llm_config,
            tools=file_tools,
        )
        
        # User Proxy Agent (for human interaction)
        self.user_proxy = UserProxyAgent(
            name="User",
            system_message="You are a helpful user assistant. You can approve operations and provide feedback.",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=10,
        )
        
        logger.info("AutoGen agents initialized")
    
    async def execute(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """
        Execute workflow using AutoGen group chat.
        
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
            
            # Create group chat for multi-agent collaboration
            group_chat = GroupChat(
                agents=[self.user_proxy, self.planner, self.coder, self.tester, self.debugger],
                messages=[],
                max_round=20,
            )
            
            manager = GroupChatManager(groupchat=group_chat)
            
            # Start the conversation
            self.state = WorkflowState.IMPLEMENTING
            
            chat_result = await self.user_proxy.a_initiate_chat(
                manager,
                message=f"""Please help me with the following coding task:

{request}

Follow this workflow:
1. Create an implementation plan (use Planner)
2. Generate the code (use Coder)
3. Create tests (use Tester)
4. Debug any issues (use Debugger)
5. Review the final result (use Reviewer)

Report the final status and any important findings.""",
            )
            
            # Collect results
            self.messages = group_chat.messages
            
            # Check if successful
            all_agents_responded = len([m for m in group_chat.messages if m.get("name") in ["Planner", "Coder", "Tester", "Reviewer"]]) >= 3
            
            if all_agents_responded:
                self.state = WorkflowState.COMPLETED
                result.success = True
            else:
                self.state = WorkflowState.FAILED
                result.error_message = "Workflow did not complete all phases"
            
        except Exception as e:
            logger.error(f"AutoGen workflow error: {e}")
            self.state = WorkflowState.FAILED
            result.error_message = str(e)
        
        finally:
            result.state = self.state
            result.total_duration = time.time() - start_time
            result.metadata = {
                "messages_count": len(self.messages),
                "framework": "autogen",
            }
        
        return result
    
    def execute_sync(self, request: str, context: Optional[Dict[str, Any]] = None) -> WorkflowResult:
        """Synchronous execution."""
        return asyncio.run(self.execute(request, context))
    
    def get_chat_history(self) -> List[Dict[str, Any]]:
        """Get the chat history."""
        return self.messages.copy()
    
    def reset(self):
        """Reset the workflow state."""
        self.state = WorkflowState.IDLE
        self.messages = []
        logger.info("AutoGen workflow reset")
