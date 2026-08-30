"""
Base agent class for the multi-agent system.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime
import logging

from src.llm.provider import LLMProvider, Message, ChatResponse


logger = logging.getLogger(__name__)


class AgentRole(Enum):
    """Agent role types."""
    PLANNER = "planner"
    CODER = "coder"
    FILE_MANAGER = "file_manager"
    TESTER = "tester"
    DEBUGGER = "debugger"
    REVIEWER = "reviewer"
    ORCHESTRATOR = "orchestrator"


@dataclass
class AgentMessage:
    """Message passed between agents."""
    sender: str
    recipient: Optional[str]  # None means broadcast
    content: str
    message_type: str = "text"
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "type": self.message_type,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class AgentResponse:
    """Response from an agent."""
    success: bool
    content: str
    agent: str
    messages: List[AgentMessage] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "content": self.content,
            "agent": self.agent,
            "messages": [m.to_dict() for m in self.messages],
            "metadata": self.metadata,
            "error": self.error,
        }


@dataclass
class ToolCall:
    """Represents a tool call from the agent."""
    name: str
    arguments: Dict[str, Any]
    result: Any = None
    error: Optional[str] = None
    success: bool = False


class BaseAgent(ABC):
    """
    Base class for all agents in the system.
    
    Each agent has:
    - A role and description
    - LLM provider for reasoning
    - Tool registry for available actions
    - Message history for context
    """
    
    def __init__(
        self,
        name: str,
        role: AgentRole,
        description: str,
        llm_provider: LLMProvider,
        tools: Optional[Dict[str, Callable]] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 10,
        temperature: float = 0.7,
    ):
        self.name = name
        self.role = role
        self.description = description
        self.llm_provider = llm_provider
        self.tools = tools or {}
        self.max_iterations = max_iterations
        self.temperature = temperature
        
        # Build system prompt
        self.system_prompt = system_prompt or self._build_system_prompt()
        
        # Message history
        self.message_history: List[Message] = []
        self.agent_messages: List[AgentMessage] = []
        
        # Tool execution history
        self.tool_calls: List[ToolCall] = []
        
        logger.info(f"Initialized agent: {name} ({role.value})")
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for this agent."""
        tools_desc = ""
        if self.tools:
            tools_desc = "\n\nAvailable tools:\n"
            for name, tool in self.tools.items():
                tools_desc += f"- {name}: {tool.__doc__ or 'No description'}\n"
        
        return f"""You are {self.name}, a {self.description}.

Your role: {self.role.value}

Guidelines:
1. Think step by step before taking action
2. Use tools when appropriate
3. Be precise and thorough in your analysis
4. Report progress clearly
5. Ask for clarification when needed

Always maintain context of the conversation and refer back to previous messages when relevant.{tools_desc}
"""
    
    @abstractmethod
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Process an incoming message and return a response.
        
        Args:
            input_message: The message to process
            context: Additional context for processing
            
        Returns:
            AgentResponse with the agent's response
        """
        pass
    
    @abstractmethod
    def process_sync(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """
        Synchronous version of process.
        """
        pass
    
    async def think(
        self,
        prompt: str,
        use_tools: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> ChatResponse:
        """
        Use the LLM to think/reason about a prompt.
        
        Args:
            prompt: The prompt/question to reason about
            use_tools: Whether to enable tool use
            tools: Tool definitions in OpenAI format
            
        Returns:
            ChatResponse from the LLM
        """
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=prompt),
        ]
        
        tool_defs = None
        if use_tools and (tools or self.tools):
            tool_defs = tools or self._get_tool_definitions()
        
        response = await self.llm_provider.chat(
            messages=messages,
            tools=tool_defs,
            temperature=self.temperature,
        )
        
        return response
    
    def think_sync(
        self,
        prompt: str,
        use_tools: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> ChatResponse:
        """Synchronous version of think."""
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=prompt),
        ]
        
        tool_defs = None
        if use_tools and (tools or self.tools):
            tool_defs = tools or self._get_tool_definitions()
        
        response = self.llm_provider.chat_sync(
            messages=messages,
            tools=tool_defs,
            temperature=self.temperature,
        )
        
        return response
    
    def _get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Get tool definitions for the LLM."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.__doc__ or f"Execute {name}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "param": {
                                "type": "string",
                                "description": "Parameters for the tool"
                            }
                        },
                        "required": ["param"]
                    }
                }
            }
            for name, tool in self.tools.items()
        ]
    
    async def execute_tool(self, name: str, **kwargs) -> Any:
        """Execute a tool by name."""
        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")
        
        tool = self.tools[name]
        
        # Record tool call
        tool_call = ToolCall(name=name, arguments=kwargs)
        self.tool_calls.append(tool_call)
        
        try:
            result = await tool(**kwargs) if hasattr(tool, '__await__') else tool(**kwargs)
            tool_call.result = result
            tool_call.success = True
            logger.debug(f"Tool {name} executed successfully")
            return result
        except Exception as e:
            tool_call.error = str(e)
            logger.error(f"Tool {name} failed: {e}")
            raise
    
    def execute_tool_sync(self, name: str, **kwargs) -> Any:
        """Synchronous tool execution."""
        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")
        
        tool = self.tools[name]
        
        tool_call = ToolCall(name=name, arguments=kwargs)
        self.tool_calls.append(tool_call)
        
        try:
            result = tool(**kwargs)
            tool_call.result = result
            tool_call.success = True
            return result
        except Exception as e:
            tool_call.error = str(e)
            raise
    
    def add_message(self, message: AgentMessage):
        """Add a message to the agent's history."""
        self.agent_messages.append(message)
    
    def get_history(self) -> List[AgentMessage]:
        """Get message history."""
        return self.agent_messages.copy()
    
    def clear_history(self):
        """Clear message history."""
        self.agent_messages.clear()
        self.tool_calls.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return {
            "name": self.name,
            "role": self.role.value,
            "message_count": len(self.agent_messages),
            "tool_call_count": len(self.tool_calls),
            "successful_tool_calls": sum(1 for tc in self.tool_calls if tc.success),
            "failed_tool_calls": sum(1 for tc in self.tool_calls if not tc.success and tc.error),
        }
