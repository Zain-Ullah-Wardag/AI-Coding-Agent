"""
Base LLM Provider interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Literal


@dataclass
class Message:
    """Represents a chat message."""
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary format."""
        result = {"role": self.role, "content": self.content}
        if self.name:
            result["name"] = self.name
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        return result
    
    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        """Create from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            name=data.get("name"),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
        )


@dataclass
class ChatResponse:
    """Represents a chat response."""
    content: str
    finish_reason: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    usage: Optional[Dict[str, int]] = None
    model: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None
    
    def __str__(self) -> str:
        return self.content


@dataclass
class ChatCompletionOptions:
    """Options for chat completion."""
    messages: List[Message]
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[str | Dict[str, Any]] = None
    stream: bool = False
    stop: Optional[List[str]] = None
    seed: Optional[int] = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        timeout: int = 120,
        **kwargs
    ):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._last_response: Optional[ChatResponse] = None
    
    @abstractmethod
    async def chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """
        Send a chat request to the LLM.
        
        Args:
            messages: List of conversation messages
            **kwargs: Additional provider-specific options
            
        Returns:
            ChatResponse with the model's response
        """
        pass
    
    @abstractmethod
    def chat_sync(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """
        Synchronous version of chat.
        """
        pass
    
    @abstractmethod
    async def stream_chat(
        self,
        messages: List[Message],
        **kwargs
    ):
        """
        Stream chat response token by token.
        
        Yields:
            str: Individual tokens/content chunks
        """
        pass
    
    @abstractmethod
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """Check if the provider is healthy and accessible."""
        pass
    
    def get_last_response(self) -> Optional[ChatResponse]:
        """Get the last response from the provider."""
        return self._last_response
    
    def prepare_messages(
        self,
        system_prompt: Optional[str] = None,
        user_message: Optional[str] = None,
        history: Optional[List[Message]] = None,
    ) -> List[Message]:
        """Prepare a message list with optional system prompt and history."""
        messages = []
        
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        
        if history:
            messages.extend(history)
        
        if user_message:
            messages.append(Message(role="user", content=user_message))
        
        return messages


def create_provider(config: dict) -> LLMProvider:
    """Factory function to create LLM provider based on config."""
    provider_type = config.get("provider", "auto")
    
    if provider_type == "openai":
        from src.llm.openai_provider import OpenAIProvider
        return OpenAIProvider(
            api_key=config.get("api_key"),
            model=config.get("model", "gpt-4"),
            base_url=config.get("base_url"),
            temperature=config.get("temperature", 0.7),
            timeout=config.get("timeout", 120),
        )
    elif provider_type == "ollama":
        from src.llm.ollama_provider import OllamaProvider
        return OllamaProvider(
            base_url=config.get("base_url", "http://localhost:11434"),
            model=config.get("model", "llama3.2"),
            temperature=config.get("temperature", 0.7),
            timeout=config.get("timeout", 120),
        )
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
