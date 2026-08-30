"""
OpenAI-compatible LLM Provider implementation.
"""

import os
from typing import List, Optional, AsyncIterator, Dict, Any
import logging

try:
    from openai import AsyncOpenAI, OpenAI
    from openai.types.chat import ChatCompletionMessageParam
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from src.llm.provider import LLMProvider, Message, ChatResponse, ChatCompletionOptions


logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider):
    """OpenAI API provider with compatibility for Azure OpenAI and other OpenAI-compatible APIs."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        timeout: int = 120,
        **kwargs
    ):
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install openai"
            )
        
        super().__init__(model=model, temperature=temperature, timeout=timeout, **kwargs)
        
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        
        # Initialize clients
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
        )
        self._async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
        )
    
    async def chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """Send a chat request to OpenAI."""
        # Convert messages to API format
        api_messages = [self._convert_message(m) for m in messages]
        
        # Build request kwargs
        request_kwargs = {
            "model": kwargs.get("model", self.model),
            "messages": api_messages,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        
        if "max_tokens" in kwargs:
            request_kwargs["max_tokens"] = kwargs["max_tokens"]
        
        if "tools" in kwargs:
            request_kwargs["tools"] = kwargs["tools"]
            request_kwargs["tool_choice"] = kwargs.get("tool_choice", "auto")
        
        if "stop" in kwargs:
            request_kwargs["stop"] = kwargs["stop"]
        
        if "seed" in kwargs:
            request_kwargs["seed"] = kwargs["seed"]
        
        try:
            response = await self._async_client.chat.completions.create(
                **request_kwargs
            )
            
            # Extract response data
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason or "stop"
            
            # Extract tool calls if present
            tool_calls = None
            if choice.message.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in choice.message.tool_calls
                ]
            
            # Extract usage info
            usage = None
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            
            chat_response = ChatResponse(
                content=content,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                usage=usage,
                model=response.model,
                raw_response=response.model_dump() if hasattr(response, 'model_dump') else None,
            )
            
            self._last_response = chat_response
            return chat_response
            
        except Exception as e:
            logger.error(f"OpenAI chat error: {e}")
            raise
    
    def chat_sync(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """Synchronous chat request to OpenAI."""
        # Convert messages to API format
        api_messages = [self._convert_message(m) for m in messages]
        
        # Build request kwargs
        request_kwargs = {
            "model": kwargs.get("model", self.model),
            "messages": api_messages,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        
        if "max_tokens" in kwargs:
            request_kwargs["max_tokens"] = kwargs["max_tokens"]
        
        if "tools" in kwargs:
            request_kwargs["tools"] = kwargs["tools"]
            request_kwargs["tool_choice"] = kwargs.get("tool_choice", "auto")
        
        try:
            response = self._client.chat.completions.create(**request_kwargs)
            
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason or "stop"
            
            tool_calls = None
            if choice.message.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in choice.message.tool_calls
                ]
            
            usage = None
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            
            chat_response = ChatResponse(
                content=content,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                usage=usage,
                model=response.model,
                raw_response=response.model_dump() if hasattr(response, 'model_dump') else None,
            )
            
            self._last_response = chat_response
            return chat_response
            
        except Exception as e:
            logger.error(f"OpenAI sync chat error: {e}")
            raise
    
    async def stream_chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream chat response token by token."""
        api_messages = [self._convert_message(m) for m in messages]
        
        request_kwargs = {
            "model": kwargs.get("model", self.model),
            "messages": api_messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": True,
        }
        
        if "tools" in kwargs:
            request_kwargs["tools"] = kwargs["tools"]
        
        try:
            stream = await self._async_client.chat.completions.create(**request_kwargs)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"OpenAI stream error: {e}")
            raise
    
    def get_available_models(self) -> List[str]:
        """Get list of available models from OpenAI."""
        try:
            models = self._client.models.list()
            return [m.id for m in models.data]
        except Exception as e:
            logger.warning(f"Could not fetch models: {e}")
            # Return common models as fallback
            return ["gpt-4", "gpt-3.5-turbo", "gpt-4-turbo"]
    
    def health_check(self) -> bool:
        """Check if OpenAI API is accessible."""
        try:
            self._client.models.list()
            return True
        except Exception as e:
            logger.warning(f"OpenAI health check failed: {e}")
            return False
    
    def _convert_message(self, message: Message) -> Dict[str, Any]:
        """Convert internal Message to OpenAI format."""
        result = {
            "role": message.role,
            "content": message.content,
        }
        
        if message.name:
            result["name"] = message.name
        
        if message.tool_calls:
            result["tool_calls"] = message.tool_calls
        
        if message.tool_call_id:
            result["tool_call_id"] = message.tool_call_id
        
        return result
