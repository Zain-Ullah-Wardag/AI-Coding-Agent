"""
Ollama local LLM Provider implementation.
"""

import json
from typing import List, Optional, AsyncIterator, Dict, Any
import logging

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

from src.llm.provider import LLMProvider, Message, ChatResponse


logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """Ollama local LLM provider for running models locally."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        temperature: float = 0.7,
        timeout: int = 120,
        **kwargs
    ):
        if not HTTPX_AVAILABLE:
            raise ImportError("httpx package required for Ollama provider")
        
        super().__init__(model=model, temperature=temperature, timeout=timeout, **kwargs)
        
        self.base_url = base_url.rstrip("/")
        self.api_base = f"{self.base_url}/api"
        
        self._client = httpx.Client(timeout=timeout)
        self._async_client = httpx.AsyncClient(timeout=timeout)
    
    async def chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """Send a chat request to Ollama."""
        # Convert messages to Ollama format
        ollama_messages = [self._convert_message(m) for m in messages]
        
        # Build request payload
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
            }
        }
        
        if "max_tokens" in kwargs:
            payload["options"]["num_predict"] = kwargs["max_tokens"]
        
        if "tools" in kwargs:
            payload["tools"] = kwargs["tools"]
        
        try:
            response = await self._async_client.post(
                f"{self.api_base}/chat",
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            content = data.get("message", {}).get("content", "")
            finish_reason = "stop" if data.get("done", False) else "length"
            
            # Extract tool calls if present (Ollama with function calling models)
            tool_calls = None
            if "tool_calls" in data.get("message", {}):
                tool_calls = data["message"]["tool_calls"]
            
            # Extract usage info
            usage = None
            if "prompt_eval_count" in data or "eval_count" in data:
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                }
            
            chat_response = ChatResponse(
                content=content,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                usage=usage,
                model=data.get("model", self.model),
                raw_response=data,
            )
            
            self._last_response = chat_response
            return chat_response
            
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code} - {e.response.text}")
            raise RuntimeError(f"Ollama API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Ollama chat error: {e}")
            raise
    
    def chat_sync(
        self,
        messages: List[Message],
        **kwargs
    ) -> ChatResponse:
        """Synchronous chat request to Ollama."""
        # Convert messages to Ollama format
        ollama_messages = [self._convert_message(m) for m in messages]
        
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
            }
        }
        
        if "max_tokens" in kwargs:
            payload["options"]["num_predict"] = kwargs["max_tokens"]
        
        if "tools" in kwargs:
            payload["tools"] = kwargs["tools"]
        
        try:
            response = self._client.post(
                f"{self.api_base}/chat",
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            content = data.get("message", {}).get("content", "")
            finish_reason = "stop" if data.get("done", False) else "length"
            
            tool_calls = None
            if "tool_calls" in data.get("message", {}):
                tool_calls = data["message"]["tool_calls"]
            
            usage = None
            if "prompt_eval_count" in data or "eval_count" in data:
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                }
            
            chat_response = ChatResponse(
                content=content,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                usage=usage,
                model=data.get("model", self.model),
                raw_response=data,
            )
            
            self._last_response = chat_response
            return chat_response
            
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code}")
            raise RuntimeError(f"Ollama API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Ollama sync chat error: {e}")
            raise
    
    async def stream_chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream chat response from Ollama."""
        ollama_messages = [self._convert_message(m) for m in messages]
        
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": ollama_messages,
            "stream": True,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
            }
        }
        
        if "tools" in kwargs:
            payload["tools"] = kwargs["tools"]
        
        try:
            async with self._async_client.stream(
                "POST",
                f"{self.api_base}/chat",
                json=payload
            ) as stream:
                async for line in stream.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if "message" in data and "content" in data["message"]:
                                content = data["message"]["content"]
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.error(f"Ollama stream error: {e}")
            raise
    
    def get_available_models(self) -> List[str]:
        """Get list of available models in Ollama."""
        try:
            response = self._client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.warning(f"Could not fetch Ollama models: {e}")
            return [self.model]
    
    def health_check(self) -> bool:
        """Check if Ollama server is accessible."""
        try:
            response = self._client.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        **kwargs
    ) -> ChatResponse:
        """Generate text using Ollama's /api/generate endpoint."""
        payload = {
            "model": kwargs.get("model", self.model),
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
            }
        }
        
        if "max_tokens" in kwargs:
            payload["options"]["num_predict"] = kwargs["max_tokens"]
        
        try:
            response = self._client.post(
                f"{self.api_base}/generate",
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            content = data.get("response", "")
            finish_reason = "stop" if data.get("done", False) else "length"
            
            chat_response = ChatResponse(
                content=content,
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                },
                model=data.get("model", self.model),
                raw_response=data,
            )
            
            self._last_response = chat_response
            return chat_response
            
        except Exception as e:
            logger.error(f"Ollama generate error: {e}")
            raise
    
    def _convert_message(self, message: Message) -> Dict[str, Any]:
        """Convert internal Message to Ollama format."""
        return {
            "role": message.role,
            "content": message.content,
        }
