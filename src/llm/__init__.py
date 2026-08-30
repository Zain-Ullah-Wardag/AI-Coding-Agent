"""
LLM Provider module - Abstract interface and implementations.
"""

from src.llm.provider import LLMProvider, Message, ChatResponse
from src.llm.openai_provider import OpenAIProvider
from src.llm.ollama_provider import OllamaProvider

__all__ = [
    "LLMProvider",
    "Message", 
    "ChatResponse",
    "OpenAIProvider",
    "OllamaProvider",
    "create_provider"
]


def create_provider(config: dict) -> LLMProvider:
    """Factory function to create LLM provider based on config."""
    provider_type = config.get("provider", "auto")
    
    if provider_type == "openai":
        return OpenAIProvider(
            api_key=config.get("api_key"),
            model=config.get("model", "gpt-4"),
            base_url=config.get("base_url"),
            temperature=config.get("temperature", 0.7),
            timeout=config.get("timeout", 120),
        )
    elif provider_type == "ollama":
        return OllamaProvider(
            base_url=config.get("base_url", "http://localhost:11434"),
            model=config.get("model", "llama3.2"),
            temperature=config.get("temperature", 0.7),
            timeout=config.get("timeout", 120),
        )
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
