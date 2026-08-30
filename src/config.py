"""
Configuration management for AI Coding Agent.
Supports both environment variables and .env files.
"""

import os
from pathlib import Path
from typing import Optional, Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Main configuration class for the AI Coding Agent."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # LLM Provider settings
    llm_provider: Literal["openai", "ollama", "auto"] = Field(
        default="auto",
        description="LLM provider: openai, ollama, or auto (detect)"
    )
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key"
    )
    openai_model: str = Field(
        default="gpt-4",
        description="OpenAI model to use"
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description="OpenAI base URL for compatible APIs"
    )
    
    # Ollama Configuration (for local models)
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL"
    )
    ollama_model: str = Field(
        default="llama3.2",
        description="Ollama model to use"
    )
    
    # Project settings
    workspace_dir: Path = Field(
        default=Path("./workspace"),
        description="Working directory for file operations"
    )
    sandbox_mode: bool = Field(
        default=True,
        description="Enable sandboxed execution"
    )
    max_execution_time: int = Field(
        default=300,
        description="Maximum execution time in seconds"
    )
    
    # Agent settings
    max_iterations: int = Field(
        default=50,
        description="Maximum agent iterations"
    )
    temperature: float = Field(
        default=0.7,
        description="LLM temperature"
    )
    request_timeout: int = Field(
        default=120,
        description="LLM request timeout in seconds"
    )
    
    # Safety settings
    allow_destructive: bool = Field(
        default=False,
        description="Allow destructive file operations"
    )
    allow_terminal: bool = Field(
        default=True,
        description="Allow terminal command execution"
    )
    
    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level"
    )
    log_file: Optional[Path] = Field(
        default=None,
        description="Log file path"
    )
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Expand workspace path
        if self.workspace_dir:
            self.workspace_dir = Path(self.workspace_dir).expanduser().absolute()
        
        # Set log file default
        if self.log_file is None:
            self.log_file = self.workspace_dir / "agent.log"
        
        # Auto-detect provider if needed
        if self.llm_provider == "auto":
            self.llm_provider = self._detect_provider()
    
    def _detect_provider(self) -> str:
        """Auto-detect the best available LLM provider."""
        # Check for OpenAI API key
        if self.openai_api_key:
            return "openai"
        
        # Check if Ollama is running
        try:
            import httpx
            response = httpx.get(
                f"{self.ollama_base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                return "ollama"
        except Exception:
            pass
        
        # Default to Ollama (local is preferred for privacy)
        return "ollama"
    
    def get_llm_config(self) -> dict:
        """Get LLM configuration dictionary."""
        if self.llm_provider == "openai":
            return {
                "provider": "openai",
                "api_key": self.openai_api_key,
                "model": self.openai_model,
                "base_url": self.openai_base_url,
                "temperature": self.temperature,
                "timeout": self.request_timeout,
            }
        else:
            return {
                "provider": "ollama",
                "base_url": self.ollama_base_url,
                "model": self.ollama_model,
                "temperature": self.temperature,
                "timeout": self.request_timeout,
            }
    
    def validate(self) -> tuple[bool, Optional[str]]:
        """Validate configuration and return (is_valid, error_message)."""
        # Check workspace directory
        if not self.workspace_dir.exists():
            try:
                self.workspace_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                return False, f"Cannot create workspace directory: {e}"
        
        # Check LLM provider configuration
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                return False, "OpenAI API key is required for OpenAI provider"
        
        return True, None


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get or create the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
        # Try to validate
        is_valid, error = _config.validate()
        if not is_valid:
            import logging
            logging.warning(f"Configuration warning: {error}")
    return _config


def reset_config() -> None:
    """Reset the global configuration (useful for testing)."""
    global _config
    _config = None
