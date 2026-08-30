"""
Tests for the workflow system.
"""

import pytest
from pathlib import Path

from src.workflow.orchestrator import WorkflowOrchestrator, WorkflowState, WorkflowResult
from src.config import Config


class TestWorkflowOrchestrator:
    """Tests for WorkflowOrchestrator."""
    
    def test_initialization(self):
        """Test orchestrator initialization."""
        config = Config(
            workspace_dir=Path("./workspace"),
            llm_provider="auto",
        )
        
        # Mock LLM to avoid actual API calls
        from unittest.mock import Mock
        from src.llm.provider import LLMProvider
        
        class MockLLM(LLMProvider):
            def __init__(self):
                super().__init__(model="mock-model")
            
            async def chat(self, messages, **kwargs):
                from src.llm.provider import ChatResponse
                return ChatResponse(content="mock", finish_reason="stop")
            
            def chat_sync(self, messages, **kwargs):
                from src.llm.provider import ChatResponse
                return ChatResponse(content="mock", finish_reason="stop")
            
            async def stream_chat(self, messages, **kwargs):
                yield "mock"
            
            def get_available_models(self):
                return ["mock-model"]
            
            def health_check(self):
                return True
        
        orchestrator = WorkflowOrchestrator(
            config=config,
            llm_provider=MockLLM(),
        )
        
        assert orchestrator.state == WorkflowState.IDLE
        assert orchestrator.config == config
    
    def test_reset(self):
        """Test workflow reset."""
        from unittest.mock import Mock
        from src.llm.provider import LLMProvider
        
        class MockLLM(LLMProvider):
            def __init__(self):
                super().__init__(model="mock-model")
            
            async def chat(self, messages, **kwargs):
                from src.llm.provider import ChatResponse
                return ChatResponse(content="mock", finish_reason="stop")
            
            def chat_sync(self, messages, **kwargs):
                from src.llm.provider import ChatResponse
                return ChatResponse(content="mock", finish_reason="stop")
            
            async def stream_chat(self, messages, **kwargs):
                yield "mock"
            
            def get_available_models(self):
                return ["mock-model"]
            
            def health_check(self):
                return True
        
        orchestrator = WorkflowOrchestrator(
            llm_provider=MockLLM(),
        )
        
        # Change state
        orchestrator.state = WorkflowState.PLANNING
        
        # Reset
        orchestrator.reset()
        
        assert orchestrator.state == WorkflowState.IDLE


class TestWorkflowResult:
    """Tests for WorkflowResult."""
    
    def test_result_creation(self):
        """Test creating workflow results."""
        result = WorkflowResult(
            success=True,
            state=WorkflowState.COMPLETED,
        )
        
        assert result.success is True
        assert result.state == WorkflowState.COMPLETED
        assert result.code_changes == []
        assert result.errors == []
    
    def test_result_to_dict(self):
        """Test result serialization."""
        result = WorkflowResult(
            success=True,
            state=WorkflowState.COMPLETED,
            total_duration=10.5,
        )
        
        data = result.to_dict()
        
        assert data["success"] is True
        assert data["state"] == "completed"
        assert data["total_duration"] == 10.5
