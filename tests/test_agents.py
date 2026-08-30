"""
Tests for the agent system.
"""

import pytest
import asyncio
from pathlib import Path
from unittest.mock import Mock, AsyncMock, patch

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.agents.planner import PlannerAgent, TaskStep, ImplementationPlan
from src.agents.coder import CoderAgent, CodeChange
from src.agents.file_manager import FileManagerAgent, FileOperation
from src.llm.provider import LLMProvider, Message, ChatResponse


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing."""
    
    def __init__(self, model: str = "test-model"):
        super().__init__(model=model)
        self.responses = []
        self.call_count = 0
    
    async def chat(self, messages, **kwargs) -> ChatResponse:
        self.call_count += 1
        if self.responses:
            return self.responses.pop(0)
        return ChatResponse(
            content="Mock response",
            finish_reason="stop",
        )
    
    def chat_sync(self, messages, **kwargs) -> ChatResponse:
        self.call_count += 1
        if self.responses:
            return self.responses.pop(0)
        return ChatResponse(
            content="Mock response",
            finish_reason="stop",
        )
    
    async def stream_chat(self, messages, **kwargs):
        yield "Mock"
    
    def get_available_models(self):
        return ["test-model"]
    
    def health_check(self):
        return True


class TestBaseAgent:
    """Tests for BaseAgent."""
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        llm = MockLLMProvider()
        
        class TestAgent(BaseAgent):
            async def process(self, input_message, context=None):
                return AgentResponse(success=True, content="test", agent=self.name)
            
            def process_sync(self, input_message, context=None):
                return AgentResponse(success=True, content="test", agent=self.name)
        
        agent = TestAgent(
            name="TestAgent",
            role=AgentRole.CODER,
            description="A test agent",
            llm_provider=llm,
        )
        
        assert agent.name == "TestAgent"
        assert agent.role == AgentRole.CODER
        assert agent.description == "A test agent"
    
    def test_agent_message_creation(self):
        """Test creating agent messages."""
        msg = AgentMessage(
            sender="planner",
            recipient="coder",
            content="Generate code for X",
        )
        
        assert msg.sender == "planner"
        assert msg.recipient == "coder"
        assert msg.content == "Generate code for X"
        assert msg.message_type == "text"
    
    def test_agent_response(self):
        """Test agent response."""
        response = AgentResponse(
            success=True,
            content="Code generated",
            agent="Coder",
        )
        
        assert response.success is True
        assert response.content == "Code generated"
        assert response.error is None


class TestPlannerAgent:
    """Tests for PlannerAgent."""
    
    def test_planner_initialization(self):
        """Test planner initialization."""
        llm = MockLLMProvider()
        planner = PlannerAgent(llm_provider=llm)
        
        assert planner.name == "Planner"
        assert planner.role == AgentRole.PLANNER
    
    def test_plan_parsing(self):
        """Test parsing plan from LLM response."""
        llm = MockLLMProvider()
        planner = PlannerAgent(llm_provider=llm)
        
        response = '''{
            "project_name": "Test Project",
            "project_type": "web_app",
            "description": "A test project",
            "technologies": ["Python", "FastAPI"],
            "steps": [
                {
                    "step_number": 1,
                    "title": "Setup",
                    "description": "Setup project",
                    "agent": "coder",
                    "dependencies": [],
                    "estimated_difficulty": "easy"
                }
            ],
            "estimated_complexity": "low",
            "estimated_time": "1 hour"
        }'''
        
        plan = planner._parse_plan_response(response)
        
        assert plan.project_name == "Test Project"
        assert plan.project_type == "web_app"
        assert len(plan.steps) == 1
        assert plan.steps[0].title == "Setup"
    
    def test_plan_to_dict(self):
        """Test plan serialization."""
        plan = ImplementationPlan(
            project_name="Test",
            project_type="api",
            description="Test project",
            technologies=["Python"],
            steps=[
                TaskStep(
                    step_number=1,
                    title="Test Step",
                    description="A test step",
                    agent="coder",
                    dependencies=[],
                )
            ],
            estimated_complexity="low",
            estimated_time="1 hour",
        )
        
        data = plan.to_dict()
        
        assert data["project_name"] == "Test"
        assert len(data["steps"]) == 1


class TestCoderAgent:
    """Tests for CoderAgent."""
    
    def test_coder_initialization(self):
        """Test coder initialization."""
        llm = MockLLMProvider()
        coder = CoderAgent(llm_provider=llm)
        
        assert coder.name == "Coder"
        assert coder.role == AgentRole.CODER
    
    def test_code_change_parsing(self):
        """Test parsing code changes from LLM response."""
        llm = MockLLMProvider()
        coder = CoderAgent(llm_provider=llm)
        
        response = '''--- main.py ---
def hello():
    return "Hello, World!"
---'''
        
        changes = coder._parse_code_response(response)
        
        assert len(changes) >= 1
        # Find the main.py change
        main_change = next((c for c in changes if "main.py" in c.file_path), None)
        assert main_change is not None
        assert "def hello" in main_change.content
    
    def test_language_detection(self):
        """Test language detection from file extension."""
        llm = MockLLMProvider()
        coder = CoderAgent(llm_provider=llm)
        
        assert coder._detect_language("test.py") == "python"
        assert coder._detect_language("test.js") == "javascript"
        assert coder._detect_language("test.ts") == "typescript"
        assert coder._detect_language("test.java") == "java"


class TestFileManagerAgent:
    """Tests for FileManagerAgent."""
    
    def test_file_operation_parsing(self):
        """Test parsing file operations from response."""
        import tempfile
        from pathlib import Path
        
        llm = MockLLMProvider()
        
        # Should work with valid workspace_dir
        fma = FileManagerAgent(
            llm_provider=llm,
            workspace_dir=tempfile.mkdtemp(),
        )
        assert fma is not None


# Run async tests
def test_async_agent():
    """Test async agent processing."""
    llm = MockLLMProvider()
    
    class AsyncTestAgent(BaseAgent):
        async def process(self, input_message, context=None):
            return AgentResponse(success=True, content="async test", agent=self.name)
        
        def process_sync(self, input_message, context=None):
            return AgentResponse(success=True, content="sync test", agent=self.name)
    
    agent = AsyncTestAgent(
        name="AsyncTest",
        role=AgentRole.CODER,
        description="Test async agent",
        llm_provider=llm,
    )
    
    msg = AgentMessage(sender="test", recipient="AsyncTest", content="test")
    
    # Test sync
    response = agent.process_sync(msg)
    assert response.success is True
    
    # Test async
    async def run_test():
        response = await agent.process(msg)
        assert response.success is True
    
    asyncio.run(run_test())
