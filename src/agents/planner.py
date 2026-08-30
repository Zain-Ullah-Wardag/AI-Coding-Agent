"""
Planner Agent - Analyzes requests and creates implementation plans.
"""

import json
import re
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.llm.provider import LLMProvider, Message


@dataclass
class TaskStep:
    """A single step in the implementation plan."""
    step_number: int
    title: str
    description: str
    agent: str  # Which agent should handle this
    dependencies: List[int]  # Step numbers this depends on
    estimated_difficulty: str = "medium"
    
    def to_dict(self) -> dict:
        return {
            "step_number": self.step_number,
            "title": self.title,
            "description": self.description,
            "agent": self.agent,
            "dependencies": self.dependencies,
            "estimated_difficulty": self.estimated_difficulty,
        }


@dataclass
class ImplementationPlan:
    """Complete implementation plan."""
    project_name: str
    project_type: str
    description: str
    technologies: List[str]
    steps: List[TaskStep]
    estimated_complexity: str
    estimated_time: str
    
    def to_dict(self) -> dict:
        return {
            "project_name": self.project_name,
            "project_type": self.project_type,
            "description": self.description,
            "technologies": self.technologies,
            "steps": [s.to_dict() for s in self.steps],
            "estimated_complexity": self.estimated_complexity,
            "estimated_time": self.estimated_time,
        }
    
    def to_markdown(self) -> str:
        """Convert plan to markdown format."""
        md = f"# {self.project_name}\n\n"
        md += f"**Type:** {self.project_type}\n\n"
        md += f"**Description:** {self.description}\n\n"
        md += f"**Technologies:** {', '.join(self.technologies)}\n\n"
        md += f"**Complexity:** {self.estimated_complexity} | **Estimated Time:** {self.estimated_time}\n\n"
        md += "## Implementation Steps\n\n"
        
        for step in self.steps:
            deps = ", ".join(f"Step {d}" for d in step.dependencies) if step.dependencies else "None"
            md += f"### {step.step_number}. {step.title}\n"
            md += f"- **Description:** {step.description}\n"
            md += f"- **Assigned to:** {step.agent}\n"
            md += f"- **Dependencies:** {deps}\n"
            md += f"- **Difficulty:** {step.estimated_difficulty}\n\n"
        
        return md


class PlannerAgent(BaseAgent):
    """
    Planner Agent - Breaks down user requests into actionable implementation steps.
    
    Responsibilities:
    - Understand natural language requirements
    - Identify project type and technologies needed
    - Create modular implementation plan
    - Assign tasks to appropriate agents
    - Handle dependencies between tasks
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        tools: Optional[Dict[str, Any]] = None,
        max_iterations: int = 10,
        temperature: float = 0.3,  # Lower temp for more consistent planning
    ):
        system_prompt = """You are an expert software architect and project planner.

Your role is to analyze user requirements and create detailed implementation plans.

When given a request, you should:
1. Identify the project type (web app, CLI tool, API, library, etc.)
2. Determine required technologies and dependencies
3. Break down the implementation into logical steps
4. Assign each step to the appropriate agent (coder, file_manager, tester, etc.)
5. Consider dependencies between steps
6. Estimate complexity and time

Output format: Return a structured JSON plan with:
- project_name, project_type, description
- technologies list
- steps array with: step_number, title, description, agent, dependencies
- estimated_complexity and estimated_time

Be specific and thorough. A good plan makes implementation straightforward."""

        super().__init__(
            name="Planner",
            role=AgentRole.PLANNER,
            description="Software architect that creates implementation plans",
            llm_provider=llm_provider,
            tools=tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.current_plan: Optional[ImplementationPlan] = None
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a planning request."""
        try:
            plan = await self.create_plan(input_message.content, context)
            
            response_content = plan.to_markdown()
            
            # Create messages to other agents
            messages = []
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "plan": plan.to_dict(),
                    "step_count": len(plan.steps),
                },
                messages=messages,
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Planning failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    def process_sync(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Synchronous processing."""
        try:
            plan = self.create_plan_sync(input_message.content, context)
            
            response_content = plan.to_markdown()
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={"plan": plan.to_dict()},
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Planning failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    async def create_plan(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ImplementationPlan:
        """Create an implementation plan from a request."""
        prompt = f"""Create a detailed implementation plan for the following request:

{request}

{self._get_context_string(context)}

Return the plan as a JSON object with this structure:
{{
    "project_name": "Name of the project",
    "project_type": "web_app/api/cli/library/etc",
    "description": "Brief description of what to build",
    "technologies": ["tech1", "tech2", ...],
    "steps": [
        {{
            "step_number": 1,
            "title": "Step title",
            "description": "Detailed description",
            "agent": "coder|file_manager|tester|debugger|reviewer",
            "dependencies": [0] or [],
            "estimated_difficulty": "easy|medium|hard"
        }}
    ],
    "estimated_complexity": "low|medium|high",
    "estimated_time": "e.g., 2-3 hours"
}}

Be thorough and break down complex tasks into smaller, manageable steps."""
        
        response = await self.think(prompt, use_tools=False)
        
        return self._parse_plan_response(response.content)
    
    def create_plan_sync(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ImplementationPlan:
        """Synchronous plan creation."""
        prompt = f"""Create a detailed implementation plan for the following request:

{request}

{self._get_context_string(context)}

Return the plan as a JSON object."""
        
        response = self.think_sync(prompt, use_tools=False)
        
        return self._parse_plan_response(response.content)
    
    def _parse_plan_response(self, content: str) -> ImplementationPlan:
        """Parse the LLM response into an ImplementationPlan."""
        # Try to extract JSON from the response
        json_match = re.search(r'\{[\s\S]*\}', content)
        
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                # Try to fix common JSON issues
                json_str = json_match.group()
                json_str = self._fix_json(json_str)
                data = json.loads(json_str)
        else:
            # Create a basic plan from the text
            data = {
                "project_name": "Generated Project",
                "project_type": "application",
                "description": content[:200],
                "technologies": ["Python"],
                "steps": [{"step_number": 1, "title": "Implement", "description": content, "agent": "coder", "dependencies": [], "estimated_difficulty": "medium"}],
                "estimated_complexity": "medium",
                "estimated_time": "1-2 hours"
            }
        
        # Convert steps to TaskStep objects
        steps = [
            TaskStep(
                step_number=s.get("step_number", i + 1),
                title=s.get("title", f"Step {i + 1}"),
                description=s.get("description", ""),
                agent=s.get("agent", "coder"),
                dependencies=s.get("dependencies", []),
                estimated_difficulty=s.get("estimated_difficulty", "medium"),
            )
            for i, s in enumerate(data.get("steps", []))
        ]
        
        return ImplementationPlan(
            project_name=data.get("project_name", "Generated Project"),
            project_type=data.get("project_type", "application"),
            description=data.get("description", ""),
            technologies=data.get("technologies", []),
            steps=steps,
            estimated_complexity=data.get("estimated_complexity", "medium"),
            estimated_time=data.get("estimated_time", "1-2 hours"),
        )
    
    def _fix_json(self, json_str: str) -> str:
        """Attempt to fix common JSON parsing issues."""
        # Remove trailing commas
        json_str = re.sub(r',\s*\}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        return json_str
    
    def _get_context_string(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context information for the prompt."""
        if not context:
            return ""
        
        parts = []
        
        if "existing_files" in context:
            parts.append(f"\nExisting project files:\n{context['existing_files']}")
        
        if "language" in context:
            parts.append(f"\nPreferred language: {context['language']}")
        
        if "framework" in context:
            parts.append(f"\nPreferred framework: {context['framework']}")
        
        return "\n".join(parts)
    
    def refine_plan(
        self,
        plan: ImplementationPlan,
        feedback: str
    ) -> ImplementationPlan:
        """Refine an existing plan based on feedback."""
        prompt = f"""Review and refine this implementation plan based on the feedback:

Current Plan:
{plan.to_markdown()}

Feedback:
{feedback}

If the feedback indicates issues, modify the plan accordingly.
Return the updated plan as JSON with the same structure."""
        
        response = self.think_sync(prompt, use_tools=False)
        return self._parse_plan_response(response.content)
