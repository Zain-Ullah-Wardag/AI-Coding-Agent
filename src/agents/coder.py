"""
Coder Agent - Generates and modifies code.
"""

import re
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.llm.provider import LLMProvider, Message


@dataclass
class CodeChange:
    """Represents a code change."""
    file_path: str
    action: str  # create, modify, delete
    content: Optional[str] = None
    language: Optional[str] = None
    description: str = ""
    
    def to_dict(self) -> dict:
        return {
            "file_path": self.file_path,
            "action": self.action,
            "content": self.content,
            "language": self.language,
            "description": self.description,
        }


class CoderAgent(BaseAgent):
    """
    Coder Agent - Generates code from requirements and modifies existing code.
    
    Responsibilities:
    - Generate code from natural language requirements
    - Write modular, well-structured code
    - Follow best practices and coding standards
    - Add documentation and comments
    - Handle code modifications and updates
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        tools: Optional[Dict[str, Any]] = None,
        max_iterations: int = 10,
        temperature: float = 0.5,
    ):
        system_prompt = """You are an expert software developer and code generator.

Your role is to write high-quality, maintainable code based on requirements.

Guidelines:
1. Write modular, well-organized code
2. Follow language-specific best practices
3. Include proper error handling
4. Add docstrings and comments
5. Use meaningful variable and function names
6. Keep functions focused and single-purpose
7. Handle edge cases and validate inputs

When generating code:
1. First understand the requirements thoroughly
2. Plan the structure and modules needed
3. Write clean, readable code
4. Include necessary imports
5. Add type hints where applicable
6. Include basic tests or usage examples

Output format:
Return code with file paths clearly marked using:
```
--- filename.py ---
code here
```

For modifications, use:
```
--- MODIFY: filename.py ---
# Describe changes
new code
```

Be thorough but practical. Prioritize working code over overly complex solutions."""
        
        super().__init__(
            name="Coder",
            role=AgentRole.CODER,
            description="Expert code generator and modifier",
            llm_provider=llm_provider,
            tools=tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.generated_changes: List[CodeChange] = []
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a code generation request."""
        try:
            changes = await self.generate_code(
                input_message.content,
                context
            )
            
            response_content = self._format_changes(changes)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "changes": [c.to_dict() for c in changes],
                    "change_count": len(changes),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Code generation failed: {str(e)}",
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
            changes = self.generate_code_sync(
                input_message.content,
                context
            )
            
            response_content = self._format_changes(changes)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={"changes": [c.to_dict() for c in changes]},
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Code generation failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    async def generate_code(
        self,
        requirements: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[CodeChange]:
        """Generate code from requirements."""
        context_str = self._format_context(context)
        
        prompt = f"""Generate code for the following requirements:

{requirements}

{context_str}

Create all necessary files with complete, working code.
Use the format:
--- filename.ext ---
code content
---

Generate all files needed for a complete, working implementation."""
        
        response = await self.think(prompt, use_tools=False)
        
        changes = self._parse_code_response(response.content)
        self.generated_changes.extend(changes)
        
        return changes
    
    def generate_code_sync(
        self,
        requirements: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[CodeChange]:
        """Synchronous code generation."""
        context_str = self._format_context(context)
        
        prompt = f"""Generate code for the following requirements:

{requirements}

{context_str}

Create all necessary files with complete, working code.
Use the format:
--- filename.ext ---
code content
---"""
        
        response = self.think_sync(prompt, use_tools=False)
        
        changes = self._parse_code_response(response.content)
        self.generated_changes.extend(changes)
        
        return changes
    
    def modify_code(
        self,
        file_path: str,
        modification: str,
        current_content: Optional[str] = None
    ) -> CodeChange:
        """Generate a code modification."""
        context = f"File to modify: {file_path}\n"
        if current_content:
            context += f"Current content:\n{current_content}\n"
        context += f"\nRequested modification:\n{modification}"
        
        prompt = f"""Modify the following code according to the request:

{context}

Return the modified code with format:
--- MODIFY: {file_path} ---
modified code
---"""
        
        response = self.think_sync(prompt, use_tools=False)
        
        changes = self._parse_code_response(response.content)
        return changes[0] if changes else CodeChange(
            file_path=file_path,
            action="modify",
            description="Modification failed",
        )
    
    def _parse_code_response(self, content: str) -> List[CodeChange]:
        """Parse code from LLM response."""
        changes = []
        
        # Pattern for file blocks
        pattern = r'---[ ]*(?:MODIFY:[ ]*)?([^\s-][^\n]*?)[ ]*---\s*\n?(.*?)(?=---|$)'
        
        matches = re.findall(pattern, content, re.DOTALL)
        
        for filename, code in matches:
            filename = filename.strip()
            code = code.strip()
            
            if not filename or not code:
                continue
            
            # Determine language from extension
            language = self._detect_language(filename)
            
            # Determine action
            action = "create"
            if "MODIFY:" in filename.upper() or "// MODIFY" in code[:100]:
                action = "modify"
                filename = filename.replace("MODIFY:", "").strip()
            
            changes.append(CodeChange(
                file_path=filename,
                action=action,
                content=code,
                language=language,
                description=f"Generated {action}: {filename}",
            ))
        
        # If no changes found, treat entire content as one file
        if not changes and content.strip():
            # Try to detect if this is code
            if any(indicator in content for indicator in ["def ", "class ", "import ", "function ", "const ", "let "]):
                changes.append(CodeChange(
                    file_path="generated.py",
                    action="create",
                    content=content,
                    language="python",
                    description="Generated code",
                ))
        
        return changes
    
    def _detect_language(self, filename: str) -> str:
        """Detect programming language from file extension."""
        ext_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".jsx": "javascript",
            ".tsx": "typescript",
            ".java": "java",
            ".c": "c",
            ".cpp": "cpp",
            ".h": "c",
            ".hpp": "cpp",
            ".cs": "csharp",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".html": "html",
            ".css": "css",
            ".scss": "scss",
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".xml": "xml",
            ".sql": "sql",
            ".sh": "bash",
            ".md": "markdown",
            ".txt": "text",
        }
        
        ext = "." + filename.split(".")[-1] if "." in filename else ""
        return ext_map.get(ext.lower(), "text")
    
    def _format_context(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context information."""
        if not context:
            return ""
        
        parts = []
        
        if "existing_files" in context:
            parts.append(f"\nExisting project structure:\n{context['existing_files']}")
        
        if "project_path" in context:
            parts.append(f"\nProject path: {context['project_path']}")
        
        if "language" in context:
            parts.append(f"\nPreferred language: {context['language']}")
        
        if "framework" in context:
            parts.append(f"\nFramework: {context['framework']}")
        
        if "style_guide" in context:
            parts.append(f"\nStyle guide:\n{context['style_guide']}")
        
        return "\n".join(parts)
    
    def _format_changes(self, changes: List[CodeChange]) -> str:
        """Format changes for display."""
        output = []
        
        for change in changes:
            output.append(f"## {change.file_path}")
            output.append(f"**Action:** {change.action}")
            if change.language:
                output.append(f"**Language:** {change.language}")
            output.append("")
            output.append(f"```{change.language or ''}")
            output.append(change.content or "")
            output.append("```")
            output.append("")
        
        return "\n".join(output)
    
    def get_generated_changes(self) -> List[CodeChange]:
        """Get all generated code changes."""
        return self.generated_changes.copy()
    
    def clear_changes(self):
        """Clear generated changes history."""
        self.generated_changes.clear()
