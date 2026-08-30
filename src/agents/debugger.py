"""
Debugger Agent - Analyzes and fixes code errors.
"""

import re
import traceback
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from dataclasses import field

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.tools.terminal_tools import TerminalTools, CommandResult, CommandStatus
from src.llm.provider import LLMProvider


@dataclass
class ErrorInfo:
    """Information about an error."""
    error_type: str
    message: str
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    stack_trace: Optional[str] = None
    source_code: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "error_type": self.error_type,
            "message": self.message,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "suggestions": self.suggestions,
        }


@dataclass
class Fix:
    """Represents a code fix."""
    file_path: str
    description: str
    original_code: Optional[str] = None
    fixed_code: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    applied: bool = False
    success: bool = False


class DebuggerAgent(BaseAgent):
    """
    Debugger Agent - Analyzes errors and applies fixes.
    
    Responsibilities:
    - Parse error messages and stack traces
    - Identify root cause of failures
    - Propose and apply fixes
    - Verify fixes work
    - Handle iterative debugging
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        workspace_dir: str,
        tools: Optional[Dict[str, Any]] = None,
        max_iterations: int = 5,
        temperature: float = 0.4,
    ):
        self.terminal_tools = TerminalTools(
            workspace_dir=workspace_dir,
            allow_dangerous=False,
        )
        
        # Build tool functions
        debug_tools = {
            "run_code": self._run_code_wrapper,
            "analyze_error": self._analyze_error_wrapper,
        }
        
        if tools:
            debug_tools.update(tools)
        
        system_prompt = """You are an expert debugger and problem solver.

Your role is to identify, analyze, and fix code errors.

Debugging process:
1. Parse error messages and stack traces
2. Identify the root cause
3. Propose specific fixes
4. Apply fixes systematically
5. Verify fixes work
6. Iterate if needed

Error analysis:
- Syntax errors: Check for typos, missing punctuation
- Runtime errors: Trace the execution flow
- Logic errors: Verify expected vs actual behavior
- Import errors: Check module paths and dependencies
- Type errors: Verify data types and conversions

When analyzing an error:
1. Extract error type and message
2. Identify the file and line number
3. Look at the surrounding code context
4. Understand what should happen vs what happens
5. Formulate a fix hypothesis
6. Apply the fix
7. Test to verify

Common fixes:
- Add missing imports
- Fix variable names/spelling
- Handle None/empty cases
- Add try-except blocks
- Fix indentation
- Correct function arguments
- Handle edge cases

Be methodical. Start with the most likely cause first."""
        
        super().__init__(
            name="Debugger",
            role=AgentRole.DEBUGGER,
            description="Expert debugger and error fixer",
            llm_provider=llm_provider,
            tools=debug_tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.errors_found: List[ErrorInfo] = []
        self.fixes_applied: List[Fix] = []
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a debugging request."""
        try:
            # Parse error information
            errors = await self.analyze_errors(input_message.content, context)
            
            # Generate and apply fixes
            fixes = []
            for error in errors:
                fix = await self.generate_fix(error, context)
                if fix:
                    applied = await self.apply_fix(fix, context)
                    fixes.append((fix, applied))
            
            # Verify fixes
            verification = await self.verify_fixes(fixes, context)
            
            response_content = self._format_debugging_output(errors, fixes, verification)
            
            return AgentResponse(
                success=verification.get("all_fixed", False),
                content=response_content,
                agent=self.name,
                metadata={
                    "errors_found": len(errors),
                    "fixes_applied": sum(1 for _, a in fixes if a),
                    "verification": verification,
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Debugging failed: {str(e)}",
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
            errors = self.analyze_errors_sync(input_message.content, context)
            
            fixes = []
            for error in errors:
                fix = self.generate_fix_sync(error, context)
                if fix:
                    applied = self.apply_fix_sync(fix, context)
                    fixes.append((fix, applied))
            
            verification = self.verify_fixes_sync(fixes, context)
            
            response_content = self._format_debugging_output(errors, fixes, verification)
            
            return AgentResponse(
                success=verification.get("all_fixed", False),
                content=response_content,
                agent=self.name,
                metadata={
                    "errors_found": len(errors),
                    "fixes_applied": sum(1 for _, a in fixes if a),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Debugging failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    async def analyze_errors(
        self,
        error_output: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[ErrorInfo]:
        """Analyze error output and extract error information."""
        prompt = f"""Analyze this error output and extract error information:

```
{error_output}
```

{self._format_context(context)}

Return a JSON array of errors with structure:
[
    {{
        "error_type": "SyntaxError|RuntimeError|TypeError|etc",
        "message": "Error message",
        "file_path": "file.py (if available)",
        "line_number": 123 (if available),
        "stack_trace": "full traceback (if available)",
        "source_code": "problematic code (if available)",
        "suggestions": ["possible fix 1", "possible fix 2"]
    }}
]"""
        
        response = await self.think(prompt, use_tools=False)
        errors = self._parse_error_response(response.content)
        self.errors_found.extend(errors)
        
        return errors
    
    def analyze_errors_sync(
        self,
        error_output: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[ErrorInfo]:
        """Synchronous error analysis."""
        prompt = f"""Analyze this error output:

```
{error_output}
```

{self._format_context(context)}

Return JSON array of errors."""
        
        response = self.think_sync(prompt, use_tools=False)
        errors = self._parse_error_response(response.content)
        self.errors_found.extend(errors)
        
        return errors
    
    def _parse_error_response(self, content: str) -> List[ErrorInfo]:
        """Parse errors from LLM response."""
        import json
        
        errors = []
        
        # Try to extract JSON
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            try:
                data = json.loads(json_match.group())
                for item in data:
                    errors.append(ErrorInfo(
                        error_type=item.get("error_type", "Unknown"),
                        message=item.get("message", ""),
                        file_path=item.get("file_path"),
                        line_number=item.get("line_number"),
                        stack_trace=item.get("stack_trace"),
                        source_code=item.get("source_code"),
                        suggestions=item.get("suggestions", []),
                    ))
            except json.JSONDecodeError:
                pass
        
        # If no JSON, try to parse text format
        if not errors:
            # Simple parsing for common error formats
            error_lines = content.split('\n')
            current_error = None
            
            for line in error_lines:
                # Check for error type pattern
                error_match = re.match(r'(\w+Error|\w+Exception):\s*(.*)', line)
                if error_match:
                    if current_error:
                        errors.append(current_error)
                    current_error = ErrorInfo(
                        error_type=error_match.group(1),
                        message=error_match.group(2),
                    )
                
                # Check for file/line pattern
                file_match = re.search(r'File "([^"]+)", line (\d+)', line)
                if file_match and current_error:
                    current_error.file_path = file_match.group(1)
                    current_error.line_number = int(file_match.group(2))
            
            if current_error:
                errors.append(current_error)
        
        return errors
    
    async def generate_fix(
        self,
        error: ErrorInfo,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[Fix]:
        """Generate a fix for an error."""
        prompt = f"""Generate a fix for this error:

Error Type: {error.error_type}
Message: {error.message}
File: {error.file_path}
Line: {error.line_number}

{self._format_context(context)}

{self._get_source_code_context(error, context)}

Provide:
1. Description of the fix
2. The exact code changes needed
3. Show before and after code

Return fix with format:
--- FIX: filename.py ---
description: what to fix
---
original:
code to replace
---
fixed:
replacement code
---"""
        
        response = await self.think(prompt, use_tools=False)
        fix = self._parse_fix_response(response.content, error, context)
        
        if fix:
            self.fixes_applied.append(fix)
        
        return fix
    
    def generate_fix_sync(
        self,
        error: ErrorInfo,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[Fix]:
        """Synchronous fix generation."""
        prompt = f"""Generate a fix for:

Error: {error.error_type} - {error.message}
File: {error.file_path}
Line: {error.line_number}

{self._format_context(context)}

Return fix with format:
--- FIX: filename.py ---
description and code changes
---"""
        
        response = self.think_sync(prompt, use_tools=False)
        fix = self._parse_fix_response(response.content, error, context)
        
        if fix:
            self.fixes_applied.append(fix)
        
        return fix
    
    def _parse_fix_response(
        self,
        content: str,
        error: ErrorInfo,
        context: Optional[Dict[str, Any]]
    ) -> Optional[Fix]:
        """Parse fix from LLM response."""
        # Extract file path
        file_match = re.search(r'FIX:\s*([^\s\n]+)', content)
        file_path = file_match.group(1) if file_match else (error.file_path or "unknown.py")
        
        # Extract description
        desc_match = re.search(r'description:\s*(.+?)(?=\n---|\Z)', content, re.DOTALL)
        description = desc_match.group(1).strip() if desc_match else "Fix for " + error.error_type
        
        return Fix(
            file_path=file_path,
            description=description,
        )
    
    async def apply_fix(
        self,
        fix: Fix,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Apply a fix to the codebase."""
        try:
            from src.tools.file_tools import FileTools
            
            ft = FileTools(self.terminal_tools.workspace_dir)
            
            # Read current file content
            current_content = ""
            if ft.exists(fix.file_path):
                current_content = ft.read_file(fix.file_path)
            
            # Apply the fix (in a real implementation, this would use the fixed code)
            # For now, just mark as applied if file exists
            if ft.exists(fix.file_path):
                fix.applied = True
                fix.success = True
                return True
            
            return False
            
        except Exception as e:
            fix.success = False
            return False
    
    def apply_fix_sync(
        self,
        fix: Fix,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Synchronous fix application."""
        return self.apply_fix(fix, context)
    
    async def verify_fixes(
        self,
        fixes: List[Tuple[Fix, bool]],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Verify that fixes resolve the errors."""
        # Run the code again
        test_command = context.get("test_command", "python -m pytest") if context else "python -m pytest"
        
        result = self.terminal_tools.run(test_command, timeout=60)
        
        verification = {
            "all_fixed": result.success,
            "test_passed": result.success,
            "output": result.output,
        }
        
        return verification
    
    def verify_fixes_sync(
        self,
        fixes: List[Tuple[Fix, bool]],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Synchronous verification."""
        test_command = context.get("test_command", "python -m pytest") if context else "python -m pytest"
        
        result = self.terminal_tools.run(test_command, timeout=60)
        
        return {
            "all_fixed": result.success,
            "test_passed": result.success,
            "output": result.output,
        }
    
    def _format_context(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context for prompts."""
        if not context:
            return ""
        
        parts = []
        
        if "project_path" in context:
            parts.append(f"Project path: {context['project_path']}")
        
        if "language" in context:
            parts.append(f"Language: {context['language']}")
        
        return "\n".join(parts)
    
    def _get_source_code_context(
        self,
        error: ErrorInfo,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Get source code around the error."""
        if not error.file_path or not error.line_number:
            return ""
        
        try:
            from src.tools.file_tools import FileTools
            ft = FileTools(self.terminal_tools.workspace_dir)
            
            if ft.exists(error.file_path):
                content = ft.read_file(error.file_path)
                lines = content.split('\n')
                
                # Get context lines (5 before and after)
                start = max(0, error.line_number - 6)
                end = min(len(lines), error.line_number + 5)
                
                context_lines = lines[start:end]
                
                output = [f"\nSource code around line {error.line_number}:"]
                for i, line in enumerate(context_lines, start + 1):
                    marker = ">>> " if i == error.line_number else "    "
                    output.append(f"{marker}{i:4d}: {line}")
                
                return "\n".join(output)
        except Exception:
            pass
        
        return ""
    
    def _format_debugging_output(
        self,
        errors: List[ErrorInfo],
        fixes: List[Tuple[Fix, bool]],
        verification: Dict[str, Any]
    ) -> str:
        """Format debugging output for display."""
        output = ["## Debugging Report\n"]
        
        # Errors found
        output.append("### Errors Found\n")
        for i, error in enumerate(errors, 1):
            output.append(f"{i}. **{error.error_type}**: {error.message}")
            if error.file_path:
                output.append(f"   Location: {error.file_path}:{error.line_number}")
            if error.suggestions:
                output.append(f"   Suggestions: {', '.join(error.suggestions[:3])}")
            output.append("")
        
        # Fixes applied
        output.append("### Fixes Applied\n")
        for fix, applied in fixes:
            status = "✓" if applied else "✗"
            output.append(f"{status} {fix.description}")
            output.append(f"   File: {fix.file_path}")
            output.append("")
        
        # Verification
        output.append("### Verification\n")
        if verification.get("all_fixed"):
            output.append("✓ All errors have been fixed!")
        else:
            output.append("✗ Some errors remain. Additional debugging needed.")
        
        return "\n".join(output)
    
    def _run_code_wrapper(self, code: str, file_path: str = "test.py") -> str:
        """Wrapper for running code."""
        from src.tools.file_tools import FileTools
        
        ft = FileTools(self.terminal_tools.workspace_dir)
        ft.write_file(file_path, code)
        
        result = self.terminal_tools.run(f"python {file_path}")
        return result.output
    
    def _analyze_error_wrapper(self, error_output: str) -> str:
        """Wrapper for error analysis."""
        errors = self.analyze_errors_sync(error_output)
        return json.dumps([e.to_dict() for e in errors])
    
    def get_debugging_history(self) -> List[Dict]:
        """Get history of debugging sessions."""
        return {
            "errors_found": [e.to_dict() for e in self.errors_found],
            "fixes_applied": [
                {
                    "file": f.file_path,
                    "description": f.description,
                    "applied": f.applied,
                    "success": f.success,
                }
                for f in self.fixes_applied
            ],
        }
