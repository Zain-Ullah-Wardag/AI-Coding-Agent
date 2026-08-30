"""
Tester Agent - Creates and runs tests.
"""

import json
import re
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
from datetime import datetime

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.tools.terminal_tools import TerminalTools, CommandResult, CommandStatus
from src.llm.provider import LLMProvider


@dataclass
class TestCase:
    """Represents a test case."""
    name: str
    description: str
    code: str
    test_type: str  # unit, integration, e2e
    language: str
    file_path: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "code": self.code,
            "type": self.test_type,
            "language": self.language,
            "file_path": self.file_path,
        }


@dataclass
class TestResult:
    """Result of running tests."""
    test_name: str
    passed: bool
    duration: float
    output: str
    error: Optional[str] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "passed": self.passed,
            "duration": self.duration,
            "output": self.output,
            "error": self.error,
            "timestamp": self.timestamp.isoformat(),
        }


class TesterAgent(BaseAgent):
    """
    Tester Agent - Creates and executes tests.
    
    Responsibilities:
    - Generate unit tests
    - Create integration tests
    - Run test suites
    - Analyze test results
    - Provide coverage reports
    - Debug failing tests
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        workspace_dir: str,
        tools: Optional[Dict[str, Callable]] = None,
        max_iterations: int = 10,
        temperature: float = 0.5,
    ):
        self.terminal_tools = TerminalTools(
            workspace_dir=workspace_dir,
            allow_dangerous=False,
        )
        
        # Build tool functions
        test_tools = {
            "run_tests": self._run_tests_wrapper,
            "run_pytest": self._run_pytest_wrapper,
            "check_coverage": self._check_coverage_wrapper,
        }
        
        if tools:
            test_tools.update(tools)
        
        system_prompt = """You are an expert software tester and quality assurance engineer.

Your role is to ensure code quality through comprehensive testing.

Testing guidelines:
1. Write tests BEFORE or AFTER code implementation
2. Cover happy path and edge cases
3. Use appropriate testing frameworks (pytest for Python, etc.)
4. Create meaningful test names that describe what is being tested
5. Use assertions effectively
6. Mock external dependencies where appropriate
7. Keep tests isolated and independent
8. Aim for high coverage but prioritize meaningful tests

Test types:
- Unit tests: Test individual functions/methods
- Integration tests: Test component interactions
- E2E tests: Test complete user flows

When creating tests:
1. Analyze the code to understand what needs testing
2. Identify test cases (inputs, expected outputs)
3. Write clean, readable test code
4. Include setup and teardown where needed
5. Add docstrings explaining what each test validates

For running tests:
- Use appropriate test runner (pytest, unittest, etc.)
- Capture and report all output
- Identify passing and failing tests
- Provide clear error messages for failures"""
        
        super().__init__(
            name="Tester",
            role=AgentRole.TESTER,
            description="Software testing and quality assurance expert",
            llm_provider=llm_provider,
            tools=test_tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.generated_tests: List[TestCase] = []
        self.test_results: List[TestResult] = []
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a testing request."""
        try:
            # Determine what action to take
            action = self._determine_action(input_message.content)
            
            if action == "generate":
                tests = await self.generate_tests(
                    input_message.content,
                    context
                )
                response_content = self._format_tests(tests)
            elif action == "run":
                results = await self.run_tests(
                    input_message.content,
                    context
                )
                response_content = self._format_results(results)
            else:
                # Default: generate and run
                tests = await self.generate_tests(input_message.content, context)
                results = await self.run_test_cases(tests)
                response_content = self._format_full_output(tests, results)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "tests_generated": len(self.generated_tests),
                    "tests_run": len(self.test_results),
                    "passed": sum(1 for r in self.test_results if r.passed),
                    "failed": sum(1 for r in self.test_results if not r.passed),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Testing failed: {str(e)}",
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
            tests = self.generate_tests_sync(input_message.content, context)
            results = self.run_test_cases_sync(tests)
            
            response_content = self._format_full_output(tests, results)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "tests_generated": len(tests),
                    "passed": sum(1 for r in results if r.passed),
                    "failed": sum(1 for r in results if not r.passed),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Testing failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    def _determine_action(self, request: str) -> str:
        """Determine what testing action to take."""
        request_lower = request.lower()
        
        if "run" in request_lower or "execute" in request_lower:
            return "run"
        elif "generate" in request_lower or "create test" in request_lower:
            return "generate"
        else:
            return "both"
    
    async def generate_tests(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[TestCase]:
        """Generate tests based on code or requirements."""
        context_str = self._format_context(context)
        
        prompt = f"""Generate comprehensive tests for:

{request}

{context_str}

Create test files with complete test code.
Use pytest format for Python.
Include:
- Test class/module documentation
- Clear test function names
- Appropriate assertions
- Edge case coverage

Return tests with format:
--- tests/test_filename.py ---
test code
---"""
        
        response = await self.think(prompt, use_tools=False)
        tests = self._parse_tests_from_response(response.content)
        self.generated_tests.extend(tests)
        
        return tests
    
    def generate_tests_sync(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[TestCase]:
        """Synchronous test generation."""
        context_str = self._format_context(context)
        
        prompt = f"""Generate tests for:

{request}

{context_str}

Use pytest format for Python.
Return tests with format:
--- tests/test_filename.py ---
test code
---"""
        
        response = self.think_sync(prompt, use_tools=False)
        tests = self._parse_tests_from_response(response.content)
        self.generated_tests.extend(tests)
        
        return tests
    
    async def run_tests(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[TestResult]:
        """Run existing tests."""
        # Find test files
        test_path = context.get("test_path", "tests") if context else "tests"
        
        result = self.terminal_tools.run(
            f"python -m pytest {test_path} -v --tb=short",
            timeout=60
        )
        
        return self._parse_pytest_output(result)
    
    async def run_test_cases(self, tests: List[TestCase]) -> List[TestResult]:
        """Run generated test cases."""
        results = []
        
        for test in tests:
            result = await self._execute_test(test)
            results.append(result)
            self.test_results.append(result)
        
        return results
    
    def run_test_cases_sync(self, tests: List[TestCase]) -> List[TestResult]:
        """Synchronous test execution."""
        results = []
        
        for test in tests:
            result = self._execute_test_sync(test)
            results.append(result)
            self.test_results.append(result)
        
        return results
    
    async def _execute_test(self, test: TestCase) -> TestResult:
        """Execute a single test."""
        import time
        start = time.time()
        
        # Write test file if path provided
        if test.file_path:
            from src.tools.file_tools import FileTools
            ft = FileTools(self.terminal_tools.workspace_dir)
            ft.write_file(test.file_path, test.code)
        
        # Run the test
        result = self.terminal_tools.run(
            f"python -m pytest -v --tb=short",
            cwd=test.file_path.parent if test.file_path else ".",
            timeout=30
        )
        
        duration = time.time() - start
        
        return TestResult(
            test_name=test.name,
            passed=result.success,
            duration=duration,
            output=result.output,
            error=result.stderr if not result.success else None,
        )
    
    def _execute_test_sync(self, test: TestCase) -> TestResult:
        """Synchronous test execution."""
        import time
        start = time.time()
        
        # Write test file
        if test.file_path:
            from src.tools.file_tools import FileTools
            ft = FileTools(self.terminal_tools.workspace_dir)
            ft.write_file(test.file_path, test.code)
        
        # Run test
        result = self.terminal_tools.run(
            f"python -m pytest -v --tb=short",
            cwd=str(test.file_path.parent) if test.file_path else ".",
            timeout=30
        )
        
        duration = time.time() - start
        
        return TestResult(
            test_name=test.name,
            passed=result.success,
            duration=duration,
            output=result.output,
            error=result.stderr if not result.success else None,
        )
    
    def _parse_tests_from_response(self, content: str) -> List[TestCase]:
        """Parse test code from LLM response."""
        tests = []
        
        # Pattern for test file blocks
        pattern = r'---[ ]*([^\n]+test[^\n]*\.py)[ ]*---\s*\n?(.*?)(?=---|$)'
        matches = re.findall(pattern, content, re.DOTALL | re.IGNORECASE)
        
        for filename, code in matches:
            filename = filename.strip()
            code = code.strip()
            
            if not filename or not code:
                continue
            
            # Extract test names
            test_names = re.findall(r'def (test_\w+)', code)
            
            tests.append(TestCase(
                name=filename,
                description=f"Generated test: {filename}",
                code=code,
                test_type="unit",
                language="python",
                file_path=filename,
            ))
        
        return tests
    
    def _parse_pytest_output(self, result: CommandResult) -> List[TestResult]:
        """Parse pytest output into TestResults."""
        results = []
        
        # Simple parsing - extract pass/fail counts
        passed = result.return_code == 0
        
        results.append(TestResult(
            test_name="Test Suite",
            passed=passed,
            duration=result.duration,
            output=result.stdout,
            error=result.stderr if not passed else None,
        ))
        
        return results
    
    def _format_context(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context for prompts."""
        if not context:
            return ""
        
        parts = []
        
        if "code" in context:
            parts.append(f"\nCode to test:\n{context['code']}")
        
        if "file_path" in context:
            parts.append(f"\nFile path: {context['file_path']}")
        
        if "language" in context:
            parts.append(f"\nLanguage: {context['language']}")
        
        return "\n".join(parts)
    
    def _format_tests(self, tests: List[TestCase]) -> str:
        """Format tests for display."""
        output = ["## Generated Tests\n"]
        
        for test in tests:
            output.append(f"### {test.name}")
            output.append(f"**Type:** {test.test_type}")
            output.append(f"**Language:** {test.language}")
            output.append("")
            output.append(f"```{test.language}")
            output.append(test.code)
            output.append("```")
            output.append("")
        
        return "\n".join(output)
    
    def _format_results(self, results: List[TestResult]) -> str:
        """Format test results for display."""
        output = ["## Test Results\n"]
        
        passed = sum(1 for r in results if r.passed)
        failed = sum(1 for r in results if not r.passed)
        
        output.append(f"**Passed:** {passed} | **Failed:** {failed}\n")
        
        for result in results:
            status = "✓" if result.passed else "✗"
            output.append(f"{status} **{result.test_name}** ({result.duration:.2f}s)")
            if result.error:
                output.append(f"  Error: {result.error[:200]}")
            output.append("")
        
        return "\n".join(output)
    
    def _format_full_output(self, tests: List[TestCase], results: List[TestResult]) -> str:
        """Format both tests and results."""
        output = self._format_tests(tests)
        output += "\n" + self._format_results(results)
        return output
    
    def _run_tests_wrapper(self, test_path: str) -> str:
        """Wrapper for running tests."""
        result = self.terminal_tools.run(f"python -m pytest {test_path} -v")
        return result.output
    
    def _run_pytest_wrapper(self, args: str) -> str:
        """Wrapper for pytest with custom args."""
        result = self.terminal_tools.run(f"python -m pytest {args}")
        return result.output
    
    def _check_coverage_wrapper(self, test_path: str) -> str:
        """Wrapper for coverage check."""
        result = self.terminal_tools.run(
            f"python -m pytest {test_path} --cov=. --cov-report=term"
        )
        return result.output
    
    def get_test_history(self) -> List[TestResult]:
        """Get history of test runs."""
        return self.test_results.copy()
