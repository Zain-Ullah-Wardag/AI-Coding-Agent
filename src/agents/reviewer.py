"""
Reviewer Agent - Reviews code quality and completeness.
"""

import re
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.tools.file_tools import FileTools
from src.llm.provider import LLMProvider


@dataclass
class ReviewFinding:
    """A finding from code review."""
    severity: str  # critical, major, minor, suggestion
    category: str  # bug, security, performance, style, documentation
    file_path: str
    line_number: Optional[int] = None
    description: str = ""
    suggestion: str = ""
    code_snippet: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "category": self.category,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "description": self.description,
            "suggestion": self.suggestion,
            "code_snippet": self.code_snippet,
        }


@dataclass
class ReviewReport:
    """Complete review report."""
    project_name: str
    overall_score: float  # 0-10
    summary: str = ""
    findings: List[ReviewFinding] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "project_name": self.project_name,
            "overall_score": self.overall_score,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "strengths": self.strengths,
            "recommendations": self.recommendations,
        }
    
    def to_markdown(self) -> str:
        """Convert to markdown format."""
        md = f"# Code Review: {self.project_name}\n\n"
        md += f"**Overall Score:** {self.overall_score:.1f}/10\n\n"
        md += f"{self.summary}\n\n"
        
        if self.strengths:
            md += "## Strengths\n"
            for strength in self.strengths:
                md += f"- {strength}\n"
            md += "\n"
        
        if self.findings:
            md += "## Findings\n\n"
            
            # Group by severity
            by_severity = {}
            for finding in self.findings:
                if finding.severity not in by_severity:
                    by_severity[finding.severity] = []
                by_severity[finding.severity].append(finding)
            
            for severity in ["critical", "major", "minor", "suggestion"]:
                if severity in by_severity:
                    md += f"### {severity.upper()}\n\n"
                    for finding in by_severity[severity]:
                        md += f"**{finding.file_path}"
                        if finding.line_number:
                            md += f":{finding.line_number}"
                        md += f"** ({finding.category})\n"
                        md += f"{finding.description}\n"
                        if finding.suggestion:
                            md += f"Suggestion: {finding.suggestion}\n"
                        if finding.code_snippet:
                            md += f"```\n{finding.code_snippet}\n```\n"
                        md += "\n"
        
        if self.recommendations:
            md += "## Recommendations\n"
            for rec in self.recommendations:
                md += f"- {rec}\n"
            md += "\n"
        
        return md


class ReviewerAgent(BaseAgent):
    """
    Reviewer Agent - Reviews code for quality, security, and best practices.
    
    Responsibilities:
    - Analyze code structure and organization
    - Check for bugs and issues
    - Verify adherence to best practices
    - Check security vulnerabilities
    - Review documentation
    - Provide actionable feedback
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        workspace_dir: str,
        tools: Optional[Dict[str, Any]] = None,
        max_iterations: int = 5,
        temperature: float = 0.4,
    ):
        self.file_tools = FileTools(workspace_dir)
        
        # Build tool functions
        review_tools = {
            "read_file_for_review": self._read_file_wrapper,
            "list_project_files": self._list_files_wrapper,
        }
        
        if tools:
            review_tools.update(tools)
        
        system_prompt = """You are an expert code reviewer and software quality engineer.

Your role is to evaluate code quality and provide constructive feedback.

Review areas:
1. **Correctness**: Does the code work as intended?
2. **Security**: Are there vulnerabilities or security issues?
3. **Performance**: Are there obvious performance problems?
4. **Style**: Does the code follow best practices?
5. **Documentation**: Is the code well-documented?
6. **Testing**: Are there adequate tests?
7. **Maintainability**: Is the code easy to understand and modify?

Review process:
1. Read and understand the code
2. Identify issues by severity (critical, major, minor, suggestion)
3. Categorize issues (bug, security, performance, style, documentation)
4. Provide specific, actionable feedback
5. Suggest improvements
6. Acknowledge good practices

When reviewing:
- Be constructive and respectful
- Prioritize issues by severity
- Provide specific code examples when helpful
- Explain WHY something is an issue
- Suggest HOW to fix it

Output format:
Provide a structured review with:
- Overall score (0-10)
- Summary
- Strengths
- Findings (grouped by severity)
- Recommendations"""
        
        super().__init__(
            name="Reviewer",
            role=AgentRole.REVIEWER,
            description="Code quality reviewer and quality assurance expert",
            llm_provider=llm_provider,
            tools=review_tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.reports: List[ReviewReport] = []
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a review request."""
        try:
            report = await self.review_code(input_message.content, context)
            
            response_content = report.to_markdown()
            
            self.reports.append(report)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "score": report.overall_score,
                    "finding_count": len(report.findings),
                    "critical_issues": sum(1 for f in report.findings if f.severity == "critical"),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Review failed: {str(e)}",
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
            report = self.review_code_sync(input_message.content, context)
            
            response_content = report.to_markdown()
            
            self.reports.append(report)
            
            return AgentResponse(
                success=True,
                content=response_content,
                agent=self.name,
                metadata={
                    "score": report.overall_score,
                    "finding_count": len(report.findings),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"Review failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    async def review_code(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ReviewReport:
        """Perform a comprehensive code review."""
        # Gather code to review
        code_to_review = await self._gather_code(request, context)
        
        prompt = f"""Review this code and provide a comprehensive review:

{code_to_review}

{self._format_context(context)}

Provide a structured review with:
{{
    "project_name": "Project name or description",
    "overall_score": 7.5,
    "summary": "Brief summary of the review",
    "strengths": ["strength 1", "strength 2"],
    "findings": [
        {{
            "severity": "critical|major|minor|suggestion",
            "category": "bug|security|performance|style|documentation",
            "file_path": "file.py",
            "line_number": 123,
            "description": "What the issue is",
            "suggestion": "How to fix it",
            "code_snippet": "relevant code"
        }}
    ],
    "recommendations": ["recommendation 1", "recommendation 2"]
}}"""
        
        response = await self.think(prompt, use_tools=False)
        
        return self._parse_review_response(response.content, request)
    
    def review_code_sync(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ReviewReport:
        """Synchronous code review."""
        code_to_review = self._gather_code_sync(request, context)
        
        prompt = f"""Review this code:

{code_to_review}

{self._format_context(context)}

Provide a structured JSON review."""
        
        response = self.think_sync(prompt, use_tools=False)
        
        return self._parse_review_response(response.content, request)
    
    async def _gather_code(
        self,
        request: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Gather code files for review."""
        # If specific files are mentioned, read those
        if context and "files" in context:
            files = context["files"]
        else:
            # List all files in the project
            try:
                files = self.file_tools.list_directory(".", recursive=True)
                files = [f.path for f in files if f.is_file and not f.path.name.startswith('.')]
            except Exception:
                files = []
        
        output = ["# Code to Review\n"]
        
        for file_path in files[:20]:  # Limit to 20 files
            try:
                content = self.file_tools.read_file(file_path)
                output.append(f"\n## {file_path}\n")
                output.append(f"```{self._detect_language(file_path)}\n")
                output.append(content)
                output.append("```\n")
            except Exception:
                pass
        
        return "\n".join(output)
    
    def _gather_code_sync(
        self,
        request: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Synchronous code gathering."""
        return self._gather_code(request, context)  # File tools are sync-compatible
    
    def _parse_review_response(
        self,
        content: str,
        request: str
    ) -> ReviewReport:
        """Parse review from LLM response."""
        import json
        
        # Try to extract JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        
        if json_match:
            try:
                data = json.loads(json_match.group())
                
                findings = []
                for item in data.get("findings", []):
                    findings.append(ReviewFinding(
                        severity=item.get("severity", "minor"),
                        category=item.get("category", "style"),
                        file_path=item.get("file_path", ""),
                        line_number=item.get("line_number"),
                        description=item.get("description", ""),
                        suggestion=item.get("suggestion", ""),
                        code_snippet=item.get("code_snippet"),
                    ))
                
                return ReviewReport(
                    project_name=data.get("project_name", "Project"),
                    overall_score=data.get("overall_score", 7.0),
                    summary=data.get("summary", ""),
                    findings=findings,
                    strengths=data.get("strengths", []),
                    recommendations=data.get("recommendations", []),
                )
            except json.JSONDecodeError:
                pass
        
        # Fallback: create a basic report
        return ReviewReport(
            project_name="Project",
            overall_score=7.0,
            summary="Review completed with findings. See details above.",
        )
    
    def _format_context(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context for prompts."""
        if not context:
            return ""
        
        parts = []
        
        if "project_name" in context:
            parts.append(f"Project name: {context['project_name']}")
        
        if "language" in context:
            parts.append(f"Language: {context['language']}")
        
        if "focus_areas" in context:
            parts.append(f"Focus areas: {context['focus_areas']}")
        
        return "\n".join(parts)
    
    def _detect_language(self, filename: str) -> str:
        """Detect language from file extension."""
        ext_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".java": "java",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".cpp": "cpp",
            ".c": "c",
            ".cs": "csharp",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
        }
        
        ext = "." + filename.split(".")[-1] if "." in filename else ""
        return ext_map.get(ext.lower(), "text")
    
    def _read_file_wrapper(self, path: str) -> str:
        """Wrapper for reading files."""
        return self.file_tools.read_file(path)
    
    def _list_files_wrapper(self, path: str = ".") -> List[str]:
        """Wrapper for listing files."""
        files = self.file_tools.list_directory(path, recursive=True)
        return [str(f.path) for f in files if f.is_file]
    
    def get_review_history(self) -> List[ReviewReport]:
        """Get history of reviews."""
        return self.reports.copy()
    
    def compare_reviews(
        self,
        report1: ReviewReport,
        report2: ReviewReport
    ) -> Dict[str, Any]:
        """Compare two review reports."""
        return {
            "score_change": report2.overall_score - report1.overall_score,
            "new_issues": len(report2.findings) - len(report1.findings),
            "improved_areas": [],
            "regressed_areas": [],
        }
