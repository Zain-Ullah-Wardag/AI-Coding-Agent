"""
File Manager Agent - Handles file system operations.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Callable
from dataclasses import dataclass

from src.agents.base import BaseAgent, AgentMessage, AgentResponse, AgentRole
from src.llm.provider import LLMProvider
from src.tools.file_tools import FileTools, FileInfo


@dataclass
class FileOperation:
    """Represents a file operation to be performed."""
    operation: str  # read, write, delete, copy, move, mkdir
    path: str
    content: Optional[str] = None
    destination: Optional[str] = None
    recursive: bool = False
    approval_required: bool = False
    result: Any = None
    success: bool = False
    error: Optional[str] = None


class FileManagerAgent(BaseAgent):
    """
    File Manager Agent - Manages file system operations safely.
    
    Responsibilities:
    - Create, read, update, delete files
    - Manage directory structure
    - Maintain project organization
    - Handle file permissions
    - Validate file operations
    - Track file changes
    """
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        workspace_dir: Union[str, Path],
        tools: Optional[Dict[str, Callable]] = None,
        allow_destructive: bool = False,
        max_iterations: int = 10,
        temperature: float = 0.3,
    ):
        # Initialize file tools
        self.file_tools = FileTools(
            workspace_dir=workspace_dir,
            allow_destructive=allow_destructive,
        )
        
        # Build tool functions
        file_tool_funcs = self._build_tool_functions()
        
        if tools:
            file_tool_funcs.update(tools)
        
        system_prompt = """You are a file management expert and project organizer.

Your role is to manage file system operations safely and efficiently.

Capabilities:
1. Create, read, update, and delete files
2. Create and manage directories
3. Copy, move, and rename files
4. List and search for files
5. View file tree structures
6. Get file information and metadata

Safety guidelines:
- Always validate paths are within the workspace
- Request approval for destructive operations (delete, overwrite)
- Create parent directories as needed
- Never modify files outside the workspace
- Log all file operations for audit

When given a file operation request:
1. Validate the path and operation
2. Check if approval is needed for destructive ops
3. Execute the operation safely
4. Report the result

Use the file tools to perform operations. Each tool call should include:
- operation: read/write/delete/copy/move/mkdir/list/search/tree/info
- path: target file or directory path
- content: file content for write operations
- recursive: for directory operations
- approval_required: for destructive operations"""
        
        super().__init__(
            name="FileManager",
            role=AgentRole.FILE_MANAGER,
            description="File system and project organization expert",
            llm_provider=llm_provider,
            tools=file_tool_funcs,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        
        self.pending_operations: List[FileOperation] = []
        self.completed_operations: List[FileOperation] = []
    
    def _build_tool_functions(self) -> Dict[str, Callable]:
        """Build file tool wrapper functions."""
        return {
            "read_file": self._read_file_wrapper,
            "write_file": self._write_file_wrapper,
            "delete_file": self._delete_file_wrapper,
            "list_directory": self._list_directory_wrapper,
            "create_directory": self._create_directory_wrapper,
            "copy_file": self._copy_file_wrapper,
            "move_file": self._move_file_wrapper,
            "search_files": self._search_files_wrapper,
            "get_file_tree": self._get_tree_wrapper,
            "file_exists": self._exists_wrapper,
            "get_file_info": self._info_wrapper,
        }
    
    def _read_file_wrapper(self, path: str) -> str:
        """Wrapper for reading files."""
        return self.file_tools.read_file(path)
    
    def _write_file_wrapper(self, path: str, content: str) -> str:
        """Wrapper for writing files."""
        self.file_tools.write_file(path, content)
        return f"Successfully wrote to {path}"
    
    def _delete_file_wrapper(self, path: str, recursive: bool = False) -> str:
        """Wrapper for deleting files."""
        self.file_tools.delete_file(path, recursive=recursive)
        return f"Successfully deleted {path}"
    
    def _list_directory_wrapper(self, path: str = ".") -> List[Dict]:
        """Wrapper for listing directories."""
        files = self.file_tools.list_directory(path)
        return [
            {
                "name": f.path.name,
                "type": "file" if f.is_file else "directory",
                "size": f.size,
            }
            for f in files
        ]
    
    def _create_directory_wrapper(self, path: str) -> str:
        """Wrapper for creating directories."""
        self.file_tools.create_directory(path)
        return f"Successfully created directory {path}"
    
    def _copy_file_wrapper(self, src: str, dst: str) -> str:
        """Wrapper for copying files."""
        self.file_tools.copy_file(src, dst)
        return f"Successfully copied {src} to {dst}"
    
    def _move_file_wrapper(self, src: str, dst: str) -> str:
        """Wrapper for moving files."""
        self.file_tools.move_file(src, dst)
        return f"Successfully moved {src} to {dst}"
    
    def _search_files_wrapper(self, pattern: str, path: str = ".") -> List[str]:
        """Wrapper for searching files."""
        results = self.file_tools.search_files(pattern, path)
        return [str(r) for r in results]
    
    def _get_tree_wrapper(self, path: str = ".") -> Dict:
        """Wrapper for getting file tree."""
        return self.file_tools.get_file_tree(path)
    
    def _exists_wrapper(self, path: str) -> bool:
        """Wrapper for checking file existence."""
        return self.file_tools.exists(path)
    
    def _info_wrapper(self, path: str) -> Dict:
        """Wrapper for getting file info."""
        info = self.file_tools.get_info(path)
        return {
            "path": str(info.path),
            "is_file": info.is_file,
            "is_dir": info.is_dir,
            "size": info.size,
            "extension": info.extension,
            "modified": info.modified,
        }
    
    async def process(
        self,
        input_message: AgentMessage,
        context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Process a file operation request."""
        try:
            # Parse the request to determine operations
            operations = await self.parse_operation_request(input_message.content, context)
            
            # Execute operations
            results = []
            for op in operations:
                result = await self.execute_operation(op)
                results.append(result)
            
            response_content = self._format_results(results)
            
            return AgentResponse(
                success=all(r.success for r in results),
                content=response_content,
                agent=self.name,
                metadata={
                    "operations": [r.to_dict() for r in results],
                    "success_count": sum(1 for r in results if r.success),
                    "failure_count": sum(1 for r in results if not r.success),
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"File operation failed: {str(e)}",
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
            operations = self.parse_operation_request_sync(
                input_message.content,
                context
            )
            
            results = []
            for op in operations:
                result = self.execute_operation_sync(op)
                results.append(result)
            
            response_content = self._format_results(results)
            
            return AgentResponse(
                success=all(r.success for r in results),
                content=response_content,
                agent=self.name,
                metadata={
                    "operations": [r.to_dict() for r in results],
                },
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                content=f"File operation failed: {str(e)}",
                agent=self.name,
                error=str(e),
            )
    
    async def parse_operation_request(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[FileOperation]:
        """Parse a natural language request into file operations."""
        prompt = f"""Analyze this file operation request and extract the operations needed:

{request}

{self._format_context(context)}

Return a JSON array of operations:
[
    {{
        "operation": "read|write|delete|copy|move|mkdir|list|search",
        "path": "/path/to/file",
        "content": "file content (for write)",
        "destination": "target path (for copy/move)",
        "recursive": false,
        "approval_required": false
    }}
]"""
        
        response = await self.think(prompt, use_tools=False)
        return self._parse_operations_from_response(response.content)
    
    def parse_operation_request_sync(
        self,
        request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[FileOperation]:
        """Synchronous operation parsing."""
        prompt = f"""Analyze this file operation request:

{request}

{self._format_context(context)}

Return JSON array of operations."""
        
        response = self.think_sync(prompt, use_tools=False)
        return self._parse_operations_from_response(response.content)
    
    def _parse_operations_from_response(self, content: str) -> List[FileOperation]:
        """Parse operations from LLM response."""
        import json
        import re
        
        operations = []
        
        # Try to extract JSON
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            try:
                data = json.loads(json_match.group())
                for item in data:
                    operations.append(FileOperation(
                        operation=item.get("operation", "read"),
                        path=item.get("path", ""),
                        content=item.get("content"),
                        destination=item.get("destination"),
                        recursive=item.get("recursive", False),
                        approval_required=item.get("approval_required", False),
                    ))
            except json.JSONDecodeError:
                pass
        
        return operations
    
    async def execute_operation(self, operation: FileOperation) -> FileOperation:
        """Execute a file operation asynchronously."""
        try:
            if operation.approval_required and not self.file_tools.allow_destructive:
                operation.error = "Approval required for destructive operation"
                operation.success = False
                return operation
            
            if operation.operation == "read":
                operation.result = self.file_tools.read_file(operation.path)
            elif operation.operation == "write":
                self.file_tools.write_file(operation.path, operation.content or "")
                operation.result = f"Wrote to {operation.path}"
            elif operation.operation == "delete":
                self.file_tools.delete_file(operation.path, recursive=operation.recursive)
                operation.result = f"Deleted {operation.path}"
            elif operation.operation == "mkdir":
                self.file_tools.create_directory(operation.path)
                operation.result = f"Created directory {operation.path}"
            elif operation.operation == "copy":
                self.file_tools.copy_file(operation.path, operation.destination or "")
                operation.result = f"Copied {operation.path} to {operation.destination}"
            elif operation.operation == "move":
                self.file_tools.move_file(operation.path, operation.destination or "")
                operation.result = f"Moved {operation.path} to {operation.destination}"
            elif operation.operation == "list":
                operation.result = self.file_tools.list_directory(operation.path)
            elif operation.operation == "tree":
                operation.result = self.file_tools.get_file_tree(operation.path)
            elif operation.operation == "search":
                operation.result = self.file_tools.search_files(
                    operation.content or "",
                    operation.path
                )
            elif operation.operation == "exists":
                operation.result = self.file_tools.exists(operation.path)
            else:
                operation.error = f"Unknown operation: {operation.operation}"
                operation.success = False
                return operation
            
            operation.success = True
            self.completed_operations.append(operation)
            
        except Exception as e:
            operation.error = str(e)
            operation.success = False
        
        return operation
    
    def execute_operation_sync(self, operation: FileOperation) -> FileOperation:
        """Synchronous operation execution."""
        return self.execute_operation(operation)  # FileTools are sync-compatible
    
    def _format_context(self, context: Optional[Dict[str, Any]]) -> str:
        """Format context for prompts."""
        if not context:
            return ""
        
        parts = []
        if "workspace" in context:
            parts.append(f"Workspace: {context['workspace']}")
        if "project_path" in context:
            parts.append(f"Project path: {context['project_path']}")
        
        return "\n".join(parts)
    
    def _format_results(self, results: List[FileOperation]) -> str:
        """Format operation results for display."""
        output = ["## File Operations Summary\n"]
        
        for i, result in enumerate(results, 1):
            status = "✓" if result.success else "✗"
            output.append(f"{status} **{result.operation}**: {result.path}")
            if result.result:
                if isinstance(result.result, str):
                    output.append(f"  → {result.result}")
                else:
                    output.append(f"  → {result.result}")
            if result.error:
                output.append(f"  → Error: {result.error}")
            output.append("")
        
        return "\n".join(output)
    
    def get_pending_operations(self) -> List[FileOperation]:
        """Get operations pending approval."""
        return [op for op in self.pending_operations if op.approval_required]
    
    def approve_operation(self, index: int) -> bool:
        """Approve a pending operation."""
        if 0 <= index < len(self.pending_operations):
            op = self.pending_operations.pop(index)
            op.approval_required = False
            self.execute_operation_sync(op)
            return True
        return False
    
    def get_operation_log(self) -> List[Dict]:
        """Get log of all operations."""
        return self.file_tools.get_operation_log()
    
    def clear_operation_log(self):
        """Clear the operation log."""
        self.file_tools.clear_operation_log()
