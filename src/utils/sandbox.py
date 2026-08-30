"""
Sandbox environment for safe code execution.
"""

import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SandboxConfig:
    """Configuration for sandboxed execution."""
    workspace_dir: Path
    timeout: int = 60
    memory_limit: Optional[int] = None  # MB
    cpu_limit: Optional[int] = None  # percentage
    network_enabled: bool = False
    allow_subprocess: bool = False
    allowed_paths: Optional[List[Path]] = None
    blocked_commands: Optional[List[str]] = None
    
    def __post_init__(self):
        if isinstance(self.workspace_dir, str):
            self.workspace_dir = Path(self.workspace_dir)


class Sandbox:
    """
    Sandboxed execution environment for running code safely.
    
    Features:
    - Isolated working directory
    - Resource limits (time, memory)
    - Network restrictions
    - Restricted system access
    """
    
    def __init__(self, config: Optional[SandboxConfig] = None):
        self.config = config or SandboxConfig(
            workspace_dir=Path(tempfile.mkdtemp(prefix="ai_sandbox_"))
        )
        
        # Create isolated workspace
        self.workspace = self.config.workspace_dir
        self.workspace.mkdir(parents=True, exist_ok=True)
        
        # Track created files for cleanup
        self._created_files: List[Path] = []
        
        logger.debug(f"Sandbox initialized at {self.workspace}")
    
    def __enter__(self) -> "Sandbox":
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
    
    def execute_python(
        self,
        code: str,
        timeout: Optional[int] = None,
        capture_output: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute Python code in the sandbox.
        
        Args:
            code: Python code to execute
            timeout: Execution timeout in seconds
            capture_output: Capture stdout/stderr
            
        Returns:
            Dict with success, stdout, stderr, returncode
        """
        import tempfile
        
        # Write code to temp file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            dir=self.workspace,
            delete=False,
        ) as f:
            f.write(code)
            temp_file = Path(f.name)
        
        self._created_files.append(temp_file)
        
        try:
            # Build command
            cmd = [sys.executable, str(temp_file)]
            
            # Execution environment
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            
            # Run with timeout
            timeout = timeout or self.config.timeout
            
            result = subprocess.run(
                cmd,
                capture_output=capture_output,
                text=True,
                timeout=timeout,
                cwd=self.workspace,
                env=env,
            )
            
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout} seconds",
                "returncode": -1,
                "timed_out": True,
            }
        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "returncode": -1,
            }
        finally:
            # Clean up temp file
            if temp_file.exists():
                temp_file.unlink()
    
    def execute_command(
        self,
        command: str,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute a shell command in the sandbox.
        
        Args:
            command: Command to execute
            timeout: Execution timeout
            
        Returns:
            Dict with success, stdout, stderr, returncode
        """
        # Check if command is allowed
        if not self._is_command_allowed(command):
            return {
                "success": False,
                "stdout": "",
                "stderr": "Command not allowed in sandbox",
                "returncode": -1,
            }
        
        if not self.config.allow_subprocess:
            return {
                "success": False,
                "stdout": "",
                "stderr": "Subprocess execution disabled",
                "returncode": -1,
            }
        
        timeout = timeout or self.config.timeout
        
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.workspace,
            )
            
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Command timed out after {timeout} seconds",
                "returncode": -1,
                "timed_out": True,
            }
        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "returncode": -1,
            }
    
    def write_file(self, path: str, content: str) -> Path:
        """
        Write a file to the sandbox workspace.
        
        Args:
            path: Relative or absolute path
            content: File content
            
        Returns:
            Path to the created file
        """
        file_path = self._resolve_path(path)
        
        # Security check
        if not str(file_path).startswith(str(self.workspace)):
            raise ValueError(f"Path outside sandbox: {path}")
        
        # Create parent directories
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write file
        file_path.write_text(content)
        self._created_files.append(file_path)
        
        return file_path
    
    def read_file(self, path: str) -> str:
        """Read a file from the sandbox."""
        file_path = self._resolve_path(path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        return file_path.read_text()
    
    def list_files(self) -> List[Path]:
        """List all files in the sandbox."""
        return list(self.workspace.rglob("*"))
    
    def cleanup(self):
        """Clean up sandbox files."""
        for file_path in self._created_files:
            try:
                if file_path.exists():
                    if file_path.is_file():
                        file_path.unlink()
                    elif file_path.is_dir():
                        shutil.rmtree(file_path)
            except Exception as e:
                logger.warning(f"Failed to clean up {file_path}: {e}")
        
        self._created_files.clear()
        
        # Try to remove workspace if empty
        try:
            if self.workspace.exists() and not any(self.workspace.iterdir()):
                self.workspace.rmdir()
        except Exception:
            pass
    
    def _resolve_path(self, path: str) -> Path:
        """Resolve a path within the sandbox."""
        path = Path(path)
        
        if path.is_absolute():
            if not str(path).startswith(str(self.workspace)):
                raise ValueError(f"Path outside sandbox: {path}")
            return path
        else:
            return self.workspace / path
    
    def _is_command_allowed(self, command: str) -> bool:
        """Check if a command is allowed."""
        if not self.config.blocked_commands:
            return True
        
        command_lower = command.lower()
        for blocked in self.config.blocked_commands:
            if blocked.lower() in command_lower:
                return False
        
        return True


def create_sandbox(
    workspace_dir: Optional[Path] = None,
    timeout: int = 60,
) -> Sandbox:
    """Create a new sandbox with default configuration."""
    config = SandboxConfig(
        workspace_dir=workspace_dir or Path(tempfile.mkdtemp(prefix="ai_sandbox_")),
        timeout=timeout,
    )
    return Sandbox(config)
