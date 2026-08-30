"""
Terminal/shell execution tools with sandboxing and safety features.
"""

import os
import sys
import subprocess
import shlex
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from enum import Enum
import logging
import signal

logger = logging.getLogger(__name__)


class CommandStatus(Enum):
    """Command execution status."""
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass
class CommandResult:
    """Result of a command execution."""
    command: str
    status: CommandStatus
    return_code: int
    stdout: str
    stderr: str
    duration: float
    killed: bool = False
    
    @property
    def success(self) -> bool:
        return self.status == CommandStatus.SUCCESS
    
    @property
    def output(self) -> str:
        """Combined stdout and stderr."""
        return f"{self.stdout}\n{self.stderr}".strip()
    
    def __str__(self) -> str:
        return (
            f"Command: {self.command}\n"
            f"Status: {self.status.value} (exit code: {self.return_code})\n"
            f"Duration: {self.duration:.2f}s\n"
            f"Output:\n{self.output}"
        )


class TerminalTools:
    """
    Terminal command execution with safety features.
    
    Features:
    - Sandboxed execution (restricted working directory)
    - Timeout protection
    - Dangerous command blacklisting
    - Environment variable control
    - Captures stdout/stderr separately
    """
    
    # Commands that are dangerous and require explicit approval
    DANGEROUS_COMMANDS = {
        "rm -rf", "rm -r /", "rm -f /", "mkfs", "dd",
        ":(){ :|:& };:",  # Fork bomb
        "chmod -R 777",   # Permission escalation
        "curl | sh", "wget | sh",  # Pipe to shell
    }
    
    def __init__(
        self,
        workspace_dir: Union[str, Path],
        allow_dangerous: bool = False,
        max_timeout: int = 300,
        env_whitelist: Optional[Dict[str, str]] = None,
        blocked_commands: Optional[List[str]] = None,
    ):
        self.workspace_dir = Path(workspace_dir).expanduser().absolute()
        self.allow_dangerous = allow_dangerous
        self.max_timeout = max_timeout
        self.env_whitelist = env_whitelist or {}
        self.blocked_commands = blocked_commands or []
        
        # Ensure workspace exists
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        # Track running processes
        self._running_processes: Dict[int, subprocess.Popen] = {}
        
        logger.info(f"TerminalTools initialized with workspace: {self.workspace_dir}")
    
    def _validate_command(self, command: str) -> tuple[bool, Optional[str]]:
        """Validate a command for safety."""
        command_lower = command.lower()
        
        # Check blocked commands
        for blocked in self.blocked_commands:
            if blocked.lower() in command_lower:
                return False, f"Command contains blocked pattern: {blocked}"
        
        # Check dangerous commands
        if not self.allow_dangerous:
            for dangerous in self.DANGEROUS_COMMANDS:
                if dangerous.lower() in command_lower:
                    return False, f"Command is dangerous: {dangerous}"
        
        return True, None
    
    def _prepare_environment(self, additional_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Prepare environment variables for execution."""
        env = dict(os.environ)
        
        # Apply whitelist restrictions
        if self.env_whitelist:
            env = {k: v for k, v in env.items() if k in self.env_whitelist}
            env.update(self.env_whitelist)
        
        # Add/override with additional env
        if additional_env:
            env.update(additional_env)
        
        # Always set workspace
        env["WORKSPACE"] = str(self.workspace_dir)
        
        return env
    
    def run(
        self,
        command: str,
        cwd: Optional[Union[str, Path]] = None,
        timeout: Optional[int] = None,
        env: Optional[Dict[str, str]] = None,
        shell: bool = False,
        check_dangerous: bool = True,
        capture_output: bool = True,
    ) -> CommandResult:
        """
        Execute a command and return the result.
        
        Args:
            command: Command to execute
            cwd: Working directory (defaults to workspace)
            timeout: Timeout in seconds
            env: Additional environment variables
            shell: Execute through shell
            check_dangerous: Check for dangerous commands
            capture_output: Capture stdout/stderr
            
        Returns:
            CommandResult with execution details
        """
        import time
        start_time = time.time()
        
        # Validate command
        if check_dangerous:
            is_valid, error = self._validate_command(command)
            if not is_valid:
                return CommandResult(
                    command=command,
                    status=CommandStatus.ERROR,
                    return_code=-1,
                    stdout="",
                    stderr=f"Safety check failed: {error}",
                    duration=time.time() - start_time,
                )
        
        # Set working directory
        if cwd is None:
            cwd = self.workspace_dir
        else:
            cwd = Path(cwd)
            if not cwd.is_absolute():
                cwd = self.workspace_dir / cwd
            if not str(cwd).startswith(str(self.workspace_dir)):
                cwd = self.workspace_dir  # Fall back to workspace
        
        # Prepare environment
        exec_env = self._prepare_environment(env)
        
        # Set timeout
        timeout = min(timeout or self.max_timeout, self.max_timeout)
        
        logger.info(f"Executing command: {command}")
        logger.debug(f"Working directory: {cwd}")
        
        try:
            # Parse command if not shell mode
            if not shell:
                cmd_args = shlex.split(command)
            else:
                cmd_args = command
            
            # Execute
            process = subprocess.Popen(
                cmd_args,
                stdout=subprocess.PIPE if capture_output else None,
                stderr=subprocess.PIPE if capture_output else None,
                cwd=str(cwd),
                env=exec_env,
                shell=shell,
                text=True,
            )
            
            self._running_processes[process.pid] = process
            
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                duration = time.time() - start_time
                
                logger.warning(f"Command timed out: {command}")
                return CommandResult(
                    command=command,
                    status=CommandStatus.TIMEOUT,
                    return_code=-1,
                    stdout=stdout or "",
                    stderr=stderr or "",
                    duration=duration,
                    killed=True,
                )
            finally:
                self._running_processes.pop(process.pid, None)
            
            duration = time.time() - start_time
            status = CommandStatus.SUCCESS if process.returncode == 0 else CommandStatus.FAILED
            
            return CommandResult(
                command=command,
                status=status,
                return_code=process.returncode,
                stdout=stdout or "",
                stderr=stderr or "",
                duration=duration,
            )
            
        except FileNotFoundError as e:
            duration = time.time() - start_time
            logger.error(f"Command not found: {command}")
            return CommandResult(
                command=command,
                status=CommandStatus.ERROR,
                return_code=-1,
                stdout="",
                stderr=f"Command not found: {e}",
                duration=duration,
            )
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Command execution error: {e}")
            return CommandResult(
                command=command,
                status=CommandStatus.ERROR,
                return_code=-1,
                stdout="",
                stderr=str(e),
                duration=duration,
            )
    
    def run_python(
        self,
        code: str,
        timeout: Optional[int] = None,
        capture_output: bool = True,
    ) -> CommandResult:
        """Execute Python code directly."""
        return self.run(
            command=f"{sys.executable} -c {shlex.quote(code)}",
            timeout=timeout,
            capture_output=capture_output,
        )
    
    def run_script(
        self,
        script_path: Union[str, Path],
        args: Optional[List[str]] = None,
        timeout: Optional[int] = None,
    ) -> CommandResult:
        """Execute a script file."""
        script_path = Path(script_path)
        
        if not script_path.exists():
            return CommandResult(
                command=str(script_path),
                status=CommandStatus.ERROR,
                return_code=-1,
                stdout="",
                stderr=f"Script not found: {script_path}",
                duration=0,
            )
        
        # Make executable
        script_path.chmod(0o755)
        
        # Build command
        cmd = f"{script_path}"
        if args:
            cmd += " " + " ".join(shlex.quote(str(a)) for a in args)
        
        return self.run(cmd, timeout=timeout)
    
    def get_running_processes(self) -> List[int]:
        """Get list of running process PIDs."""
        return list(self._running_processes.keys())
    
    def kill_process(self, pid: int) -> bool:
        """Kill a running process."""
        if pid in self._running_processes:
            process = self._running_processes[pid]
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                self._running_processes.pop(pid)
                return True
            except ProcessLookupError:
                self._running_processes.pop(pid, None)
                return False
        return False
    
    def kill_all_processes(self) -> int:
        """Kill all running processes. Returns count killed."""
        count = 0
        for pid in list(self._running_processes.keys()):
            if self.kill_process(pid):
                count += 1
        return count
