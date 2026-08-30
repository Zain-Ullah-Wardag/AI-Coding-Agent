"""
Git operations tool for version control functionality.
"""

import subprocess
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class GitStatus(Enum):
    """Git status types."""
    MODIFIED = "modified"
    ADDED = "added"
    DELETED = "deleted"
    RENAMED = "renamed"
    COPIED = "copied"
    UNTRACKED = "untracked"
    IGNORED = "ignored"
    UNMERGED = "unmerged"


@dataclass
class GitCommit:
    """Represents a git commit."""
    hash: str
    short_hash: str
    message: str
    author: str
    date: str
    branch: Optional[str] = None


@dataclass
class GitFileChange:
    """Represents a changed file."""
    path: str
    status: GitStatus
    old_path: Optional[str] = None


class GitTools:
    """
    Git operations wrapper with safety features.
    """
    
    def __init__(self, repo_path: Union[str, Path]):
        self.repo_path = Path(repo_path).absolute()
        self._validate_repo()
    
    def _validate_repo(self):
        """Check if path is a git repository."""
        if not (self.repo_path / ".git").exists():
            raise ValueError(f"Not a git repository: {self.repo_path}")
    
    def _run_git(self, *args, capture_output: bool = True) -> subprocess.CompletedProcess:
        """Run a git command."""
        cmd = ["git", "-C", str(self.repo_path)] + list(args)
        try:
            result = subprocess.run(
                cmd,
                capture_output=capture_output,
                text=True,
                check=True,
            )
            return result
        except subprocess.CalledProcessError as e:
            logger.error(f"Git command failed: {' '.join(cmd)}")
            logger.error(f"Error: {e.stderr}")
            raise
    
    def status(self) -> List[GitFileChange]:
        """Get git status of all changed files."""
        result = self._run_git("status", "--porcelain")
        
        changes = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            
            # Parse status line (e.g., "M  file.py", "A  new.py")
            status_code = line[:2].strip()
            path = line[3:].strip()
            
            # Handle renamed files
            old_path = None
            if " -> " in path:
                parts = path.split(" -> ")
                old_path = parts[0]
                path = parts[1]
            
            # Map status codes to GitStatus
            if status_code == "M":
                status = GitStatus.MODIFIED
            elif status_code == "A":
                status = GitStatus.ADDED
            elif status_code == "D":
                status = GitStatus.DELETED
            elif status_code == "R":
                status = GitStatus.RENAMED
            elif status_code == "C":
                status = GitStatus.COPIED
            elif status_code == "?":
                status = GitStatus.UNTRACKED
            elif status_code == "!":
                status = GitStatus.IGNORED
            elif status_code == "U":
                status = GitStatus.UNMERGED
            else:
                status = GitStatus.MODIFIED  # Default
            
            changes.append(GitFileChange(
                path=path,
                status=status,
                old_path=old_path,
            ))
        
        return changes
    
    def get_current_branch(self) -> str:
        """Get current branch name."""
        result = self._run_git("branch", "--show-current")
        return result.stdout.strip()
    
    def get_branches(self, all_branches: bool = False) -> List[str]:
        """Get list of branches."""
        args = ["branch"]
        if all_branches:
            args.append("-a")
        
        result = self._run_git(*args)
        branches = []
        
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            
            # Remove leading/trailing whitespace and markers
            branch = line.strip().replace("* ", "")
            if branch:
                branches.append(branch)
        
        return branches
    
    def get_log(
        self,
        max_count: int = 10,
        file_path: Optional[Path] = None
    ) -> List[GitCommit]:
        """Get commit history."""
        args = ["log", f"--max-count={max_count}", "--pretty=format:%H|%h|%s|%an|%ai"]
        
        if file_path:
            args.append("--")
            args.append(str(file_path))
        
        result = self._run_git(*args)
        
        commits = []
        current_branch = self.get_current_branch()
        
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            
            parts = line.split("|")
            if len(parts) >= 5:
                commits.append(GitCommit(
                    hash=parts[0],
                    short_hash=parts[1],
                    message=parts[2],
                    author=parts[3],
                    date=parts[4],
                    branch=current_branch,
                ))
        
        return commits
    
    def diff(
        self,
        file_path: Optional[Path] = None,
        staged: bool = False,
        cached: bool = False,
    ) -> str:
        """Get diff of changes."""
        args = ["diff"]
        if staged or cached:
            args.append("--cached")
        
        if file_path:
            args.append(str(file_path))
        
        result = self._run_git(*args)
        return result.stdout
    
    def add(self, files: List[Path], all_files: bool = False) -> bool:
        """Stage files for commit."""
        if all_files:
            self._run_git("add", "-A")
        else:
            for file in files:
                self._run_git("add", str(file))
        return True
    
    def commit(self, message: str) -> Optional[str]:
        """Create a commit."""
        result = self._run_git("commit", "-m", message)
        # Extract commit hash from output
        for line in result.stdout.split("\n"):
            if "commit" in line.lower():
                return line.split()[-1] if line.split() else None
        return None
    
    def checkout(
        self,
        branch: str,
        create: bool = False,
        force: bool = False
    ) -> bool:
        """Checkout a branch."""
        args = ["checkout"]
        if create:
            args.append("-b")
        if force:
            args.append("--force")
        
        args.append(branch)
        
        self._run_git(*args)
        return True
    
    def stash(self, message: Optional[str] = None, pop: bool = False) -> bool:
        """Stash or stash pop changes."""
        if pop:
            self._run_git("stash", "pop")
        elif message:
            self._run_git("stash", "push", "-m", message)
        else:
            self._run_git("stash", "push")
        return True
    
    def get_remote_url(self) -> Optional[str]:
        """Get remote URL."""
        try:
            result = self._run_git("remote", "get-url", "origin")
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return None
    
    def pull(self, rebase: bool = False) -> bool:
        """Pull from remote."""
        args = ["pull"]
        if rebase:
            args.append("--rebase")
        
        self._run_git(*args)
        return True
    
    def push(
        self,
        set_upstream: bool = False,
        force: bool = False
    ) -> bool:
        """Push to remote."""
        args = ["push"]
        if set_upstream:
            args.append("-u")
        if force:
            args.append("--force")
        
        self._run_git(*args)
        return True
    
    def is_dirty(self) -> bool:
        """Check if repository has uncommitted changes."""
        result = self._run_git("status", "--porcelain")
        return bool(result.stdout.strip())
