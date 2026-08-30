"""
File system tools for the AI Coding Agent.
Provides safe file operations with sandboxing and approval requirements.
"""

import os
import shutil
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class FileOperation(Enum):
    """Types of file operations."""
    READ = "read"
    WRITE = "write"
    APPEND = "append"
    DELETE = "delete"
    COPY = "copy"
    MOVE = "move"
    CREATE_DIR = "create_dir"
    LIST_DIR = "list_dir"
    SEARCH = "search"
    TREE = "tree"
    EXISTS = "exists"
    GET_INFO = "get_info"


@dataclass
class FileInfo:
    """Information about a file or directory."""
    path: Path
    is_file: bool
    is_dir: bool
    size: int
    modified: Optional[float] = None
    created: Optional[float] = None
    permissions: Optional[str] = None
    extension: Optional[str] = None
    
    @classmethod
    def from_path(cls, path: Path) -> "FileInfo":
        """Create FileInfo from a path."""
        stat = path.stat()
        return cls(
            path=path,
            is_file=path.is_file(),
            is_dir=path.is_dir(),
            size=stat.st_size if path.is_file() else 0,
            modified=stat.st_mtime,
            created=stat.st_ctime,
            permissions=oct(stat.st_mode)[-3:],
            extension=path.suffix if path.is_file() else None,
        )


class FileTools:
    """
    File system operations with safety checks and logging.
    
    Features:
    - Sandboxed operations (restricted to workspace)
    - Destructive operation approval
    - File content hashing for integrity
    - Recursive operations
    - Pattern-based search
    """
    
    def __init__(
        self,
        workspace_dir: Union[str, Path],
        allow_destructive: bool = False,
        max_file_size: int = 10 * 1024 * 1024,  # 10MB
    ):
        self.workspace_dir = Path(workspace_dir).expanduser().absolute()
        self.allow_destructive = allow_destructive
        self.max_file_size = max_file_size
        self._operation_log: List[Dict[str, Any]] = []
        
        # Ensure workspace exists
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"FileTools initialized with workspace: {self.workspace_dir}")
    
    def _validate_path(self, path: Union[str, Path]) -> Path:
        """Validate and resolve a path within workspace."""
        path = Path(path)
        
        # Make absolute
        if not path.is_absolute():
            path = self.workspace_dir / path
        
        # Resolve to real path (handles .., symlinks, etc.)
        path = path.resolve()
        
        # Check if within workspace
        try:
            path.relative_to(self.workspace_dir)
        except ValueError:
            raise PermissionError(
                f"Path '{path}' is outside workspace '{self.workspace_dir}'"
            )
        
        return path
    
    def _log_operation(
        self,
        operation: FileOperation,
        path: Path,
        success: bool,
        details: Optional[str] = None
    ):
        """Log a file operation."""
        self._operation_log.append({
            "operation": operation.value,
            "path": str(path),
            "success": success,
            "details": details,
        })
    
    def read_file(
        self,
        path: Union[str, Path],
        encoding: str = "utf-8",
        max_size: Optional[int] = None
    ) -> str:
        """
        Read contents of a file.
        
        Args:
            path: Path to the file
            encoding: File encoding
            max_size: Maximum file size to read (bytes)
            
        Returns:
            File contents as string
        """
        path = self._validate_path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        if not path.is_file():
            raise IsADirectoryError(f"Path is a directory: {path}")
        
        size = path.stat().st_size
        max_size = max_size or self.max_file_size
        
        if size > max_size:
            raise ValueError(
                f"File too large ({size} bytes). Max size: {max_size} bytes"
            )
        
        try:
            content = path.read_text(encoding=encoding)
            self._log_operation(FileOperation.READ, path, True)
            logger.debug(f"Read file: {path}")
            return content
        except UnicodeDecodeError:
            # Try with binary and decode
            content = path.read_bytes()[:max_size].decode("utf-8", errors="replace")
            self._log_operation(FileOperation.READ, path, True, "binary fallback")
            return content
    
    def write_file(
        self,
        path: Union[str, Path],
        content: str,
        encoding: str = "utf-8",
        create_dirs: bool = True,
        approval_required: bool = False
    ) -> bool:
        """
        Write content to a file.
        
        Args:
            path: Path to write to
            content: Content to write
            encoding: File encoding
            create_dirs: Create parent directories if needed
            approval_required: Require explicit approval for destructive write
            
        Returns:
            True if successful
        """
        path = self._validate_path(path)
        
        # Check for destructive operation
        if path.exists() and approval_required and not self.allow_destructive:
            raise PermissionError(
                f"File exists and destructive write requires approval: {path}"
            )
        
        # Check file size
        if len(content.encode(encoding)) > self.max_file_size:
            raise ValueError("Content too large")
        
        # Create parent directories
        if create_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write file
        path.write_text(content, encoding=encoding)
        self._log_operation(FileOperation.WRITE, path, True)
        logger.info(f"Wrote file: {path}")
        return True
    
    def append_file(
        self,
        path: Union[str, Path],
        content: str,
        encoding: str = "utf-8"
    ) -> bool:
        """Append content to a file."""
        path = self._validate_path(path)
        
        if not path.exists():
            path.write_text(content, encoding=encoding)
        else:
            with open(path, "a", encoding=encoding) as f:
                f.write(content)
        
        self._log_operation(FileOperation.APPEND, path, True)
        return True
    
    def delete_file(
        self,
        path: Union[str, Path],
        recursive: bool = False,
        approval_required: bool = True
    ) -> bool:
        """
        Delete a file or directory.
        
        Args:
            path: Path to delete
            recursive: Delete directories recursively
            approval_required: Require approval for deletion
        """
        path = self._validate_path(path)
        
        if not path.exists():
            logger.warning(f"Path does not exist: {path}")
            return False
        
        # Check approval
        if approval_required and not self.allow_destructive:
            raise PermissionError(
                f"Destructive operation (delete) requires approval: {path}"
            )
        
        if path.is_dir():
            if recursive:
                shutil.rmtree(path)
            else:
                path.rmdir()
        else:
            path.unlink()
        
        self._log_operation(FileOperation.DELETE, path, True)
        logger.info(f"Deleted: {path}")
        return True
    
    def copy_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        overwrite: bool = False
    ) -> bool:
        """Copy a file or directory."""
        src = self._validate_path(src)
        dst = self._validate_path(dst)
        
        if not src.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Destination exists: {dst}")
        
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=overwrite)
        else:
            shutil.copy2(src, dst)
        
        self._log_operation(FileOperation.COPY, dst, True)
        logger.info(f"Copied {src} -> {dst}")
        return True
    
    def move_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path]
    ) -> bool:
        """Move/rename a file or directory."""
        src = self._validate_path(src)
        dst = self._validate_path(dst)
        
        if not src.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        
        # Create parent directories
        dst.parent.mkdir(parents=True, exist_ok=True)
        
        shutil.move(str(src), str(dst))
        self._log_operation(FileOperation.MOVE, dst, True)
        logger.info(f"Moved {src} -> {dst}")
        return True
    
    def create_directory(
        self,
        path: Union[str, Path],
        parents: bool = True
    ) -> bool:
        """Create a directory."""
        path = self._validate_path(path)
        path.mkdir(parents=parents, exist_ok=True)
        self._log_operation(FileOperation.CREATE_DIR, path, True)
        logger.info(f"Created directory: {path}")
        return True
    
    def list_directory(
        self,
        path: Union[str, Path],
        include_hidden: bool = False,
        recursive: bool = False
    ) -> List[FileInfo]:
        """List contents of a directory."""
        path = self._validate_path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        
        results = []
        
        if recursive:
            for item in path.rglob("*"):
                if not include_hidden and item.name.startswith("."):
                    continue
                results.append(FileInfo.from_path(item))
        else:
            for item in path.iterdir():
                if not include_hidden and item.name.startswith("."):
                    continue
                results.append(FileInfo.from_path(item))
        
        return results
    
    def search_files(
        self,
        pattern: str,
        path: Optional[Union[str, Path]] = None,
        recursive: bool = True,
        file_pattern: Optional[str] = None
    ) -> List[Path]:
        """
        Search for files matching patterns.
        
        Args:
            pattern: Text pattern to search for in files
            path: Directory to search in
            recursive: Search recursively
            file_pattern: Glob pattern for file names (e.g., "*.py")
        """
        path = self._validate_path(path) if path else self.workspace_dir
        
        if not path.exists():
            raise FileNotFoundError(f"Search path not found: {path}")
        
        results = []
        
        if recursive:
            files = path.rglob(file_pattern or "*")
        else:
            files = path.glob(file_pattern or "*")
        
        for file in files:
            if file.is_file():
                # Check file pattern
                if file_pattern and not file.match(file_pattern):
                    continue
                
                # Search for pattern in content
                if pattern:
                    try:
                        content = file.read_text(encoding="utf-8", errors="ignore")
                        if pattern.lower() in content.lower():
                            results.append(file)
                    except Exception:
                        continue
                else:
                    results.append(file)
        
        return results
    
    def get_file_tree(
        self,
        path: Optional[Union[str, Path]] = None,
        max_depth: int = 5,
        include_hidden: bool = False
    ) -> Dict[str, Any]:
        """Get a tree representation of directory structure."""
        path = self._validate_path(path) if path else self.workspace_dir
        
        def build_tree(current_path: Path, depth: int) -> Dict[str, Any]:
            if depth > max_depth:
                return {"_truncated": True}
            
            info = FileInfo.from_path(current_path)
            
            if info.is_file:
                return {
                    "name": current_path.name,
                    "type": "file",
                    "size": info.size,
                    "extension": info.extension,
                }
            
            # Directory
            children = {}
            try:
                for item in sorted(current_path.iterdir()):
                    if not include_hidden and item.name.startswith("."):
                        continue
                    children[item.name] = build_tree(item, depth + 1)
            except PermissionError:
                children["_error"] = "Permission denied"
            
            return {
                "name": current_path.name,
                "type": "directory",
                "children": children,
            }
        
        return build_tree(path, 0)
    
    def get_file_hash(self, path: Union[str, Path]) -> str:
        """Get MD5 hash of file contents."""
        path = self._validate_path(path)
        
        if not path.is_file():
            raise ValueError(f"Not a file: {path}")
        
        return hashlib.md5(path.read_bytes()).hexdigest()
    
    def exists(self, path: Union[str, Path]) -> bool:
        """Check if path exists."""
        try:
            path = self._validate_path(path)
            return path.exists()
        except PermissionError:
            return False
    
    def get_info(self, path: Union[str, Path]) -> FileInfo:
        """Get detailed information about a path."""
        path = self._validate_path(path)
        return FileInfo.from_path(path)
    
    def get_operation_log(self) -> List[Dict[str, Any]]:
        """Get log of all operations."""
        return self._operation_log.copy()
    
    def clear_operation_log(self):
        """Clear the operation log."""
        self._operation_log.clear()
