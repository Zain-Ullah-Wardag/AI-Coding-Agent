"""
Tests for the tools module.
"""

import pytest
import tempfile
from pathlib import Path

from src.tools.file_tools import FileTools, FileOperation, FileInfo, FileOperation
from src.tools.terminal_tools import TerminalTools, CommandResult, CommandStatus


class TestFileTools:
    """Tests for FileTools."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create a temporary workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def file_tools(self, temp_workspace):
        """Create FileTools instance."""
        return FileTools(workspace_dir=temp_workspace, allow_destructive=True)
    
    def test_write_and_read_file(self, file_tools, temp_workspace):
        """Test writing and reading files."""
        test_content = "Hello, World!"
        test_file = temp_workspace / "test.txt"
        
        file_tools.write_file(test_file, test_content)
        content = file_tools.read_file(test_file)
        
        assert content == test_content
    
    def test_file_exists(self, file_tools, temp_workspace):
        """Test file existence check."""
        test_file = temp_workspace / "test.txt"
        
        assert not file_tools.exists(test_file)
        
        file_tools.write_file(test_file, "content")
        
        assert file_tools.exists(test_file)
    
    def test_delete_file(self, file_tools, temp_workspace):
        """Test file deletion."""
        test_file = temp_workspace / "test.txt"
        file_tools.write_file(test_file, "content")
        
        result = file_tools.delete_file(test_file, approval_required=False)
        
        assert result is True
        assert not file_tools.exists(test_file)
    
    def test_create_directory(self, file_tools, temp_workspace):
        """Test directory creation."""
        test_dir = temp_workspace / "subdir"
        
        result = file_tools.create_directory(test_dir)
        
        assert result is True
        assert test_dir.exists()
        assert test_dir.is_dir()
    
    def test_list_directory(self, file_tools, temp_workspace):
        """Test directory listing."""
        # Create test files
        (temp_workspace / "file1.txt").write_text("content1")
        (temp_workspace / "file2.txt").write_text("content2")
        (temp_workspace / "subdir").mkdir()
        
        files = file_tools.list_directory(temp_workspace)
        
        assert len(files) == 3
    
    def test_copy_file(self, file_tools, temp_workspace):
        """Test file copying."""
        src = temp_workspace / "source.txt"
        dst = temp_workspace / "dest.txt"
        
        file_tools.write_file(src, "content")
        file_tools.copy_file(src, dst)
        
        assert dst.exists()
        assert file_tools.read_file(dst) == "content"
    
    def test_move_file(self, file_tools, temp_workspace):
        """Test file moving."""
        src = temp_workspace / "source.txt"
        dst = temp_workspace / "moved.txt"
        
        file_tools.write_file(src, "content")
        file_tools.move_file(src, dst)
        
        assert not src.exists()
        assert dst.exists()
    
    def test_get_file_tree(self, file_tools, temp_workspace):
        """Test file tree generation."""
        # Create test structure
        (temp_workspace / "file.txt").write_text("content")
        subdir = temp_workspace / "subdir"
        subdir.mkdir()
        (subdir / "nested.txt").write_text("nested")
        
        tree = file_tools.get_file_tree(temp_workspace, max_depth=3)
        
        assert tree["type"] == "directory"
        assert "children" in tree
    
    def test_workspace_validation(self, file_tools, temp_workspace):
        """Test that paths outside workspace are rejected."""
        outside_path = Path("/etc/passwd")
        
        with pytest.raises(PermissionError):
            file_tools.read_file(outside_path)


class TestTerminalTools:
    """Tests for TerminalTools."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create a temporary workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def terminal_tools(self, temp_workspace):
        """Create TerminalTools instance."""
        return TerminalTools(
            workspace_dir=temp_workspace,
            allow_dangerous=False,
        )
    
    def test_run_echo_command(self, terminal_tools):
        """Test running echo command."""
        result = terminal_tools.run("echo 'Hello, World!'")
        
        assert result.success is True
        assert "Hello, World!" in result.stdout
    
    def test_run_python_code(self, terminal_tools):
        """Test running Python code."""
        result = terminal_tools.run_python("print('Hello from Python!')")
        
        assert result.success is True
        assert "Hello from Python!" in result.stdout
    
    def test_command_timeout(self, terminal_tools):
        """Test command timeout."""
        result = terminal_tools.run("sleep 10", timeout=1)
        
        assert result.status == CommandStatus.TIMEOUT
        assert result.killed is True
    
    def test_dangerous_command_blocked(self, terminal_tools):
        """Test dangerous commands are blocked."""
        result = terminal_tools.run("rm -rf /", check_dangerous=True)
        
        assert result.status == CommandStatus.ERROR
    
    def test_failed_command(self, terminal_tools):
        """Test handling failed commands."""
        # Use bash -c to properly handle exit codes
        result = terminal_tools.run("bash -c 'exit 1'")
        
        assert result.success is False
        assert result.return_code == 1
    
    def test_working_directory(self, terminal_tools, temp_workspace):
        """Test custom working directory."""
        # Create a test script
        script = temp_workspace / "test_script.sh"
        script.write_text('#!/bin/bash\necho "PWD: $(pwd)"')
        script.chmod(0o755)
        
        result = terminal_tools.run(str(script))
        
        assert result.success is True
        assert str(temp_workspace) in result.stdout
