#!/usr/bin/env python3
"""
AI Coding Agent - Main CLI Entry Point

A local AI-powered coding assistant that behaves like a simplified AI coding agent.
Supports AutoGen and CrewAI multi-agent frameworks with OpenAI and Ollama backends.
"""

import sys
import os
import asyncio
import json
from pathlib import Path
from typing import Optional, List

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich.markdown import Markdown

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config, get_config, reset_config
from src.llm import create_provider
from src.workflow import WorkflowOrchestrator
from src.workflow.autogen_workflow import AutoGenWorkflow
from src.workflow.crewai_workflow import CrewAIWorkflow, check_crewai_available
from src.utils import setup_logger, get_logger


console = Console()


def print_header():
    """Print application header."""
    header = """
[bold cyan]╔═══════════════════════════════════════════════════════════╗[/bold cyan]
[bold cyan]║[/bold cyan]           [bold]AI Coding Agent[/bold]                                 [bold cyan]║[/bold cyan]
[bold cyan]║[/bold cyan]                                                           [bold cyan]║[/bold cyan]
[bold cyan]║[/bold cyan]   Multi-Agent Code Generation & Development Assistant  [bold cyan]║[/bold cyan]
[bold cyan]║[/bold cyan]                                                           [bold cyan]║[/bold cyan]
[bold cyan]╚═══════════════════════════════════════════════════════════╝[/bold cyan]
"""
    console.print(header)


def print_status(config: Config):
    """Print current configuration status."""
    llm_config = config.get_llm_config()
    
    status = f"""
[bold]Configuration:[/bold]
  LLM Provider: [cyan]{config.llm_provider}[/cyan]
  Model: [cyan]{llm_config.get('model', 'N/A')}[/cyan]
  Workspace: [cyan]{config.workspace_dir}[/cyan]
  Sandbox: [cyan]{'Enabled' if config.sandbox_mode else 'Disabled'}[/cyan]
"""
    console.print(Panel(status, title="Status", border_style="blue"))


@click.group()
@click.option("--config", type=click.Path(exists=True), help="Config file path")
@click.option("--workspace", type=click.Path(), help="Workspace directory")
@click.option("--provider", type=click.Choice(["openai", "ollama", "auto"]), help="LLM provider")
@click.option("--model", help="Model to use")
@click.option("--verbose", is_flag=True, help="Verbose output")
@click.pass_context
def cli(ctx, config, workspace, provider, model, verbose):
    """AI Coding Agent - Multi-agent code generation assistant."""
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    logger = setup_logger(level=log_level)
    
    # Reset and load config
    reset_config()
    
    # Override config from CLI args
    config_data = {}
    if workspace:
        config_data["workspace_dir"] = workspace
    if provider:
        config_data["llm_provider"] = provider
    if model:
        config_data["openai_model"] = model if provider == "openai" else None
        config_data["ollama_model"] = model if provider == "ollama" else None
    
    ctx.ensure_object(dict)
    ctx.obj["config"] = Config(**config_data)
    ctx.obj["logger"] = logger


@cli.command()
@click.pass_context
def status(ctx):
    """Show current configuration status."""
    config = ctx.obj["config"]
    print_header()
    print_status(config)


@cli.command()
@click.argument("request")
@click.option("--framework", type=click.Choice(["default", "autogen", "crewai"]), default="default")
@click.option("--context", type=click.Path(exists=True), help="Context file (JSON)")
@click.option("--output", type=click.Path(), help="Output file for results")
@click.option("--no-review", is_flag=True, help="Skip review phase")
@click.pass_context
def run(ctx, request: str, framework: str, context: Optional[str], output: Optional[str], no_review: bool):
    """Execute a coding request."""
    config = ctx.obj["config"]
    logger = ctx.obj["logger"]
    
    print_header()
    print_status(config)
    
    # Load context if provided
    ctx_data = None
    if context:
        with open(context) as f:
            ctx_data = json.load(f)
    
    # Show request
    console.print(f"\n[bold]Request:[/bold] {request}\n")
    
    # Choose workflow
    if framework == "autogen":
        console.print("[yellow]Using AutoGen framework[/yellow]")
        workflow = AutoGenWorkflow(config=config)
    elif framework == "crewai":
        if not check_crewai_available():
            console.print("[red]CrewAI not installed. Install with: pip install crewai[/red]")
            sys.exit(1)
        console.print("[yellow]Using CrewAI framework[/yellow]")
        workflow = CrewAIWorkflow(config=config)
    else:
        console.print("[yellow]Using default workflow[/yellow]")
        workflow = WorkflowOrchestrator(config=config)
    
    # Execute workflow
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing request...", total=None)
        
        try:
            result = workflow.execute_sync(request, ctx_data)
            progress.update(task, completed=True)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            sys.exit(1)
    
    # Display results
    console.print("\n[bold green]✓ Workflow Complete![/bold green]\n")
    
    # Show result summary
    summary = f"""
[bold]Results:[/bold]
  Status: {'[green]Success[/green]' if result.success else '[red]Failed[/red]'}
  State: [cyan]{result.state.value}[/cyan]
  Duration: [cyan]{result.total_duration:.2f}s[/cyan]
  Steps: [cyan]{len(result.steps)}[/cyan]
"""
    console.print(Panel(summary, title="Summary", border_style="green"))
    
    # Show plan if available
    if result.plan:
        console.print("\n[bold]Implementation Plan:[/bold]")
        console.print(Panel(
            result.plan.to_markdown(),
            border_style="blue"
        ))
    
    # Show code changes
    if result.code_changes:
        console.print(f"\n[bold]Code Changes ({len(result.code_changes)}):[/bold]")
        for change in result.code_changes[:5]:
            console.print(f"  - {change.file_path} [{change.action}]")
    
    # Show test results
    if result.test_results:
        passed = sum(1 for r in result.test_results if r.passed)
        total = len(result.test_results)
        console.print(f"\n[bold]Tests:[/bold] {passed}/{total} passed")
    
    # Show review
    if result.review_report and not no_review:
        console.print("\n[bold]Code Review:[/bold]")
        console.print(Panel(
            result.review_report.to_markdown(),
            border_style="yellow"
        ))
    
    # Save output if requested
    if output:
        with open(output, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        console.print(f"\n[green]Results saved to {output}[/green]")


@cli.command()
@click.option("--framework", type=click.Choice(["default", "autogen", "crewai"]), default="default")
@click.pass_context
def interactive(ctx, framework: str):
    """Start an interactive session."""
    config = ctx.obj["config"]
    
    print_header()
    print_status(config)
    
    console.print("\n[bold cyan]Interactive Mode[/bold cyan]")
    console.print("Type your coding requests. Press Ctrl+C to exit.\n")
    
    # Initialize workflow
    if framework == "autogen":
        workflow = AutoGenWorkflow(config=config)
    elif framework == "crewai":
        if not check_crewai_available():
            console.print("[red]CrewAI not installed.[/red]")
            sys.exit(1)
        workflow = CrewAIWorkflow(config=config)
    else:
        workflow = WorkflowOrchestrator(config=config)
    
    try:
        while True:
            # Get user input
            request = console.input("\n[bold green]>[bold] ")
            
            if not request.strip():
                continue
            
            if request.lower() in ["exit", "quit"]:
                break
            
            # Execute
            console.print("\n[cyan]Processing...[/cyan]")
            
            try:
                result = workflow.execute_sync(request)
                
                console.print(f"\n[bold]Result:[/bold] {'Success' if result.success else 'Failed'}")
                console.print(f"[cyan]{result.state.value}[/cyan]")
                
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                
    except KeyboardInterrupt:
        console.print("\n\n[yellow]Goodbye![/yellow]")


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.pass_context
def inspect(ctx, path: str):
    """Inspect an existing project."""
    config = ctx.obj["config"]
    
    print_header()
    
    from src.tools.file_tools import FileTools
    
    ft = FileTools(Path(path))
    
    console.print(f"\n[bold]Inspecting:[/bold] {path}\n")
    
    # Get file tree
    tree = ft.get_file_tree(max_depth=4)
    
    def print_tree(node: dict, indent: int = 0):
        prefix = "  " * indent
        name = node.get("name", "")
        node_type = node.get("type", "file")
        
        if node_type == "directory":
            console.print(f"{prefix}[bold blue]{name}/[/bold blue]")
            children = node.get("children", {})
            if isinstance(children, dict):
                for child in sorted(children.values()):
                    print_tree(child, indent + 1)
        else:
            size = node.get("size", 0)
            ext = node.get("extension", "")
            console.print(f"{prefix}{name} [dim]({size} bytes)[/dim]")
    
    print_tree(tree)


@cli.command()
@click.argument("request")
@click.pass_context
def plan(ctx, request: str):
    """Create an implementation plan only."""
    config = ctx.obj["config"]
    
    print_header()
    
    from src.agents.planner import PlannerAgent
    
    llm = create_provider(config.get_llm_config())
    planner = PlannerAgent(llm_provider=llm)
    
    console.print(f"\n[bold]Creating plan for:[/bold] {request}\n")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Planning...", total=None)
        
        from src.agents.base import AgentMessage
        message = AgentMessage(
            sender="cli",
            recipient="planner",
            content=request,
        )
        
        response = planner.process_sync(message)
        progress.update(task, completed=True)
    
    if response.success:
        console.print("\n[bold green]Plan Created:[/bold green]\n")
        console.print(Panel(
            response.content,
            border_style="green"
        ))
    else:
        console.print(f"[red]Planning failed: {response.error}[/red]")


@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--tests", is_flag=True, help="Generate tests")
@click.option("--review", is_flag=True, help="Review the code")
@click.pass_context
def enhance(ctx, file_path: str, tests: bool, review: bool):
    """Enhance existing code (add tests or review)."""
    config = ctx.obj["config"]
    
    from src.tools.file_tools import FileTools
    from src.agents.base import AgentMessage
    
    ft = FileTools(config.workspace_dir)
    
    # Read the file
    content = ft.read_file(file_path)
    
    console.print(f"\n[bold]Enhancing:[/bold] {file_path}\n")
    
    if tests:
        from src.agents.tester import TesterAgent
        llm = create_provider(config.get_llm_config())
        tester = TesterAgent(llm_provider=llm, workspace_dir=str(config.workspace_dir))
        
        message = AgentMessage(
            sender="cli",
            recipient="tester",
            content=f"Generate tests for:\n{content}",
        )
        
        response = tester.process_sync(message)
        
        if response.success:
            console.print("\n[bold green]Generated Tests:[/bold green]\n")
            console.print(Panel(response.content, border_style="green"))
    
    if review:
        from src.agents.reviewer import ReviewerAgent
        llm = create_provider(config.get_llm_config())
        reviewer = ReviewerAgent(llm_provider=llm, workspace_dir=str(config.workspace_dir))
        
        message = AgentMessage(
            sender="cli",
            recipient="reviewer",
            content=f"Review this code:\n{content}",
        )
        
        response = reviewer.process_sync(message)
        
        if response.success:
            console.print("\n[bold green]Review:[/bold green]\n")
            console.print(Panel(response.content, border_style="yellow"))


@cli.command()
@click.option("--framework", type=click.Choice(["autogen", "crewai"]), help="Check specific framework")
@click.pass_context
def check(ctx, framework: str):
    """Check system requirements and configuration."""
    console.print("\n[bold]System Check[/bold]\n")
    
    checks = []
    
    # Python version
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(("Python", py_version, sys.version_info >= (3, 9)))
    
    # Config
    try:
        config = ctx.obj.get("config") or get_config()
        llm_config = config.get_llm_config()
        checks.append(("Config", f"Provider: {config.llm_provider}", True))
    except Exception as e:
        checks.append(("Config", str(e), False))
    
    # LLM Provider
    try:
        config = ctx.obj.get("config") or get_config()
        llm = create_provider(config.get_llm_config())
        healthy = llm.health_check()
        checks.append(("LLM Provider", "Connected" if healthy else "Not connected", healthy))
    except Exception as e:
        checks.append(("LLM Provider", str(e), False))
    
    # AutoGen
    try:
        import autogen
        checks.append(("AutoGen", autogen.__version__, True))
    except ImportError:
        checks.append(("AutoGen", "Not installed", False))
    
    # CrewAI
    if check_crewai_available():
        from crewai import __version__
        checks.append(("CrewAI", __version__, True))
    else:
        checks.append(("CrewAI", "Not installed", False))
    
    # Print results
    for name, value, status in checks:
        icon = "[green]✓[/green]" if status else "[red]✗[/red]"
        console.print(f"  {icon} {name}: {value}")
    
    console.print()


if __name__ == "__main__":
    cli(obj={})
