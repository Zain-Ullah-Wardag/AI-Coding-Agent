# AI Coding Agent

A local AI-powered coding assistant that behaves like a simplified AI coding agent (Codex, Cursor, Claude Code). This system understands coding requests, inspects projects, generates and modifies code, creates modular files, executes programs, detects errors, and iteratively debugs.

## Features

- **Multi-Agent Architecture**: Planner, Coder, File Manager, Tester, Debugger, and Reviewer agents
- **Code Generation**: Generate complete code from natural-language requirements
- **File Management**: Create, read, update, and organize files and folders
- **Modular Development**: Split applications into logical modules
- **Project Understanding**: Inspect existing files and use project context
- **Code Correction**: Identify syntax, structural and logical problems
- **Debugging**: Run code, capture errors, diagnose and fix issues
- **Testing**: Create and run basic tests

## Architecture

```
USER REQUEST → PLANNER → CODER → FILE MANAGER → TESTER → DEBUGGER → REVIEWER → COMPLETED
```

## Technology Stack

- **LLM**: OpenAI API / Ollama (Qwen, Llama, DeepSeek)
- **Agent Framework**: AutoGen + CrewAI
- **Language**: Python 3.9+
- **Interface**: CLI with rich terminal output

## Installation

```bash
# Clone repository
cd AI-Coding-Agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys or Ollama settings
```

## Configuration

Edit `.env` file:

```env
# LLM Provider: openai, ollama, or auto
LLM_PROVIDER=ollama

# OpenAI Configuration
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-4

# Ollama Configuration (for local models)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# Project settings
WORKSPACE_DIR=./workspace
SANDBOX_MODE=true
```

## Usage

### CLI Mode

```bash
# Start interactive session
python -m src.main cli

# Execute specific request
python -m src.main run "Create a FastAPI todo application"

# Inspect existing project
python -m src.main inspect ./my-project

# Run with specific LLM provider
python -m src.main --provider openai run "Create a REST API"
```

### Interactive Mode

```bash
python -m src.main interactive
```

## Project Structure

```
AI-Coding-Agent/
├── src/
│   ├── __init__.py
│   ├── main.py                 # CLI entry point
│   ├── config.py               # Configuration management
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py             # Base agent class
│   │   ├── planner.py          # Planner agent
│   │   ├── coder.py            # Coder agent
│   │   ├── file_manager.py      # File manager agent
│   │   ├── tester.py           # Tester agent
│   │   ├── debugger.py         # Debugger agent
│   │   └── reviewer.py          # Reviewer agent
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── provider.py         # LLM provider abstraction
│   │   ├── openai_provider.py  # OpenAI implementation
│   │   └── ollama_provider.py  # Ollama implementation
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── file_tools.py       # File system operations
│   │   ├── terminal_tools.py   # Terminal execution
│   │   └── git_tools.py        # Git operations
│   ├── workflow/
│   │   ├── __init__.py
│   │   ├── orchestrator.py     # Main workflow orchestrator
│   │   └── autogen_workflow.py # AutoGen implementation
│   │   └── crewai_workflow.py  # CrewAI implementation
│   └── utils/
│       ├── __init__.py
│       ├── logger.py           # Logging utilities
│       └── sandbox.py          # Sandboxed execution
├── tests/
│   ├── test_agents.py
│   ├── test_tools.py
│   └── test_workflow.py
├── workspace/                  # Default workspace directory
├── requirements.txt
├── .env.example
└── README.md
```

## Demo: Create FastAPI Employee API

```bash
python -m src.main run "Create a Python FastAPI employee-management application with CRUD operations, SQLite database, validation and tests."
```

This will create:
```
employee_api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── models.py
│   ├── schemas.py
│   ├── database.py
│   └── routes/
│       └── employees.py
├── tests/
│   └── test_employees.py
├── requirements.txt
└── README.md
```

## Safety

- **Sandboxed Execution**: Terminal commands run in isolated environment
- **Destructive Operations**: Require explicit user approval
- **Rate Limiting**: Prevent excessive API calls
- **Timeout Protection**: Commands have configurable timeouts

## License

MIT
