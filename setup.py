"""
Setup configuration for AI Coding Agent.
"""

from setuptools import setup, find_packages

setup(
    name="ai-coding-agent",
    version="1.0.0",
    description="Local AI-powered coding assistant using AutoGen, CrewAI, and Local LLMs",
    author="AI Coding Agent Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "python-dotenv>=1.0.0",
        "pydantic>=2.5.0",
        "pydantic-settings>=2.1.0",
        "rich>=13.7.0",
        "click>=8.1.7",
        "typer>=0.9.0",
        "httpx>=0.26.0",
        "pytest>=7.4.0",
        "pytest-asyncio>=0.23.0",
    ],
    extras_require={
        "openai": ["openai>=1.12.0"],
        "autogen": ["autogen-agentchat>=0.4.0"],
        "crewai": ["crewai>=0.80.0"],
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ai-coding-agent=src.main:cli",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
