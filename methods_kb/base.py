#!/usr/bin/env python3
"""Base method class for KernelBench agent."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MethodResult:
    """Result from a method execution."""
    code: str | None
    passed: bool = False
    speedup: float | None = None
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseMethod(ABC):
    """Base class for agent methods."""

    name: str = "base"

    @abstractmethod
    def launch(
        self,
        problem_id: int,
        prompt_path: Path,
        workspace_dir: Path,
        gpu_id: int,
        config: dict,
    ) -> Any:
        """Launch the agent for a problem.

        Args:
            problem_id: Problem ID to generate kernel for
            prompt_path: Path to the problem's prompt file
            workspace_dir: Working directory for this problem
            gpu_id: GPU ID for execution
            config: Configuration dict

        Returns:
            Handle containing process and file references
        """
        pass

    @abstractmethod
    def finish(
        self,
        problem_id: int,
        handle: Any,
        workspace_dir: Path,
        config: dict,
    ) -> MethodResult:
        """Extract results from completed execution.

        Args:
            problem_id: Problem ID
            handle: Handle from launch()
            workspace_dir: Working directory
            config: Configuration dict

        Returns:
            MethodResult with generated code and metadata
        """
        pass

    def get_process(self, handle: Any):
        """Get the subprocess.Popen object from handle."""
        raise NotImplementedError

    def get_timeout(self, config: dict) -> int:
        """Get timeout in seconds for this method."""
        return config.get("timeout", 600)