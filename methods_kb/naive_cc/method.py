#!/usr/bin/env python3
"""Naive LLM method - single call per problem."""

import json
import logging
import os
import subprocess
import sys
import re
from pathlib import Path
from threading import Thread

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from ..base import BaseMethod, MethodResult

logger = logging.getLogger(__name__)

METHOD_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = METHOD_DIR.parent.parent


class KernelBenchNaiveCC(BaseMethod):
    """Naive method - calls LLM once per problem."""

    name = "naive_cc"

    def launch(
        self,
        problem_id: int,
        prompt_path: Path,
        workspace_dir: Path,
        gpu_id: int,
        config: dict,
    ):
        """Launch LLM for a single problem.

        Args:
            problem_id: Problem ID to generate kernel for
            prompt_path: Path to the problem's prompt file
            workspace_dir: Working directory for this problem
            gpu_id: GPU ID for execution
            config: Configuration dict

        Returns:
            Handle dict containing process and file references
        """
        workspace_dir.mkdir(parents=True, exist_ok=True)

        # Read prompt
        with open(prompt_path) as f:
            prompt = f.read()

        # Add GPU info to prompt
        prompt = prompt.replace("{{GPU_ID}}", str(gpu_id))

        # Check if using OpenAI-compatible API (e.g., Kingsoft Cloud)
        provider = config.get("agent", {}).get("provider", "claude")

        if provider == "openai":
            # Use OpenAI-compatible API (Kingsoft Cloud)
            self._call_openai(prompt, workspace_dir, config)
            # Return completed handle
            return {
                "proc": None,
                "workspace_dir": workspace_dir,
                "problem_id": problem_id,
                "completed": True,
            }
        else:
            # Use Claude Code CLI
            return self._call_claude(prompt, workspace_dir, config, problem_id)

    def _call_openai(self, prompt: str, workspace_dir: Path, config: dict):
        """Call OpenAI-compatible API."""
        agent_config = config.get("agent", {})
        api_key = agent_config.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        base_url = agent_config.get("base_url", "https://api.openai.com/v1")
        model = agent_config.get("model", "gpt-4")
        max_tokens = agent_config.get("max_tokens", 16384)

        if not api_key:
            raise ValueError("OpenAI API key not configured. Set OPENAI_API_KEY or agent.api_key")

        client = OpenAI(api_key=api_key, base_url=base_url)

        output_path = workspace_dir / "cc_output.jsonl"

        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )

            content = response.choices[0].message.content

            # Save as JSONL format similar to Claude Code output
            with open(output_path, "w") as f:
                f.write(json.dumps({"type": "message", "content": content}) + "\n")

            logger.info(f"Called OpenAI API for problem")

        except Exception as e:
            with open(workspace_dir / "cc_error.log", "w") as f:
                f.write(str(e))
            raise

    def _call_claude(self, prompt: str, workspace_dir: Path, config: dict, problem_id: int):
        """Call Claude Code CLI."""
        # Environment
        env = os.environ.copy()
        env.pop("CLAUDECODE", None)
        env["IS_SANDBOX"] = "1"

        # Build command
        agent_config = config.get("agent", {})
        claude_bin = agent_config.get("bin", "claude")
        budget = agent_config.get("budget")

        cmd = [
            claude_bin,
            "-p", prompt,
            "--dangerously-skip-permissions",
            "--output-format", "stream-json",
            "--verbose",
        ]

        if budget:
            cmd.extend(["--max-budget-usd", str(budget)])

        stdout_path = workspace_dir / "cc_output.jsonl"
        stdout_file = open(stdout_path, "w")
        stderr_file = open(workspace_dir / "cc_error.log", "w")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(workspace_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
            )
        except Exception:
            stdout_file.close()
            stderr_file.close()
            raise

        logger.info(f"Launched naive CC for problem {problem_id} (GPU={0})")

        return {
            "proc": proc,
            "workspace_dir": workspace_dir,
            "stdout_file": stdout_file,
            "stderr_file": stderr_file,
            "problem_id": problem_id,
        }

    def finish(
        self,
        problem_id: int,
        handle: dict,
        workspace_dir: Path,
        config: dict,
    ) -> MethodResult:
        """Extract code from LLM output.

        Args:
            problem_id: Problem ID
            handle: Handle from launch()
            workspace_dir: Working directory
            config: Configuration dict

        Returns:
            MethodResult with generated code
        """
        # Check if completed synchronously (OpenAI call)
        if handle.get("completed"):
            output_path = workspace_dir / "cc_output.jsonl"
        else:
            # For async Claude Code, close file handles first
            stdout_file = handle.get("stdout_file")
            stderr_file = handle.get("stderr_file")
            try:
                if stdout_file and not stdout_file.closed:
                    stdout_file.close()
            except Exception:
                pass
            try:
                if stderr_file and not stderr_file.closed:
                    stderr_file.close()
            except Exception:
                pass
            output_path = workspace_dir / "cc_output.jsonl"

        # Try to extract code from output
        if output_path.exists():
            code = self._extract_code_from_output(output_path)
            if code:
                # Save kernel
                kernel_path = workspace_dir / "kernel.py"
                kernel_path.write_text(code)
                return MethodResult(
                    code=code,
                    passed=False,
                    metadata={"method": "naive_cc", "problem_id": problem_id},
                )

        # Try to find existing kernel
        kernel_path = workspace_dir / "kernel.py"
        if kernel_path.exists():
            code = kernel_path.read_text()
            return MethodResult(
                code=code,
                passed=False,
                metadata={"method": "naive_cc", "problem_id": problem_id},
            )

        return MethodResult(
            code=None,
            passed=False,
            metadata={"method": "naive_cc", "problem_id": problem_id},
        )

    def _extract_code_from_output(self, output_path: Path) -> str | None:
        """Extract code from LLM JSONL output.

        Args:
            output_path: Path to output.jsonl

        Returns:
            Extracted code or None
        """
        try:
            with open(output_path) as f:
                content = f.read()

            # Try to parse as JSONL
            for line in content.strip().split("\n"):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    text = data.get("content", "")
                    if isinstance(text, str):
                        # Check for python code blocks
                        match = re.search(r"```(?:python|py)?\n(.*?)```", text, re.DOTALL)
                        if match:
                            return match.group(1).strip()
                        # Also check for direct code
                        if "def " in text and ("class " in text or "import " in text):
                            return text
                except json.JSONDecodeError:
                    continue

        except Exception as e:
            logger.warning(f"Failed to extract code: {e}")

        return None

    def get_process(self, handle: dict) -> subprocess.Popen:
        """Get the subprocess.Popen object from handle."""
        return handle.get("proc")

    def get_timeout(self, config: dict) -> int:
        """Get timeout in seconds."""
        agent_config = config.get("agent", {})
        return agent_config.get("cc_timeout", 1800)
