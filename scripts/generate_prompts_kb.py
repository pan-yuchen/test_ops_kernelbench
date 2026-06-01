#!/usr/bin/env python3
"""Generate prompt files for KernelBench problems."""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# Add KernelBench to path
KERNELBENCH_ROOT = REPO_ROOT.parent / "KernelBench"
sys.path.insert(0, str(KERNELBENCH_ROOT / "src"))


def load_template(template_path: Path) -> str:
    """Load prompt template from file."""
    with open(template_path, "r") as f:
        return f.read()


def generate_prompts_for_level(
    level: int,
    output_dir: Path,
    template_path: Path,
    backend: str = "triton",
    problems: list[int] | None = None,
    force: bool = False,
) -> None:
    """Generate prompt files for all problems in a level.

    Args:
        level: KernelBench level (1-4)
        output_dir: Output directory for prompt files
        template_path: Path to prompt template
        problems: Optional list of specific problem IDs to generate
        force: Overwrite existing files
    """
    if level not in [1, 2, 3, 4]:
        raise ValueError(f"Invalid level: {level}. Must be 1-4")

    try:
        from kernelbench.dataset import construct_kernelbench_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"KernelBench is required at {KERNELBENCH_ROOT}. "
            "Clone/install KernelBench before generating prompts."
        ) from exc

    # Load dataset
    dataset = construct_kernelbench_dataset(
        level=level,
        source="local",
    )

    # Get all problem IDs
    all_problem_ids = dataset.get_problem_ids()

    # Filter to specific problems if specified
    if problems:
        problem_ids = [pid for pid in all_problem_ids if pid in problems]
    else:
        problem_ids = all_problem_ids

    # Load template
    template = load_template(template_path)

    # Create output directory
    dataset_output_dir = output_dir / f"level{level}"
    dataset_output_dir.mkdir(parents=True, exist_ok=True)

    # Generate ops_list.txt
    ops_list_path = dataset_output_dir / "problems_list.txt"
    with open(ops_list_path, "w") as f:
        for pid in sorted(problem_ids):
            f.write(f"{pid}\n")
    print(f"Generated {ops_list_path} ({len(problem_ids)} problems)")

    # Generate prompt for each problem
    generated = 0
    skipped = 0

    for problem_id in problem_ids:
        problem = dataset.get_problem_by_id(problem_id)
        problem_name = problem.name

        # Output file path
        prompt_path = dataset_output_dir / f"problem_{problem_id}.md"

        # Skip if exists and not force
        if prompt_path.exists() and not force:
            skipped += 1
            continue

        # Get problem info
        ref_arch = problem.code

        # Render prompt
        prompt = template
        prompt = prompt.replace("{{PROBLEM_ID}}", str(problem_id))
        prompt = prompt.replace("{{PROBLEM_NAME}}", problem_name)
        prompt = prompt.replace("{{REFERENCE_CODE}}", ref_arch)
        prompt = prompt.replace("{{LEVEL}}", str(level))
        prompt = prompt.replace("{{BACKEND}}", backend)

        # Write prompt file
        with open(prompt_path, "w") as f:
            f.write(prompt)

        generated += 1

    print(f"Generated {generated} prompts, skipped {skipped} existing")


def main():
    parser = argparse.ArgumentParser(description="Generate prompt files for KernelBench problems")
    parser.add_argument(
        "--level", "-l",
        type=int,
        choices=[1, 2, 3, 4],
        default=1,
        help="Level to generate prompts for (default: 1)"
    )
    parser.add_argument(
        "-p", "--problems",
        type=str,
        default=None,
        help="Specific problem ID(s), comma-separated (e.g., 1,2,3)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "prompts_kb",
        help="Output directory for prompts (default: prompts_kb/)"
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=REPO_ROOT / "templates" / "kernelbench_problem.md",
        help="Path to prompt template"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Overwrite existing prompt files"
    )
    parser.add_argument(
        "--backend", "-b",
        type=str,
        default="triton",
        choices=["triton", "cuda"],
        help="Backend for kernel generation (default: triton)"
    )

    args = parser.parse_args()

    # Parse problems
    problem_ids = None
    if args.problems:
        problem_ids = [int(p.strip()) for p in args.problems.split(",")]

    # Generate prompts
    generate_prompts_for_level(
        level=args.level,
        output_dir=args.output_dir,
        template_path=args.template,
        backend=args.backend,
        problems=problem_ids,
        force=args.force,
    )


if __name__ == "__main__":
    main()
