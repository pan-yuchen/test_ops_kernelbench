#!/bin/bash
# One-click script to test operators with KernelBench agent benchmark
#
# Usage:
#   ./test_ops_kb.sh -l 1                        # Test entire level 1
#   ./test_ops_kb.sh -l 1 --skip-gen             # Skip prompt generation
#   ./test_ops_kb.sh -l 1 -p 1                   # Test single problem
#   ./test_ops_kb.sh -l 1 --skip-verify          # Skip verification (only generate)
#   ./test_ops_kb.sh -l 1 --max-optimize-calls 5 # Use iterative optimizer with 5 iterations
#   ./test_ops_kb.sh -l 2 -m iterative_optimizer # Use iterative optimizer method

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Activate KernelBench venv for correct Python/torch environment
KERNELBENCH_VENV="$(cd "$REPO_ROOT/../KernelBench/.venv" 2>/dev/null && pwd)"
if [[ -f "$KERNELBENCH_VENV/bin/activate" ]]; then
    source "$KERNELBENCH_VENV/bin/activate"
fi

# Default values
LEVEL="1"
METHOD="naive_cc"
BACKEND="triton"
DEVICE_COUNT=1
TIMEOUT=600
SKIP_GEN=false
SKIP_VERIFY=false
VERBOSE=""
MAX_OPTIMIZE_CALLS=""
TARGET_SPEEDUP=""
PROBLEMS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -l|--level)
            LEVEL="$2"
            shift 2
            ;;
        -m|--method)
            METHOD="$2"
            shift 2
            ;;
        -b|--backend)
            BACKEND="$2"
            shift 2
            ;;
        -d|--device-count)
            DEVICE_COUNT="$2"
            shift 2
            ;;
        --timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        --max-optimize-calls)
            MAX_OPTIMIZE_CALLS="$2"
            shift 2
            ;;
        --target-speedup)
            TARGET_SPEEDUP="$2"
            shift 2
            ;;
        --skip-gen)
            SKIP_GEN=true
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY=true
            shift
            ;;
        -p|--problem)
            PROBLEMS="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE="-v"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  -l, --level              Level to test (default: 1)"
            echo "  -m, --method             Agent method (default: naive_cc)"
            echo "                          Available: naive_cc, iterative_optimizer"
            echo "  -b, --backend            Backend to use (default: triton)"
            echo "  -d, --device-count       Number of GPUs (default: 1)"
            echo "  --timeout                Timeout per problem in seconds (default: 600)"
            echo "  --max-optimize-calls     Max CC calls for iterative_optimizer (default: 10)"
            echo "  --target-speedup         Target speedup for iterative_optimizer (default: 1.0)"
            echo "  -p, --problem            Specific problem ID(s), comma-separated"
            echo "  --skip-gen               Skip prompt generation step"
            echo "  --skip-verify            Skip verification step (only generate)"
            echo "  -v, --verbose            Enable verbose output"
            echo "  -h, --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 -l 1                           # Test entire level 1"
            echo "  $0 -l 1 -p 1                      # Test problem 1 only"
            echo "  $0 -l 1 -p 1,2,3                  # Test problems 1,2,3"
            echo "  $0 -l 1 --skip-gen                # Skip regenerating prompts"
            echo "  $0 -l 1 -m iterative_optimizer -p 1  # Use iterative optimizer"
            echo "  $0 -l 1 -m iterative_optimizer --max-optimize-calls 5  # Limit iterations"
            exit 0
            ;;
        -*)
            echo "Unknown option: $1"
            exit 1
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

echo "=================================================="
echo "KernelBench Agent Benchmark"
echo "Level: $LEVEL"
echo "Method: $METHOD"
echo "Backend: $BACKEND"
echo "Device Count: $DEVICE_COUNT"
echo "================================================="

# Step 1: Generate prompts
if [[ "$SKIP_GEN" == "false" ]]; then
    echo ""
    echo "[Step 1/3] Generating prompts..."
    if [[ -n "$PROBLEMS" ]]; then
        python scripts/generate_prompts_kb.py --level "$LEVEL" --backend "$BACKEND" --problems "$PROBLEMS" --force
    else
        python scripts/generate_prompts_kb.py --level "$LEVEL" --backend "$BACKEND" --force
    fi
else
    echo ""
    echo "[Step 1/3] Skipping prompt generation (--skip-gen)"
fi

# Step 2: Run agent
echo ""
echo "[Step 2/3] Running agent to generate kernels..."

# Build run.py command as an array
RUN_ARGS=(--level "$LEVEL" --method "$METHOD" --backend "$BACKEND")
if [[ -n "$PROBLEMS" ]]; then
    RUN_ARGS+=(--problem "$PROBLEMS")
fi
if [[ -n "$VERBOSE" ]]; then
    RUN_ARGS+=($VERBOSE)
fi
if [[ -n "$MAX_OPTIMIZE_CALLS" ]]; then
    RUN_ARGS+=(--max-optimize-calls "$MAX_OPTIMIZE_CALLS")
fi
if [[ -n "$TARGET_SPEEDUP" ]]; then
    RUN_ARGS+=(--target-speedup "$TARGET_SPEEDUP")
fi

python scripts/run_kb.py "${RUN_ARGS[@]}"

# Get the latest run directory
LATEST_RUN=$(ls -td runs/${METHOD}_kb_${LEVEL}_* 2>/dev/null | head -1)
if [[ -z "$LATEST_RUN" ]]; then
    echo "Error: No run directory found"
    exit 1
fi
RUN_NAME=$(basename "$LATEST_RUN")

echo ""
echo "Run completed: $RUN_NAME"

# Step 3: Verify
if [[ "$SKIP_VERIFY" == "false" ]]; then
    echo ""
    echo "[Step 3/3] Verifying generated kernels..."
    python scripts/verify_kb.py --run "$RUN_NAME" --device-count "$DEVICE_COUNT" --timeout "$TIMEOUT" $VERBOSE
else
    echo ""
    echo "[Step 3/3] Skipping verification (--skip-verify)"
fi

echo ""
echo "=================================================="
echo "Done! Results in: runs/$RUN_NAME/"
echo "=================================================="
