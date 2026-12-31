#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"

# Default values
ENV_NAME=tracktok
PYTHON_VERSION=3.13
CUDA_VERSION=12.4
PYTORCH_VERSION=2.6.0
INSTALL_NIGHTLY=false
INSTALL_PYTORCH_TEST=false
ENV_MANAGER=conda
PIP_TIMEOUT=100
PIP_RETRIES=3

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --env-name)
            ENV_NAME="$2"
            shift 2
            ;;
        --python-version)
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --cuda-version)
            CUDA_VERSION="$2"
            shift 2
            ;;
        --pytorch-version)
            PYTORCH_VERSION="$2"
            shift 2
            ;;
        --pytorch-nightly)
            INSTALL_NIGHTLY=true
            shift
            ;;
        --pytorch-test)
            INSTALL_PYTORCH_TEST=true
            shift
            ;;
        --env-manager)
            ENV_MANAGER="$2"
            shift 2
            ;;
        --pip-timeout)
            PIP_TIMEOUT="$2"
            shift 2
            ;;
        --pip-retries)
            PIP_RETRIES="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo "Options:"
            echo "  --env-name NAME             Environment name to use (default: tracktok)"
            echo "  --python-version VERSION    Python version to use (default: 3.13)"
            echo "  --cuda-version VERSION      CUDA version to use (default: 12.4)"
            echo "  --pytorch-version VERSION   PyTorch version to use (default: 2.6.0; empty installs latest)"
            echo "  --env-manager MANAGER       Environment manager to use: conda, mamba, micromamba (default: conda)"
            echo "  --pip-timeout SECONDS       Pip download timeout in seconds (default: 100)"
            echo "  --pip-retries COUNT         Pip download resume retry count (default: 3)"
            echo "  --pytorch-nightly           Install nightly PyTorch version with --pre flag"
            echo "  --pytorch-test              Install test PyTorch version from test index"
            echo "  -h, --help                  Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate flag combinations
if [ "$INSTALL_NIGHTLY" = true ] && [ "$INSTALL_PYTORCH_TEST" = true ]; then
    echo "Error: Cannot set both --pytorch-nightly and --pytorch-test flags at the same time"
    exit 1
fi

# Convert CUDA version to PyTorch wheel format (e.g., 12.9 -> cu129, 11.8 -> cu118)
CUDA_WHEEL_VERSION=$(echo $CUDA_VERSION | sed 's/\.//')
if [[ ${#CUDA_WHEEL_VERSION} -eq 2 ]]; then
    CUDA_WHEEL_VERSION="${CUDA_WHEEL_VERSION}0"
fi

# Set PyTorch index URL based on flags
if [ "$INSTALL_NIGHTLY" = true ]; then
    PYTORCH_INDEX_URL="https://download.pytorch.org/whl/nightly/cu${CUDA_WHEEL_VERSION}"
    PYTORCH_PRE_FLAG="--pre"
    echo "Using nightly PyTorch builds"
elif [ "$INSTALL_PYTORCH_TEST" = true ]; then
    PYTORCH_INDEX_URL="https://download.pytorch.org/whl/test/cu${CUDA_WHEEL_VERSION}"
    PYTORCH_PRE_FLAG=""
    echo "Using test PyTorch builds"
else
    PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu${CUDA_WHEEL_VERSION}"
    PYTORCH_PRE_FLAG=""
fi

echo "Creating environment '$ENV_NAME' with Python $PYTHON_VERSION and CUDA $CUDA_VERSION using $ENV_MANAGER"
echo "PyTorch index URL: $PYTORCH_INDEX_URL"
echo "Pip settings: timeout=${PIP_TIMEOUT}s, resume-retries=${PIP_RETRIES}"

# Set pip options
PIP_OPTIONS="--timeout $PIP_TIMEOUT --resume-retries $PIP_RETRIES"

# Validate environment manager
if ! command -v $ENV_MANAGER &> /dev/null; then
    echo "Error: $ENV_MANAGER command not found. Please install $ENV_MANAGER first."
    exit 1
fi

case $ENV_MANAGER in
    conda|mamba|micromamba)
        ;;
    *)
        echo "Error: Unsupported environment manager: $ENV_MANAGER"
        echo "Supported managers: conda, mamba, micromamba"
        exit 1
        ;;
esac

# Function to install conda packages
install_conda_packages() {
    echo "Installing CUDA toolkit..."
    $ENV_MANAGER install ${1:+-n $1} -c nvidia cuda-toolkit=$CUDA_VERSION -y
}

# Function to install pip packages
install_pip_packages() {
    local pip_cmd="python -m pip install $PIP_OPTIONS"

    if [[ -n "$1" ]]; then
        # Use run command for specific environment
        pip_cmd="$ENV_MANAGER run -n $1 $pip_cmd"
    fi

    echo "Installing PyTorch and torchvision..."
    # Set torch package name based on version specification
    if [[ -n "$PYTORCH_VERSION" ]]; then
        TORCH_PACKAGE="torch==$PYTORCH_VERSION"
    else
        TORCH_PACKAGE="torch"
    fi
    local torchvision_package=torchvision
    if [[ "$PYTORCH_VERSION" == 2.6.0 ]]; then
        torchvision_package=torchvision==0.21.0
    fi
    $pip_cmd $PYTORCH_PRE_FLAG "$TORCH_PACKAGE" "$torchvision_package" --index-url "$PYTORCH_INDEX_URL"

    echo "Installing main requirements (excluding torch-dependent packages)..."
    $pip_cmd -r requirements.txt --extra-index-url $PYTORCH_INDEX_URL
}

# Create the environment
echo "Creating environment..."
$ENV_MANAGER create -n $ENV_NAME python=$PYTHON_VERSION -y

# Try to activate environment using activate_env.sh
echo "Activating environment using activate_env.sh..."
if ! source ./activate_env.sh --env-name "$ENV_NAME" --env-manager "$ENV_MANAGER"; then
    echo "Failed to activate environment. Using fallback installation method..."
    # Fallback: install packages using run commands
    install_conda_packages $ENV_NAME
    install_pip_packages $ENV_NAME
else
    # Environment successfully activated, install normally
    install_conda_packages
    install_pip_packages
fi

echo "Environment setup complete!"
echo "To activate the environment in future sessions, run:"
echo "  source ./activate_env.sh --env-name $ENV_NAME --env-manager $ENV_MANAGER"
