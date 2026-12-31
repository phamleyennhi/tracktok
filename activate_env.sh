#!/bin/bash

# Default values
ENV_NAME=tracktok # default environment name
ENV_MANAGER=conda

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --env-name)
            ENV_NAME="$2"
            shift 2
            ;;
        --env-manager)
            ENV_MANAGER="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: source $0 [OPTIONS]"
            echo ""
            echo "IMPORTANT: This script must be SOURCED, not executed directly!"
            echo "  Correct:   source ./activate_env.sh [OPTIONS]"
            echo "  Correct:   source activate_env.sh [OPTIONS]"
            echo "  Incorrect: ./activate_env.sh [OPTIONS]"
            echo "  Incorrect: bash activate_env.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --env-name NAME         Environment name to activate (default: tracktok)"
            echo "  --env-manager MANAGER   Environment manager to use: conda, mamba, micromamba (default: conda)"
            echo "  -h, --help              Show this help message"
            return 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            return 1
            ;;
    esac
done

# Function to activate environment based on manager
activate_environment() {
    local manager=$1
    local env_name=$2

    case $manager in
        conda)
            # Try to setup conda shell integration
            if command -v conda &> /dev/null; then
                __conda_setup="$('conda' 'shell.bash' 'hook' 2> /dev/null)"
                if [[ $? -eq 0 ]]; then
                    eval "$__conda_setup"
                else
                    # Fallback: try to find and source conda.sh
                    CONDA_BASE=$(conda info --base 2>/dev/null)
                    CONDA_SH_PATHS=(
                        "$CONDA_BASE/etc/profile.d/conda.sh"
                        "$HOME/miniconda3/etc/profile.d/conda.sh"
                        "$HOME/anaconda3/etc/profile.d/conda.sh"
                        "/opt/conda/etc/profile.d/conda.sh"
                        "/usr/local/miniconda3/etc/profile.d/conda.sh"
                        "/usr/local/anaconda3/etc/profile.d/conda.sh"
                    )

                    for conda_sh in "${CONDA_SH_PATHS[@]}"; do
                        if [[ -f "$conda_sh" ]]; then
                            echo "Sourcing conda from: $conda_sh"
                            source "$conda_sh"
                            break
                        fi
                    done
                fi
                conda activate $env_name
            else
                echo "Error: conda not found"
                return 1
            fi
            ;;
        mamba)
            if command -v mamba &> /dev/null; then
                # Mamba uses conda's shell integration
                __conda_setup="$('conda' 'shell.bash' 'hook' 2> /dev/null)"
                if [[ $? -eq 0 ]]; then
                    eval "$__conda_setup"
                fi
                mamba activate $env_name
            else
                echo "Error: mamba not found"
                return 1
            fi
            ;;
        micromamba)
            if command -v micromamba &> /dev/null; then
                eval "$(micromamba shell hook --shell bash)"
                micromamba activate $env_name
            else
                echo "Error: micromamba not found"
                return 1
            fi
            ;;
        *)
            echo "Error: Unsupported environment manager: $manager"
            echo "Supported managers: conda, mamba, micromamba"
            return 1
            ;;
    esac
}

echo "Activating environment '$ENV_NAME' using $ENV_MANAGER..."
activate_environment $ENV_MANAGER $ENV_NAME

if [[ $? -eq 0 ]]; then
    echo "Successfully activated environment: $ENV_NAME"

    # Get the actual path of the conda environment and fix PATH if needed
    if [[ "$ENV_MANAGER" == "conda" ]] || [[ "$ENV_MANAGER" == "mamba" ]]; then
        ENV_PATH=$(conda info --envs | grep "^$ENV_NAME " | awk '{print $NF}')
        if [[ -n "$ENV_PATH" && -d "$ENV_PATH/bin" ]]; then
            # Check if the environment's bin directory is actually in PATH
            if [[ ":$PATH:" != *":$ENV_PATH/bin:"* ]]; then
                echo "Adding $ENV_PATH/bin to PATH"
                export PATH="$ENV_PATH/bin:$PATH"
            fi

            # Verify python is available
            if command -v python &> /dev/null; then
                echo "Python is available: $(python --version 2>&1)"
            else
                echo "Warning: python command not found even after PATH adjustment"
            fi
        else
            echo "Warning: Could not find environment path or bin directory for $ENV_NAME"
        fi
    fi
else
    echo "Failed to activate environment: $ENV_NAME"
    return 1
fi
