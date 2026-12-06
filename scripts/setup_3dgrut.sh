#!/usr/bin/env bash
# Install NVIDIA 3DGRUT (3DGUT Gaussian splatting trainer, NuRec USDZ export) into third_party/3dgrut/.venv.
#
#   bash scripts/setup_3dgrut.sh            # clone (pinned commit) + install, ~10 min
#
# Uses the system CUDA toolkit (CUDA_HOME, default /usr/local/cuda-11.8; 3DGRUT supports 11.8 / 12.4 / 12.6 / 12.8)
# and builds the CUDA code for TORCH_CUDA_ARCH_LIST only (default 8.9 = RTX 4090). Needs uv
# (curl -LsSf https://astral.sh/uv/install.sh | sh). The venv is separate from the conda envs: run it outside any
# conda env (this script unsets CONDA_PREFIX for the installer).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="$ROOT/third_party/3dgrut"
COMMIT="dfd3d54c8c612003fb7948443edf7778f2bcd5ec"   # tested 2026-12-05 (blue_wall aerial baseline)
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
ARCH="${TORCH_CUDA_ARCH_LIST:-8.9}"

if [ ! -d "$DIR/.git" ]; then
    git clone --recursive https://github.com/nv-tlabs/3dgrut.git "$DIR"
fi
git -C "$DIR" checkout -q "$COMMIT"
git -C "$DIR" submodule update --init --recursive

cd "$DIR"
if [ ! -x .venv/bin/python ]; then
    env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV TORCH_CUDA_ARCH_LIST="$ARCH" CUDA_HOME="$CUDA_HOME" \
        PATH="$CUDA_HOME/bin:$PATH" ./install_env_uv.sh 3dgrut
fi
# nvidia-ncore 20.x dropped CameraModel.from_parameters, which the COLMAP loader of this commit calls
# (pyproject only asks for >=19.0.0)
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install "nvidia-ncore==19.9.3"
python -c "import ncore.sensors as s, torch; assert hasattr(s.CameraModel, 'from_parameters'); \
print('3dgrut ready, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
