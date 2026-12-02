#!/usr/bin/env bash
# Rebuild the CARLA 0.9.10 / RTX 4090 runtime in a new Conda environment.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:-v2xverse}
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda run -n "$name" true >/dev/null 2>&1; then
    echo "Conda environment already exists: $name. Supply a new name to rebuild." >&2
    exit 1
fi
conda create -y -n "$name" --override-channels -c conda-forge python=3.7.12 pip=24 cudatoolkit=11.3.1
conda activate "$name"

python -m pip install setuptools==59.8.0 cmake==3.22.1 patchelf==0.19.3.0
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu113 \
    torch==1.10.1+cu113 torchvision==0.11.2+cu113
python -m pip install numpy==1.18.3 cython==0.29.37 networkx==2.2 py-trees==0.8.3 \
    carla-birdeye-view==1.1.1 pygame ephem dictor shapely==1.8.5.post1 scipy==1.7.3 \
    scikit-image==0.19.3 h5py einops pyquaternion tensorboardX==2.6.2.2 protobuf==3.20.3 \
    matplotlib icecream pyyaml tqdm tabulate open3d==0.17.0 psutil \
    efficientnet-pytorch==0.7.0 ./vendor/pypcd ./vendor/spconv-v1.2.1/dist/spconv-1.2.1-cp37-cp37m-linux_x86_64.whl

python - <<'PY'
from pathlib import Path
import site
import zipfile
root = Path.cwd()
packages = Path(site.getsitepackages()[0])
egg = next(root.glob('carla/PythonAPI/carla/dist/*py3.7*.egg'))
with zipfile.ZipFile(egg) as archive:
    archive.extractall(packages / egg.name)
paths = [packages / egg.name, root, root / 'carla/PythonAPI/carla',
         root / 'simulation/leaderboard', root / 'simulation/leaderboard/team_code',
         root / 'simulation/scenario_runner']
(packages / 'v2xverse-local.pth').write_text('\n'.join(map(str, paths)) + '\n')
PY
# The inherited binary wheel was linked against the original machine's directories.
spconv_dir="$CONDA_PREFIX/lib/python3.7/site-packages/spconv"
for lib in "$spconv_dir"/{libspconv.so,libcuhash.so,spconv_utils.*.so}; do
    patchelf --set-rpath '$ORIGIN:$ORIGIN/../torch/lib:$ORIGIN/../../..' "$lib"
done
mkdir -p external_paths
ln -sfnT ../carla external_paths/carla_root
ln -sfnT ../dataset external_paths/data_root
python -c 'import carla, torch; from spconv.utils import VoxelGeneratorV2; from opencood.utils import box_overlaps; print(torch.__version__, torch.cuda.get_device_name())'
