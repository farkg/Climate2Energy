#!/bin/bash
set -e

echo "Running environment creation from: $(pwd)"

# 1. Load Cluster Python Modules
module purge
module load stack/2024-06  
module load python/3.11.6  

# 2. Define the VENV target folder in HOME using the $HOME variable
# This keeps it safe from deletion and structurally organized
VENV_PATH="$HOME/venvs/CESM2energy"

echo "Creating the Python environment inside your safe Home directory..."
python3 -m venv "$VENV_PATH"

# 3. Activate and install
source "$VENV_PATH/bin/activate"

echo "Upgrading pip tools..."
pip install --upgrade pip setuptools wheel

echo "Installing heavy climate and geospatial libraries..."
pip install \
    "numpy>=1.15.0" \
    "pandas>=1.0,<1.1" \
    "xarray>=0.16,<0.17" \
    "scipy>=1.1.0" \
    "seaborn>=0.9.0" \
    "dask>=2.8" \
    "distributed>=2.8" \
    "joblib>=0.12" \
    "pvlib-python>=0.6.3" \
    "ephem>=3.7.6.0" \
    cython netcdf4 nc-time-axis bias_correction tqdm salem geopandas rasterio

pip install "basemap>=1.1.0"
pip install --no-deps git+https://github.com/renewables-ninja/gsee.git

echo "Environment successfully built!"