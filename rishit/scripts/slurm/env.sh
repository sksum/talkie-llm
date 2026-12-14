# Shared settings: keep everything large on /scratch, since /home is limited to 50 GB.
export HF_HOME=$SCRATCH/hf-cache
export TALKIE_CACHE=$SCRATCH/talkie-checkpoints
export UV_CACHE_DIR=$SCRATCH/uv-cache
export UV_PYTHON_INSTALL_DIR=$SCRATCH/uv-python
export PATH=$HOME/.local/bin:$PATH
export PY=.venv/bin/python
export PYTHONPATH=src
