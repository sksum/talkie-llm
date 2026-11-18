# Running the pilot on NYU Greene (free)

One person with an HPC account runs this once; results come back as small JSON files.
(Module names below are the usual Greene patterns — adjust to `module avail` output.)

## 1. Copy the repo up
```bash
# from your laptop (repo lives at ~/repos/talkie-compgen)
rsync -av --exclude .venv --exclude results ~/repos/talkie-compgen/ \
    <netid>@greene.hpc.nyu.edu:/scratch/<netid>/talkie-compgen/
```

## 2. Environment (login node)
```bash
cd /scratch/<netid>/talkie-compgen
module load python/intel/3.8.6 2>/dev/null || module load anaconda3  # or any python>=3.10
python -m venv .venv && source .venv/bin/activate
pip install "transformers==4.57.3" accelerate tiktoken "peft>=0.13" bitsandbytes \
    datasets hf_transfer "huggingface_hub[cli]" pytest torch
python -m pytest tests -q          # should print: 7 passed
python scripts/build_benchmark.py  # regenerates data/ deterministically
```

## 3. Models (big: 2×53GB download, 2×26GB converted; use /scratch)
```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /scratch/<netid>/ckpts
# template config/code (small), then raw ckpts, then convert to bf16 HF
hf download ricdomolm/talkie-1930-coder --local-dir /scratch/<netid>/ckpts/template-1930 --exclude "model.safetensors"
hf download ricdomolm/talkie-web-coder  --local-dir /scratch/<netid>/ckpts/template-web  --exclude "model.safetensors"
hf download talkie-lm/talkie-1930-13b-base --local-dir /scratch/<netid>/ckpts/raw-1930
python remote/convert_to_hf.py --ckpt /scratch/<netid>/ckpts/raw-1930/final.ckpt \
    --template-dir /scratch/<netid>/ckpts/template-1930 --dst /scratch/<netid>/ckpts/talkie-1930-hf
cp /scratch/<netid>/ckpts/raw-1930/vocab.txt /scratch/<netid>/ckpts/talkie-1930-hf/
rm -rf /scratch/<netid>/ckpts/raw-1930
# repeat for web: talkie-lm/talkie-web-13b-base (file is base.ckpt), template-web
```
Conversion is CPU-only but needs ~60GB RAM: run it in an interactive job
(`srun --mem=100GB --cpus-per-task=8 -t 2:00:00 --pty bash`).

## 4. Pilot (single GPU is enough; A100/H100/RTX8000 all fine)
```bash
sbatch --gres=gpu:1 --mem=64GB --cpus-per-task=8 -t 08:00:00 --wrap \
  "cd /scratch/<netid>/talkie-compgen && source .venv/bin/activate && \
   sed -i 's#/workspace/ckpts#/scratch/<netid>/ckpts#g; s#/workspace/talkie-compgen#/scratch/<netid>/talkie-compgen#g' remote/run_pilot.sh && \
   bash remote/run_pilot.sh"
```
With one GPU the matrix runs serially (~4–6 h). Afterwards:
```bash
python scripts/collect_results.py           # one table from all summary.json
rsync -av <netid>@greene.hpc.nyu.edu:/scratch/<netid>/talkie-compgen/results/ ./results-greene/
```

## What the pilot answers (lanes in run_pilot.sh)
- A zero-shot = leakage probe (talkie should be ~0; if not, the DSL leaks into English priors)
- B atom calibration 2/4/8-shot × 3 dialects (is talkie in the 30–70% band? else re-tune DSL)
- C first CDC OOD read with comp-gap conditioning

Send `results/all_results.tsv` back to the chat and the analysis continues from there.
