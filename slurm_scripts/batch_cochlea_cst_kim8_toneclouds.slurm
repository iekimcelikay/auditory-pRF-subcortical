#!/bin/bash
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --job-name=cochlea_cst_kim8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=350G
#SBATCH --array=0-24
#SBATCH --output=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cochlea_cst_kim8_%A_%a.out
#SBATCH --error=/scratch/ecelikay/workspace/auditory-pRF-subcortical/outputs_terminal/cochlea_cst_kim8_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=e.celikay@bcbl.eu

# Cochlear simulation of the cst_kim8_toneclouds design: 25 WAVs = 24 trials (8 Kim conditions x 3 bands) + 1 silence.
# Array index i -> the i-th WAV in sorted order (index 0 is the silence WAV).
#
# Before submitting, render the stimuli (about 4 s, 25 files, 169 MB) into the project's stimuli/produced folder:
#     cd $AUDITORY_PRF_ROOT && python stimuli/render_cst_kim8_toneclouds_wavs.py
# (or render locally and copy stimuli/produced/cst_kim8_toneclouds/ to the cluster).
# The array size below must equal the number of WAVs: select_wav() raises an error for an index past the last file.
# Results: $AUDITORY_PRF_ROOT/models_output/cst_kim8_toneclouds/wav<index>/  (PSTH at 1 ms, fs_target = 1000 Hz)

# Print job information
echo "==================================="
echo "Job started at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on cluster: $SLURM_CLUSTER_NAME"
echo "Running on host: $SLURM_NODELIST"
echo "Job name: $SLURM_JOB_NAME"
echo "Working directory: $SLURM_SUBMITDIR"
echo "Partition: $SLURM_JOB_PARTITION"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Tasks: $SLURM_NTASKS"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "==================================="

# Load required modules
module load Miniforge3

# ---- Environment Setup -------------------------------------------------------
export AUDITORY_PRF_ROOT=/scratch/ecelikay/workspace/auditory-pRF-subcortical

# Run the Python script
cd $AUDITORY_PRF_ROOT
conda run -n strf3.9 python -c "import sys; print(sys.executable)"
conda run -n strf3.9 python $AUDITORY_PRF_ROOT/examples/cochlea_cst_kim8_toneclouds.py \
    --wav-index $SLURM_ARRAY_TASK_ID \
    --wav-dir $AUDITORY_PRF_ROOT/stimuli/produced/cst_kim8_toneclouds
# End of job
echo "==================================="
echo "Job finished at $(date)"
echo "==================================="
