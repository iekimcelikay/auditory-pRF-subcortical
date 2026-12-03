"""
cochlea_cst_kim8_toneclouds.py

Runs the Zilany2014 cochlear simulation on one WAV file of the cst_kim8_toneclouds design (produced by
stimuli/render_cst_kim8_toneclouds_wavs.py): tone clouds with Kim et al. (2024)'s eight timing conditions,
3 bands -> 24 trials + 1 silence WAV = 25 files (array indices 0-24; the silence WAV sorts first).

Designed for SLURM array jobs: pass $SLURM_ARRAY_TASK_ID as --wav-index. WAVs are 44.1 kHz; the runner resamples
them to the 100 kHz peripheral rate. The PSTH is saved at 1 ms (fs_target = 1000 Hz), the resolution of the CST model.

Usage
-----
    # one file (local test)
    python examples/cochlea_cst_kim8_toneclouds.py --wav-index 1

    # explicit directory (default: <project root>/stimuli/produced/cst_kim8_toneclouds)
    python examples/cochlea_cst_kim8_toneclouds.py --wav-index 5 \
        --wav-dir /scratch/ecelikay/workspace/auditory-pRF-subcortical/stimuli/produced/cst_kim8_toneclouds

Results go to <project root>/models_output/cst_kim8_toneclouds/wav<index>/.

Filename convention (decimal timing tokens, see the renderer):
    tonecloud{band:02d}_fc{centre}hz_dur{ms}ms_isi{ms}ms_numtones{N}.wav     e.g. dur133.333ms_isi33.333ms
    tonecloud00_dur0ms_isi0ms.wav                                              silence / null trial
"""

import argparse
import os
import re
from pathlib import Path
from typing import Optional

from auditory_prf.peripheral_models.cochlea_config import CochleaConfig
from auditory_prf.peripheral_models.cochlea_simulation import CochleaWavSimulation

PROJECT_ROOT = Path(os.environ.get("AUDITORY_PRF_ROOT", Path(__file__).parent.parent))
DESIGN_NAME = "cst_kim8_toneclouds"
DEFAULT_WAV_DIR = PROJECT_ROOT / "stimuli" / "produced" / DESIGN_NAME


def parse_tonecloud_filename(filename: str) -> dict:
    """Parse a cst_kim8_toneclouds filename into metadata tokens, keeping decimal ms values.

    Parameters
    ----------
    filename : str
        Basename, e.g. ``tonecloud01_fc572hz_dur133.333ms_isi33.333ms_numtones120.wav`` or the silence file.

    Returns
    -------
    dict
        Keys: sequence, center_freq, tone_duration, isi, num_tones (strings, tokens as in the filename).
    """
    stem = filename.replace(".wav", "")
    fc_match = re.search(r"fc(\d+)hz", stem)
    dur_match = re.search(r"dur(\d+(?:\.\d+)?)ms", stem)
    isi_match = re.search(r"isi(\d+(?:\.\d+)?)ms", stem)
    tones_match = re.search(r"numtones(\d+)", stem)
    return {
        "sequence": stem.split("_")[0],
        "center_freq": f"fc{fc_match.group(1)}hz" if fc_match else "fc0hz",
        "tone_duration": f"dur{dur_match.group(1)}ms" if dur_match else "dur0ms",
        "isi": f"isi{isi_match.group(1)}ms" if isi_match else "isi0ms",
        "num_tones": f"numtones{tones_match.group(1)}" if tones_match else "numtones0",
    }


def select_wav(wav_dir: Path, wav_index: int) -> Path:
    """The ``wav_index``-th WAV of ``wav_dir`` in sorted order (index 0 is the silence file).

    Raises
    ------
    FileNotFoundError
        If the folder holds no WAV files.
    IndexError
        If ``wav_index`` is out of range, so a SLURM array larger than the file count fails loudly.
    """
    wav_files = sorted(Path(wav_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in {wav_dir}")
    if not 0 <= wav_index < len(wav_files):
        raise IndexError(f"wav_index {wav_index} out of range: {len(wav_files)} files in {wav_dir}")
    return wav_files[wav_index]


def build_config(wav_dir_name: str, wav_index: int) -> CochleaConfig:
    """Cochlea configuration: same model as the other tone-cloud runs, PSTH at 1 ms (fs_target = 1000 Hz)."""
    return CochleaConfig(
        peripheral_fs=100000,
        min_cf=125,
        max_cf=2500,
        num_cf=30,
        num_ANF=(128, 128, 128),
        powerlaw="approximate",
        seed=0,
        fs_target=1000.0,
        output_dir=str(PROJECT_ROOT / "models_output" / wav_dir_name / f"wav{wav_index:03d}"),
        experiment_name=f"{DESIGN_NAME}_128ANF_wav{wav_index:03d}",
        save_formats=["npz"],
        save_mean_rates=False,
        save_psth=True,
        log_console_level="INFO",
        log_file_level="DEBUG",
    )


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=f"Cochlear simulation for the {DESIGN_NAME} stimuli.")
    parser.add_argument("--wav-index", type=int, default=0,
                        help="Index of the WAV file to process. Pass $SLURM_ARRAY_TASK_ID.")
    parser.add_argument("--wav-dir", type=str, default=None,
                        help=f"Stimulus directory (default: {DEFAULT_WAV_DIR}).")
    args = parser.parse_args(argv)

    wav_dir = Path(args.wav_dir) if args.wav_dir else DEFAULT_WAV_DIR
    wav_file = select_wav(wav_dir, args.wav_index)
    print(f"Stimulus directory : {wav_dir}")
    print(f"Task {args.wav_index}: {wav_file.name}")

    simulation = CochleaWavSimulation(
        build_config(wav_dir.name, args.wav_index), [wav_file],
        auto_parse=True, parser_func=parse_tonecloud_filename,
    )
    simulation.run()


if __name__ == "__main__":
    main()
