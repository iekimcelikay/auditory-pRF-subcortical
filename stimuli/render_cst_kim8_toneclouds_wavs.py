"""Render the CST-experiment stimuli: tone clouds with Kim et al. (2024)'s eight timing conditions.

Design name: cst_kim8_toneclouds (design name = output folder = cochlea script name).

Carrier: the repo's tone clouds, filterbank unchanged (stimuli/save_tone_clouds_gaussian_prf.py: 3 Gaussians over
450-1600 Hz in ERB space, k = 2, bell-curve counts, pure tones, 5 ms ramps, 65 dB SPL, stereo float WAV). Every
(band, condition) pair is one 20 s trial: 8 conditions x 3 bands = 24 trials, plus a 20 s silence WAV (the null trial).

Timing: Kim et al. (2024), Methods, "Spatiotemporal pRF mapping experiment". His durations are whole frames of a
60 Hz display, so each tone / ISI is a whole number of frames (735 samples per frame at 44.1 kHz) and every trial is
exactly 1200 frames = 20 s of identical [tone, ISI] blocks, the trailing silence being the last ISI:

    cond  tone/ISI (frames)  tone/ISI (ms)       blocks in 20 s
     1       8 /  2          133.333 /  33.333    120
     2       8 / 12          133.333 / 200         60
     3       8 / 52          133.333 / 866.667     20
     4       2 /  8           33.333 / 133.333    120
     5      12 /  8          200     / 133.333     60
     6      52 /  8          866.667 / 133.333     20
     7      16 /  4          266.667 /  66.667     60
     8      48 / 12          800     / 200         20

Condition 9 of Kim et al. (a single 5 s stimulus) is not used (tone and ISI <= 1000 ms).

Filenames follow the harmonic-tau / sweep designs (stimuli/render_harmonic_tau_wavs.py): <design>_<index>_..., the
index 01-24 running band by band and, within a band, Kim condition 1-8; silence_20s.wav is the null trial and sorts
last (the 25th WAV, index 24 of the cochlea job). The fractional timings are decimal tokens (the pipeline reads dur /
isi from the filename and ``timing_utils.parse_timing`` accepts decimals; the exact samples are in design_info.json):
    cst_kim8_toneclouds_<index>_fc<centre hz>hz_dur<ms>ms_isi<ms>ms.wav   e.g. cst_kim8_toneclouds_01_fc572hz_dur133.333ms_isi33.333ms.wav
    silence_20s.wav
The cochlea job is the shared one: DESIGN=cst_kim8_toneclouds sbatch slurm_scripts/batch_cochlea_sweep_cfbatch.slurm
(examples/cochlea_sweep_wavs.py parses these names; stimuli/sweep_design_names.py knows the design).

Every (band, condition) has its own frequency seed (band * 100000 + condition index): the old sampler
``sample_all_conditions`` keys on the tone duration alone, which would give conditions 1-3 (all 133.333 ms tones)
the same seed and overwrite each other.

One folder per design: <out-root>/cst_kim8_toneclouds/ holds the 25 WAVs and design_info.json (the design, the
carrier parameters, the band centres and, per trial, the exact samples, seed and frequencies).

Usage (from the project root)
-----------------------------
    python stimuli/render_cst_kim8_toneclouds_wavs.py            # -> stimuli/produced/cst_kim8_toneclouds/
    python stimuli/render_cst_kim8_toneclouds_wavs.py --out-root /scratch/.../stimuli/produced
    python stimuli/render_cst_kim8_toneclouds_wavs.py --overwrite
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from stimuli.sample_tone_cloud_freqs_gaussian import (  # noqa: E402
    MasterFrequencyList,
    build_master_list,
    fit_gaussian_filterbank,
    sample_from_master,
)
from stimuli.save_sound import save_sequence_as_wav  # noqa: E402
from stimuli.save_tone_clouds_gaussian_prf import (  # noqa: E402
    DBSPL,
    FREQ_MAX_HZ,
    FREQ_MIN_HZ,
    HARMONIC_FACTOR,
    K_SIGMA,
    MASTER_SEED,
    N_BINS,
    N_GAUSSIANS,
    N_MASTER,
    NUM_HARMONICS,
    STEREO,
    TAU_RAMP,
    WAV_SUBTYPE,
)
from stimuli.soundgen import SoundGen  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("AUDITORY_PRF_ROOT", Path(__file__).parents[1]))

# ── Design constants ──────────────────────────────────────────────────────────
DESIGN_NAME = "cst_kim8_toneclouds"
SAMPLE_RATE_HZ = 44_100            # whole samples for every Kim duration (735 per frame); the cochlea runner resamples
FRAME_RATE_HZ = 60                 # Kim's display refresh rate
SAMPLES_PER_FRAME = SAMPLE_RATE_HZ // FRAME_RATE_HZ
TRIAL_DURATION_S = 20.0
TRIAL_SAMPLES = int(TRIAL_DURATION_S * SAMPLE_RATE_HZ)
KIM_CONDITION_FRAMES = ((8, 2), (8, 12), (8, 52), (2, 8), (12, 8), (52, 8), (16, 4), (48, 12))   # (tone, ISI) frames
SILENCE_FILENAME = "silence_20s.wav"
SEED_STRIDE_PER_BAND = 100_000


def kim_conditions() -> list:
    """Kim et al.'s eight conditions as exact frame and sample counts.

    Returns
    -------
    list of dict
        One per condition, keys: index (1-8), tone_frames, isi_frames, tone_ms, isi_ms, n_tone_samples,
        n_isi_samples, n_blocks (blocks that tile the 20 s trial exactly).
    """
    conditions = []
    for index, (tone_frames, isi_frames) in enumerate(KIM_CONDITION_FRAMES, start=1):
        n_tone_samples = tone_frames * SAMPLES_PER_FRAME
        n_isi_samples = isi_frames * SAMPLES_PER_FRAME
        period_samples = n_tone_samples + n_isi_samples
        assert TRIAL_SAMPLES % period_samples == 0, f"condition {index} does not tile the trial"
        conditions.append({
            "index": index, "tone_frames": tone_frames, "isi_frames": isi_frames,
            "tone_ms": 1000.0 * tone_frames / FRAME_RATE_HZ, "isi_ms": 1000.0 * isi_frames / FRAME_RATE_HZ,
            "n_tone_samples": n_tone_samples, "n_isi_samples": n_isi_samples,
            "n_blocks": TRIAL_SAMPLES // period_samples,
        })
    return conditions


def format_ms_token(duration_ms: float) -> str:
    """Filename token for a duration in ms: three decimals, trailing zeros dropped (133.333, 200, 33.333)."""
    return f"{duration_ms:.3f}".rstrip("0").rstrip(".")


def trial_index(band_index: int, condition: dict) -> int:
    """Trial number 1-24 of a (band, condition) pair: band by band, then Kim condition (the harmonic-tau convention)."""
    return band_index * len(KIM_CONDITION_FRAMES) + condition["index"]


def wav_filename(index: int, center_hz: float, condition: dict) -> str:
    """Trial WAV name with decimal dur / isi tokens, e.g. cst_kim8_toneclouds_01_fc572hz_dur133.333ms_isi33.333ms.wav."""
    return (f"{DESIGN_NAME}_{index:02d}_fc{int(round(center_hz))}hz"
            f"_dur{format_ms_token(condition['tone_ms'])}ms_isi{format_ms_token(condition['isi_ms'])}ms.wav")


def build_masters() -> list:
    """The three bands' master frequency lists (filterbank and seeds as in save_tone_clouds_gaussian_prf.py)."""
    filterbank = fit_gaussian_filterbank(FREQ_MIN_HZ, FREQ_MAX_HZ, N_GAUSSIANS, K_SIGMA)
    return [build_master_list(filterbank, gaussian_idx=band, n_bins=N_BINS, n_master=N_MASTER,
                              seed=MASTER_SEED + band) for band in range(filterbank.n)]


def condition_seed(band_index: int, condition: dict) -> int:
    """Frequency seed of one (band, condition) trial: unique per pair."""
    return band_index * SEED_STRIDE_PER_BAND + condition["index"]


def condition_frequencies(masters: Sequence[MasterFrequencyList], band_index: int, condition: dict) -> np.ndarray:
    """Tone frequencies of one (band, condition) trial: ``n_blocks`` draws from the band's master list.

    Returns
    -------
    np.ndarray, shape (n_blocks,)
        Frequencies in Hz, one per tone, in presentation order (deterministic for a given pair).
    """
    return sample_from_master(masters[band_index], condition["n_blocks"], condition_seed(band_index, condition))


def render_trial(freqs_hz: np.ndarray, condition: dict) -> np.ndarray:
    """Render one 20 s trial: one pure tone per frequency, each followed by the ISI, tiling the trial exactly.

    Returns
    -------
    np.ndarray, shape (TRIAL_SAMPLES, 2), float32
        Stereo (the same signal in both channels).
    """
    assert freqs_hz.size == condition["n_blocks"], "one frequency per block"
    soundgen = SoundGen(SAMPLE_RATE_HZ, TAU_RAMP)
    sequence = soundgen.generate_sequence_from_freq_array(
        frequencies=freqs_hz, num_harmonics=NUM_HARMONICS,
        tone_duration=condition["n_tone_samples"] / SAMPLE_RATE_HZ, harmonic_factor=HARMONIC_FACTOR,
        dbspl=DBSPL, isi=condition["n_isi_samples"] / SAMPLE_RATE_HZ, total_duration=TRIAL_DURATION_S, stereo=STEREO)
    return sequence.astype(np.float32)


def render_design(
    out_root: Path,
    bands: Optional[Sequence[int]] = None,
    condition_indices: Optional[Sequence[int]] = None,
    overwrite: bool = False,
) -> Path:
    """Write the design's WAVs, the silence WAV and design_info.json to ``<out_root>/cst_kim8_toneclouds/``.

    Parameters
    ----------
    out_root : Path
        Parent folder (e.g. stimuli/produced); the design folder is created inside it.
    bands : sequence of int, optional
        Zero-based band indices to render (default all three).
    condition_indices : sequence of int, optional
        Kim condition numbers 1-8 to render (default all eight).
    overwrite : bool
        Allow writing into a folder that already holds WAVs (default: refuse).

    Returns
    -------
    Path
        The design folder.
    """
    out_dir = Path(out_root) / DESIGN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    if list(out_dir.glob("*.wav")) and not overwrite:
        raise FileExistsError(f"{out_dir} already holds WAV files; pass overwrite=True to replace them")

    masters = build_masters()
    centers_hz = [float(c) for c in masters[0].filterbank.means_hz]
    conditions = [c for c in kim_conditions() if condition_indices is None or c["index"] in condition_indices]
    trials = []
    for band_index in (range(len(masters)) if bands is None else bands):
        for condition in conditions:
            freqs_hz = condition_frequencies(masters, band_index, condition)
            index = trial_index(band_index, condition)
            filename = wav_filename(index, centers_hz[band_index], condition)
            save_sequence_as_wav(render_trial(freqs_hz, condition), SAMPLE_RATE_HZ, str(out_dir / filename),
                                 subtype=WAV_SUBTYPE)
            trials.append({
                "file": filename, "index": index, "band": band_index + 1, "band_center_hz": centers_hz[band_index],
                "condition": condition["index"], "tone_frames": condition["tone_frames"],
                "isi_frames": condition["isi_frames"], "tone_ms": condition["tone_ms"], "isi_ms": condition["isi_ms"],
                "n_tone_samples": condition["n_tone_samples"], "n_isi_samples": condition["n_isi_samples"],
                "n_blocks": condition["n_blocks"], "seed": condition_seed(band_index, condition),
                "frequencies_hz": [float(f) for f in freqs_hz]})
            print(f"  {filename}")

    silence = np.zeros((TRIAL_SAMPLES, 2) if STEREO else (TRIAL_SAMPLES,), dtype=np.float32)
    save_sequence_as_wav(silence, SAMPLE_RATE_HZ, str(out_dir / SILENCE_FILENAME), subtype=WAV_SUBTYPE)

    info = {
        "design": DESIGN_NAME, "sample_rate_hz": SAMPLE_RATE_HZ, "trial_duration_s": TRIAL_DURATION_S,
        "frame_rate_hz": FRAME_RATE_HZ, "samples_per_frame": SAMPLES_PER_FRAME, "silence_file": SILENCE_FILENAME,
        "carrier": {"freq_min_hz": FREQ_MIN_HZ, "freq_max_hz": FREQ_MAX_HZ, "n_gaussians": N_GAUSSIANS,
                    "k_sigma": K_SIGMA, "n_bins": N_BINS, "n_master": N_MASTER, "master_seed": MASTER_SEED,
                    "num_harmonics": NUM_HARMONICS, "dbspl": DBSPL, "ramp_s": TAU_RAMP, "stereo": STEREO,
                    "wav_subtype": WAV_SUBTYPE},
        "band_centers_hz": centers_hz, "trials": trials,
    }
    (out_dir / "design_info.json").write_text(json.dumps(info, indent=2))
    print(f"Wrote {len(trials)} trials + silence to {out_dir}")
    return out_dir


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=f"Render the {DESIGN_NAME} stimuli.")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "stimuli" / "produced",
                        help="Parent folder; the design folder is created inside it.")
    parser.add_argument("--overwrite", action="store_true", help="Replace WAVs in an existing design folder.")
    args = parser.parse_args(argv)
    render_design(args.out_root, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
