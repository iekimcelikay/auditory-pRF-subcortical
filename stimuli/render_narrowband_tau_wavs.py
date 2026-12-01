"""Render the narrowband tau TEST stimuli (3-ERB noise bursts at three centre frequencies, separated by ISIs) to .wav files.

THROWAWAY TEST, not an experiment design. Question it answers: does concentrating a trial's energy at one cochlear
channel (a narrowband carrier at a voxel's CF) raise the typical response amplitude, and with it the tau distance, compared
with the broadband harmonic complexes of harmonic_tau_setA? Run the cochlear model on this folder on dIPC, build one
24-run grid seed, and compare the amplitude distribution of the candidate templates with set A's
(auditory-prf-docs-all/ notes; amplitude check in solver/tau_info_vs_amplitude.py).

Trial: exactly 20 s of identical [noise burst, ISI] blocks, ending with silence. Tone and ISI are both between 66.7 ms (the
shortest tone/ISI of set A; 10 ms gaps are not heard as separate tones) and 1000 ms, and tone + ISI = 20 s / n_blocks in
whole samples. The 4 conditions (tone/ISI ms), chosen by the offline screening of solver/tau_condition_search.py with a
66.7 ms floor (mean distance 2.54 at low noise, weakest adjacent-tau pair 1.59; set A: 2.09 / 1.26):
    1  500 / 500     (20 blocks)
    2  600 / 66.7    (30 blocks)
    3  66.7 / 100    (120 blocks)
    4  1000 / 666.7  (12 blocks)

Carrier: band-limited Gaussian noise, flat between fc -/+ ERB(fc)/2 (3 ERB wide), centres 210, 670 and 1640 Hz (placed
to drive the most of the model's 30 Greenwood-spaced channels with three bands; solver-side search, not equal ERB steps). The noise is FROZEN within a trial: one waveform per (centre, repetition), every burst of the trial starts with the
same samples of it (seeded, reproducible), so bursts do not differ by chance. 5 ms sine ramps (RAMP_S here, not the 10 ms of
the other designs), RMS of every burst ramps included = 60 dB SPL RMS of SoundGen (the rule of
stimuli/render_harmonic_sweep_wavs.py). The band is 3 ERB wide (142 Hz at 210 Hz, 291 Hz at 670 Hz, 605 Hz at 1640 Hz), so
even the 66.7 ms bursts (spectral spread about 15 Hz) fill it. A 3-ERB band drives several model channels per centre.

A trial is a (repetition, centre, condition) triple: 2 repetitions x 3 centres x 4 conditions = 24 trials per run, in this
order (repetition first, then centre, then condition). The two repetitions use different noise draws.

One folder per design, named like the design: <out-root>/narrowband_tau_test/ holds
    narrowband_tau_test_<index>_fc<hz>hz_dur<ms>ms_isi<ms>ms.wav     index 01-24
    silence_20s.wav     the null trial (the 25th WAV, the last index of the cochlea job)
    design_info.json    design, rendering parameters, estimated CF drive and the 24 trials (exact samples)

Usage (from the project root)
-----------------------------
    python stimuli/render_narrowband_tau_wavs.py
    python stimuli/render_narrowband_tau_wavs.py --out-root /scratch/.../stimuli/produced
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from stimuli.render_harmonic_sweep_wavs import (
    DBSPL,
    SAMPLE_RATE_HZ,
    TRIAL_DURATION_S,
    TRIAL_SAMPLES,
    reference_rms,
    render_silence_wav,
    write_mono_wav,
)
from auditory_prf.utils.stimulus_utils import calc_cfs
from stimuli.render_harmonic_tau_wavs import CF_RANGE_HZ, MAX_TONE_ISI_MS, N_CF_FOR_DRIVE, erb_bandwidth_hz
from stimuli.soundgen import SoundGen

PROJECT_ROOT = Path(os.environ.get("AUDITORY_PRF_ROOT", Path(__file__).parents[1]))

# ── Design constants ──────────────────────────────────────────────────────────
DESIGN_NAME = "narrowband_tau_test"
DESIGN_LABEL = "Narrowband noise bursts (3 ERB) at 3 centres x 4 tone/ISI conditions x 2 (tau test)"
CENTRES_HZ_DEFAULT = (210.0, 670.0, 1640.0)       # user-chosen after a coverage search over the real (Greenwood) channels
N_REPETITIONS = 2
RAMP_S = 0.005                                          # 5 ms sine ramps (user request; the other designs use 10 ms)
MIN_SEGMENT_MS = 66.6                                   # shortest tone / ISI: set A's 66.7 ms (user: 10 ms ISIs are not heard as gaps)
# (tone, ISI) in whole samples at 44.1 kHz: 500/500, 600/66.7, 66.7/100, 1000/666.7 ms
CONDITION_SAMPLES = ((22050, 22050), (26460, 2940), (2940, 4410), (44100, 29400))
NOISE_SEED_BASE = 20261201
BAND_WIDTH_ERB = 3.0                                    # band width in ERBs around the centre


def design_name() -> str:
    return DESIGN_NAME


def design_label() -> str:
    return DESIGN_LABEL


# ── Conditions ────────────────────────────────────────────────────────────────
def timing_conditions() -> list:
    """The 4 timing conditions in whole samples.

    Returns
    -------
    list of dict, keys: index (1-4), n_tone_samples, n_isi_samples, n_blocks, tone_ms, isi_ms.
    """
    min_samples = int(np.ceil(MIN_SEGMENT_MS * SAMPLE_RATE_HZ / 1000.0))
    max_samples = int(MAX_TONE_ISI_MS * SAMPLE_RATE_HZ / 1000.0)
    conditions = []
    for index, (n_tone, n_isi) in enumerate(CONDITION_SAMPLES, start=1):
        assert TRIAL_SAMPLES % (n_tone + n_isi) == 0, f"condition {index} does not tile the trial"
        assert min_samples <= n_tone <= max_samples and min_samples <= n_isi <= max_samples, f"condition {index}"
        conditions.append({"index": index, "n_tone_samples": n_tone, "n_isi_samples": n_isi,
                           "n_blocks": TRIAL_SAMPLES // (n_tone + n_isi),
                           "tone_ms": 1000.0 * n_tone / SAMPLE_RATE_HZ, "isi_ms": 1000.0 * n_isi / SAMPLE_RATE_HZ})
    return conditions


def trial_conditions(centres_hz: Sequence[float] = CENTRES_HZ_DEFAULT, n_repetitions: int = N_REPETITIONS) -> list:
    """All trials of a run: repetition first, then centre, then timing condition.

    Returns
    -------
    list of dict, the keys of timing_conditions plus: index (1-based over all trials), timing_condition (1-4),
    repetition (1-based), centre_hz, noise_seed.
    """
    centres_hz = [float(c) for c in centres_hz]
    assert len(set(centres_hz)) == len(centres_hz) and n_repetitions >= 1
    timing = timing_conditions()
    trials = []
    for repetition in range(1, n_repetitions + 1):
        for centre_index, centre_hz in enumerate(centres_hz):
            for condition in timing:
                trials.append({**condition, "index": len(trials) + 1, "timing_condition": condition["index"],
                               "repetition": repetition, "centre_hz": centre_hz,
                               "noise_seed": NOISE_SEED_BASE + 100 * repetition + centre_index})
    return trials


def wav_stem(trial: dict) -> str:
    """File name without extension, e.g. narrowband_tau_test_01_fc250hz_dur500ms_isi500ms (ms rounded)."""
    return (f"{DESIGN_NAME}_{trial['index']:02d}_fc{trial['centre_hz']:g}hz"
            f"_dur{round(trial['tone_ms'])}ms_isi{round(trial['isi_ms'])}ms")


# ── Carrier ───────────────────────────────────────────────────────────────────
def band_edges_hz(centre_hz: float, band_width_erb: float = BAND_WIDTH_ERB) -> tuple:
    """Lower and upper edge of the noise band: centre -/+ half the band width (ERB at the centre)."""
    half_width_hz = 0.5 * band_width_erb * float(erb_bandwidth_hz(centre_hz))
    return centre_hz - half_width_hz, centre_hz + half_width_hz


def frozen_band_noise(n_samples: int, centre_hz: float, seed: int, band_width_erb: float = BAND_WIDTH_ERB) -> np.ndarray:
    """Gaussian noise limited to the band by zeroing all other FFT bins; unit RMS.

    Returns
    -------
    np.ndarray, shape (n_samples,)
    """
    low_hz, high_hz = band_edges_hz(centre_hz, band_width_erb)
    assert low_hz > 0 and high_hz < SAMPLE_RATE_HZ / 2
    white = np.random.default_rng(seed).standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freq_hz = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE_HZ)
    spectrum[(freq_hz < low_hz) | (freq_hz > high_hz)] = 0.0
    noise = np.fft.irfft(spectrum, n=n_samples)
    return noise / np.sqrt(np.mean(noise ** 2))


def render_burst(noise: np.ndarray, n_tone_samples: int) -> np.ndarray:
    """First n_tone_samples of the trial's frozen noise, 5 ms sine ramps, RMS (ramps included) = the DBSPL RMS.

    Returns
    -------
    np.ndarray, shape (n_tone_samples,), file units (|x| < 1)
    """
    assert len(noise) >= n_tone_samples
    burst = SoundGen(sample_rate=SAMPLE_RATE_HZ, tau=RAMP_S).sine_ramp(noise[:n_tone_samples].copy())
    assert burst.shape == (n_tone_samples,)
    return burst * (reference_rms() / np.sqrt(np.mean(burst ** 2)))


def render_trial(trial: dict) -> np.ndarray:
    """One 20 s trial: n identical [burst, ISI] blocks at the trial's centre, ending with silence.

    Returns
    -------
    np.ndarray, shape (TRIAL_SAMPLES,), file units
    """
    noise = frozen_band_noise(trial["n_tone_samples"], trial["centre_hz"], trial["noise_seed"])
    block = np.concatenate([render_burst(noise, trial["n_tone_samples"]), np.zeros(trial["n_isi_samples"])])
    sound = np.tile(block, trial["n_blocks"])
    assert sound.shape == (TRIAL_SAMPLES,) and sound[-1] == 0.0
    assert np.abs(sound).max() < 1.0, "trial would clip"
    return sound


def band_cf_drive(centre_hz: float) -> tuple:
    """Estimated drive of the 30 model channels by a flat band of 1 Hz spaced components.

    Power seen through a 4th-order gammatone magnitude response, |H(f)|^2 = (1 + ((f - cf) / b) ** 2) ** -4 with
    b = 1.019 ERB(cf); the channels are the model's real Greenwood-spaced CFs (calc_cfs, human). A diagnostic only: no
    cochlear model, no compression.

    Returns
    -------
    cf_hz : np.ndarray, shape (30,)
    drive : np.ndarray, shape (30,), relative power
    """
    low_hz, high_hz = band_edges_hz(centre_hz)
    component_hz = np.arange(np.ceil(low_hz), np.floor(high_hz) + 1.0)
    cf_hz = np.asarray(calc_cfs((CF_RANGE_HZ[0], CF_RANGE_HZ[1], N_CF_FOR_DRIVE), "human"), dtype=float)
    bandwidth_hz = 1.019 * erb_bandwidth_hz(cf_hz)
    gain_squared = (1.0 + ((component_hz[None, :] - cf_hz[:, None]) / bandwidth_hz[:, None]) ** 2) ** -4
    return cf_hz, gain_squared.sum(axis=1)


def write_design_info(out_dir: Path, centres_hz: Sequence[float], n_repetitions: int) -> Path:
    """design_info.json: design name and label, rendering parameters, estimated CF drive and the trials."""
    drive_summary = {}
    for centre_hz in centres_hz:
        cf_hz, drive = band_cf_drive(centre_hz)
        drive_summary[f"{centre_hz:g}"] = {"peak_cf_hz": float(cf_hz[np.argmax(drive)]),
                                           "min_over_max_across_30_channels": float(drive.min() / drive.max())}
    info = {
        "design": DESIGN_NAME, "label": DESIGN_LABEL,
        "purpose": "throwaway test: does a narrowband carrier raise template amplitude vs harmonic_tau_setA?",
        "carrier": "frozen Gaussian noise, flat over centre -/+ ERB/2, one waveform per (centre, repetition)",
        "centres_hz": [float(c) for c in centres_hz], "repetitions_per_run": n_repetitions,
        "band_width_erb": BAND_WIDTH_ERB, "ramp_s": RAMP_S, "min_segment_ms": MIN_SEGMENT_MS,
        "max_tone_isi_ms": MAX_TONE_ISI_MS, "sample_rate_hz": SAMPLE_RATE_HZ, "trial_duration_s": TRIAL_DURATION_S,
        "dbspl": DBSPL, "cf_range_hz": list(CF_RANGE_HZ),
        "estimated_cf_drive": drive_summary,
        "conditions": [{**trial, "wav": f"{wav_stem(trial)}.wav"} for trial in trial_conditions(centres_hz, n_repetitions)],
    }
    info_path = out_dir / "design_info.json"
    info_path.write_text(json.dumps(info, indent=2))
    return info_path


def render_design(out_dir: Path, centres_hz: Sequence[float] = CENTRES_HZ_DEFAULT,
                  n_repetitions: int = N_REPETITIONS, write_silence: bool = True) -> list:
    """Render the trials into out_dir (+ silence_20s.wav and design_info.json).

    Returns
    -------
    list of Path, the written .wav files in sorted (= cochlea array-index) order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = trial_conditions(centres_hz, n_repetitions)
    written = []
    for trial in trials:
        wav_path = out_dir / f"{wav_stem(trial)}.wav"
        write_mono_wav(wav_path, render_trial(trial))
        written.append(wav_path)
        print(f"{trial['index']}/{len(trials)} {wav_path.name}", flush=True)
    if write_silence:
        written.append(render_silence_wav(out_dir))
    write_design_info(out_dir, centres_hz, n_repetitions)
    return written


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out-root", type=str, default=str(PROJECT_ROOT / "stimuli" / "produced"),
                        help="Folder that receives the sub-folder narrowband_tau_test.")
    parser.add_argument("--centres-hz", type=float, nargs="+", default=list(CENTRES_HZ_DEFAULT))
    parser.add_argument("--n-repetitions", type=int, default=N_REPETITIONS)
    parser.add_argument("--no-silence", action="store_true", help="Do not write silence_20s.wav.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_root) / DESIGN_NAME
    print(f"== {DESIGN_NAME}: {DESIGN_LABEL} centres {args.centres_hz} -> {out_dir}", flush=True)
    written = render_design(out_dir, args.centres_hz, args.n_repetitions, write_silence=not args.no_silence)
    print(f"{len(written)} wav files in {out_dir}")


if __name__ == "__main__":
    main()
