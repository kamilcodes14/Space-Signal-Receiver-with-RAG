"""Held-out radio-search stress tests; no hardware or real-data claims.

The historical scripts/benchmark.py and its report remain unchanged.
This additional test uses off-bin complex Fourier amplitudes, antenna-like
bandpass variation, intermittent interference, and curved tracks. These are
still synthetic scenarios, not a realistic full instrument model.
"""
import argparse
import json
import math
import platform
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detector import dedoppler_search, normalize_channel_medians

NT, NF = 48, 192
FLOOR = 4.0
FIXED_THRESHOLD = 6.0
CONDITIONS = ("white", "structured")
MODES = ("off_grid", "structured", "curved")
STRENGTHS = (1.0, 2.0, 4.0)
METHODS = ("raw", "median_normalized")


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z*z/n
    mid = (p + z*z/(2*n))/d
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0., mid-radius), min(1., mid+radius)]


def fractional_tone(n, centers):
    """Complex DFT of a unit tone with arbitrary fractional channel center.
    Rectangular-window Dirichlet kernel; total squared magnitude is one.
    """
    delta = centers[:, None] - np.arange(n)[None, :]
    return (np.sinc(delta) / np.sinc(delta/n) *
            np.exp(1j*np.pi*delta*(n-1)/n))


def simulation(seed, condition, strength=0., curved=False):
    rng = np.random.default_rng(seed)
    t = np.arange(NT, dtype=float)
    x = np.linspace(-1, 1, NF)
    # Independent complex Gaussian thermal-noise bins before gain variation.
    v = rng.normal(size=(NT, NF)) + 1j*rng.normal(size=(NT, NF))
    if condition == "structured":
        bandpass = 0.8 + .55*x*x + .18*np.cos(4*x)
        gain = 1 + .25*np.sin(2*np.pi*t/NT + rng.uniform(-np.pi, np.pi))
        v *= np.sqrt(gain[:, None]*bandpass[None, :])
        # One persistent off-grid interferer and finite-duration other tones.
        for j in range(4):
            center = rng.uniform(15, NF-15)
            amplitude = rng.uniform(5, 15) if j == 0 else rng.uniform(3, 8)
            active = np.ones(NT) if j == 0 else (
                abs(t-rng.uniform(0, NT-1)) < rng.uniform(2, 8))
            phase = np.exp(1j*rng.uniform(-np.pi, np.pi, NT))
            v += np.sqrt(amplitude)*active[:, None]*phase[:, None]*fractional_tone(
                NF, np.full(NT, center))
    elif condition != "white":
        raise ValueError("Unknown condition")
    truth = None
    if strength:
        start = rng.uniform(.35*NF, .65*NF)
        drift = rng.choice((-1, 1))*rng.uniform(.15, .55)
        centers = start + drift*t
        if curved:
            centers += rng.choice((-1, 1))*5*(t/(NT-1))**2
        modulation = (1 + .35*np.sin(2*np.pi*t/NT + rng.uniform(-np.pi, np.pi))
                      if condition == "structured" else np.ones(NT))
        phase = np.exp(1j*rng.uniform(-np.pi, np.pi, NT))
        # Total injected narrowband power / nominal white-noise mean (2).
        v += np.sqrt(2*strength*modulation)[:, None]*phase[:, None]*fractional_tone(NF, centers)
        truth = centers
    return np.abs(v)**2, truth


def normalize_columns(power):
    return normalize_channel_medians(power)

def top_track(power, method):
    p = normalize_columns(power) if method == "median_normalized" else power
    candidates = dedoppler_search(p, n_sigma=FLOOR, max_drift_bins_per_step=1.,
                                 max_candidates=1)
    return candidates[0] if candidates else None


def score(top):
    return float(top["snr"]) if top else 0.


def track_matches(top, truth):
    if top is None:
        return False
    path = top["start_freq_bin"] + top["drift_rate_bins_per_step"]*np.arange(len(truth))
    # Every row is checked, not merely endpoints (important for curved tracks).
    return bool(np.all(np.abs(path-truth) <= 2.))


def threshold_from_calibration(scores):
    # Upper empirical 95th percentile from CALIBRATION observation maxima only.
    # Each independent background contributes one maximum, not a per-track p-value.
    return float(max(FIXED_THRESHOLD, np.quantile(scores, .95, method="higher")))


def summarize_trials(rows, thresholds):
    out = {}
    for method in METHODS:
        entry = {}
        for policy, threshold in (("fixed_6", FIXED_THRESHOLD),
                                  ("calibrated", thresholds[method])):
            groups = {}
            for group in sorted({r["group"] for r in rows}):
                selected = [r for r in rows if r["group"] == group]
                accepted = [r for r in selected if r[method]["score"] > threshold]
                k = sum(r[method]["matches"] for r in accepted) if selected[0]["injected"] else len(accepted)
                n = len(selected)
                metric = "strongest_track_recall" if selected[0]["injected"] else "noise_observation_candidate_rate"
                groups[group] = {"metric": metric, "count": int(k), "n": n,
                                 "rate": float(k/n), "wilson_95": wilson(k,n),
                                 "wrong_top": len(accepted)-int(k) if selected[0]["injected"] else None}
            entry[policy] = {"threshold": threshold, "groups": groups}
        out[method] = entry
    return out


def evaluate(n_calibration=30, n_heldout=25):
    if not 1 <= n_calibration <= 100 or not 1 <= n_heldout <= 100:
        raise ValueError("Calibration and held-out counts must be between 1 and 100")
    calibration = []
    rows = []
    def run(seed, condition, group, strength=0., curved=False):
        p, truth = simulation(seed, condition, strength, curved)
        row = {"seed":seed, "group":group, "injected":bool(strength)}
        for method in METHODS:
            top = top_track(p,method)
            row[method] = {"score":score(top), "matches":bool(truth is not None and track_matches(top,truth))}
        return row
    for i, condition in enumerate(CONDITIONS):
        calibration.extend(run(100000+i*10000+j, condition, condition)
                           for j in range(n_calibration))
    thresholds = {m:threshold_from_calibration([r[m]["score"] for r in calibration]) for m in METHODS}
    for i, condition in enumerate(CONDITIONS):
        rows.extend(run(200000+i*10000+j, condition, "noise_"+condition)
                    for j in range(n_heldout))
    for i, mode in enumerate(MODES):
        for j, strength in enumerate(STRENGTHS):
            condition = "white" if mode == "off_grid" else "structured"
            rows.extend(run(300000+i*10000+j*1000+k, condition, f"{mode}_{strength:g}",
                            strength, mode == "curved") for k in range(n_heldout))
    summary = {"scope":"synthetic stress tests, not real-data or hardware validation",
               "python":platform.python_version(), "numpy":np.__version__,
               "configuration":{"n_time":NT,"n_freq":NF,
                                "nominal_df_hz":1,"nominal_dt_s":1,
                                "calibration_trials_per_background":n_calibration,
                                "heldout_trials_per_group":n_heldout,
                                "calibration_seed_range_starts":[100000,110000],
                                "heldout_noise_seed_range_starts":[200000,210000],
                                "heldout_signal_seed_range_start":300000,
                                "strengths_relative_to_nominal_noise_mean":STRENGTHS,
                                "matching":"Strongest line must lie within 2 channels in EVERY row",
                                "threshold_calibration":"Pooled background-observation maxima only, higher empirical 95th percentile, at least 6"},
               "thresholds":thresholds,
               "results":summarize_trials(rows,thresholds),
               "limitations":["Artificial complex Gaussian bins with rectangular-window DFT tones; no actual telescope/SDR data.",
                              "Interference is a simplified synthetic model, not a claim of instrument-realistic RFI.",
                              "Median normalization targets MOVING lines; it can attenuate stationary/slow tones.",
                              "Calibration target and Wilson intervals are conditional on these scenarios, not physical false-alarm probabilities.",
                              "Curved tracks intentionally mismatch the linear detector; low recall is a limitation, not a failure of reproducibility."]}
    return summary, calibration, rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-trials", type=int, default=30)
    parser.add_argument("--heldout-trials", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("reports/stress"))
    args=parser.parse_args()
    summary, calibration, rows = evaluate(args.calibration_trials,args.heldout_trials)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("summary.json",summary),("calibration.json",calibration),("heldout.json",rows)):
        (args.out/name).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
