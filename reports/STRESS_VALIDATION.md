# Additional stress validation and hardware bounds

## Scope and reproducibility

This is an additional engineering experiment after the original
[400-observation synthetic benchmark and known-signal reproduction](VALIDATION.md).
The original data, thresholds, and measurements are unchanged. The new
experiment explicitly tests failures, rather than claiming a radio-astronomy
instrument or discovery.

```bash
python scripts/stress_validate.py
python -m pytest -q
```

Run configuration and every score are saved in
[summary](stress/summary.json), [calibration rows](stress/calibration.json),
and [held-out rows](stress/heldout.json). This run used Python 3.12.16
and NumPy 2.3.5.

## Synthetic stress experiment

The 48 x 192-bin simulation uses fractional-bin complex DFT tones (including
spectral leakage), complex Gaussian noise, structured bandpass and gain,
persistent and intermittent interference, and a curved-track mismatch case.
Injected strengths are total narrowband added power relative to the nominal
white complex-noise mean; they are **not** the original benchmark's additive
power units. The detector's strongest candidate must match the injected
track to within two channels in every integration. Misses and wrong top
tracks are retained.

There are 60 separate background-only calibration observations and 275
held-out observations (25 per condition). Calibration selects an upper
empirical 95th percentile of whole-observation maximum scores, with a floor
of 6. The resulting cutoffs are 32.97175 for raw power and 7.15458 for
column-median normalization. The older threshold of 6 is also reported.
These values are conditional to this specific simulation, not calibrated
Gaussian probabilities, a false-alarm guarantee, or recommended thresholds
for other instruments.

| Held-out condition | Raw, fixed threshold 6 | Column-median normalized + calibrated threshold |
|---|---:|---:|
| Structured background, no target (candidate rate) | 25/25 | 3/25 |
| Structured moving target, strength 2 | 0/25 | 20/25 |
| Structured moving target, strength 4 | 5/25 | 25/25 |
| White background, no target (candidate rate) | 0/25 | 1/25 |
| White off-grid moving target, strength 2 | 24/25 | 15/25 |
| Curved track, strength 2 | 2/25 | 14/25 |

Median normalization is an **optional, exploratory** moving-track workflow.
It helps in the simulated structured conditions but costs sensitivity in
clean white noise and may suppress slow or stationary signals. For example,
the normalized structured-background candidate rate 3/25 has a Wilson
95% interval of approximately 4.2–30.0%; a 25/25 recovery count has a
Wilson interval of approximately 86.7–100%. The raw pooled calibrated
method still gave 8/25 structured-background candidates and missed all of
these injected signals. Small sample sizes and synthetic noise assumptions
preclude extrapolation to real false-alarm rates. All methods and strengths,
including failures, appear in the machine-readable results.

Try normalization explicitly with a threshold chosen for the relevant
background, rather than silently changing historical behavior:

```bash
python src/app.py --seed 42 --preprocess median_normalized --threshold 7.15
```

The waterfall continues to display original power while the JSON records
which preprocessing was used for scoring. The 7.15 example is only this
synthetic stress experiment's approximate calibrated score cutoff.

## Actual telescope data: one exploratory off-carrier sub-band

The known Voyager 1 carrier reproduction was rerun successfully from the
checksum-verified [Berkeley tutorial dataset](https://github.com/UCBerkeleySETI/blimpy/blob/master/examples/voyager.ipynb).
The original recorded drift of -0.3775574624 Hz/s and known carrier at
8419.297027867 MHz matched. To test injection on actual measured background,
a second bounded band was selected **before examining its power**, at
8419.4000–8419.4008 MHz, more than 100 kHz from the previous known-carrier
window. The first 16 integrations and 286 channels were used.

```bash
python scripts/inject_background.py \
  --file data/Voyager1.single_coarse.fine_res.h5 \
  --sha256 c9a9a54f4140e3754ffb2455fae4eeb2eb70c8207123116ee953e4fce15c36ac \
  --provenance 'Berkeley GBT Voyager tutorial, same observation but off-known-carrier sub-band, selected before inspecting its power' \
  --f-start 8419.4 --f-stop 8419.4008 --time-steps 16 --trials 20 \
  --out reports/voyager/off_carrier_injection.json
```

The unmodified background's top excess-power score was about 4.16 (raw)
and 4.01 (normalized), below the fixed threshold of 6. At each of the three
tested added-power strengths (1, 2 and 4 times each row median), both
methods recovered 20/20 injected tracks, on this one background only.
[All trial rows and provenance](voyager/off_carrier_injection.json) are
preserved. This is not a blind detection test, not an independent telescope
observation, and not a measurement of false-positive rates. Injection in
power space omits voltage phase and signal/noise cross terms.

For independent real-background validation, predeclare distinct public
off-source observations and bounded bands from the
[Breakthrough Listen archive](https://breakthroughinitiatives.org/opendatasearch),
record original checksums and observation IDs, then rerun the same script.
Use many disjoint observations and do not label real-background candidates
false positives without labels. Independent instrument/reviewer validation
is still outstanding.

## Hardware resolution safeguard (no physical validation)

```bash
python src/app.py --sdr-preflight --required-drift-hz-s 0.4
python src/app.py --source rtlsdr --required-drift-hz-s 0.4
```

The first command requires no SDR hardware. The second refuses to open the
device if the target drift magnitude cannot traverse at least two channels
under the capture settings. With the default 2.048 MHz sample rate and
2048-point FFT, the channel width is 1000 Hz; the 256 frames span 0.255 s
from first to last center, so 0.4 Hz/s drifts only 0.000102 channels. This
configuration fails the geometry gate. Captures without an explicit
target still warn and record sampling geometry and unverified hardware
status in their run log.

Geometry is necessary but not sufficient. A field test must also retain
raw data, timestamps, actual instrument settings, calibration and reference
measurements; document reception chain and sample losses; and compare
separate sessions/background observations. No physical receiver was attached
or tested in this environment. The simulator and RAG assistant do not
constitute hardware validation.
