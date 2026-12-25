# External-data engineering tests and turboSETI comparison

## Scope

This extends the historical [validation](VALIDATION.md) and [stress validation](STRESS_VALIDATION.md).
It is not an astrophysical discovery, independent expert review, a blind
survey benchmark, or a field test of the RTL-SDR. The objective is to
compare a simple prototype with an established search algorithm and test
injected signals against more than one measured telescope background.
All historical reports and default detector behavior remain unchanged.

## Public observations: separate GBT OFF-source scans

The [Breakthrough Listen 3I/ATLAS data release](https://seti.berkeley.edu/atlas/)
describes the December 18, 2025 Green Bank Telescope campaign and its public
HDF5 spectra. The release reports no artificial radio emission localized
to 3I/ATLAS. We do **not** search for or claim any new signal from the object.
We select three separate OFF-labelled scans (0014, 0016 and 0018) from the
same campaign, receiver and backend, node blc21, using the L-receiver
cadence's public mid-resolution products. These distinct pointings are
not independent receivers or campaigns.

The three complete source files total 154,758,824 bytes; the exact
URLs, byte counts, SHA-256 checksums and observation metadata appear in
[central-window trial results](atlas_backgrounds.json). Data files are
not redistributed in this repository. Obtain the original HDF5 files
from the official [GBT archive directory](https://bldata.berkeley.edu/ATLAS/GB_ATLAS/)
before running:

```bash
python scripts/validate_atlas_backgrounds.py --data-dir /path/to/atlas-files
python scripts/validate_atlas_backgrounds.py --data-dir /path/to/atlas-files \
  --window-set offcenter --out reports/atlas_offcenter_backgrounds.json
```

The products have 279 integrations, 65,536 channels per file, approximately
2.861 kHz channel width and 1.074 s integration spacing. Before inspecting
power, we selected the first 64 integrations and two 256-channel
windows at the centers of coarse channels 16 and 48 in stored order.
The three scans and two windows each give six windows, **not six
independent observations**. Injected tracks have 10 trial seeds per
strength (1, 2, 4 times each row's median power), for 180 total
injections per window set. Both methods use the same power array,
strongest-track recovery rule and fixed excess-power threshold of 6.
Threshold 6 is not a calibrated telescope false-alarm probability.

| Central windows | Raw SSPHex | Channel-median normalized |
|---|---:|---:|
| Unmodified-background top score above 6 | 6/6 | 0/6 |
| Strength 1, injected track recovered | 0/60 | 60/60 |
| Strength 2, injected track recovered | 0/60 | 60/60 |
| Strength 4, injected track recovered | 0/60 | 60/60 |

The central windows had a large stationary feature at channel 127 in
ascending order, with median power 244–293 times the typical channel
median. This is a measured background feature, not an identified
celestial or interference source. The raw search's strongest score
was about 127.75 and corresponded to this stationary feature rather
than the injection. Column-median normalization reduced this dominance.

After observing the central-window behavior, we ran a clearly labeled
**secondary exploratory** off-center sensitivity check using different
fixed channel intervals in the same three files. Both raw and normalized
methods recovered 60/60 at each injected strength, and neither returned
an unmodified-background score above 6. These results are recorded in
[off-center trial results](atlas_offcenter_backgrounds.json).
They show that the improvement depends on structured background, not
that the normalized variant always outperforms the raw variant.

The injection scale and geometry are deliberately favorable engineering
tests: they add synthetic power, not coherent voltage signals, to measured
arrays. The mid-resolution bins are far too coarse to represent ordinary
slow (sub-Hz/s) astronomical Doppler drift at the injected bin rates. Existing
background features have unknown truth labels; do not call any of them
false positives. Shared background and seeds also prevent treating 180
injections as 180 independent telescope observations.

## Paired comparison with turboSETI 2.3.2

[turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/tree/2.3.2) is an
established narrowband drifting-signal search tool. This optional benchmark
uses the installed official 2.3.2 package in CPU mode, default non-flagging
configuration and DC blanking disabled. The three compared methods are
SSPHex raw, SSPHex column-median normalized, and turboSETI. The exact
same little-endian float32 64 x 512 power array is supplied to each
method. The HDF5 input frequency axis is descending for turboSETI;
the reference truth uses ascending channel coordinates.

The signed nonzero search range is ±32/63 Hz/s, with 1 Hz and 1 second
sampling. A zero-drift track is excluded from the comparison because
turboSETI's minimum-drift check excludes exactly zero. Strong positive
and negative signed smoke injections were recovered by all three methods,
validating the coordinate convention before scoring held-out results.
The strongest accepted track must lie within 2 channels of the injected
linear path at every row. Raw numeric score scales are **not** comparable.
The experiment is intentionally a bounded CPU engineering comparison,
not a throughput benchmark and not the full capabilities of turboSETI.

```bash
python -m pip install -r requirements-turboseti.txt
python scripts/compare_turboseti.py
```

The separate threshold calibration uses 60 background-only observations
(30 white, 30 structured) and a pooled higher empirical 95th percentile
of per-observation maxima for each method, using a strict above-threshold
decision. 160 held-out observations (20 per group) have disjoint seeds.
Every seed, input-array SHA-256, top track, score and recovery decision
is preserved in [calibration rows](turboseti_comparison/calibration.json)
and [held-out rows](turboseti_comparison/heldout.json); the
[summary](turboseti_comparison/summary.json) gives Wilson intervals for
each condition.

| Held-out group (20 observations each) | Raw SSPHex | Normalized SSPHex | turboSETI |
|---|---:|---:|---:|
| White no target, candidate count | 0 | 0 | 0 |
| Structured no target, candidate count | 4 | 3 | 5 |
| White target, strength 2, recovered | 0 | 18 | 0 |
| Structured target, strength 2, recovered | 0 | 20 | 0 |
| Structured target, strength 4, recovered | 2 | 20 | 0 |

The pooled calibration thresholds are 24.858 (raw SSPHex), 6.572
(normalized SSPHex), and 26.766 (turboSETI). The structured noise
candidate rates are not matched on the held-out set, despite calibrating
all three using the same target rule. A direct claim that SSPHex
outperforms turboSETI universally would be unsupported.

To show the effect of mixed environments, we also compute a secondary
background-specific threshold for each method using only the existing
calibration subset for the corresponding background type. With
background-specific white calibration, the meaningfully stronger comparison
is different:

| Held-out white group (20 observations) | Raw SSPHex | Normalized SSPHex | turboSETI |
|---|---:|---:|---:|
| No target, candidate count | 1 | 0 | 2 |
| Strength 1 recovered | 14 | 3 | 8 |
| Strength 2 recovered | 20 | 18 | 19 |
| Strength 4 recovered | 20 | 20 | 20 |

The background-specific thresholds and all results are in the summary.
This is exploratory because the background classification is supplied
by synthetic labels rather than inferred from real observations. It
shows why one must not use the mixed calibration failure to suggest
turboSETI cannot recover ordinary synthetic signals. The median
preprocessing can reduce weak signal sensitivity in clean backgrounds.
A robust survey would need realistic telescope data, better RFI labels,
larger independent samples, a predefined tolerance for achieved background
candidate rates, and review of the upstream algorithm configurations.

## Optional high-resolution range access (not a completed result)

The corresponding fine-resolution archive files are about 10 GB each.
An experimental [bounded HTTP range reader](../scripts/ranged_hdf5.py)
requires HTTPS, a known length and strong ETag, exact 206 and Content-Range
responses, and per-source byte, request and time budgets. It separately
records hashes of transferred ranges and extracted arrays, never falsely
claiming a checksum of an undownloaded full file. A real archive metadata
probe confirmed 2.794 Hz channel width and approximately 6.085 s
integration spacing. The full fine-resolution injection run was stopped
while waiting for remote range transfers; there are no fine-resolution
recovery results in this report. The range and selection safeguards have
offline tests, but the full remote experiment is not yet verified.

```bash
python scripts/validate_atlas_highres.py
```

Keep this experimental path separate from the completed mid-resolution
and paired synthetic results.

## What this means for SSPHex

The results support offering column-median normalization as an optional
preprocessing step depending on background; they do not validate it as
a default detector for all signals. They also provide a reproducible
baseline comparison to established software. Physical hardware remains
unverified. Perform repeated passive recordings from a calibrated
reference, retain raw data and sampling settings, independently check
the sample clock and frequency reference, and report calibration and
background limitations as described in [stress validation](STRESS_VALIDATION.md).
Do not present the tool as having detected a new astronomical signal,
measured a physical false-positive rate or established a scientific
performance lead over turboSETI.
