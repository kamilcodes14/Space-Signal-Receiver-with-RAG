"""Reproducible capture -> detect -> visualize -> JSON run-log pipeline."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from source import SimulatedSource, RTLSDRSource, FileSource
from detector import dedoppler_search, physical_candidates, normalize_channel_medians
from visualizer import plot_waterfall
from quality import sdr_preflight, from_axes

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['simulated', 'rtlsdr', 'file'], default='simulated')
    parser.add_argument('--freq-mhz', type=float, default=137.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-signal', action='store_true')
    parser.add_argument('--strength', type=float, default=3.0)
    parser.add_argument('--drift-hz-s', type=float, default=0.4)
    parser.add_argument('--file', type=Path)
    parser.add_argument('--f-start', type=float, help='MHz; file sub-band lower bound')
    parser.add_argument('--f-stop', type=float, help='MHz; file sub-band upper bound')
    parser.add_argument('--max-time-steps', type=int, default=256)
    parser.add_argument('--threshold', type=float, default=6.0)
    parser.add_argument('--preprocess', choices=['raw','median_normalized'], default='raw',
                        help='Experimental column-median normalization for moving tracks; may attenuate slow/stationary signals.')
    parser.add_argument('--max-drift-bins', type=float, default=1.0)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'waterfall.png')
    parser.add_argument('--log', type=Path, help='Run JSON path; default is a timestamped data/logs entry')
    parser.add_argument('--required-drift-hz-s', type=float, default=None,
                        help='SDR-only: refuse capture unless this positive drift magnitude spans 2 channels.')
    parser.add_argument('--sdr-preflight', action='store_true',
                        help='Print default SDR sampling geometry without opening hardware.')
    args = parser.parse_args()
    quality = None
    if args.sdr_preflight or args.source == 'rtlsdr':
        target = args.required_drift_hz_s if args.required_drift_hz_s is not None else .4
        try:
            quality = sdr_preflight(target_drift_hz_s=target)
        except ValueError as error:
            parser.error(str(error))
        if args.sdr_preflight:
            print(json.dumps(quality, indent=2))
            return
        if not quality['geometry_pass']:
            if args.required_drift_hz_s is not None:
                parser.error('Requested drift cannot span even two channels in this capture.')
            print('Warning: default SDR capture cannot resolve a 0.4 Hz/s drift; this is an unvalidated engineering capture.', file=sys.stderr)
    elif args.required_drift_hz_s is not None:
        parser.error('--required-drift-hz-s is for RTL-SDR only.')
    if args.source == 'file':
        if args.file is None:
            parser.error('--source file requires --file')
        source = FileSource(args.file, args.f_start, args.f_stop, args.max_time_steps)
    elif args.source == 'rtlsdr':
        source = RTLSDRSource(center_freq_hz=args.freq_mhz * 1e6)
    else:
        source = SimulatedSource(seed=args.seed, inject_signal=not args.no_signal,
                                 signal_strength=args.strength, drift_rate_hz_per_s=args.drift_hz_s)
    try:
        freqs, times, power = source.capture()
    finally:
        if hasattr(source, 'close'):
            source.close()
    if args.source == 'rtlsdr':
        try:
            quality = from_axes(freqs, times, target)
        except ValueError as error:
            parser.error(str(error))
        if args.required_drift_hz_s is not None and not quality['geometry_pass']:
            parser.error('Actual capture cannot resolve the explicitly requested drift magnitude.')
    search_power = normalize_channel_medians(power) if args.preprocess == "median_normalized" else power
    candidates = physical_candidates(dedoppler_search(search_power, n_sigma=args.threshold,
                                      max_drift_bins_per_step=args.max_drift_bins), freqs, times)
    plot_waterfall(freqs, times, power, candidates=candidates, out_path=args.out)
    now = datetime.now(timezone.utc)
    run = {
        'schema_version': 1, 'created_utc': now.isoformat(), 'source': args.source,
        'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'shape': list(power.shape), 'frequency_start_mhz': float(freqs[0]),
        'frequency_end_mhz': float(freqs[-1]), 'channel_width_hz': float((freqs[1]-freqs[0])*1e6),
        'integration_spacing_s': float(times[1]-times[0]),
        'truth': getattr(source, 'truth', None), 'candidates': candidates,
        'score_definition': 'sum of per-row mean-subtracted power / sqrt(sum of per-row variances)',
        'preprocessing': args.preprocess,
        'limitations': 'Candidate score is not a calibrated false-alarm probability. A track is not proof of celestial origin.'
    }
    if args.preprocess == 'median_normalized':
        run['preprocessing_limitations'] = 'Column normalization can attenuate stationary and slow signals; thresholds must be validated for each background. Waterfall shows original power.'
    if args.source == 'rtlsdr':
        run['sampling_geometry'] = quality
        run['hardware_validation'] = 'unverified'
    if args.source == 'file':
        with args.file.open('rb') as handle:
            run['input_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    log = args.log or ROOT/'src'/'data'/'logs'/f"run_{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(run, indent=2)+'\n')
    print(json.dumps({'candidates': len(candidates), 'top_candidate': candidates[0] if candidates else None,
                      'plot': str(args.out), 'log': str(log)}, indent=2))


if __name__ == '__main__':
    main()
