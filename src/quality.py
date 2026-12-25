"""Sampling-geometry checks; not a calibration or detection guarantee."""
import math
import numpy as np


def resolution(channel_width_hz, integration_spacing_s, n_integrations,
               target_drift_hz_s=.4, minimum_bins=2.):
    values=(channel_width_hz,integration_spacing_s,target_drift_hz_s,minimum_bins)
    if not all(math.isfinite(float(v)) and float(v)>0 for v in values):
        raise ValueError("Sampling dimensions, target drift magnitude, and minimum bins must be finite and positive.")
    if not isinstance(n_integrations,(int,np.integer)) or n_integrations<2:
        raise ValueError("At least two integrations are required.")
    span=(n_integrations-1)*integration_spacing_s
    traversed=abs(target_drift_hz_s)*span/channel_width_hz
    return {"channel_width_hz":float(channel_width_hz),
            "integration_spacing_s":float(integration_spacing_s),
            "observation_span_s":float(span),
            "target_drift_magnitude_hz_s":float(target_drift_hz_s),
            "expected_channel_traversal":float(traversed),
            "minimum_channel_traversal":float(minimum_bins),
            "min_drift_magnitude_for_geometry_hz_s":float(minimum_bins*channel_width_hz/span),
            "geometry_pass":bool(traversed>=minimum_bins),
            "limitations":"Only geometric channel traversal; timing integrity, noise, calibration, interference, and detectability remain unverified."}


def sdr_preflight(sample_rate_hz=2.048e6,fft_size=2048,n_integrations=256,target_drift_hz_s=.4):
    if not math.isfinite(float(sample_rate_hz)) or sample_rate_hz<=0:
        raise ValueError("Sample rate must be finite and positive.")
    if not isinstance(fft_size,(int,np.integer)) or fft_size<2:
        raise ValueError("FFT length must be an integer >= 2.")
    return resolution(sample_rate_hz/fft_size,fft_size/sample_rate_hz,n_integrations,target_drift_hz_s)


def from_axes(freqs_mhz,times_s,target_drift_hz_s=.4):
    f,t=np.asarray(freqs_mhz,dtype=float),np.asarray(times_s,dtype=float)
    if f.ndim!=1 or t.ndim!=1 or min(f.size,t.size)<2 or not np.isfinite(f).all() or not np.isfinite(t).all():
        raise ValueError("Expected finite one-dimensional axes with at least two samples.")
    df,dt=(float(np.median(np.diff(f))),float(np.median(np.diff(t))))
    if df<=0 or dt<=0 or not np.allclose(np.diff(f),df,rtol=1e-5,atol=1e-12) or not np.allclose(np.diff(t),dt):
        raise ValueError("Sampling geometry requires uniform increasing coordinate axes.")
    return resolution(df*1e6,dt,len(t),target_drift_hz_s)
