import sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/p) for p in ['src','scripts']]
from stress_validate import fractional_tone, simulation, normalize_columns, evaluate, track_matches
from inject_background import inject, evaluate_background
from quality import sdr_preflight, from_axes


def test_fractional_tone_energy_and_determinism():
    assert np.allclose(np.sum(np.abs(fractional_tone(192,np.array([42.33,80.,0.,191.])))**2,axis=1),1)
    p,t=simulation(123,'structured',2.)
    p2,t2=simulation(123,'structured',2.)
    assert p.shape==(48,192) and t.shape==(48,)
    assert np.array_equal(p,p2) and np.array_equal(t,t2)
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.allclose(np.median(normalize_columns(p),axis=0),1.)


def test_mismatch_at_interior_rejected():
    top={'start_freq_bin':4.,'drift_rate_bins_per_step':1.}
    assert track_matches(top,np.array([4.,5.,6.,7.]))
    assert not track_matches(top,np.array([4.,8.,6.,7.]))


def test_heldout_split():
    summary,calibration,rows=evaluate(2,2)
    assert len(calibration)==4 and len(rows)==22
    assert not {r['seed'] for r in calibration}&{r['seed'] for r in rows}
    assert len({r['seed'] for r in rows})==len(rows)
    assert all(v>=6 for v in summary['thresholds'].values())


def test_background_injection_no_mutation():
    p,_=simulation(1,'structured')
    before=p.copy()
    mixed,truth=inject(p,3,2.)
    assert np.array_equal(p,before)
    assert (mixed>=p).all()
    assert np.allclose((mixed-p).sum(axis=1),2*np.median(p,axis=1))
    assert (truth>=0).all() and (truth<p.shape[1]).all()
    r=evaluate_background(p,2)
    assert len(r['trials'])==6
    assert 'false_positive_rate' not in r


def test_sdr_geometry_guard():
    r=sdr_preflight()
    assert not r['geometry_pass']
    assert r['channel_width_hz']==1000
    assert np.isclose(r['expected_channel_traversal'],.000102)
    assert from_axes(1420.+np.arange(256)*1e-6,np.arange(64),.4)['geometry_pass']
    with pytest.raises(ValueError): from_axes([1,3,6],[0,1],.4)
    with pytest.raises(ValueError): sdr_preflight(target_drift_hz_s=0.)


def test_cli_preflight_and_reject_before_opening_hardware():
    import json
    import subprocess
    root = Path(__file__).resolve().parents[1]
    argv = [sys.executable, str(root/'src'/'app.py')]
    result = subprocess.run(argv+['--sdr-preflight'],capture_output=True,text=True)
    assert result.returncode == 0
    assert json.loads(result.stdout)['geometry_pass'] is False
    result = subprocess.run(argv+['--source','rtlsdr','--required-drift-hz-s','0.4'],capture_output=True,text=True)
    assert result.returncode == 2
    assert 'cannot span even two channels' in result.stderr


def test_cli_explicit_preprocessing(tmp_path):
    import json
    import subprocess
    root = Path(__file__).resolve().parents[1]
    log=tmp_path/'normalized.json'
    result = subprocess.run([sys.executable, str(root/'src'/'app.py'),
        '--preprocess','median_normalized','--threshold','7.15',
        '--out',str(tmp_path/'waterfall.png'),'--log',str(log)],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    record=json.loads(log.read_text())
    assert record['preprocessing']=='median_normalized'
    assert record['parameters']['threshold']==7.15
    assert 'attenuate' in record['preprocessing_limitations']
