"""Inject fractional-channel power tracks into a predeclared real background.
This is exploratory same-background recovery—not independent noise trials.
Acquire an authorized public file yourself; the tool never downloads data.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detector import validate_power
from source import FileSource
from stress_validate import (fractional_tone, top_track, score, track_matches,
                              METHODS, FIXED_THRESHOLD)


def inject(power, seed, strength):
    p = validate_power(power)
    nt,nf = p.shape
    if nt < 16 or not 64 <= nf <= 512 or nt > 128:
        raise ValueError("Choose a bounded background (16–128 integrations, 64–512 channels).")
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Strength must be finite and nonnegative.")
    rng = np.random.default_rng(seed)
    # Stay well inside band and select a linear off-grid track. The actual
    # Hz/s depends on the data axes; the simulated coordinate is bins/step.
    max_drift=min(.5,.25*nf/(nt-1))
    start=rng.uniform(.4*nf,.6*nf)
    drift=rng.choice((-1,1))*rng.uniform(.25*max_drift,max_drift)
    centers=start+drift*np.arange(nt)
    # Power spectra do not retain voltage phase. Addition in power space is
    # a useful engineering check, not a coherent signal/instrument simulation.
    scale=np.median(p,axis=1)
    if np.any(scale<=0):
        raise ValueError("Cannot scale injection against nonpositive row medians.")
    return p+strength*scale[:,None]*np.abs(fractional_tone(nf,centers))**2,centers


def evaluate_background(power, trials=20):
    if not 1 <= trials <= 100:
        raise ValueError("Choose 1–100 exploratory trials per strength.")
    p=validate_power(power)
    nt,nf=p.shape
    if not 16<=nt<=128 or not 64<=nf<=512:
        raise ValueError("Choose a bounded background (16–128 integrations, 64–512 channels).")
    # Evaluate unchanged background once. Real data may already contain
    # transmitters: a candidate on it cannot be labeled false positive.
    background={m:score(top_track(p,m)) for m in METHODS}
    rows=[]
    for i,strength in enumerate((1.,2.,4.)):
        for j in range(trials):
            seed=410000+i*1000+j
            mixed,truth=inject(p,seed,strength)
            row={"strength_relative_to_row_median":strength,"seed":seed}
            for m in METHODS:
                top=top_track(mixed,m)
                row[m]={"score":score(top),"recovered":bool(score(top)>FIXED_THRESHOLD and track_matches(top,truth))}
            rows.append(row)
    summary={}
    for m in METHODS:
        summary[m]={}
        for strength in (1.,2.,4.):
            group=[r for r in rows if r["strength_relative_to_row_median"]==strength]
            count=sum(r[m]["recovered"] for r in group)
            summary[m][str(strength)]={"count":count,"n":len(group),"fraction":count/len(group)}
    return {"background_top_score":background,"fixed_excess_power_threshold":FIXED_THRESHOLD,
            "recovery":summary,"trials":rows,
            "limitations":["Single shared real background; trials are not independent observations.",
                           "Unknown existing signals/instrumental contamination; report candidates, not false positives.",
                           "Power-only injections; no phase cross-terms, calibration or RFI truth labels.",
                           "Synthetic threshold cannot establish a real-data false-alarm rate."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file",type=Path,required=True)
    p.add_argument("--sha256",required=True,help="Pre-recorded expected SHA-256 of file.")
    p.add_argument("--provenance",required=True,help="Public observatory/archive reference or observation ID.")
    p.add_argument("--f-start",type=float,required=True,help="Predeclared lower frequency in MHz.")
    p.add_argument("--f-stop",type=float,required=True,help="Predeclared upper frequency in MHz.")
    p.add_argument("--time-steps",type=int,default=64)
    p.add_argument("--trials",type=int,default=20)
    p.add_argument("--out",type=Path,default=Path("reports/real_background_injection.json"))
    a=p.parse_args()
    if not np.isfinite([a.f_start,a.f_stop]).all() or a.f_start>=a.f_stop or not 16<=a.time_steps<=128:
        p.error("Use increasing finite frequency bounds and 16–128 integrations.")
    if not a.provenance.strip() or len(a.sha256)!=64:
        p.error("Record the archive reference and a 64-character SHA-256 before validation.")
    with a.file.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest.lower()!=a.sha256.lower():
        p.error("File SHA-256 mismatch.")
    freqs,times,power=FileSource(a.file,a.f_start,a.f_stop,a.time_steps).capture()
    result=evaluate_background(power,a.trials)
    result.update({"scope":"Exploratory injected-track recovery on one predeclared real background",
                   "file":a.file.name,"sha256":digest,"provenance":a.provenance,
                   "requested_frequency_selection_mhz":[a.f_start,a.f_stop],
                   "actual_frequency_centers_mhz":[float(freqs[0]),float(freqs[-1])],
                   "channel_spacing_hz":float((freqs[1]-freqs[0])*1e6),
                   "integration_spacing_s":float(times[1]-times[0]),"shape":list(power.shape)})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
