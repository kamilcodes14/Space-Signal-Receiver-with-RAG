"""Bounded injection recovery on public 3I/ATLAS OFF-source GBT scans.

Three distinct integrations/pointings, one campaign and receiver. Each
analysis window is predeclared from header indices rather than power.
No candidate is labeled an extraterrestrial signal or a false positive.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import h5py
import hdf5plugin  # register compression filters used in Breakthrough Listen HDF5
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from inject_background import evaluate_background
from stress_validate import top_track

BASE = "https://bldata.berkeley.edu/ATLAS/GB_ATLAS/"
SOURCE = "https://seti.berkeley.edu/atlas/"
FILES = {
    "blc21_guppi_61027_17543_DIAG_3I_ATLAS_OFF_0014.rawspec.0002.h5": ("cf5969af38d6842c5f20ffbd6e73b41b5acd34c4a80e46ce58933249b3aef7bf",51657023),
    "blc21_guppi_61027_18179_DIAG_3I_ATLAS_OFF_0016.rawspec.0002.h5": ("946447065fe97665f783cc7794a4caf2cc8d462413e03b052272b1f05da49931",51573911),
    "blc21_guppi_61027_18814_DIAG_3I_ATLAS_OFF_0018.rawspec.0002.h5": ("16102729b13bb4059f450aa7478413aa5a89e9068af5fcc9f82f03f5e16d44de",51527890),
}
TIME_STEPS = 64
CHANNELS = 256
COARSE_WIDTH = 1024
# Two predetermined interior windows, at approximately 1/4 and 3/4 of the
# 64-coarse-channel file in stored channel order, avoiding coarse-band edges.
STARTS = (16*COARSE_WIDTH+(COARSE_WIDTH-CHANNELS)//2,
          48*COARSE_WIDTH+(COARSE_WIDTH-CHANNELS)//2)
OFFCENTER_STARTS=(16*COARSE_WIDTH+128,48*COARSE_WIDTH+128)
TRIALS = 10


def load_window(data, start):
    if data.ndim != 3 or data.shape[1] != 1 or data.shape[0] < TIME_STEPS or data.shape[2] < start+CHANNELS:
        raise ValueError("Unexpected observation shape")
    header = data.attrs
    fch1, foff, dt = [float(header[name]) for name in ("fch1","foff","tsamp")]
    if not np.isfinite([fch1,foff,dt]).all() or foff == 0 or dt <= 0:
        raise ValueError("Bad frequency/time header")
    power = np.asarray(data[:TIME_STEPS,0,start:start+CHANNELS],dtype=float)
    freqs = fch1+foff*np.arange(start,start+CHANNELS)
    if foff < 0:
        power,freqs=power[:,::-1],freqs[::-1]
    return power, freqs, dt


def diagnostics(power):
    median=np.median(power,axis=0)
    top=top_track(power,'raw')
    return {"brightest_median_channel":int(np.argmax(median)),
            "peak_to_typical_channel_median_ratio":float(np.max(median)/np.median(median)),
            "strongest_raw_track":top}


def run(directory,window_set='central'):
    starts=STARTS if window_set=='central' else OFFCENTER_STARTS
    observations=[]
    for name,(expected,nbytes) in FILES.items():
        file=directory/name
        if file.stat().st_size != nbytes:
            raise ValueError(f"Unexpected size: {name}")
        with file.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected SHA-256: {name}")
        with h5py.File(file,"r") as f:
            data=f["data"]
            head=data.attrs
            row={"filename":name,"url":BASE+name,"sha256":digest,"bytes":nbytes,
                 "source_name":str(head["source_name"]),"start_mjd":float(head["tstart"]),
                 "source_ra_hours":float(head["src_raj"]),"source_dec_deg":float(head["src_dej"]),
                 "full_shape":list(data.shape),"windows":[]}
            for start in starts:
                p,freqs,dt=load_window(data,start)
                # Same fixed seeds across distinct windows enable paired engineering comparison.
                result=evaluate_background(p,TRIALS)
                row["windows"].append({"stored_channel_start":start,
                    "time_selection":[0,TIME_STEPS],"shape":list(p.shape),
                    "frequency_centers_mhz":[float(freqs[0]),float(freqs[-1])],
                    "channel_spacing_hz":abs(float(head["foff"]))*1e6,"integration_spacing_s":dt,
                    "diagnostics":diagnostics(p),**result})
            observations.append(row)
    return {"scope":"Injected-track recovery on three distinct OFF-source scans of one GBT campaign",
            "source":SOURCE,"python":platform.python_version(),"numpy":np.__version__,
            "design":{"window_set":window_set,"selection":"first 64 integrations; two fixed-index 256-channel windows inside coarse channels 16 and 48 in stored order", "selected_before_power_inspection":window_set=="central", "selection_note":"Off-center is a secondary exploratory sensitivity check chosen after the central-window results." if window_set=="offcenter" else "Central windows chosen using header only.",
                      "trials_per_strength_per_window":TRIALS,"strengths_relative_to_row_median":[1,2,4],
                      "threshold":6,"indices_defined_from_header":True},
            "observations":observations,
            "limitations":["Three separate scan pointings, same campaign/receiver; not independent instruments or campaigns.",
                           "Six windows, not six independent telescope observations; injected trials in one window share background.",
                           "Mid-resolution channels are about 2.86 kHz, so the injected channel drift does not represent slow narrowband astronomical drift.",
                           "Unknown existing signals and interference; the unmodified background can contain real candidates.",
                           "Power-only injections; no phase cross-terms, no absolute calibration, and no measured real-data false-alarm probability."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("reports/atlas_backgrounds.json"))
    p.add_argument("--window-set",choices=["central","offcenter"],default="central")
    args=p.parse_args()
    result=run(args.data_dir,args.window_set)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    for obs in result["observations"]:
        print(obs["filename"],[(w["stored_channel_start"],w["background_top_score"],w["recovery"]) for w in obs["windows"]],flush=True)


if __name__ == "__main__":
    main()
