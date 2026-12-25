"""Bounded range-based high-resolution injection checks on public GBT OFF scans.

The original files are about 10 GB each. Only HDF5 metadata and necessary
compressed chunks are transferred. The complete archive files are not
downloaded or hashed. Source ETag, transferred range hashes and extracted
array SHA-256 are reported separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import h5py
import hdf5plugin
import numpy as np
from ranged_hdf5 import RangeFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from inject_background import evaluate_background

BASE="https://bldata.berkeley.edu/ATLAS/GB_ATLAS/"
PUBLIC_RELEASE="https://seti.berkeley.edu/atlas/"
FILES={
 "blc23_guppi_61027_17543_DIAG_3I_ATLAS_OFF_0014.rawspec.0000.h5":(10191722143,'"69442f3c-25f79569f"'),
 "blc23_guppi_61027_18179_DIAG_3I_ATLAS_OFF_0016.rawspec.0000.h5":(10177907367,'"6944311e-25ea68aa7"'),
 "blc23_guppi_61027_18814_DIAG_3I_ATLAS_OFF_0018.rawspec.0000.h5":(10192739799,'"69443304-25f88ddd7"'),
}
# Target center fixed before observing power: 1600 MHz in the L receiver.
TARGET_CENTER_MHZ=1600.0
NT,NF=16,128
TRIALS=20
MAX_BYTES=80*1024*1024


def selection(header,shape,chunks):
    if len(shape)!=3 or shape[0]<NT or shape[1]!=1 or chunks is None or chunks[2]<NF:
        raise ValueError('Unexpected high-resolution HDF5 shape/chunk dimensions')
    f0,foff,dt=[float(header[k]) for k in ('fch1','foff','tsamp')]
    if not np.isfinite([f0,foff,dt]).all() or foff==0 or dt<=0:
        raise ValueError('Invalid axes')
    center=round((TARGET_CENTER_MHZ-f0)/foff)
    if not 0<=center<shape[2]:
        raise ValueError('Predeclared center unavailable in the selected node')
    # Clamp the window to the same HDF5 channel chunk rather than doubling download.
    chunk_start=(center//chunks[2])*chunks[2]
    chunk_end=min(shape[2],chunk_start+chunks[2])
    if chunk_end-chunk_start<NF:
        raise ValueError('Short chunk')
    start=max(chunk_start,min(center-NF//2,chunk_end-NF))
    freqs=f0+foff*np.arange(start,start+NF)
    return start,freqs,dt


def run_one(name,expected):
    url=BASE+name
    with RangeFile(url,max_bytes=MAX_BYTES) as reader:
        if (reader.length,reader.etag)!=expected:
            raise ValueError('Published revision differs; refuse to silently reselect')
        with h5py.File(reader,'r') as f:
            data=f['data'];hdr=data.attrs
            start,freqs,dt=selection(hdr,data.shape,data.chunks)
            chunk_pos=(start//data.chunks[2])*data.chunks[2]
            chunks=[data.id.get_chunk_info_by_coord((i,0,chunk_pos)) for i in range(NT)]
            ranges=[(c.byte_offset,c.byte_offset+c.size-1) for c in chunks if c.byte_offset is not None and c.size>0]
            if len(ranges)!=NT:
                raise ValueError('Unexpected unallocated HDF5 chunks')
            obs={'filename':name,'source_name':str(hdr['source_name']),
                 'start_mjd':float(hdr['tstart']),'source_ra_hours':float(hdr['src_raj']),
                 'source_dec_deg':float(hdr['src_dej']),'full_shape':list(data.shape),
                 'chunks':list(data.chunks),
                 'stored_channel_start':start,'time_selection':[0,NT],
                 'shape':[NT,NF],'channel_spacing_hz':abs(float(hdr['foff']))*1e6,
                 'integration_spacing_s':dt}
        print(name, 'prefetching',len(ranges),'compressed chunks',sum(b-a+1 for a,b in ranges),'bytes',flush=True)
        reader.prefetch(ranges,workers=4)
        reader.seek(0)
        with h5py.File(reader,'r') as f:
            power=np.array(f['data'][:NT,0,start:start+NF],dtype='<f4')
        if freqs[0]>freqs[-1]:
            power=np.ascontiguousarray(power[:,::-1]);freqs=freqs[::-1]
        obs.update({'frequency_centers_mhz':[float(freqs[0]),float(freqs[-1])],
                    'extracted_ascending_float32_sha256':hashlib.sha256(power.tobytes()).hexdigest()})
        obs['range_provenance']=reader.provenance()
    obs['injection']=evaluate_background(power,TRIALS)
    print(name,obs['range_provenance']['transferred_bytes'],obs['injection']['recovery'],flush=True)
    return obs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('reports/atlas_highres_backgrounds.json'))
    a=p.parse_args()
    observations=[run_one(name,expected) for name,expected in FILES.items()]
    result={'source':PUBLIC_RELEASE,'scope':'Exploratory injection on bounded high-resolution real telescope OFF-source scans',
            'config':{'center_mhz':TARGET_CENTER_MHZ,'integrations':NT,'channels':NF,'trials_per_strength':TRIALS,
                      'max_range_bytes_per_source':MAX_BYTES,'selection_declared_before_power_inspection':True},
            'python':platform.python_version(),'numpy':np.__version__,'observations':observations,
            'limitations':['Distinct scans of a single telescope campaign, not independent instruments or campaigns.',
                          'Shared background per scan; injected trials are not independent telescope observations.',
                          'Unknown existing interference; a candidate is not a known false positive.',
                          'Power-only injection; no coherent phase or absolute calibration.',
                          'Full source files were not downloaded or hashed; ETag/length pin the source revision and exact transferred ranges and extracted arrays are hashed.']}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
