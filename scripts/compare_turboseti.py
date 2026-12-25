"""Matched-input synthetic comparison with official turboSETI 2.3.2, not survey validation."""
import argparse, contextlib, hashlib, importlib.metadata, io, json, logging, platform, sys, tempfile
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from detector import dedoppler_search, normalize_channel_medians
from stress_validate import fractional_tone, wilson

NT,NF=64,512
BASE=1420.0
DRIFTS=np.r_[np.arange(-32,0),np.arange(1,33)]/(NT-1)
LIMIT=float(DRIFTS[-1]); FLOOR=2.0
METHODS=('ssph_raw','ssph_median','turboseti')

def simulation(seed, background, strength=0., signed_drift=None):
    rng=np.random.default_rng(seed); t=np.arange(NT,dtype=float); x=np.linspace(-1,1,NF)
    v=rng.normal(size=(NT,NF))+1j*rng.normal(size=(NT,NF))
    if background=='structured':
        gain=1+.25*np.sin(2*np.pi*t/NT+rng.uniform(-np.pi,np.pi))
        v*=np.sqrt(gain[:,None]*(.8+.55*x*x+.18*np.cos(4*x))[None,:])
        for j in range(4):
            center=rng.uniform(60,NF-60); amplitude=rng.uniform(5,15) if j==0 else rng.uniform(3,8)
            active=np.ones(NT) if j==0 else abs(t-rng.uniform(0,NT-1))<rng.uniform(2,8)
            phase=np.exp(1j*rng.uniform(-np.pi,np.pi,NT))
            v+=np.sqrt(amplitude)*active[:,None]*phase[:,None]*fractional_tone(NF,np.full(NT,center))
    elif background!='white':
        raise ValueError('Unknown background')
    truth=None
    if strength:
        start=rng.uniform(.35*NF,.65*NF)
        drift=signed_drift if signed_drift is not None else rng.choice((-1,1))*rng.uniform(.15,.48)
        truth=start+drift*t
        phase=np.exp(1j*rng.uniform(-np.pi,np.pi,NT)); v+=np.sqrt(2*strength)*phase[:,None]*fractional_tone(NF,truth)
    return np.asarray(np.abs(v)**2,dtype='<f4'),truth

def write_h5(p,path):
    with h5py.File(path,'w') as h:
        h.attrs['CLASS']='FILTERBANK'; h.attrs['VERSION']='1.0'
        d=h.create_dataset('data',data=p[:,None,::-1]); d.dims[0].label='time'; d.dims[1].label='feed_id'; d.dims[2].label='frequency'
        for k,v in dict(fch1=BASE+(NF-1)*1e-6,foff=-1e-6,tsamp=1.,tstart=57000.,nchans=NF,nifs=1,nbits=32,nfpc=NF,source_name='SYNTHETIC_COMPARISON',src_raj=0.,src_dej=0.,telescope_id=6,machine_id=0,data_type=1).items(): d.attrs[k]=v

def turbo(p,work):
    from turbo_seti.find_doppler.find_doppler import FindDoppler
    h5=work/'trial.h5'; out=work/'trial.dat'; write_h5(p,h5)
    # capture noisy stdout (not errors); fresh run never reuses an earlier output.
    out.unlink(missing_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        fd=FindDoppler(datafile=str(h5),max_drift=LIMIT,min_drift=0.,snr=FLOOR,out_dir=str(work),n_coarse_chan=1,gpu_backend=False,blank_dc=False,flagging=False,log_level_int=logging.ERROR)
        fd.search(n_partitions=1)
    if not out.is_file(): raise RuntimeError('turboSETI did not create output .dat')
    candidates=[]
    for line in out.read_text().splitlines():
        if not line.strip() or line.startswith('#'): continue
        fields=line.split(); drift,score,freq=float(fields[1]),float(fields[2]),float(fields[3])
        if not np.isfinite([drift,score,freq]).all(): raise ValueError('Nonfinite turboSETI output')
        # Frequency, not the suppression-range freq_start/end fields.
        candidates.append({'start':(freq-BASE)*1e6,'drift':drift,'score':score})
    return max(candidates,key=lambda c:c['score'],default=None)

def strongest(p,method,work):
    if method=='turboseti': return turbo(p,work)
    q=normalize_channel_medians(p) if method=='ssph_median' else p
    hits=dedoppler_search(q,DRIFTS,n_sigma=FLOOR,min_coverage=1.,max_candidates=1)
    if not hits:return None
    c=hits[0]; return {'start':float(c['start_freq_bin']),'drift':float(c['drift_rate_bins_per_step']),'score':float(c['snr'])}

def matches(candidate,truth):
    return bool(candidate is not None and truth is not None and np.all(np.abs(candidate['start']+candidate['drift']*np.arange(NT)-truth)<=2.))

def trial(seed,background,strength,work,group,drift=None):
    p,truth=simulation(seed,background,strength,drift)
    r={'seed':seed,'group':group,'strength':strength,'float32_power_sha256':hashlib.sha256(p.tobytes()).hexdigest(),'truth_endpoints_bins':None if truth is None else [float(truth[0]),float(truth[-1])]}
    for method in METHODS:
        top=strongest(p,method,work);r[method]={'candidate':top,'score':top['score'] if top else 0.,'matches':matches(top,truth)}
    return r

def summarize_by_background(cal,test):
    """Secondary analysis: calibrate separately on each known background.
    These thresholds are learned solely from calibration rows, not held-out
    observations. This avoids pooled interference penalizing clean windows.
    """
    thresholds={}; results={}
    for m in METHODS:
        thresholds[m]={};results[m]={}
        for bg in ('white','structured'):
            t=max(FLOOR,float(np.quantile([r[m]['score'] for r in cal if r['group']=='noise_'+bg],.95,method='higher')))
            thresholds[m][bg]=t
            for g in ('noise_'+bg,bg+'_1',bg+'_2',bg+'_4'):
                rows=[r for r in test if r['group']==g]
                accepted=[r for r in rows if r[m]['score']>t]
                k=len(accepted) if g.startswith('noise') else sum(r[m]['matches'] for r in accepted)
                results[m][g]={'metric':'background_candidate_rate' if g.startswith('noise') else 'strongest_track_recall',
                    'count':int(k),'n':len(rows),'rate':float(k/len(rows)),'wilson95':wilson(k,len(rows)),
                    'wrong_accepted_top':None if g.startswith('noise') else len(accepted)-int(k)}
    return {'thresholds':thresholds,'results':results,
            'scope':'Separate calibration distributions for white and structured backgrounds; not a general deployment classifier.'}


def evaluate(work,ncal,nhold):
    # Fixed strong signed smoke checks exclude accidental frequency/sign reversal.
    smoke=[trial(501010+i,'white',20.,work,'signed_smoke',sign*16/(NT-1)) for i,sign in enumerate((-1,1))]
    if not all(row[m]['matches'] for row in smoke for m in METHODS):
        raise RuntimeError('Signed smoke mismatch: '+json.dumps(smoke))
    cal=[];test=[]
    for i,bg in enumerate(('white','structured')):
        cal.extend(trial(510000+i*10000+j,bg,0.,work,'noise_'+bg) for j in range(ncal))
        print('calibration',bg,'complete',flush=True)
    thresholds={m:max(FLOOR,float(np.quantile([r[m]['score'] for r in cal],.95,method='higher'))) for m in METHODS}
    for i,bg in enumerate(('white','structured')):
        test.extend(trial(610000+i*10000+j,bg,0.,work,'noise_'+bg) for j in range(nhold))
        for k,strength in enumerate((1.,2.,4.)):
            test.extend(trial(710000+i*10000+k*1000+j,bg,strength,work,f'{bg}_{strength:g}') for j in range(nhold))
        print('held-out',bg,'complete',flush=True)
    results={}
    for m in METHODS:
        results[m]={}
        for g in sorted({r['group'] for r in test}):
            rows=[r for r in test if r['group']==g];accepted=[r for r in rows if r[m]['score']>thresholds[m]]
            k=len(accepted) if g.startswith('noise') else sum(r[m]['matches'] for r in accepted)
            results[m][g]={'metric':'background_candidate_rate' if g.startswith('noise') else 'strongest_track_recall','count':int(k),'n':len(rows),'rate':float(k/len(rows)),'wilson95':wilson(k,len(rows)),'wrong_accepted_top':None if g.startswith('noise') else len(accepted)-int(k)}
    return {'scope':'Paired synthetic engineering comparison; no astronomical discovery or physical false alarm claim.','versions':{x:importlib.metadata.version(x) for x in ('turbo-seti','numpy','h5py','blimpy','numba')},'python':platform.python_version(),'config':{'nt':NT,'nf':NF,'df_hz':1,'dt_s':1,'max_drift_hz_s':LIMIT,'nonzero_signed_grid':True,'blank_dc':False,'target_calibration':'Pooled background maxima empirical 95th percentile; strict >; disjoint test seeds','cal_per_bg':ncal,'test_per_group':nhold,'match':'All rows within 2 channels of injected linear path using reported start frequency/drift'},'thresholds':thresholds,'results':results,'background_specific':summarize_by_background(cal,test),'limitations':['The score definitions differ; raw threshold magnitudes are not comparable.','The heldout achieved background candidate rates may differ; do not claim matched false-alarm performance if they differ.','Synthetic interference conditions are simplified and not real survey data.','Only strongest candidate is scored; search suppression, channelization and preprocessing differ between tools.','A candidate in structured interference is a background candidate, not a labeled instrument false positive.']},smoke,cal,test

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--calibration-per-bg',type=int,default=30);p.add_argument('--heldout-per-group',type=int,default=20);p.add_argument('--out',type=Path,default=Path('reports/turboseti_comparison'));a=p.parse_args()
    if not 5<=a.calibration_per_bg<=100 or not 5<=a.heldout_per_group<=100:p.error('Use 5–100 independent trials per group')
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='compare-',dir=a.out) as tmp:
        summary,smoke,cal,test=evaluate(Path(tmp),a.calibration_per_bg,a.heldout_per_group)
    for name,data in [('summary.json',summary),('smoke.json',smoke),('calibration.json',cal),('heldout.json',test)]: (a.out/name).write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
