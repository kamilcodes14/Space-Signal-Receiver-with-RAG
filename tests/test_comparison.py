import hashlib
import io
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_turboseti import simulation, matches, summarize_by_background, NT, NF, write_h5, METHODS
from ranged_hdf5 import RangeFile
from validate_atlas_highres import selection
from validate_atlas_backgrounds import load_window, STARTS, TIME_STEPS, CHANNELS


def test_benchmark_identical_power_and_track_sign():
    for sign in (-1,1):
        a,truth=simulation(99,'white',20.,sign*.25)
        b,truth2=simulation(99,'white',20.,sign*.25)
        assert a.dtype==np.dtype('<f4') and a.shape==(NT,NF)
        assert np.array_equal(a,b) and np.array_equal(truth,truth2)
        assert matches({'start':truth[0],'drift':sign*.25},truth)
        assert not matches({'start':truth[0],'drift':-sign*.25},truth)
        assert hashlib.sha256(a.tobytes()).hexdigest()==hashlib.sha256(b.tobytes()).hexdigest()


def test_h5_roundtrip_uses_descending_frequency_with_original_power(tmp_path):
    import h5py
    a,_=simulation(100,'structured',2.)
    fn=tmp_path/'trial.h5';write_h5(a,fn)
    with h5py.File(fn,'r') as h:
        d=h['data'];assert d.shape==(NT,1,NF)
        assert d.attrs['foff']==-1e-6 and d.attrs['tsamp']==1
        assert np.array_equal(np.asarray(d[:,0,:])[:,::-1],a)


def test_background_calibration_never_uses_test_scores():
    cal=[];test=[]
    for bg in ('white','structured'):
        for score in (3,4,5):
            cal.append({'group':'noise_'+bg,**{m:{'score':score,'matches':False} for m in METHODS}})
        for group in ('noise_'+bg,bg+'_1',bg+'_2',bg+'_4'):
            test.append({'group':group,**{m:{'score':99,'matches':not group.startswith('noise')} for m in METHODS}})
    result=summarize_by_background(cal,test)
    assert result['thresholds']['turboseti']=={'white':5.,'structured':5.}
    assert result['results']['turboseti']['white_2']['count']==1


class FakeResponse(io.BytesIO):
    def __init__(self,body,headers,status=206):
        super().__init__(body);self.headers=headers;self.status=status
    def geturl(self):return 'https://example.org/file'


def test_range_reader_exact_partial_and_budget():
    data=b'abcdefghijklmnop';etag='"revision"'
    def respond(req,timeout):
        if req.get_method()=='HEAD':
            return FakeResponse(b'',{'Content-Length':str(len(data)),'ETag':etag},200)
        span=req.headers['Range'].split('=')[1]
        start,end=map(int,span.split('-'))
        assert req.headers['If-match']==etag
        return FakeResponse(data[start:end+1],{'ETag':etag,'Content-Range':f'bytes {start}-{end}/{len(data)}'})
    with patch('ranged_hdf5.urllib.request.urlopen',side_effect=respond):
        with RangeFile('https://example.org/file',block_size=4,max_bytes=8) as f:
            assert f.read(2)==b'ab'
            f.seek(3);assert f.read(2)==b'de'
            assert f.bytes_read==8 and f.requests==2
            f.seek(8)
            with pytest.raises(OSError,match='budget'):f.read(1)
            assert f.provenance()['full_source_sha256'] is None


def test_range_reader_refuses_full_response_and_wrong_revision():
    for bad in ('status','etag'):
        def respond(req,timeout):
            if req.get_method()=='HEAD':
                return FakeResponse(b'',{'Content-Length':'32','ETag':'"revision"'},200)
            return FakeResponse(b'x'*4,{'ETag':'"wrong"' if bad=='etag' else '"revision"','Content-Range':'bytes 0-3/32'},200 if bad=='status' else 206)
        with patch('ranged_hdf5.urllib.request.urlopen',side_effect=respond):
            with RangeFile('https://example.org/file',block_size=4) as f:
                with pytest.raises(OSError,match='partial content'):f.read(1)


def test_highres_geometry_inside_chunk():
    start,f,dt=selection({'fch1':1688.0,'foff':-2.7939677238464355e-6,'tsamp':6.084537},(49,1,67108864),(1,1,1048576))
    assert start//1048576==(start+127)//1048576
    assert abs(np.mean(f)-1600.)<.001
    assert dt>0
    with pytest.raises(ValueError,match='unavailable'):
        selection({'fch1':2200.,'foff':-1e-6,'tsamp':1.},(49,1,1000),(1,1,128))

def test_prefetch_uses_cached_compressed_ranges():
    data=b'abcdefghijklmnop';etag='"revision"'
    def respond(req,timeout):
        if req.get_method()=='HEAD':
            return FakeResponse(b'',{'Content-Length':str(len(data)),'ETag':etag},200)
        start,end=map(int,req.headers['Range'].split('=')[1].split('-'))
        return FakeResponse(data[start:end+1],{'ETag':etag,'Content-Range':f'bytes {start}-{end}/{len(data)}'})
    with patch('ranged_hdf5.urllib.request.urlopen',side_effect=respond):
        with RangeFile('https://example.org/file',block_size=4,max_bytes=8) as f:
            f.prefetch([(0,3),(8,11)],workers=2)
            assert f.bytes_read==8 and f.requests==2
            f.seek(8);assert f.read(4)==b'ijkl'
            f.seek(1);assert f.read(2)==b'bc'
            assert f.requests==2
