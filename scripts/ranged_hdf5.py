"""Bounded, revision-pinned HTTP Range reading for public HDF5 observations."""
import hashlib
import io
import re
import urllib.request
import threading
import time
from concurrent.futures import ThreadPoolExecutor


class RangeFile(io.RawIOBase):
    """Read-only seekable file. Never accepts a whole-file 200 response."""
    def __init__(self, url, max_bytes=80*1024*1024, block_size=262144,
                 max_requests=512, timeout=45, max_seconds=180):
        super().__init__()
        self.url, self.max_bytes, self.block_size = url, max_bytes, block_size
        self.max_requests, self.timeout = max_requests, timeout
        self.deadline=time.monotonic()+max_seconds
        if not url.startswith("https://"):
            raise ValueError("HTTPS is required")
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD',
                headers={'Accept-Encoding':'identity'}),timeout=timeout) as r:
            if not r.geturl().startswith('https://'):
                raise ValueError('HTTPS redirect required')
            self.length=int(r.headers['Content-Length'])
            self.etag=r.headers.get('ETag')
        if not self.etag or self.etag.startswith('W/') or self.length<=0:
            raise ValueError('A strong ETag and known file length are required')
        self.pos=0
        self.bytes_read=0
        self.requests=0
        self.read_log=[]
        self.cache={}
        self.exact_cache={}
        self._reserved=0
        self._lock=threading.Lock()

    def readable(self): return True
    def seekable(self): return True
    def writable(self): return False
    def tell(self): return self.pos
    def seek(self,offset,whence=io.SEEK_SET):
        p = offset if whence==io.SEEK_SET else self.pos+offset if whence==io.SEEK_CUR else self.length+offset if whence==io.SEEK_END else -1
        if p<0: raise ValueError("Invalid seek")
        self.pos=p
        return self.pos

    def _range(self,start,end):
        size=end-start+1
        remaining=self.deadline-time.monotonic()
        if remaining<=0:
            raise OSError("HTTP range time budget exceeded")
        if start<0 or end>=self.length or size<=0:
            raise OSError("Invalid HTTP byte range")
        with self._lock:
            if self.requests>=self.max_requests or self.bytes_read+self._reserved+size>self.max_bytes:
                raise OSError("HTTP range budget exceeded")
            self.requests+=1
            self._reserved+=size
        hdr={'Range':f'bytes={start}-{end}','If-Match':self.etag,'Accept-Encoding':'identity'}
        req=urllib.request.Request(self.url,headers=hdr)
        try:
            with urllib.request.urlopen(req,timeout=min(self.timeout,remaining)) as r:
                if r.status != 206 or r.headers.get('ETag') != self.etag:
                    raise OSError("Server did not return revision-matched partial content")
                m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                if not m or tuple(map(int,m.groups()))!=(start,end,self.length):
                    raise OSError("Unexpected Content-Range")
                data=r.read(size+1)
                if len(data)!=size:
                    raise OSError("Short or oversize HTTP range")
            with self._lock:
                self.bytes_read+=len(data)
                self.read_log.append({'start':start,'end':end,'sha256':hashlib.sha256(data).hexdigest()})
            return data
        finally:
            with self._lock:
                self._reserved-=size

    def prefetch(self,ranges,workers=4):
        """Download exact compressed HDF5 chunks concurrently, outside HDF5's global lock."""
        todo=sorted(set(ranges)-self.exact_cache.keys())
        if time.monotonic()>=self.deadline:
            raise OSError("HTTP range time budget exceeded")
        if not 1<=workers<=4 or any(end<start or start<0 or end>=self.length for start,end in todo):
            raise ValueError("Invalid prefetch limits")
        if self.bytes_read+sum(end-start+1 for start,end in todo)>self.max_bytes:
            raise OSError("Prefetch exceeds range byte budget")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending=[(key,pool.submit(self._range,*key)) for key in todo]
            for key,future in pending:
                self.exact_cache[key]=future.result()

    def read(self,size=-1):
        if self.pos>=self.length: return b''
        if size is None or size<0: size=self.length-self.pos
        size=min(size,self.length-self.pos)
        if size==0:return b''
        start=self.pos;end=start+size
        cached=next((data[start-a:end-a] for (a,b),data in self.exact_cache.items() if a<=start and end-1<=b),None)
        if cached is not None:
            data=cached
        elif size>=self.block_size:
            data=self._range(start,end-1)
        else:
            chunks=[]
            k=start
            while k<end:
                base=(k//self.block_size)*self.block_size
                if base not in self.cache:
                    self.cache[base]=self._range(base,min(self.length-1,base+self.block_size-1))
                b=self.cache[base]
                n=min(end-k,len(b)-(k-base))
                if n<=0: raise OSError('Range cache made no progress')
                chunks.append(b[k-base:k-base+n]);k+=n
            data=b''.join(chunks)
        self.pos=end
        return data

    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data
        return len(data)

    def write(self,*args,**kwargs): raise io.UnsupportedOperation("Read-only range file")

    def provenance(self):
        return {'url':self.url,'source_length':self.length,'source_etag':self.etag,
                'transferred_bytes':self.bytes_read,'requests':self.requests,
                'ranges':sorted(self.read_log,key=lambda r:(r['start'],r['end'])),'full_source_sha256':None}
