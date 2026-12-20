"""Two owner threads; same view and frame order as serial. No session sharing."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

class DualC7x:
    def __init__(self,factory):
        self.pools=[ThreadPoolExecutor(max_workers=1,thread_name_prefix=f'c7x{n}') for n in (1,2)]
        self.sessions={}
        self.info=None
        def create(i):
            session=factory(i+1)
            self.sessions[i]=session
            return session.get_inputs(),session.get_outputs(),session.get_providers()
        try:
            meta=[pool.submit(create,i).result() for i,pool in enumerate(self.pools)]
            def sig(m):
                i,o,p=m
                return ([(v.name,tuple(v.shape),v.type) for v in i],
                        [(v.name,tuple(v.shape),v.type) for v in o],p)
            if sig(meta[0])!=sig(meta[1]):raise RuntimeError('C7x session metadata mismatch')
            self.info=meta[0]
        except BaseException:
            self.close()
            raise

    def get_inputs(self):return self.info[0]
    def get_outputs(self):return self.info[1]
    def get_providers(self):return self.info[2]

    def run_three(self,name,crops):
        if len(crops)!=3:raise ValueError('Dual C7x requires three fixed views')
        def call(i,x):
            # Per-view input from prepare_views is already an independent array.
            out=self.sessions[i].run(['dets','labels'],{name:x})
            return [np.ascontiguousarray(v).copy() for v in out]
        a=self.pools[0].submit(call,0,crops[0][3])
        b=self.pools[1].submit(call,1,crops[1][3])
        x,y=a.result(),b.result()
        z=self.pools[0].submit(call,0,crops[2][3]).result()
        return x,y,z

    def close(self):
        for i,pool in enumerate(self.pools):
            # Release the underlying C session on its dedicated owner thread.
            pool.submit(lambda k: self.sessions.pop(k,None) is not None,i).result()
            pool.shutdown(wait=True)
        self.pools=[]
