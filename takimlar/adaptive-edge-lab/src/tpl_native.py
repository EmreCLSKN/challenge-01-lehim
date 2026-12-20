import ctypes as c
from pathlib import Path
import numpy as np

def sampler():
    lib=c.CDLL(str(Path(__file__).with_name('gemstone_template.so')))
    D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    U=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    lib.sample_bgr.argtypes=[U,c.c_int,c.c_int,D,F]
    lib.sample_bgr.restype=c.c_int
    lib.template_sim.argtypes=[F,F]
    lib.template_sim.restype=c.c_float
    def vec(im,box):
        h,w=im.shape[:2]
        out=np.empty(243,np.float32)
        if lib.sample_bgr(im,w,h,np.ascontiguousarray(box,dtype=np.float64),out):
            return out
    def cosine(a,b):return float(lib.template_sim(a,b))
    return vec,cosine
