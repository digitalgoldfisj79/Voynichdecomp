"""T28: Python side of the C count (s154_slope.c)."""
import ctypes, numpy as np
_L = ctypes.CDLL('/home/claude/work/libslope.so'); _I = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'); _D = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_L.slope.argtypes = [_I, _I, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _D]; _L.rewrap.argtypes = [_I, _I, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _D]
def encode(lines, coder):
    lab = {}; code = np.array([lab.setdefault(coder(w), len(lab)) for l in lines for w in l], dtype=np.int32); return code, np.array([len(l) for l in lines], dtype=np.int32), len(lab)
def slope(enc, nmin=5, nmax=9999, nsh=1000, seed=1):
    o = np.zeros(3); _L.slope(enc[0], enc[1], len(enc[1]), enc[2], nmin, nmax, nsh, seed, o); return dict(effect=float(o[0]), null_sd=float(o[1]), z=float(o[0] / o[1]) if o[1] > 0 else 0.0, n=int(o[2]))
def rewrap(enc, nmin=5, nmax=9999, nsh=60, nrw=40, seed=2):
    o = np.zeros(nrw); _L.rewrap(enc[0], enc[1], len(enc[1]), enc[2], nmin, nmax, nsh, nrw, seed, o); return dict(mean=float(o.mean()), sd=float(o.std(ddof=1)))
