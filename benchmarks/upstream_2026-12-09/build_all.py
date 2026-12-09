import time, torch
from common import *
t=time.time(); e=load_ours_causal(); print("ours causal", time.time()-t, [s for s in dir(e) if not s.startswith('_')])
t=time.time(); u,_,_=load_up(); print("up", time.time()-t, [s for s in dir(u) if not s.startswith('_')])
t=time.time(); ops=load_ours_noncausal(); ops.load_extension(verbose=False); print("ours noncausal", time.time()-t)
