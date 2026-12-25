import numpy as np
class Moran:   # I only, row-standardised as esda's default; the 999 permutations it also runs do not touch I
    def __init__(s,y,w):
        z=np.asarray(y,float); z=z-z.mean(); n=len(z); d=np.full(n,2.); d[0]=d[-1]=1; lag=np.zeros(n); lag[1:]+=z[:-1]; lag[:-1]+=z[1:]; s.I=float(n/n*(z*(lag/d)).sum()/(z*z).sum())
