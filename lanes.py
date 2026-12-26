"""Detect blank text dividers with visible writing on both sides.

Pure 2D routine. Input: uint8, bright ink, zero outside the canvas.
Pixel coordinates index centers and are always in the original image, x first.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, binary_closing
from scipy.signal import find_peaks


@dataclass
class Band:
    """Map all spatial distances through cells with side height / 300."""
    ink: np.ndarray
    support: np.ndarray
    density: np.ndarray
    a: np.ndarray
    b: np.ndarray
    void: np.ndarray
    gain: np.ndarray
    block: int

    @property
    def shape(self):
        return self.ink.shape

    def locate(self, index):
        return (index + 0.5) * self.block - 0.5


def _window(x,lo,hi):
    """Mean over [center+lo, center+hi); outside values are zero."""
    cols=np.arange(x.shape[1])
    run=np.pad(x.cumsum(axis=1,dtype=float),((0,0),(1,0)))
    return (run[:,(cols+hi).clip(0,len(cols))]-run[:,(cols+lo).clip(0,len(cols))])/(hi-lo)


def features(image):
    if image.ndim!=2 or image.dtype!=np.uint8 or min(image.shape)<256:
        raise ValueError('Need a grayscale uint8 image of at least 256 pixels per side.')
    block=max(1,round(len(image)/300))
    rows,cols=(x//block for x in image.shape)
    # Pool boolean masks before filtering. The highest-resolution intermediates are bytes.
    A=image[:rows*block,:cols*block].reshape(rows,block,cols,block)
    ink=(A>=135).mean(axis=(1,3))
    black=(A<=6).mean(axis=(1,3))
    v=lambda z:uniform_filter1d(z,25,axis=0,mode='constant')
    left,right=_window(ink,-53,-16),_window(ink,17,54)
    a,b=v(left),v(right)
    core=v(_window(ink,-7,8))
    # Boundaries should contain a strip of surviving papyrus, not merely a no-data trace.
    void=_window(black,-3,4)
    blank=v(_window(black,-7,8))
    weaker=np.minimum(a,b)
    # Saturate rich flanks. Strong ink on only one side is not positive evidence.
    flank=np.clip((weaker-.025)/.070,0,1)
    gain=(flank*(1-np.minimum(1,core/(.003+weaker*.70)))-np.minimum(1,4*blank))
    support=(weaker>=.042)&(core<weaker*.55)&(blank<=.08)
    return Band(ink,support,core,a,b,void,gain,block)


def seeds(band):
    # A seed is a prominent minimum of ink with two-sided support on many scanlines.
    h,w=band.shape
    trace=gaussian_filter1d((band.gain.clip(0,1)*band.support).mean(axis=0),3)
    peaks,_=find_peaks(trace,height=.145,prominence=.060,distance=max(1,round(.23*h)))
    return [(int(i),float(trace[i])) for i in peaks if min(i,w-1-i)>=40]


def _path(gain,anchor):
    """Finite dynamic program. Moves of one cell cost 0.08. Hard bound on drift."""
    n,m=gain.shape
    xs=np.arange(max(0,anchor-24),min(m,anchor+25))
    cost=gain[:,xs]-.00065*(xs-anchor)**2
    prev=cost[0].copy()
    back=np.empty(cost.shape,dtype=np.int16)
    for y in range(1,n):
        buf=np.pad(prev,1,constant_values=-np.inf)
        moves=np.stack((prev,buf[:-2]-.08,buf[2:]-.08))
        back[y]=np.take([0,-1,1],np.argmax(moves,axis=0))
        prev=moves.max(axis=0)+cost[y]
    idx=int(np.argmax(prev))
    path=np.empty(n,dtype=int)
    for y in range(n-1,-1,-1):
        path[y]=xs[idx]
        if y: idx+=int(back[y,idx])
    return path


def runs(mask):
    """Yield start, stop (excluded) for each True run, including at the edges."""
    start,stop=np.nonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))[0].reshape(-1,2).T
    return list(zip(start,stop))


def _flank_peaks(ink,path,ys,left):
    lo,hi=(-53,-16) if left else (17,54)
    line=_window(ink,lo,hi)[ys,path[ys]]
    local=gaussian_filter1d(line,1.3)
    return len(find_peaks(local,height=.070,distance=11,prominence=.050)[0])


def paths(band,straight=False,debug=False):
    """Return one longest supported run per seed. Never close across invalid paper."""
    n,m=band.shape
    proposals=[]
    for anchor,quality in seeds(band):
        p=np.full(n,anchor,dtype=int) if straight else _path(band.gain,anchor)
        idx=(np.arange(n),p)
        good=band.support[idx]
        # Close only short interruptions in the evidence from the neighboring text.
        supported=binary_closing(good,np.ones(10,bool))
        supported &= band.void[idx]<.20
        supported &= (p>36)&(p<m-37)
        choices=[]
        for start,stop in runs(supported):
            if stop-start<.30*n: continue
            ys=np.arange(start,stop)
            scores=band.gain[ys,p[ys]]
            peaks=[_flank_peaks(band.ink,p,ys,k) for k in (True,False)]
            if min(peaks)<4 or good[ys].mean()<.75 or scores.mean()<.43: continue
            coords=np.stack([band.locate(p[ys]),band.locate(ys)],axis=1)
            choices.append(dict(anchor=round(band.locate(anchor),2),
                x=float(np.median(coords[:,0])),support=round(float(good[ys].mean()),5),
                measured_gain=round(float(scores.mean()),5),strength=round(quality,6),
                peaks=peaks,length=int(stop-start)*band.block,pixels=coords.tolist()))
        if debug: print('seed',anchor,round(quality,2),round(good.mean(),2),
                         [(int(i),int(j)) for i,j in runs(supported) if j-i>=18])
        if choices:proposals.append(max(choices,key=lambda p:(p['length'],p['measured_gain'])))
    return proposals
