import numpy as np
from scipy.ndimage import gaussian_filter
R=6371e3
def make_grid(step, lat0=75., lat1=15., lon0=-60., lon1=0.):
    lat=np.arange(lat0,lat1-1e-9,-step); lon=np.arange(lon0,lon1+1e-9,step)
    return lat.astype(np.float64), lon.astype(np.float64)
def grid_area(lat,lon):
    dl=np.radians(abs(lon[1]-lon[0])); dp=np.radians(abs(lat[1]-lat[0]))
    return (R**2*np.cos(np.radians(lat))[:,None]*dl*dp*np.ones(len(lon))[None,:]).astype(np.float64)
def make_winds(n,lat,lon,seed=0):
    rng=np.random.default_rng(seed); step=abs(lon[1]-lon[0])
    LAT,LON=np.meshgrid(lat,lon,indexing='ij'); out=np.empty((n,len(lat),len(lon)),np.float32)
    for t in range(n):
        f=np.full(LAT.shape,-2.0)
        for j in range(rng.choice([0,1,1,1,1,2],p=[.05,.2,.25,.25,.1,.15]) ):
            lat_c=rng.normal(46,9); tilt=np.radians(rng.normal(8,12)); lon_c=rng.uniform(-45,-15)
            amp=rng.uniform(8,28); L=rng.uniform(12,45); W=rng.uniform(4,10)
            dx=(LON-lon_c); dy=(LAT-lat_c)
            u= dx*np.cos(tilt)+dy*np.sin(tilt); v=-dx*np.sin(tilt)+dy*np.cos(tilt)
            f+=amp*np.exp(-(u/L)**2-(v/W)**2)
        f+=gaussian_filter(rng.normal(0,1,LAT.shape),max(1.0,3.0/step))*rng.uniform(2,6)*max(1.0,np.sqrt(3.0/step))*0.6
        out[t]=f.astype(np.float32)
    return out
