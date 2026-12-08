"""Run the ORIGINAL algorithm (unchanged functions.py / my_regions.py) on numpy arrays,
replicating the diagnostics section of the original driver script."""
import sys, numpy as np
_here = __import__('pathlib').Path(__file__).resolve().parent
sys.path.insert(0, str(_here / 'iris_shim')); sys.path.insert(0, str(_here.parent / 'legacy'))
from functions import blob_finder
from my_regions import EDJregion
class _Coord:
    def __init__(s,p): s.points=p
class FakeCube:
    def __init__(s,data,lat,lon): s.data=data; s._lat=lat; s._lon=lon
    def copy(s): return FakeCube(s.data.copy(),s._lat,s._lon)
    def coord(s,n): return _Coord(s._lat if n=='latitude' else s._lon)
def run_original(wind,lat,lon,area,ucrit=8,min_length=1661,min_zonal=20):
    cube=FakeCube(wind,lat,lon); grid=FakeCube(area,lat,lon)
    regions,floods,maxima,uc=blob_finder(cube,ucrit,grid,min_length,min_zonal)
    out=[]
    for i in range(len(wind)):
        objs=[]
        for k,reg in enumerate(regions[i]):
            e=EDJregion(reg[0],floods[i][k],wind[i],area,lon,lat)
            objs.append(dict(phibar=e.phibar(),lambdabar=e.lambdabar(),alpha=e.alpha(),
                             umean=e.mean_intensity(),umass=e.mass(),area=e.region_area(),
                             major=e.get_axis_length(),minor=e.get_axis_width()))
        out.append(objs)
    return out, uc
