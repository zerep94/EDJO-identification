# Requires edjo 2.x (pip install "edjo<3"): part of the 2.x methodology review, which compared the published code's
# length measure and the cos(latitude) metric with the paper's method; both options were removed in 3.0.
import sys, time, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'src'))
from synth import *; from harness_legacy import run_original
from edjo.detect import detect_day, GridContext
from edjo.params import EDJOParams
step=float(sys.argv[1]); n=int(sys.argv[2]); kw=eval(sys.argv[3]) if len(sys.argv)>3 else {}
seed=int(sys.argv[4]) if len(sys.argv)>4 else 7
lat,lon=make_grid(step); area=grid_area(lat,lon); w=make_winds(n,lat,lon,seed=seed)
t=time.time(); ref,_=run_original(w,lat,lon,area,ucrit=kw.get('ucrit',8),min_length=kw.get('min_length',1661),min_zonal=kw.get('min_zonal',20)); t_ref=time.time()-t
ctx=GridContext(lat,lon,area,EDJOParams.published(ucrit=kw.get('ucrit',8),min_length_km=kw.get('min_length',1661),min_zonal_extent_deg=kw.get('min_zonal',20)))
t=time.time(); new=[detect_day(w[i],ctx) for i in range(n)]; t_new=time.time()-t
km={'major':'major_axis_length','minor':'minor_axis_length'}
mis=0; maxrel=0; tot=0
for a,b in zip(ref,new):
    if len(a)!=len(b): mis+=1; continue
    for oa,ob in zip(a,b):
        tot+=1
        for k in ['phibar','lambdabar','alpha','umean','umass','area','major']:
            x=oa[k]; y=ob[km.get(k,k)]; maxrel=max(maxrel,abs(x-y)/max(abs(x),1e-12))
        x=abs(oa['minor']); y=ob['minor_axis_length']   # original can return a ~1e-12 complex number for a 1-cell-wide object
        maxrel=max(maxrel, abs(x-y)/max(abs(x),1e-12) if x>1e-6 else abs(y))
print(f"grid {step}deg {kw} seed {seed}: {n} days, {tot} objects | days with differing object count: {mis} | max rel diff: {maxrel:.1e} | original {t_ref:.2f}s new {t_new:.3f}s  x{t_ref/t_new:.0f} ({t_new/n*1000:.2f} ms/day)")
