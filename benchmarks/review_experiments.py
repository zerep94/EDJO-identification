# Requires edjo 2.x (pip install "edjo<3"): part of the 2.x methodology review, which compared the published code's
# length measure and the cos(latitude) metric with the paper's method; both options were removed in 3.0.
import sys, warnings, numpy as np
warnings.filterwarnings('ignore'); sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'src'))
import edjo
from edjo.detect import detect_day, GridContext, _legacy_length, _geodesic_length, _moments
from edjo.params import EDJOParams
from synth import make_grid, grid_area, make_winds
from harness_legacy import run_original
from scipy import ndimage
import functools

# The review measures each correction against the published configuration.
find_edjos = functools.partial(edjo.find_edjos, params=EDJOParams.published())

def analytic_fields(n, seed=0):
    """Smooth analytic fields, so the SAME weather can be sampled on any grid."""
    rng=np.random.default_rng(seed); days=[]
    for t in range(n):
        jets=[]
        for j in range(rng.choice([1,1,1,2])):
            jets.append((rng.normal(46,9), np.radians(rng.normal(8,12)), rng.uniform(-45,-15), rng.uniform(9,26), rng.uniform(12,40), rng.uniform(4,10)))
        modes=[(rng.normal(0,1.5), rng.uniform(1,4), rng.uniform(1,4), rng.uniform(0,2*np.pi), rng.uniform(0,2*np.pi)) for _ in range(6)]
        days.append((jets,modes))
    def sample(lat,lon):
        LAT,LON=np.meshgrid(lat,lon,indexing='ij'); out=np.empty((n,len(lat),len(lon)))
        for t,(jets,modes) in enumerate(days):
            f=np.full(LAT.shape,-2.0)
            for (lc,ti,lo,a,L,W) in jets:
                dx=LON-lo; dy=LAT-lc; u=dx*np.cos(ti)+dy*np.sin(ti); v=-dx*np.sin(ti)+dy*np.cos(ti)
                f+=a*np.exp(-(u/L)**2-(v/W)**2)
            for (amp,kx,ky,px,py) in modes:
                f+=amp*np.sin(2*np.pi*kx*LON/60+px)*np.sin(2*np.pi*ky*LAT/60+py)
            out[t]=f
        return out
    return sample

print("== E1: legacy vs paper-consistent (geodesic) length, same objects ==")
for step in (2.0,1.0,0.5,0.25):
    lat,lon=make_grid(step); area=grid_area(lat,lon)
    W=analytic_fields(400 if step>=1 else 120, seed=1)(lat,lon)
    ctx=GridContext(lat,lon,area,EDJOParams.published(min_length_km=0,min_zonal_extent_deg=0))
    ratios=[]; flips=0; n=0
    for F in W:
        lab,k=ndimage.label(F>=8,structure=np.ones((3,3)))
        for j,sl in enumerate(ndimage.find_objects(lab)):
            m=lab[sl]==j+1; rr,cc=np.nonzero(m); rows,cols=rr+sl[0].start,cc+sl[1].start
            if rows.size<4: continue
            mom=_moments(rows,cols,F,ctx)
            Ll=_legacy_length(rows,cols,m,sl[0].start,sl[1].start,ctx); Lg=_geodesic_length(m,sl[0].start,sl[1].start,mom,ctx)
            if Lg>500: ratios.append(Ll/Lg); n+=1; flips+= (Ll>1661)!=(Lg>1661)
    r=np.array(ratios)
    print(f" {step:4}deg: {n:4d} objects  legacy/geodesic median {np.median(r):.3f}  IQR [{np.percentile(r,25):.3f},{np.percentile(r,75):.3f}]  5-95% [{np.percentile(r,5):.2f},{np.percentile(r,95):.2f}]  pass/fail flips at L*=1661: {flips} ({100*flips/n:.1f}%)")

print("\n== E2: resolution dependence: same analytic weather on 2deg vs 0.25deg ==")
sample=analytic_fields(150, seed=2)
res={}
for step in (2.0,0.25):
    lat,lon=make_grid(step); W=sample(lat,lon)
    for meth in ("legacy","geodesic"):
        r=find_edjos(W,lat,lon,length_method=meth)
        res[(step,meth)]=r
for meth in ("legacy","geodesic"):
    a=res[(2.0,meth)]; b=res[(0.25,meth)]
    na,nb=a.n_objects,b.n_objects
    pa,pb=a.largest.phibar.to_numpy(),b.largest.phibar.to_numpy(); ok=~np.isnan(pa)&~np.isnan(pb)
    print(f" {meth:8s}: total objects 2deg={na.sum()} 0.25deg={nb.sum()} | days where object count differs: {(na!=nb).sum()}/{len(na)} | median |dphi| largest object {np.median(abs(pa[ok]-pb[ok])):.2f} deg")

print("\n== E3: 'daily mean' threshold in the original code ==")
lat,lon=make_grid(2); area=grid_area(lat,lon); W=make_winds(40,lat,lon,seed=4).astype(float)
_,uc=run_original(W,lat,lon,area,ucrit='daily mean')
true=[np.mean(f[f>0]) for f in W]
print(f" thresholds used by original: unique values {np.unique(np.round(uc.astype(float),3))[:5]} ...; actual daily means range {min(true):.2f}-{max(true):.2f}")

print("\n== E4: zonal-extent threshold: strict (code) vs inclusive (paper) on 2deg grid ==")
lat,lon=make_grid(2); area=grid_area(lat,lon); W=make_winds(3000,lat,lon,seed=5)
for inc in (False,True):
    r=find_edjos(W,lat,lon,inclusive_thresholds=inc); print(f" inclusive_thresholds={inc}: objects={r.n_objects.sum()}, days with >=1 object={np.sum(r.n_objects>0)}, two-object days={np.sum(r.n_objects==2)}")

print("\n== E5: tilt in angular vs physical metric for a jet with known physical tilt ==")
lat,lon=make_grid(0.25); area=grid_area(lat,lon)
for latc in (35,45,55,65):
    for phys_tilt in (10,20):
        LAT,LON=np.meshgrid(lat,lon,indexing='ij'); c=np.cos(np.radians(latc))
        x=(LON+30)*c; y=LAT-latc; t=np.radians(phys_tilt)   # local physical (km-proportional) coordinates
        u= x*np.cos(t)+y*np.sin(t); v=-x*np.sin(t)+y*np.cos(t)
        F=20*np.exp(-(u/14)**2-(v/3.5)**2)-1
        a=find_edjos(F,lat,lon,min_length_km=0,min_zonal_extent_deg=0).largest.alpha[0]
        b=find_edjos(F,lat,lon,min_length_km=0,min_zonal_extent_deg=0,physical_metric=True).largest.alpha[0]
        print(f"  centre {latc}N, true tilt {phys_tilt:2d}: alpha(paper, angular)={a:5.1f}  alpha(physical)={b:5.1f}  expected atan(cos*tan)={np.degrees(np.arctan(np.tan(t)*c)):5.1f}")

print("\n== E6: boundary truncation (jet running past 0E) ==")
latW=np.arange(75,14,-1.0); lonW=np.arange(-60,40.1,1.0)
LAT,LON=np.meshgrid(latW,lonW,indexing='ij'); t=np.radians(15)
dx=LON+5; dy=LAT-50; u=dx*np.cos(t)+dy*np.sin(t); v=-dx*np.sin(t)+dy*np.cos(t); F=20*np.exp(-(u/35)**2-(v/6)**2)-1
full=find_edjos(F,latW,lonW).largest.iloc[0]; cut=find_edjos(F[:,lonW<=0],latW,lonW[lonW<=0]).largest.iloc[0]
print(f"  full jet: phi={full.phibar:.1f} lambda={full.lambdabar:.1f} alpha={full.alpha:.1f} umass={full.umass:.2e}")
print(f"  cut at 0E: phi={cut.phibar:.1f} lambda={cut.lambdabar:.1f} alpha={cut.alpha:.1f} umass={cut.umass:.2e} touches_boundary={bool(cut.touches_boundary)}")

print("\n== E7: zero-filled no-object days in the original _lm output ==")
phi=np.r_[np.full(983,45.7),np.zeros(17)]   # 1.7% no-object days as in the paper
print(f"  mean phi with zeros included: {phi.mean():.2f} vs {45.7} -> bias {phi.mean()-45.7:.2f} deg; std inflates to {phi.std():.1f} deg")

print("\n== E8: misc ==")
print("  Lanczos weight sum:", edjo.filtering.weight_sum())
print("  default L* for 15-75N, 60W-0:", round(edjo.default_min_length_km(np.arange(75,14,-2.),np.arange(-60,0.1,2.)),1),"km; parallel arc length at 75N:", round(6371*np.cos(np.radians(75))*np.radians(60),1))

print("\n== E9: input ordering, hemisphere and domains crossing 0 deg longitude ==")
lat,lon=make_grid(2); area=grid_area(lat,lon); W=make_winds(800,lat,lon,seed=21).astype(float)
n1=np.array([len(r) for r in run_original(W,lat,lon,area)[0]])
n2=np.array([len(r) for r in run_original(W[:,::-1,:].copy(),lat[::-1].copy(),lon,area[::-1].copy())[0]])
n3=np.array([len(r) for r in run_original(W,lat,lon+30,area)[0]])
print(f"  original: descending lat {n1.sum()} objects | ascending lat {n2.sum()} ({(n1!=n2).sum()} days differ) | domain 30W-30E {n3.sum()}")
p1=find_edjos(W,lat,lon).n_objects; p2=find_edjos(W[:,::-1,:],lat[::-1],lon).n_objects; p3=find_edjos(W,lat,lon+30).n_objects
print(f"  package : descending {p1.sum()} | ascending {p2.sum()} | 30W-30E {p3.sum()}")
g1=find_edjos(W,lat,lon,length_method='geodesic').n_objects; g2=find_edjos(W[:,::-1,:].copy(),-lat[::-1],lon,length_method='geodesic').n_objects
print(f"  geodesic length: NH {g1.sum()} vs mirrored SH {g2.sum()} (identical per day: {np.array_equal(g1,g2)})")
