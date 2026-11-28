"""Synthetic CCTA teaching images (NOT patient data).

One parametric LAD with an intermediate proximal-mid lesion is defined in vessel coordinates
(s = distance along the vessel, u = up/down, v = sideways, all in mm). The straightened CPR,
the cross-sections and the plaque-analysis overlays are all cut from that same model, so they
agree with each other. The axial slice is a separate schematic heart cross-section.

usage: python -I make_ccta_panels.py <output folder>
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

# ---------------- vessel model (mm, Hounsfield units) ----------------
LEN = 100.0                      # LAD length shown in the CPR
LES_S, LES_HALF = 36.0, 7.0      # lesion centre and half-length
CALC_S = 31.5                    # spot calcification

def smooth_bump(s, c, half):
    t = np.clip(1 - ((s - c) / half) ** 2, 0, 1)
    return t * t * (3 - 2 * t)

def lumen_r(s):
    base = 1.85 - 0.95 * (s / LEN)               # gentle taper
    return base * (1 - 0.60 * smooth_bump(s, LES_S, LES_HALF))   # ~60% diameter narrowing

def outer_r(s):                                  # positive remodelling at the lesion
    return 1.85 - 0.95 * (s / LEN) + 0.35 + 0.45 * smooth_bump(s, LES_S, LES_HALF * 1.25)

def lumen_off(s):                                # eccentric plaque pushes lumen toward the epicardial side
    return -0.85 * smooth_bump(s, LES_S, LES_HALF)

HU = dict(contrast=450, fat=-95, myo=105, fibro=75, lap=15, calc=950, wall=55, lung=-820)

def hu_field(s, u, v):
    s, u, v = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float), np.asarray(v, float))
    out = np.full(s.shape, HU['fat'], float)
    # myocardium beneath the groove (u > 0 is toward the heart)
    myo_top = 3.2 + 0.25 * np.sin(s / 9.0)
    out[u > myo_top] = HU['myo']
    rl, ro = lumen_r(s), outer_r(s)
    du = u - lumen_off(s)
    d_l = np.sqrt(du ** 2 + v ** 2)
    d_o = np.sqrt(u ** 2 + v ** 2)
    in_vessel = d_o < ro
    plaque_zone = in_vessel & (d_l >= rl)
    bump = smooth_bump(s, LES_S, LES_HALF * 1.2)
    out[in_vessel] = HU['wall']
    pl = plaque_zone & (bump > 0.05)
    out[pl] = HU['fibro']
    # low-attenuation necrotic core in the thickest part of the plaque
    core = pl & (np.sqrt((u - 0.9) ** 2 + v ** 2) < 0.75 * bump) & (np.abs(s - LES_S) < LES_HALF * 0.7)
    out[core] = HU['lap']
    # spot calcium on the myocardial side
    calc = np.sqrt((s - CALC_S) ** 2 / 1.4 + (u - 1.35) ** 2 + (v - 0.3) ** 2) < 0.75
    out[calc] = HU['calc']
    out[d_l < rl] = HU['contrast']
    # side branches: first diagonal (leaves sideways/up) and first septal (dives into the myocardium)
    for s0, dirn, r in ((22.0, -1, 0.75), (27.0, +1, 0.55)):
        along = (s - s0)
        if dirn < 0:   # diagonal: shows as a stub on the epicardial side in this CPR plane
            dd = np.sqrt((along - (-u - 1.0) * 0.6) ** 2 + v ** 2)
            br = (dd < r) & (u < -1.0) & (u > -9)
        else:          # septal: runs down into the myocardium
            dd = np.sqrt((along - (u - 2.0) * 0.35) ** 2 + v ** 2)
            br = (dd < r) & (u > 1.5) & (u < 12)
        out[br] = HU['contrast'] * 0.9
    return out

def ct_look(hu, px_mm, sigma_mm=0.3, noise=20):
    img = gaussian_filter(hu, sigma_mm / px_mm)                          # scanner blur (also gives calcium blooming)
    n = gaussian_filter(rng.normal(0, 1, hu.shape), 0.35 / px_mm)
    n *= noise / (n.std() + 1e-9)
    return img + n

def window(hu, level=200, width=800):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

meta = {"note": "synthetic teaching data; not from any patient",
        "lesion_center_mm": LES_S, "lesion_half_mm": LES_HALF, "calc_mm": CALC_S}

# ---------------- 1) straightened CPR ----------------
PX = 0.1                                   # mm per pixel
S = np.arange(0, LEN, PX); U = np.arange(-14, 14, PX)
ss, uu = np.meshgrid(S, U)
cpr_hu = hu_field(ss, uu, 0.0)
cpr = ct_look(cpr_hu, PX)
Image.fromarray(window(cpr)).save(os.path.join(OUT, "cpr.png"))
meta["cpr"] = {"width": len(S), "height": len(U), "mm_per_px": PX, "u_min": -14}

# ---------------- 2) cross-sections (reference, minimal lumen) ----------------
PXC = 0.03
V = np.arange(-4.5, 4.5, PXC); UU = np.arange(-4.5, 4.5, PXC)
vv, uc = np.meshgrid(V, UU)
for name, s0 in (("xs_ref", 14.0), ("xs_mla", LES_S)):
    hu = hu_field(s0, uc, vv)
    img = ct_look(hu, PXC)
    Image.fromarray(window(img)).resize((480, 480), Image.LANCZOS).save(os.path.join(OUT, name + ".png"))
    d_ref = 2 * lumen_r(14.0); d_here = 2 * lumen_r(s0)
    meta[name] = {"s_mm": s0, "lumen_diam_mm": round(d_here, 2), "remodeling_index": round(outer_r(s0) ** 2 / outer_r(14.0) ** 2, 2),
                  "lumen_area_mm2": round(np.pi * lumen_r(s0) ** 2, 2),
                  "vessel_area_mm2": round(np.pi * outer_r(s0) ** 2, 2)}
meta["diameter_stenosis_pct"] = round(100 * (1 - 2 * lumen_r(LES_S) / (2 * lumen_r(14.0))), 0)

# ---------------- 3) plaque-analysis colour overlays ----------------
def plaque_classes(hu_clean):
    cls = np.zeros(hu_clean.shape, np.uint8)
    cls[(hu_clean > 130) & (hu_clean < 600)] = 1        # lumen (contrast)
    cls[hu_clean >= 600] = 4                              # calcified
    cls[(hu_clean > 35) & (hu_clean < 100) & (np.abs(hu_clean - HU['fibro']) < 1)] = 2  # non-calcified (fibro-fatty)
    cls[np.abs(hu_clean - HU['lap']) < 1] = 3             # low-attenuation
    return cls
COL = {2: (245, 158, 11), 3: (220, 38, 38), 4: (250, 230, 90)}
def overlay(gray, cls, alpha=0.6):
    rgb = np.stack([gray] * 3, -1).astype(float)
    for k, c in COL.items():
        m = cls == k
        rgb[m] = rgb[m] * (1 - alpha) + np.array(c) * alpha
    return rgb.astype(np.uint8)
cls_cpr = plaque_classes(cpr_hu)
Image.fromarray(overlay(window(cpr), cls_cpr)).save(os.path.join(OUT, "cpr_plaque.png"))
hu_x = hu_field(LES_S, uc, vv)
img_x = window(ct_look(hu_x, PXC))
Image.fromarray(overlay(img_x, plaque_classes(hu_x))).resize((480, 480), Image.LANCZOS).save(os.path.join(OUT, "xs_mla_plaque.png"))
# plaque volumes over the lesion (mm^3), integrated from the same model
ds = 0.25; vol = {2: 0.0, 3: 0.0, 4: 0.0}
for s0 in np.arange(LES_S - LES_HALF * 1.3, LES_S + LES_HALF * 1.3, ds):
    c = plaque_classes(hu_field(s0, uc, vv))
    for k in vol: vol[k] += (c == k).sum() * PXC * PXC * ds
meta["plaque_volume_mm3"] = {"non_calcified": round(vol[2]), "low_attenuation": round(vol[3]),
                             "calcified": round(vol[4]), "total": round(sum(vol.values()))}

# ---------------- 4) schematic axial slice at mid-ventricular level ----------------
PXA = 0.5; X = np.arange(-120, 120, PXA); Y = np.arange(-120, 120, PXA)
xx, yy = np.meshgrid(X, Y)            # x: patient's left on screen right? radiology convention: patient's left = screen right
def ell(cx, cy, rx, ry, ang=0.0):
    a = np.radians(ang); dx, dy = xx - cx, yy - cy
    xr, yr = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    return (xr / rx) ** 2 + (yr / ry) ** 2 < 1
ax = np.full(xx.shape, -1000.0)                               # air
ax[ell(0, 5, 150, 112)] = HU['fat'] - 10                       # body (subcutaneous fat)
ax[ell(0, 5, 140, 102)] = 45                                   # chest wall muscle
ax[ell(-62, 8, 58, 78, -10)] = HU['lung']; ax[ell(62, 8, 58, 78, 10)] = HU['lung']   # lungs
ax[ell(8, -2, 62, 52, -25)] = HU['fat']                        # epicardial fat / heart envelope
ax[ell(8, -2, 56, 46, -25)] = HU['myo']                        # heart
ax[ell(26, 6, 22, 30, -25)] = 420                              # LV cavity (bright contrast)
ax[ell(-14, -14, 20, 26, -35)] = 300                           # RV cavity (contrast mixing)
ax[ell(-30, 30, 20, 16)] = 330                                 # RA
ax[ell(14, 38, 22, 12)] = 400                                  # LA
ax[ell(16, -32, 6, 4, -30)] = HU['fat']                        # anterior interventricular groove fat
lad_c = (16.0, -31.0)
ax[ell(*lad_c, 2.3, 2.3)] = HU['fibro']                        # plaque around LAD
ax[ell(lad_c[0] - 0.4, lad_c[1] - 0.6, 1.0, 1.0)] = HU['contrast']   # narrowed lumen
ax[ell(22, 72, 13, 13)] = 430                                  # descending aorta
ax[ell(4, 64, 7, 5)] = 30                                      # oesophagus
ax[ell(0, 98, 20, 18)] = 280; ax[ell(0, 98, 16, 14)] = 650     # vertebral body (cortex/marrow look)
ax[ell(0, -100, 16, 6)] = 700                                  # sternum
axial = ct_look(ax, PXA, sigma_mm=0.6, noise=18)
Image.fromarray(window(axial)).resize((600, 600), Image.LANCZOS).save(os.path.join(OUT, "axial.png"))
meta["axial"] = {"fov_mm": 240, "lad_mm": lad_c}

with open(os.path.join(OUT, "panels.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta, indent=2))
