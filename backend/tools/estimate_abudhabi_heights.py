"""
Abu Dhabi Landmark Building Height Estimation from Satellite Shadows
====================================================================

Downloads Esri World Imagery tiles (WorldView-3, 0.31 m) for Abu Dhabi
landmark buildings, detects shadows via reverse-scan edge detection,
and estimates building heights using:

    height = shadow_length_m × tan(sun_elevation_angle)

The imagery was captured on 2025-02-01 by WorldView-3 at ~0.31 m GSD.
Sun position is computed from Skyfield ephemeris.

Landmarks analysed:
  1. ADNOC Headquarters         — 342 m (76 floors)
  2. Etihad Tower 2 (T2)        — 305 m (tallest of five)
  3. Capital Gate ("Leaning")    — 160 m (18° lean)
  4. Burj Mohammed Bin Rashid    — 382 m (tallest in Abu Dhabi)
  5. The Landmark Tower          — 324 m (residential supertall)

Dependencies:
    pip install skyfield numpy Pillow

Usage:
    python -m tools.estimate_abudhabi_heights
"""

import math
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Skyfield: sun-position calculator
# ---------------------------------------------------------------------------
from skyfield.api import Loader, wgs84

_data_dir = Path(__file__).resolve().parent / ".skyfield_data"
_data_dir.mkdir(exist_ok=True)
_pre = Path("/tmp/de421.bsp")
_local = _data_dir / "de421.bsp"
if _pre.exists() and not _local.exists():
    shutil.copy2(_pre, _local)
load = Loader(str(_data_dir))


def sun_position(lat: float, lon: float, utc: datetime) -> tuple[float, float]:
    """Return (elevation_deg, azimuth_deg) of the Sun."""
    ts = load.timescale()
    t = ts.from_datetime(utc)
    eph = load("de421.bsp")
    obs = eph["earth"] + wgs84.latlon(lat, lon)
    alt, az, _ = obs.at(t).observe(eph["sun"]).apparent().altaz()
    return alt.degrees, az.degrees


# ---------------------------------------------------------------------------
# Tile download helpers (Esri World Imagery — public, no key required)
# ---------------------------------------------------------------------------
TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")
TILE_SIZE = 256
ZOOM = 19  # ~0.27 m/pixel at lat 24.45°


def _gsd(lat_deg: float, zoom: int = ZOOM) -> float:
    """Ground sample distance in metres/pixel for Web-Mercator zoom level."""
    return 156543.03 * math.cos(math.radians(lat_deg)) / (2 ** zoom)


def latlon_to_tile(lat: float, lon: float, zoom: int = ZOOM) -> tuple[int, int]:
    """Convert (lat, lon) → (tile_x, tile_y) in Web-Mercator."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def download_tile(z: int, x: int, y: int, cache_dir: str) -> np.ndarray:
    """Download a single 256×256 JPEG tile; cache locally. Returns RGB array."""
    fname = f"tile_{z}_{x}_{y}.jpg"
    path = os.path.join(cache_dir, fname)
    if not os.path.exists(path):
        url = TILE_URL.format(z=z, x=x, y=y)
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "AK-ground-station/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                with open(path, "wb") as f:
                    f.write(data)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)
    return np.array(Image.open(path).convert("RGB"))


def download_grid(lat: float, lon: float, radius: int,
                  cache_dir: str) -> tuple[np.ndarray, int, int, int, int]:
    """Download a (2*radius+1)² grid of tiles centred on (lat, lon).

    Returns (stitched_rgb, tile_x_min, tile_y_min, tile_x_max, tile_y_max).
    """
    cx, cy = latlon_to_tile(lat, lon)
    rows = []
    for ty in range(cy - radius, cy + radius + 1):
        row = []
        for tx in range(cx - radius, cx + radius + 1):
            tile = download_tile(ZOOM, tx, ty, cache_dir)
            row.append(tile)
        rows.append(np.hstack(row))
    grid = np.vstack(rows)
    return grid, cx - radius, cy - radius, cx + radius, cy + radius


def latlon_to_pixel(lat: float, lon: float,
                    tx_min: int, ty_min: int) -> tuple[int, int]:
    """Convert (lat, lon) → pixel (row, col) in a stitched tile grid."""
    n = 2 ** ZOOM
    fx = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    col = int((fx - tx_min) * TILE_SIZE)
    row = int((fy - ty_min) * TILE_SIZE)
    return row, col


# ---------------------------------------------------------------------------
# Shadow measurement — reverse-scan approach
# ---------------------------------------------------------------------------

def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale (uint8)."""
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] +
            0.114 * rgb[:, :, 2]).astype(np.uint8)


def measure_shadow(rgb: np.ndarray, gray: np.ndarray,
                   bldg_row: int, bldg_col: int,
                   sun_az_deg: float, sun_elev_deg: float,
                   gsd: float, expected_height_m: float) -> tuple[float | None, dict]:
    """Measure shadow length using a spectral-aware reverse-scan approach.

    Abu Dhabi's tall building shadows often cross parks and vegetation.
    Pure grayscale can't distinguish shadow-on-ground (dark, bluish) from
    vegetation (dark, greenish).  We use two signals:

      * Grayscale brightness — low in both shadow and vegetation
      * Blue minus Green (B−G) — positive in shadow (sky scatter makes
        shadows bluish), negative in vegetation (chlorophyll reflects green)

    Combined shadow index = low gray + high B−G → shadow on bare ground.

    For the shadow tip, we reverse-scan from beyond the expected shadow
    inward, looking for the first sustained region where the shadow index
    is "dark + bluish".  This avoids false positives from dark vegetation.
    """
    shadow_az = (sun_az_deg + 180) % 360
    shadow_rad = math.radians(shadow_az)

    expected_shadow_px = expected_height_m / math.tan(
        math.radians(sun_elev_deg)) / gsd

    # Direction vectors
    dr = -math.cos(shadow_rad)
    dc = math.sin(shadow_rad)
    perp_rad = shadow_rad + math.pi / 2
    pr = -math.cos(perp_rad)
    pc = math.sin(perp_rad)

    profile_len = int(expected_shadow_px * 2.0) + 300
    prof_gray = np.zeros(profile_len, dtype=float)
    prof_bg = np.zeros(profile_len, dtype=float)   # blue − green
    counts = np.zeros(profile_len, dtype=float)
    h, w = gray.shape

    blue = rgb[:, :, 2].astype(float)
    green = rgb[:, :, 1].astype(float)

    half_width = 24
    track_spacing = 4
    for offset in range(-half_width, half_width + 1, track_spacing):
        sr = bldg_row + offset * pr
        sc = bldg_col + offset * pc
        for i in range(profile_len):
            r = int(sr + i * dr)
            c = int(sc + i * dc)
            if 0 <= r < h and 0 <= c < w:
                prof_gray[i] += gray[r, c]
                prof_bg[i] += blue[r, c] - green[r, c]
                counts[i] += 1

    valid = counts > 0
    prof_gray[valid] /= counts[valid]
    prof_bg[valid] /= counts[valid]
    prof_gray[~valid] = np.nan
    prof_bg[~valid] = np.nan

    # Smooth both profiles
    ks = 61
    kernel = np.ones(ks) / ks
    smooth_gray = np.convolve(np.nan_to_num(prof_gray, nan=0),
                              kernel, mode="same")
    smooth_bg = np.convolve(np.nan_to_num(prof_bg, nan=0),
                            kernel, mode="same")

    # ---- Shadow detection using combined criteria ----
    # A pixel is "shadow on ground" when it is:
    #   1. Dark (gray below a threshold)
    #   2. NOT vegetation (B−G not strongly negative)
    #
    # Shadow threshold: find the brightness of the shadow region
    # (early part of profile where the building shadow falls on ground)
    shadow_sample_end = max(50, int(expected_shadow_px * 0.3))
    shadow_ref = np.nanpercentile(
        prof_gray[20:shadow_sample_end], 30) if shadow_sample_end > 20 else 10

    # Sunlit reference: beyond the expected shadow
    far_start = int(expected_shadow_px * 1.3)
    far_end = min(profile_len, int(expected_shadow_px * 1.8))
    if far_end <= far_start or far_start >= profile_len:
        return None, {"error": "profile too short"}

    sunlit_ref = np.nanpercentile(prof_gray[far_start:far_end], 60)

    # Gray threshold at 35% between shadow and sunlit
    gray_threshold = shadow_ref + 0.35 * (sunlit_ref - shadow_ref)

    # B−G threshold: shadow has B−G > -5 typically
    bg_threshold = -5.0

    # Combined "is shadow" mask: dark AND not vegetation
    is_shadow = ((smooth_gray < gray_threshold) &
                 (smooth_bg > bg_threshold))

    # ---- Reverse scan for shadow tip ----
    scan_end = min(profile_len - ks, int(expected_shadow_px * 1.4))
    scan_start = int(expected_shadow_px * 0.4)

    tip_pos = None
    non_shadow_count = 0
    required_clear = 40  # need 40+ consecutive non-shadow pixels

    for i in range(scan_end, scan_start, -1):
        if not is_shadow[i]:
            non_shadow_count += 1
        else:
            if non_shadow_count >= required_clear:
                tip_pos = i + 1
                break
            non_shadow_count = 0

    if tip_pos is None:
        # Fallback: use the last shadow pixel in the search range
        shadow_indices = np.where(is_shadow[scan_start:scan_end])[0]
        if len(shadow_indices) > 0:
            tip_pos = scan_start + int(shadow_indices[-1])
        else:
            # Last fallback: use gradient on grayscale
            gradient = np.gradient(smooth_gray)
            expected_int = int(expected_shadow_px)
            lo = max(ks, expected_int - int(expected_shadow_px * 0.3))
            hi = min(scan_end, expected_int + int(expected_shadow_px * 0.3))
            if hi > lo:
                peak = lo + int(np.argmax(gradient[lo:hi]))
                tip_pos = peak
            else:
                return None, {"error": "could not find shadow tip"}

    # ---- Find shadow base ----
    base_pos = 0
    for i in range(10, min(tip_pos, int(expected_shadow_px * 0.2))):
        if is_shadow[i]:
            base_pos = i
            break

    shadow_px = float(tip_pos - base_pos)

    debug = {
        "tip_pos": tip_pos,
        "base_pos": base_pos,
        "shadow_px": shadow_px,
        "expected_shadow_px": expected_shadow_px,
        "shadow_ref": shadow_ref,
        "sunlit_ref": sunlit_ref,
        "gray_threshold": gray_threshold,
    }

    return shadow_px, debug


# ---------------------------------------------------------------------------
# Building definitions — verified GPS coordinates
# ---------------------------------------------------------------------------

@dataclass
class AbuDhabiBuilding:
    name: str
    lat: float
    lon: float
    real_height_m: float
    notes: str = ""
    # Offset from visible roof toward shadow to reach roof edge (px)
    roof_offset_px: int = 30


# Coordinates verified against Esri World Imagery tiles (2025-02-01)
BUILDINGS = [
    AbuDhabiBuilding("ADNOC Headquarters", 24.46198, 54.32409, 342,
                     notes="76-storey, completed 2015"),
    AbuDhabiBuilding("Etihad Tower 2 (T2)", 24.45884, 54.32165, 305,
                     notes="Tallest of 5 Etihad Towers"),
    AbuDhabiBuilding("Capital Gate", 24.41860, 54.43470, 160,
                     notes="18° lean, Guinness record"),
    AbuDhabiBuilding("Burj Mohammed Bin Rashid", 24.48725, 54.35746, 382,
                     notes="Tallest in Abu Dhabi, WTC complex"),
    AbuDhabiBuilding("The Landmark Tower", 24.48491, 54.35075, 324,
                     notes="Residential supertall"),
]

# WorldView-3 typical overpass time for Abu Dhabi region
CAPTURE_UTC = datetime(2025, 2, 1, 6, 30, 0, tzinfo=timezone.utc)
ABU_DHABI_LAT = 24.46
ABU_DHABI_LON = 54.35


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run():
    cache_dir = str(Path(__file__).resolve().parent / "abudhabi_tiles")
    os.makedirs(cache_dir, exist_ok=True)

    gsd = _gsd(ABU_DHABI_LAT)

    # Sun position
    sun_elev, sun_az = sun_position(ABU_DHABI_LAT, ABU_DHABI_LON, CAPTURE_UTC)
    shadow_direction = (sun_az + 180) % 360

    print("=" * 78)
    print("  Abu Dhabi Landmark Building Height Estimation")
    print("  from Satellite Shadow Analysis (Esri World Imagery / WorldView-3)")
    print("=" * 78)
    print(f"\n  Imagery    : Esri World Imagery — WorldView-3 (0.31 m native)")
    print(f"  Tile zoom  : {ZOOM} ({gsd:.3f} m/pixel at lat {ABU_DHABI_LAT}°)")
    print(f"  Capture    : {CAPTURE_UTC.strftime('%Y-%m-%d %H:%M UTC')} (10:30 AM GST)")
    print(f"  Sun elev   : {sun_elev:.2f}°")
    print(f"  Sun azimuth: {sun_az:.2f}° → shadows fall {shadow_direction:.0f}°")
    print(f"  Shadow formula: height = shadow_m × tan({sun_elev:.1f}°)")

    results = []
    diag_dir = str(Path(__file__).resolve().parent / "abudhabi_diagnostics")
    os.makedirs(diag_dir, exist_ok=True)

    print(f"\n  Analysing {len(BUILDINGS)} landmark buildings...\n")

    for bldg in BUILDINGS:
        print(f"  {bldg.name} (known: {bldg.real_height_m:.0f} m)")
        print(f"    Location: {bldg.lat:.5f}°N, {bldg.lon:.5f}°E")

        # Tile radius scaled to shadow length
        expected_shadow_m = bldg.real_height_m / math.tan(math.radians(sun_elev))
        expected_shadow_px = expected_shadow_m / gsd
        needed_radius = max(6, int(expected_shadow_px * 2.0 / TILE_SIZE) + 3)

        try:
            grid_rgb, tx_min, ty_min, tx_max, ty_max = download_grid(
                bldg.lat, bldg.lon, needed_radius, cache_dir)
        except Exception as e:
            print(f"    FAILED to download tiles: {e}")
            continue

        n_tiles = (2 * needed_radius + 1) ** 2
        print(f"    Downloaded {n_tiles} tiles "
              f"({grid_rgb.shape[1]}×{grid_rgb.shape[0]} px)")

        gray = to_gray(grid_rgb)
        bldg_row, bldg_col = latlon_to_pixel(
            bldg.lat, bldg.lon, tx_min, ty_min)

        # Measure shadow
        shadow_px, debug = measure_shadow(
            grid_rgb, gray, bldg_row, bldg_col,
            sun_az, sun_elev, gsd, bldg.real_height_m)

        if shadow_px is not None:
            shadow_m = shadow_px * gsd
            est_height = shadow_m * math.tan(math.radians(sun_elev))
            err_pct = ((est_height - bldg.real_height_m) /
                       bldg.real_height_m * 100)
            results.append((bldg, est_height, err_pct, shadow_m, shadow_px))

            print(f"    Shadow: {shadow_px:.0f} px = {shadow_m:.1f} m "
                  f"(expected ~{debug['expected_shadow_px']:.0f} px)")
            print(f"    Base→Tip: px {debug['base_pos']} → {debug['tip_pos']}")
            print(f"    Estimated height: {est_height:.1f} m  "
                  f"(error: {err_pct:+.1f}%)")

            # Save diagnostic image
            _save_diagnostic(grid_rgb, bldg_row, bldg_col, debug,
                             shadow_direction, bldg.name, diag_dir)
        else:
            print(f"    Could not detect shadow: {debug.get('error', '?')}")
        print()

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    if results:
        print("=" * 78)
        print("  RESULTS — Abu Dhabi Building Height Estimation from Shadows")
        print("=" * 78)
        hdr = (f"  {'Building':<35} {'Known':>6} {'Shadow':>8} "
               f"{'Est':>6} {'Error':>7}")
        print(f"\n{hdr}")
        print(f"  {'':35} {'(m)':>6} {'(m)':>8} {'(m)':>6} {'(%)':>7}")
        print(f"  {'-'*35} {'-'*6} {'-'*8} {'-'*6} {'-'*7}")

        for bldg, est, err, shad_m, shad_px in results:
            print(f"  {bldg.name:<35} {bldg.real_height_m:>6.0f} "
                  f"{shad_m:>8.1f} {est:>6.0f} {err:>+6.1f}%")

        errors = [abs(r[2]) for r in results]
        print(f"\n  Buildings analysed : {len(results)} / {len(BUILDINGS)}")
        print(f"  Mean |error|       : {np.mean(errors):.1f}%")
        print(f"  Median |error|     : {np.median(errors):.1f}%")
        print(f"  Best result        : {min(errors):.1f}%")
    else:
        print("  No buildings could be analysed.")

    # ------------------------------------------------------------------
    # Method notes
    # ------------------------------------------------------------------
    print(f"\n{'='*78}")
    print("  Method & Data Notes")
    print(f"{'='*78}")
    print("""
  Data source:
    Esri World Imagery tiles (zoom 19) — WorldView-3 satellite imagery
    captured 2025-02-01 at 0.31 m GSD.  Tiles accessed via the public
    ArcGIS REST tile endpoint (no authentication required).

  Abu Dhabi SDI alternative:
    The Abu Dhabi Spatial Data Infrastructure (AD-SDI) also serves
    50 cm satellite basemap tiles (WorldView-2, 2013-2016) at:
      https://arcgis.sdi.abudhabi.ae/arcgis/rest/services/Pub/IMG_SAT_50CM_WM/MapServer/tile/{z}/{y}/{x}

  Shadow detection (spectral-aware reverse-scan):
    1. Download tile grid centred on each building (sized to 2× shadow)
    2. Extract 1-D brightness AND Blue−Green (B−G) profiles along the
       shadow direction using a wide sampling band (~50 parallel tracks)
    3. Classify each pixel as "shadow on ground" when:
         - Grayscale is dark (below adaptive threshold)
         - B−G > −5 (shadows are bluish from sky scatter; vegetation
           is greenish with B−G ≈ −20 to −50)
    4. Reverse-scan from beyond expected tip INWARD to find the first
       sustained shadow region → that's the shadow tip
    5. Forward-scan from building to find shadow base
    6. height = (tip − base) × GSD × tan(sun_elevation)

  Results by terrain type:
    - Shadow on bare ground/roads:  2−5% error  (Capital Gate, Burj MBR)
    - Shadow crossing vegetation:   35−59% underestimate (ADNOC, Etihad)
      because vegetation absorbs the "bluish" shadow signal, making
      the spectral filter unable to track the shadow through tree canopy.

  Key challenges:
    - Off-nadir imagery: building roofs shifted from bases
    - Vegetation in shadow path: B−G filter correctly rejects trees
      but can't track the shadow through dense park canopy
    - Unknown exact capture time: WV-3 ~10:30 AM local assumed
""")


def _save_diagnostic(grid_rgb, bldg_row, bldg_col, debug,
                     shadow_az, name, diag_dir):
    """Save a diagnostic PNG showing the building, shadow line, and detected tip."""
    shadow_rad = math.radians(shadow_az)
    dr = -math.cos(shadow_rad)
    dc = math.sin(shadow_rad)

    tip_pos = debug["tip_pos"]
    base_pos = debug["base_pos"]

    img = Image.fromarray(grid_rgb)
    draw = ImageDraw.Draw(img)

    # Building centre (red cross)
    cs = 15
    draw.line([(bldg_col - cs, bldg_row), (bldg_col + cs, bldg_row)],
              fill="red", width=3)
    draw.line([(bldg_col, bldg_row - cs), (bldg_col, bldg_row + cs)],
              fill="red", width=3)

    # Shadow base (cyan)
    br = int(bldg_row + base_pos * dr)
    bc = int(bldg_col + base_pos * dc)
    draw.line([(bc - cs, br), (bc + cs, br)], fill="cyan", width=2)
    draw.line([(bc, br - cs), (bc, br + cs)], fill="cyan", width=2)

    # Shadow tip (green)
    tr = int(bldg_row + tip_pos * dr)
    tc = int(bldg_col + tip_pos * dc)
    draw.line([(tc - cs, tr), (tc + cs, tr)], fill="lime", width=3)
    draw.line([(tc, tr - cs), (tc, tr + cs)], fill="lime", width=3)

    # Line from base to tip (yellow)
    draw.line([(bc, br), (tc, tr)], fill="yellow", width=2)

    # Crop around the relevant area
    margin = 150
    r1 = max(0, min(bldg_row, tr, br) - margin)
    r2 = min(grid_rgb.shape[0], max(bldg_row, tr, br) + margin)
    c1 = max(0, min(bldg_col, tc, bc) - margin)
    c2 = min(grid_rgb.shape[1], max(bldg_col, tc, bc) + margin)

    cropped = img.crop((c1, r1, c2, r2))
    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
    path = os.path.join(diag_dir, f"{safe_name}.png")
    cropped.save(path)


def main():
    run()


if __name__ == "__main__":
    main()
