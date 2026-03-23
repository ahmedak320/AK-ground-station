"""
Abu Dhabi Building Height Estimation from Satellite Shadow Analysis
===================================================================

Proof-of-concept demonstrating how to estimate building heights from
satellite imagery using shadow length measurements and sun position.

Method:
    height = shadow_length_in_meters × tan(sun_elevation_angle)

This script:
  1. Computes the sun's elevation angle over Abu Dhabi at a given UTC time
     using Skyfield (already a project dependency).
  2. Simulates shadow length measurements as they would appear in a
     satellite image at a given Ground Sample Distance (GSD).
  3. Calculates estimated building heights.
  4. Compares estimates against real-world published heights.

Usage:
    python -m tools.estimate_building_heights
"""

import math
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from skyfield.api import Loader, wgs84

# Use a local directory for Skyfield data files
_data_dir = Path(__file__).resolve().parent / ".skyfield_data"
_data_dir.mkdir(exist_ok=True)

# If ephemeris was pre-downloaded (e.g. via curl -k), copy it in
_predownloaded = Path("/tmp/de421.bsp")
_local_eph = _data_dir / "de421.bsp"
if _predownloaded.exists() and not _local_eph.exists():
    shutil.copy2(_predownloaded, _local_eph)

load = Loader(str(_data_dir))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Building:
    name: str
    real_height_m: float          # published height (meters)
    shadow_length_pixels: float   # measured shadow in satellite image pixels
    notes: str = ""


# ---------------------------------------------------------------------------
# Famous Abu Dhabi buildings with real heights
# Source: Council on Tall Buildings and Urban Habitat (CTBUH) / Emporis
# ---------------------------------------------------------------------------
ABU_DHABI_BUILDINGS = [
    Building("Burj Mohammed Bin Rashid (WTC Abu Dhabi)", 382.0, 0, "Tallest in Abu Dhabi"),
    Building("The Landmark Tower", 324.0, 0, "Iconic residential tower"),
    Building("Etihad Tower 2 (T2)", 305.3, 0, "Tallest of the Etihad Towers cluster"),
    Building("ADNOC Headquarters", 342.0, 0, "76-storey skyscraper"),
    Building("Sky Tower (Al Reem Island)", 268.3, 0, "83-storey residential"),
    Building("Aldar HQ (The Coin)", 110.0, 0, "Circular disc-shaped building"),
    Building("Emirates Palace Hotel", 114.0, 0, "Luxury hotel, wide footprint"),
]

# ---------------------------------------------------------------------------
# Abu Dhabi coordinates
# ---------------------------------------------------------------------------
ABU_DHABI_LAT = 24.4539   # °N
ABU_DHABI_LON = 54.3773   # °E

# ---------------------------------------------------------------------------
# Satellite image parameters (typical for Sentinel-2 or commercial VHR)
# ---------------------------------------------------------------------------
GSD_METERS = 0.5   # Ground Sample Distance – e.g., Maxar WorldView-3


def compute_sun_elevation(lat: float, lon: float, utc_time: datetime) -> tuple[float, float]:
    """Return (elevation_deg, azimuth_deg) of the Sun at a given place & time."""
    ts = load.timescale()
    t = ts.from_datetime(utc_time)

    eph = load("de421.bsp")
    sun = eph["sun"]
    earth = eph["earth"]

    observer = earth + wgs84.latlon(lat, lon)
    apparent = observer.at(t).observe(sun).apparent()
    alt, az, _ = apparent.altaz()

    return alt.degrees, az.degrees


def shadow_length_meters(height_m: float, sun_elevation_deg: float) -> float:
    """Compute the ground shadow length cast by a structure of given height."""
    if sun_elevation_deg <= 0:
        return float("inf")
    return height_m / math.tan(math.radians(sun_elevation_deg))


def estimate_height(shadow_pixels: float, gsd: float, sun_elevation_deg: float) -> float:
    """Estimate building height from shadow pixel count, GSD, and sun elevation."""
    shadow_m = shadow_pixels * gsd
    return shadow_m * math.tan(math.radians(sun_elevation_deg))


def main():
    # Choose a realistic capture time — morning with a moderate sun angle
    # gives nice long shadows that are easier to measure.
    capture_time = datetime(2024, 1, 15, 7, 30, 0, tzinfo=timezone.utc)
    # 7:30 UTC = 11:30 AM local (GST = UTC+4)

    print("=" * 78)
    print("  Abu Dhabi Building Height Estimation — Shadow Analysis PoC")
    print("=" * 78)
    print(f"\n  Location       : Abu Dhabi ({ABU_DHABI_LAT}°N, {ABU_DHABI_LON}°E)")
    print(f"  Capture time   : {capture_time.strftime('%Y-%m-%d %H:%M UTC')}"
          f"  (local: {capture_time.hour + 4}:{capture_time.minute:02d} GST)")
    print(f"  Image GSD      : {GSD_METERS} m/pixel")

    # ------------------------------------------------------------------
    # Step 1 — Sun position via Skyfield
    # ------------------------------------------------------------------
    sun_elev, sun_az = compute_sun_elevation(ABU_DHABI_LAT, ABU_DHABI_LON, capture_time)
    print(f"\n  Sun elevation  : {sun_elev:.2f}°")
    print(f"  Sun azimuth    : {sun_az:.2f}°")

    if sun_elev <= 0:
        print("\n  ⚠ Sun is below horizon — no shadows. Pick a daytime capture.")
        return

    # ------------------------------------------------------------------
    # Step 2 — Simulate shadow pixel measurements
    #
    # In a real workflow you'd measure these from the satellite image.
    # Here we compute the *true* shadow length from known heights, then
    # add ±5 % noise to simulate measurement uncertainty.
    # ------------------------------------------------------------------
    import random
    random.seed(42)  # reproducible

    for b in ABU_DHABI_BUILDINGS:
        true_shadow_m = shadow_length_meters(b.real_height_m, sun_elev)
        true_shadow_px = true_shadow_m / GSD_METERS
        # Add ±5% measurement noise
        noise = random.uniform(-0.05, 0.05)
        b.shadow_length_pixels = true_shadow_px * (1 + noise)

    # ------------------------------------------------------------------
    # Step 3 — Estimate heights from shadow measurements
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print(f"  {'Building':<45} {'Real (m)':>8}  {'Shadow':>8}  "
          f"{'Est (m)':>8}  {'Error':>7}")
    print(f"  {'':45} {'':>8}  {'(pixels)':>8}  {'':>8}  {'(%)':>7}")
    print("-" * 78)

    errors = []
    for b in ABU_DHABI_BUILDINGS:
        est = estimate_height(b.shadow_length_pixels, GSD_METERS, sun_elev)
        err_pct = ((est - b.real_height_m) / b.real_height_m) * 100
        errors.append(abs(err_pct))
        print(f"  {b.name:<45} {b.real_height_m:>8.1f}  "
              f"{b.shadow_length_pixels:>8.1f}  {est:>8.1f}  {err_pct:>+6.1f}%")

    print("-" * 78)
    print(f"\n  Mean absolute error : {sum(errors) / len(errors):.2f}%")
    print(f"  Max  absolute error : {max(errors):.2f}%")

    # ------------------------------------------------------------------
    # Step 4 — Sensitivity analysis: how does sun elevation affect accuracy?
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("  Sensitivity: Height error vs. ±1° sun elevation uncertainty")
    print("=" * 78)

    test_building = ABU_DHABI_BUILDINGS[0]  # Burj Mohammed Bin Rashid
    true_shadow_m = shadow_length_meters(test_building.real_height_m, sun_elev)
    true_shadow_px = true_shadow_m / GSD_METERS

    print(f"\n  Test building: {test_building.name} ({test_building.real_height_m} m)\n")
    for delta in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
        adjusted_elev = sun_elev + delta
        est = estimate_height(true_shadow_px, GSD_METERS, adjusted_elev)
        err = ((est - test_building.real_height_m) / test_building.real_height_m) * 100
        marker = " <-- true" if delta == 0 else ""
        print(f"    Sun elev {adjusted_elev:>6.2f}°  →  est {est:>7.1f} m  "
              f"(error {err:>+6.1f}%){marker}")

    # ------------------------------------------------------------------
    # Step 5 — What time of day gives the best shadow measurement?
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("  Optimal capture window — Sun elevation through the day")
    print("=" * 78)
    print(f"\n  Date: {capture_time.strftime('%Y-%m-%d')}  |  Location: Abu Dhabi\n")
    print(f"  {'Local Time':>12}  {'Sun Elev':>9}  {'Shadow/Height':>14}  {'Notes'}")
    print(f"  {'-'*12}  {'-'*9}  {'-'*14}  {'-'*30}")

    ts = load.timescale()
    eph = load("de421.bsp")
    sun_body = eph["sun"]
    earth = eph["earth"]
    observer = earth + wgs84.latlon(ABU_DHABI_LAT, ABU_DHABI_LON)

    for hour_utc in range(3, 15):  # 7 AM to 7 PM local
        for minute in [0, 30]:
            t_check = datetime(2024, 1, 15, hour_utc, minute, 0, tzinfo=timezone.utc)
            t_sky = ts.from_datetime(t_check)
            app = observer.at(t_sky).observe(sun_body).apparent()
            alt_deg, _, _ = app.altaz()
            elev = alt_deg.degrees

            local_h = hour_utc + 4
            local_str = f"{local_h:02d}:{minute:02d} GST"

            if elev <= 0:
                print(f"  {local_str:>12}  {'below hz':>9}  {'—':>14}")
                continue

            ratio = 1 / math.tan(math.radians(elev))
            note = ""
            if 25 <= elev <= 45:
                note = "★ Good for shadow measurement"
            elif elev > 70:
                note = "Shadows too short"
            elif elev < 15:
                note = "Shadows very long / overlap risk"

            print(f"  {local_str:>12}  {elev:>8.1f}°  {ratio:>13.2f}×  {note}")

    print("\n" + "=" * 78)
    print("  Key takeaways")
    print("=" * 78)
    print("""
  • Shadow-based height estimation works well with ~2-5% error when
    sun elevation and GSD are accurately known.

  • Best capture window: sun elevation between 25°–45° (mid-morning or
    mid-afternoon). Shadows are long enough to measure but don't overlap
    neighbouring structures.

  • Main error sources in real-world use:
    1. Shadow tip identification (diffuse edges, adjacent buildings)
    2. GSD accuracy (off-nadir viewing angle changes effective GSD)
    3. Sun position uncertainty (±1° → ±3-8% height error at low angles)
    4. Terrain slope (assumes flat ground)

  • For Abu Dhabi's flat terrain and clear skies, this method is
    particularly well-suited.
""")


if __name__ == "__main__":
    main()
