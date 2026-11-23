"""
display_geometry.py — Paraxial Screen-to-Retina Display Geometry Modeling
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Provides an immutable, strictly validated configuration object that maps physical
display screen specifications, user viewing distances, and ocular optics into discrete
retinal focal-plane sampling coordinates.

Mathematical Formulation:
-------------------------
For a paraxial flat display observed at distance `d_v`:
    1. Screen sample pitch:
       p_screen = display_pixel_pitch * image_pixel_scale  (meters)

    2. Angular subtense of one image pixel (small-angle approximation: tan(theta) ~= theta):
       Delta_theta = p_screen / d_v  (radians)
       Delta_theta_arcmin = Delta_theta * (180 * 60 / pi)  (arcminutes)

    3. Retinal sample pitch in posterior focal plane (effective eye focal length f_eye ~= 17 mm):
       Delta_x_retinal = f_eye * Delta_theta = f_eye * p_screen / d_v  (meters)

    4. Angular visual frequency limit (Nyquist cutoff of the pixel grid):
       pixels_per_degree = 1.0 / (Delta_theta * (180 / pi))  (pixels / degree)
       f_nyquist_cpd = 0.5 * pixels_per_degree  (cycles / degree)

Assumptions and Limitations:
----------------------------
- Small-angle approximation: valid for foveal and parafoveal field angles (|theta| < 10 deg).
- Square pixel assumption: Delta_x_retinal == Delta_y_retinal.
- Flat screen geometry: distance d_v is measured normal to the display center.
- Synthetic experimental parameters: these configurations are computational models,
  NOT clinical prescriptions or user-specific calibrated profiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Any, Union

import numpy as np

# Standard reduced eye focal length (Gullstrand / Atchison): 17.0 mm
DEFAULT_FOCAL_LENGTH_EYE: float = 0.017  # meters


def _validate_finite_positive(val: float, name: str) -> None:
    """Validate that a numeric parameter is finite and strictly positive."""
    if not isinstance(val, (int, float, np.floating, np.integer)):
        raise TypeError(f"Parameter '{name}' must be numeric, got {type(val).__name__}")
    if not math.isfinite(float(val)):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
    if float(val) <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly positive (> 0), got {val}")


@dataclass(frozen=True)
class DisplayGeometry:
    """
    Immutable configuration representing physical display geometry and viewing conditions.

    Attributes:
        display_pixel_pitch (float): Physical distance between adjacent display subpixel centers (meters).
                                     E.g., 96 DPI ~= 0.264583 mm = 2.64583e-4 m.
        viewing_distance (float): Perpendicular distance from eye to screen surface (meters).
                                  E.g., desktop monitor ~= 0.60 m.
        focal_length_eye (float): Effective focal length of the eye in meters (default 0.017 m).
        image_pixel_scale (float): Multiplier relating image pixels to display pixels (>= 1.0).
                                   E.g., 1.0 = native 1:1 pixel mapping, 2.0 = 2x2 display pixels per image pixel.
        scenario_name (str): Descriptive label for the experimental display scenario.
    """

    display_pixel_pitch: float
    viewing_distance: float
    focal_length_eye: float = DEFAULT_FOCAL_LENGTH_EYE
    image_pixel_scale: float = 1.0
    scenario_name: str = "custom"

    def __post_init__(self) -> None:
        """Validate all parameters upon construction."""
        _validate_finite_positive(self.display_pixel_pitch, "display_pixel_pitch")
        _validate_finite_positive(self.viewing_distance, "viewing_distance")
        _validate_finite_positive(self.focal_length_eye, "focal_length_eye")
        _validate_finite_positive(self.image_pixel_scale, "image_pixel_scale")

        if self.image_pixel_scale < 1.0:
            raise ValueError(
                f"image_pixel_scale must be >= 1.0 (got {self.image_pixel_scale}). "
                "Subpixel image scaling is not supported in discrete forward models."
            )

    # -------------------------------------------------------------
    # Derived Paraxial Properties
    # -------------------------------------------------------------

    @property
    def screen_sample_pitch(self) -> float:
        """Effective physical pitch of one image pixel on the display surface (meters)."""
        return float(self.display_pixel_pitch * self.image_pixel_scale)

    @property
    def pixel_angular_subtense_rad(self) -> float:
        """Angular visual angle subtended by one image pixel in radians (small-angle approximation)."""
        return float(self.screen_sample_pitch / self.viewing_distance)

    @property
    def pixel_angular_subtense_arcmin(self) -> float:
        """Angular visual angle subtended by one image pixel in arcminutes (1 deg = 60 arcmin)."""
        return float(self.pixel_angular_subtense_rad * (180.0 * 60.0 / math.pi))

    @property
    def retinal_sample_pitch(self) -> float:
        """
        Physical dimension of one image pixel projected onto the posterior retinal focal plane (meters).

        Formula:
            Delta_x_retinal = f_eye * (p_screen / d_v)
        """
        return float(self.focal_length_eye * self.pixel_angular_subtense_rad)

    @property
    def pixels_per_degree(self) -> float:
        """Visual sampling density in image pixels per degree of visual angle."""
        return float(1.0 / (self.pixel_angular_subtense_rad * (180.0 / math.pi)))

    @property
    def nyquist_frequency_cpd(self) -> float:
        """
        Highest unaliased visual spatial frequency displayable by the pixel lattice (cycles / degree).
        By Shannon-Nyquist, f_nyquist = 0.5 * pixels_per_degree.
        """
        return float(0.5 * self.pixels_per_degree)

    @property
    def display_dpi(self) -> float:
        """Equivalent display resolution in dots (pixels) per inch."""
        return float(0.0254 / self.display_pixel_pitch)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration and derived metrics into a JSON-compatible dictionary."""
        return {
            "scenario_name": self.scenario_name,
            "display_pixel_pitch_m": self.display_pixel_pitch,
            "display_pixel_pitch_mm": self.display_pixel_pitch * 1e3,
            "display_dpi": self.display_dpi,
            "viewing_distance_m": self.viewing_distance,
            "viewing_distance_cm": self.viewing_distance * 1e2,
            "focal_length_eye_m": self.focal_length_eye,
            "focal_length_eye_mm": self.focal_length_eye * 1e3,
            "image_pixel_scale": self.image_pixel_scale,
            "screen_sample_pitch_m": self.screen_sample_pitch,
            "screen_sample_pitch_mm": self.screen_sample_pitch * 1e3,
            "pixel_angular_subtense_rad": self.pixel_angular_subtense_rad,
            "pixel_angular_subtense_arcmin": self.pixel_angular_subtense_arcmin,
            "retinal_sample_pitch_m": self.retinal_sample_pitch,
            "retinal_sample_pitch_um": self.retinal_sample_pitch * 1e6,
            "pixels_per_degree": self.pixels_per_degree,
            "nyquist_frequency_cpd": self.nyquist_frequency_cpd,
        }


# =====================================================================
# Canonical Illustrative Synthetic Display Scenarios
# =====================================================================
# Note: These scenarios represent synthetic experimental benchmarks for
# computational optics validation, not clinical hardware specifications.

# 1. Standard Desktop Monitor (24-inch 1080p Full HD)
#    Pixel pitch: 0.2745 mm (~92.6 DPI), viewing distance: 65 cm (0.65 m)
#    Retinal pixel size: ~7.18 um (pixel subtense: ~1.45 arcmin, Nyquist: ~20.7 cpd)
SCENARIO_DESKTOP_STANDARD = DisplayGeometry(
    display_pixel_pitch=0.0002745,
    viewing_distance=0.65,
    focal_length_eye=DEFAULT_FOCAL_LENGTH_EYE,
    image_pixel_scale=1.0,
    scenario_name="standard_desktop_24in_fhd",
)

# 2. High-DPI Laptop Display (14-inch 2.8K Retina-class)
#    Pixel pitch: 0.1154 mm (~220 DPI), viewing distance: 50 cm (0.50 m)
#    Retinal pixel size: ~3.92 um (pixel subtense: ~0.79 arcmin, Nyquist: ~37.8 cpd)
SCENARIO_LAPTOP_HIGHDPI = DisplayGeometry(
    display_pixel_pitch=0.0001154,
    viewing_distance=0.50,
    focal_length_eye=DEFAULT_FOCAL_LENGTH_EYE,
    image_pixel_scale=1.0,
    scenario_name="high_dpi_laptop_14in",
)

# 3. Mobile Smartphone Display (6.1-inch OLED Super Retina)
#    Pixel pitch: 0.0552 mm (~460 DPI), viewing distance: 35 cm (0.35 m)
#    Retinal pixel size: ~2.68 um (pixel subtense: ~0.54 arcmin, Nyquist: ~55.3 cpd)
SCENARIO_MOBILE_SMARTPHONE = DisplayGeometry(
    display_pixel_pitch=0.0000552,
    viewing_distance=0.35,
    focal_length_eye=DEFAULT_FOCAL_LENGTH_EYE,
    image_pixel_scale=1.0,
    scenario_name="mobile_smartphone_6in_oled",
)

# Dictionary of standard scenarios for programmatic benchmarking
STANDARD_DISPLAY_SCENARIOS: Dict[str, DisplayGeometry] = {
    "desktop_standard": SCENARIO_DESKTOP_STANDARD,
    "laptop_highdpi": SCENARIO_LAPTOP_HIGHDPI,
    "mobile_smartphone": SCENARIO_MOBILE_SMARTPHONE,
}
