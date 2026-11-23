"""
test_phase53_display_geometry.py — Unit Tests for Screen-to-Retina Display Geometry
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.
"""

from __future__ import annotations

import math
import pytest

from visionfree_research.simulation.display_geometry import (
    DEFAULT_FOCAL_LENGTH_EYE,
    DisplayGeometry,
    SCENARIO_DESKTOP_STANDARD,
    SCENARIO_LAPTOP_HIGHDPI,
    SCENARIO_MOBILE_SMARTPHONE,
    STANDARD_DISPLAY_SCENARIOS,
)


class TestDisplayGeometry:
    """Test paraxial display geometry modeling and coordinate transformation."""

    def test_paraxial_scaling_analytical(self) -> None:
        """
        Verify analytical paraxial geometry formula:
            screen_pitch = display_pitch * scale
            Delta_theta = screen_pitch / viewing_distance
            retinal_pitch = f_eye * Delta_theta
        """
        pitch = 0.00025  # 0.25 mm
        dist = 0.50      # 50 cm
        f_eye = 0.017    # 17 mm
        scale = 1.0

        geom = DisplayGeometry(
            display_pixel_pitch=pitch,
            viewing_distance=dist,
            focal_length_eye=f_eye,
            image_pixel_scale=scale,
        )

        expected_theta = pitch / dist
        expected_retinal = f_eye * expected_theta  # 0.017 * 0.00025 / 0.50 = 8.5e-6 m (8.5 um)

        assert math.isclose(geom.screen_sample_pitch, pitch, rel_tol=1e-9)
        assert math.isclose(geom.pixel_angular_subtense_rad, expected_theta, rel_tol=1e-9)
        assert math.isclose(geom.retinal_sample_pitch, expected_retinal, rel_tol=1e-9)
        assert math.isclose(geom.retinal_sample_pitch, 8.5e-6, rel_tol=1e-9)

    def test_image_pixel_scaling(self) -> None:
        """Verify image_pixel_scale linearly increases screen and retinal sample pitches."""
        pitch = 0.00010
        dist = 0.40
        f_eye = 0.017

        geom_1x = DisplayGeometry(display_pixel_pitch=pitch, viewing_distance=dist, focal_length_eye=f_eye, image_pixel_scale=1.0)
        geom_2x = DisplayGeometry(display_pixel_pitch=pitch, viewing_distance=dist, focal_length_eye=f_eye, image_pixel_scale=2.0)

        assert math.isclose(geom_2x.screen_sample_pitch, 2.0 * geom_1x.screen_sample_pitch, rel_tol=1e-9)
        assert math.isclose(geom_2x.retinal_sample_pitch, 2.0 * geom_1x.retinal_sample_pitch, rel_tol=1e-9)
        assert math.isclose(geom_2x.pixel_angular_subtense_arcmin, 2.0 * geom_1x.pixel_angular_subtense_arcmin, rel_tol=1e-9)

    def test_standard_scenarios_properties(self) -> None:
        """Verify standard scenarios contain valid and physically realistic parameters."""
        for name, sc in STANDARD_DISPLAY_SCENARIOS.items():
            assert sc.display_pixel_pitch > 0.0
            assert sc.viewing_distance > 0.0
            assert sc.focal_length_eye == DEFAULT_FOCAL_LENGTH_EYE
            assert sc.image_pixel_scale >= 1.0
            # Retinal pitch must be between 1 um and 20 um
            assert 1.0e-6 <= sc.retinal_sample_pitch <= 20.0e-6
            # Visual angle per pixel must be between 0.2 and 3.0 arcmin
            assert 0.2 <= sc.pixel_angular_subtense_arcmin <= 3.0
            # Nyquist visual frequency must be between 10 and 150 cpd
            assert 10.0 <= sc.nyquist_frequency_cpd <= 150.0

    def test_dpi_conversion(self) -> None:
        """Verify DPI calculation: DPI = (1 / 0.0254) / pitch."""
        pitch_96dpi = 0.0254 / 96.0
        geom = DisplayGeometry(display_pixel_pitch=pitch_96dpi, viewing_distance=0.60)
        assert math.isclose(geom.display_dpi, 96.0, rel_tol=1e-6)

    def test_invalid_parameters_rejection(self) -> None:
        """Verify non-positive, non-finite, and invalid parameters are strictly rejected."""
        with pytest.raises(ValueError):
            DisplayGeometry(display_pixel_pitch=0.0, viewing_distance=0.50)
        with pytest.raises(ValueError):
            DisplayGeometry(display_pixel_pitch=-0.0001, viewing_distance=0.50)
        with pytest.raises(ValueError):
            DisplayGeometry(display_pixel_pitch=0.0001, viewing_distance=-0.50)
        with pytest.raises(ValueError):
            DisplayGeometry(display_pixel_pitch=float("nan"), viewing_distance=0.50)
        with pytest.raises(ValueError):
            DisplayGeometry(display_pixel_pitch=0.0001, viewing_distance=0.50, image_pixel_scale=0.5)
        with pytest.raises(TypeError):
            DisplayGeometry(display_pixel_pitch="invalid", viewing_distance=0.50)  # type: ignore

    def test_serialization_dict(self) -> None:
        """Verify to_dict() returns complete JSON-serializable dictionary."""
        d = SCENARIO_DESKTOP_STANDARD.to_dict()
        assert isinstance(d, dict)
        assert "retinal_sample_pitch_um" in d
        assert "display_dpi" in d
        assert "nyquist_frequency_cpd" in d
        assert d["scenario_name"] == "standard_desktop_24in_fhd"
