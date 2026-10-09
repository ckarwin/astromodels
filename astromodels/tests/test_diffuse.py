import numpy as np
import pytest
import astropy.units as u

from astromodels import (
    ExtendedSource,
    Isotropic_on_sphere,
    Model,
    Powerlaw,
    TabulatedSpectrum,
    clone_model,
    load_model,
)


def test_isotropic_intensity_and_units():
    spectrum = Powerlaw(K=4 * np.pi * 1e-10, piv=1e5, index=-2)
    source = ExtendedSource("iso", Isotropic_on_sphere(), spectrum)
    energies = np.array([1e5, 1e6])
    expected = np.array([1e-10, 1e-12])
    np.testing.assert_allclose(
        source(np.array([0.0, 120.0]), np.array([0.0, 70.0]), energies),
        np.tile(expected, (2, 1)),
    )
    np.testing.assert_allclose(
        source.get_spatially_integrated_flux(energies), 4 * np.pi * expected
    )
    shape = source.spatial_shape
    np.testing.assert_allclose(
        shape(np.array([0.0, 1.0]) * u.deg, np.array([2.0, 3.0]) * u.deg).to_value(
            1 / u.sr
        ),
        1 / (4 * np.pi),
    )
    assert shape.A.free is False


def test_tabulated_units_and_round_trip(tmp_path):
    filename = tmp_path / "intensity.txt"
    np.savetxt(filename, [[100, 1e-7], [1000, 1e-9], [10000, 1e-11]])
    spectrum = TabulatedSpectrum()
    spectrum.load_file(
        filename,
        energy_unit="MeV",
        flux_unit="1/(cm2 s sr MeV)",
        solid_angle=4 * np.pi * u.sr,
    )
    source = ExtendedSource("iso", Isotropic_on_sphere(), spectrum)
    model = Model(source)
    energies = np.array([1e5, np.sqrt(1e11), 1e6])
    expected = 4 * np.pi * 1e-10 * (energies / 1e5) ** -2
    np.testing.assert_allclose(spectrum(energies), expected)
    np.testing.assert_allclose(
        spectrum(energies * u.keV).to_value(1 / (u.keV * u.cm**2 * u.s)), expected
    )
    path = tmp_path / "model.yml"
    model.save(path)
    filename.unlink()
    for restored in (clone_model(model), load_model(path)):
        np.testing.assert_allclose(
            restored.iso.get_spatially_integrated_flux(energies), expected
        )
    spectrum.K = 2
    np.testing.assert_allclose(spectrum(energies), 2 * expected)
    with pytest.raises(ValueError):
        spectrum(np.array([1e4]))


@pytest.mark.parametrize(
    "energies,flux",
    [([1, 1], [1, 2]), ([0, 1], [1, 2]), ([1, 2], [-1, 2]), ([1, 2], [1, np.nan])],
)
def test_invalid_tables(energies, flux):
    with pytest.raises(ValueError):
        TabulatedSpectrum().set_table(
            np.array(energies) * u.keV, np.array(flux) / (u.keV * u.cm**2 * u.s)
        )


def test_zero_segment_and_cache_invalidation():
    spectrum = TabulatedSpectrum()
    energies = np.array([1.0, 10.0]) * u.keV
    spectrum.set_table(energies, np.array([0.0, 2.0]) / (u.keV * u.cm**2 * u.s))
    np.testing.assert_allclose(
        spectrum(np.array([1.0, np.sqrt(10.0), 10.0])), [0, 1, 2]
    )
    old_hash = spectrum.hash.value
    spectrum.set_table(energies, np.array([0.0, 4.0]) / (u.keV * u.cm**2 * u.s))
    assert spectrum.hash.value != old_hash
    np.testing.assert_allclose(
        spectrum(np.array([1.0, np.sqrt(10.0), 10.0])), [0, 2, 4]
    )


def test_intensity_requires_solid_angle():
    with pytest.raises(u.UnitConversionError):
        TabulatedSpectrum().set_table(
            np.array([1, 2]) * u.MeV, np.ones(2) / (u.MeV * u.s * u.cm**2 * u.sr)
        )


def test_explicit_photon_units():
    spectrum = TabulatedSpectrum()
    spectrum.set_table(
        np.array([1.0, 2.0]) * u.MeV,
        np.ones(2) * u.photon / (u.MeV * u.s * u.cm**2 * u.sr),
        4 * np.pi * u.sr,
    )
    np.testing.assert_allclose(spectrum(np.array([1000.0, 2000.0])), 4 * np.pi / 1000)
