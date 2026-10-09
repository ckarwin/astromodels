"""Uniform spatial emission and tabulated differential spectra."""

import hashlib

import astropy.units as u
import numpy as np

from astromodels.functions.function import Function1D, Function2D, FunctionMeta


class Isotropic_on_sphere(Function2D, metaclass=FunctionMeta):
    r"""
    description :
        Uniform emission on the sphere, normalized to unit solid-angle integral.
        The associated spectral function specifies the full-sky differential flux.

    latex : $ f(l,b) = A / (4\pi) $

    parameters :
        A :
            desc : Spatial normalization; normally kept fixed at one
            initial value : 1.0
            min : 0.0
            fix : yes
    """

    def _set_units(self, x_unit, y_unit, z_unit):
        self.A.unit = u.dimensionless_unscaled

    def evaluate(self, x, y, A):
        value = A * np.ones(np.broadcast_shapes(np.shape(x), np.shape(y))) / (4 * np.pi)
        if isinstance(x, u.Quantity):
            return value / u.sr
        return value

    def get_boundaries(self):
        return (0.0, 360.0), (-90.0, 90.0)

    def get_total_spatial_integral(self, z=None):
        if z is None:
            return self.A.value
        return self.A.value * np.ones_like(np.asarray(z))


class TabulatedSpectrum(Function1D, metaclass=FunctionMeta):
    r"""
    description :
        A tabulated differential photon flux with a fitted multiplicative scale.
        Positive samples are interpolated as a power law between adjacent energies.
        Segments containing zero use linear flux interpolation in log energy.
        Evaluation outside the supplied energy range raises ValueError.

    latex : $ f(E) = K T(E) $

    parameters :
        K :
            desc : Multiplicative normalization of the table
            initial value : 1.0
            min : 0.0
            max : 1000.0
            is_normalization : True
        hash :
            desc : Table identifier for memoization
            initial value : 1
            fix : yes
    """

    def _setup(self):
        self._table = None

    def _set_units(self, x_unit, y_unit):
        self.K.unit = u.dimensionless_unscaled

    def load_file(
        self,
        filename,
        energy_unit="MeV",
        flux_unit="1 / (cm2 s MeV)",
        solid_angle=None,
    ):
        """Read the first two columns of a whitespace-delimited text file.

        :param filename: energy and differential photon flux table
        :param energy_unit: unit of column one
        :param flux_unit: unit of column two; an explicit photon unit is optional
        :param solid_angle: Quantity in sr when column two is an intensity;
            use ``4 * np.pi * u.sr`` for an isotropic full-sky source
        """
        table = np.loadtxt(filename, usecols=(0, 1), ndmin=2)
        self.set_table(
            table[:, 0] * u.Unit(energy_unit),
            table[:, 1] * u.Unit(flux_unit),
            solid_angle,
        )

    def set_table(self, energies, fluxes, solid_angle=None):
        """Set energy and flux Quantities; store a self-contained table in YAML."""
        energy = u.Quantity(energies).to_value(u.keV)
        flux = u.Quantity(fluxes)
        if solid_angle is not None:
            angle = u.Quantity(solid_angle).to(u.sr)
            if not angle.isscalar or not np.isfinite(angle.value) or angle.value <= 0:
                raise ValueError(
                    "solid_angle must be a finite positive scalar Quantity"
                )
            flux = flux * angle
        flux_unit = 1 / (u.cm**2 * u.s * u.keV)
        if flux.unit.is_equivalent(u.photon * flux_unit):
            flux = flux / u.photon
        flux = flux.to_value(flux_unit)
        if (
            energy.ndim != 1
            or flux.shape != energy.shape
            or energy.size < 2
            or not np.all(np.isfinite(energy))
            or not np.all(np.isfinite(flux))
            or np.any(energy <= 0)
            or np.any(np.diff(energy) <= 0)
            or np.any(flux < 0)
        ):
            raise ValueError(
                "Use at least two increasing positive energies and finite nonnegative fluxes"
            )
        self._table = {"energy_keV": energy.tolist(), "flux_per_keV": flux.tolist()}
        digest = hashlib.sha256(np.column_stack((energy, flux)).tobytes()).hexdigest()
        self.hash = int(digest[:12], 16)

    @property
    def energy_bounds(self):
        if self._table is None:
            raise RuntimeError(
                "Call load_file or set_table before evaluating TabulatedSpectrum"
            )
        return np.asarray(self._table["energy_keV"])[[0, -1]] * u.keV

    def evaluate(self, x, K, hash):
        if self._table is None:
            raise RuntimeError(
                "Call load_file or set_table before evaluating TabulatedSpectrum"
            )
        input_unit = self.x_unit or u.keV
        output_unit = self.y_unit or (1 / (u.cm**2 * u.s * u.keV))
        energy = u.Quantity(x, input_unit).to_value(u.keV)
        grid = np.asarray(self._table["energy_keV"])
        flux = np.asarray(self._table["flux_per_keV"])
        if (
            not np.all(np.isfinite(energy))
            or np.any(energy < grid[0] * (1 - 1e-12))
            or np.any(energy > grid[-1] * (1 + 1e-12))
        ):
            raise ValueError("Requested energies lie outside the tabulated spectrum")
        energy = np.clip(energy, grid[0], grid[-1])
        index = np.clip(
            np.searchsorted(grid, energy, side="right") - 1, 0, grid.size - 2
        )
        fraction = np.log(energy / grid[index]) / np.log(grid[index + 1] / grid[index])
        left, right = flux[index], flux[index + 1]
        positive = (left > 0) & (right > 0)
        result = (1 - fraction) * left + fraction * right
        log_result = np.exp(
            (1 - fraction) * np.log(np.maximum(left, np.finfo(float).tiny))
            + fraction * np.log(np.maximum(right, np.finfo(float).tiny))
        )
        result = np.where(positive, log_result, result)
        value = u.Quantity(K).value * result / (u.cm**2 * u.s * u.keV)
        if isinstance(x, u.Quantity):
            return value.to(output_unit)
        return value.to_value(output_unit)

    def to_dict(self, minimal=False):
        data = super().to_dict(minimal)
        if not minimal:
            data["extra_setup"] = {"_table": self._table}
        return data
