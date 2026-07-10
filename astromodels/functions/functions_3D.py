import hashlib
from astropy import wcs
import astropy.units as u
import numpy as np
from astropy.coordinates import ICRS, Galactic, BaseCoordinateFrame, SkyCoord
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator, interp1d

from astromodels.functions.function import Function3D, FunctionMeta
from astromodels.utils.angular_distance import angular_distance_fast


class Continuous_injection_diffusion_ellipse(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        Positron and electrons diffusing away from the accelerator

    latex : $\left(\frac{180^\circ}{\pi}\right)^2 \frac{1.2154}{\sqrt{\pi^3}
            r_{\rm diff} ({\rm angsep} ({\rm x, y, lon_0, lat_0})+0.06 r_{\rm diff} )}
            \, {\rm exp}\left(-\frac{{\rm angsep}^2 ({\rm x, y, lon_0, lat_0})}
            {r_{\rm diff} ^2} \right)$

    parameters :

        lon0 :

            desc : Longitude of the center of the source
            initial value : 0.0
            min : 0.0
            max : 360.0

        lat0 :

            desc : Latitude of the center of the source
            initial value : 0.0
            min : -90.0
            max : 90.0

        rdiff0 :

            desc : Projected diffusion radius. The maximum allowed value is used to
                    define the truncation radius.
            initial value : 1.0
            min : 0
            max : 20

        delta :

            desc : index for the diffusion coefficient
            initial value : 0.5
            min : 0.3
            max : 0.6
            fix : yes

        b :

            desc : b field strength in uG
            initial value : 3
            min : 1
            max : 10.
            fix : yes

        piv :

            desc : Pivot for the diffusion radius
            initial value : 2e10
            min : 0
            fix : yes

        piv2 :

            desc : Pivot for converting gamma energy to electron energy (always be
                    1 TeV)
            initial value : 1e9
            min : 0
            fix : yes

        incl :

            desc : inclination of semimajoraxis to a line of constant latitude
            initial value : 0.0
            min : -90.0
            max : 90.0
            fix : yes

        elongation :

            desc : elongation of the ellipse (b/a)
            initial value : 1.
            min : 0.1
            max : 10.

    """

    def _set_units(self, x_unit, y_unit, z_unit, w_unit):

        # lon0 and lat0 and rdiff have most probably all units of degrees. However,
        # let's set them up here just to save for the possibility of using the
        # formula with other units (although it is probably never going to happen)

        self.lon0.unit = x_unit
        self.lat0.unit = y_unit
        self.rdiff0.unit = x_unit

        # Delta is of course unitless

        self.delta.unit = u.dimensionless_unscaled
        self.b.unit = u.dimensionless_unscaled
        self.incl.unit = x_unit
        self.elongation.unit = u.dimensionless_unscaled

        # Piv has the same unit as energy (which is z)

        self.piv.unit = z_unit
        self.piv2.unit = z_unit

    def evaluate(
        self, x, y, z, lon0, lat0, rdiff0, delta, b, piv, piv2, incl, elongation
    ):

        lon, lat = x, y
        energy = z

        # energy in kev -> TeV.
        # NOTE: the use of piv2 is necessary to preserve dimensional correctness: the
        # logarithm can only be taken of a dimensionless quantity, so there must be a
        # pivot there.

        e_energy_piv2 = 17.0 * np.power(
            energy / piv2,
            0.54 + 0.046 * np.log10(energy / piv2),
        )
        e_piv_piv2 = 17.0 * np.power(piv / piv2, 0.54 + 0.046 * np.log10(piv / piv2))

        try:

            rdiff_a = (
                rdiff0
                * np.power(
                    e_energy_piv2 / e_piv_piv2,
                    (delta - 1.0) / 2.0,
                )
                * np.sqrt(
                    b * b / 8.0 / np.pi * 0.624
                    + 0.26 * np.power(1.0 + 0.0107 * e_piv_piv2, -1.5)
                )
                / np.sqrt(
                    b * b / 8.0 / np.pi * 0.624
                    + 0.26 * np.power(1.0 + 0.0107 * e_energy_piv2, -1.5)
                )
            )

        except ValueError:

            # This happens when using units, because astropy.units fails with the
            # message: "ValueError: Quantities and Units may only be raised to a scalar
            # power"

            # Work around the problem with this loop, which is slow but using units is
            # only for testing purposes or single calls, so it shouldn't matter too much
            rdiff_a = (
                np.array(
                    [
                        (rdiff0 * np.power(e_energy_piv2 / e_piv_piv2, x)).value
                        for x in (delta - 1.0)
                        / 2.0
                        * np.sqrt(
                            b * b / 8.0 / np.pi * 0.624
                            + 0.26 * np.power(1.0 + 0.0107 * e_piv_piv2, -1.5)
                        )
                        / np.sqrt(
                            b * b / 8.0 / np.pi * 0.624
                            + 0.26 * np.power(1.0 + 0.0107 * e_energy_piv2, -1.5)
                        )
                    ]
                )
                * rdiff0.unit
            )

        rdiff_b = rdiff_a * elongation

        pi = np.pi

        angsep = angular_distance_fast(lon, lat, lon0, lat0)
        ang = np.arctan2(lat - lat0, (lon - lon0) * np.cos(lat0 * np.pi / 180.0))

        theta = np.arctan2(
            np.sin(ang - incl * np.pi / 180.0) / elongation,
            np.cos(ang - incl * np.pi / 180.0),
        )

        rdiffs_a, thetas = np.meshgrid(rdiff_a, theta)
        rdiffs_b, angseps = np.meshgrid(rdiff_b, angsep)

        rdiffs = np.sqrt(
            rdiffs_a**2 * np.cos(thetas) ** 2 + rdiffs_b**2 * np.sin(thetas) ** 2
        )

        results = (
            np.power(180.0 / pi, 2)
            * 1.22
            / (
                pi
                * np.sqrt(pi)
                * rdiffs_a
                * np.sqrt(elongation)
                * (angseps + 0.06 * rdiffs)
            )
            * np.exp(-np.power(angseps, 2) / rdiffs**2)
        )

        return results

    def get_boundaries(self):

        # Truncate the function at the max of rdiff allowed

        maximum_rdiff = self.rdiff0.max_value

        min_latitude = max(-90.0, self.lat0.value - maximum_rdiff)
        max_latitude = min(90.0, self.lat0.value + maximum_rdiff)

        max_abs_lat = max(np.absolute(min_latitude), np.absolute(max_latitude))

        if (
            max_abs_lat > 89.0
            or maximum_rdiff / np.cos(max_abs_lat * np.pi / 180.0) >= 180.0
        ):

            min_longitude = 0.0
            max_longitude = 360.0

        else:

            min_longitude = self.lon0.value - maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            max_longitude = self.lon0.value + maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            if min_longitude < 0.0:

                min_longitude += 360.0

            elif max_longitude > 360.0:

                max_longitude -= 360.0

        return (min_longitude, max_longitude), (min_latitude, max_latitude)

    def get_total_spatial_integral(self, z=None):
        """Returns the total integral (for 2D functions) or the integral over
        the spatial components (for 3D functions). needs to be implemented in
        subclasses.

        :return: an array of values of the integral (same dimension as
            z).
        """

        if isinstance(z, u.Quantity):
            z = z.value
        return np.ones_like(z)


class Continuous_injection_diffusion(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        Positron and electrons diffusing away from the accelerator

    latex : $\left(\frac{180^\circ}{\pi}\right)^2 \frac{1.2154}{\sqrt{\pi^3}
            r_{\rm diff} ({\rm angsep} ({\rm x, y, lon_0, lat_0})+0.06 r_{\rm diff} )}
            \, {\rm exp}\left(-\frac{{\rm angsep}^2 ({\rm x, y, lon_0, lat_0})}
            {r_{\rm diff} ^2} \right)$

    parameters :

        lon0 :

            desc : Longitude of the center of the source
            initial value : 0.0
            min : 0.0
            max : 360.0

        lat0 :

            desc : Latitude of the center of the source
            initial value : 0.0
            min : -90.0
            max : 90.0

        rdiff0 :

            desc : Projected diffusion radius limited by the cooling time. The maximum
                    allowed value is used to define the truncation radius.
            initial value : 1.0
            min : 0
            max : 20

        rinj :

            desc : Ratio of diffusion radius limited by the injection time over rdiff0.
                    The maximum allowed value is used to define the truncation radius.
            initial value : 100.0
            min : 0
            max : 200
            fix : yes

        delta :

            desc : index for the diffusion coefficient
            initial value : 0.5
            min : 0.3
            max : 0.6
            fix : yes

        b :

            desc : b field strength in uG
            initial value : 3
            min : 1
            max : 10.
            fix : yes

        piv :

            desc : Pivot for the diffusion radius
            initial value : 2e10
            min : 0
            fix : yes

        piv2 :
            desc : Pivot for converting gamma energy to electron energy (always be 1
                    TeV)
            initial value : 1e9
            min : 0
            fix : yes

    """

    def _set_units(self, x_unit, y_unit, z_unit, w_unit):

        # lon0 and lat0 and rdiff have most probably all units of degrees. However,
        # let's set them up here just to save for the possibility of using the
        # formula with other units (although it is probably never going to happen)

        self.lon0.unit = x_unit
        self.lat0.unit = y_unit
        self.rdiff0.unit = x_unit
        self.rinj.unit = u.dimensionless_unscaled

        # Delta is of course unitless

        self.delta.unit = u.dimensionless_unscaled
        self.b.unit = u.dimensionless_unscaled

        # Piv has the same unit as energy (which is z)

        self.piv.unit = z_unit
        self.piv2.unit = z_unit

    def evaluate(self, x, y, z, lon0, lat0, rdiff0, rinj, delta, b, piv, piv2):

        lon, lat = x, y
        energy = z

        # energy in kev -> TeV.
        # NOTE: the use of piv2 is necessary to preserve dimensional correctness: the
        # logarithm can only be taken of a dimensionless quantity, so there must be a
        # pivot there.

        e_energy_piv2 = 17.0 * np.power(
            energy / piv2,
            0.54 + 0.046 * np.log10(energy / piv2),
        )
        e_piv_piv2 = 17.0 * np.power(piv / piv2, 0.54 + 0.046 * np.log10(piv / piv2))

        rdiff_c = (
            rdiff0
            * np.power(e_energy_piv2 / e_piv_piv2, (delta - 1.0) / 2.0)
            * np.sqrt(
                b * b / 8.0 / np.pi * 0.624
                + 0.26 * np.power(1.0 + 0.0107 * e_piv_piv2, -1.5)
            )
            / np.sqrt(
                b * b / 8.0 / np.pi * 0.624
                + 0.26 * np.power(1.0 + 0.0107 * e_energy_piv2, -1.5)
            )
        )

        rdiff_i = rdiff0 * rinj * np.power(e_energy_piv2 / e_piv_piv2, delta / 2.0)

        rdiff = np.minimum(rdiff_c, rdiff_i)

        angsep = angular_distance_fast(lon, lat, lon0, lat0)

        pi = np.pi

        rdiffs, angseps = np.meshgrid(rdiff, angsep)

        return (
            np.power(180.0 / pi, 2)
            * 1.2154
            / (pi * np.sqrt(pi) * rdiffs * (angseps + 0.06 * rdiffs))
            * np.exp(-np.power(angseps, 2) / rdiffs**2)
        )

    def get_boundaries(self):

        # Truncate the function at the max of rdiff allowed

        maximum_rdiff = self.rdiff0.max_value

        min_latitude = max(-90.0, self.lat0.value - maximum_rdiff)
        max_latitude = min(90.0, self.lat0.value + maximum_rdiff)

        max_abs_lat = max(np.absolute(min_latitude), np.absolute(max_latitude))

        if (
            max_abs_lat > 89.0
            or maximum_rdiff / np.cos(max_abs_lat * np.pi / 180.0) >= 180.0
        ):

            min_longitude = 0.0
            max_longitude = 360.0

        else:

            min_longitude = self.lon0.value - maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            max_longitude = self.lon0.value + maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            if min_longitude < 0.0:

                min_longitude += 360.0

            elif max_longitude > 360.0:

                max_longitude -= 360.0

        return (min_longitude, max_longitude), (min_latitude, max_latitude)

    def get_total_spatial_integral(self, z=None):
        """Returns the total integral (for 2D functions) or the integral over
        the spatial components (for 3D functions). needs to be implemented in
        subclasses.

        :return: an array of values of the integral (same dimension as
            z).
        """

        if isinstance(z, u.Quantity):
            z = z.value
        return np.ones_like(z)


class Continuous_injection_diffusion_legacy(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        Positron and electrons diffusing away from the accelerator

    latex : $\left(\frac{180^\circ}{\pi}\right)^2 \frac{1.2154}{\sqrt{\pi^3}
            r_{\rm diff} ({\rm angsep} ({\rm x, y, lon_0, lat_0})+0.06 r_{\rm diff} )}
            \, {\rm exp}\left(-\frac{{\rm angsep}^2 ({\rm x, y, lon_0, lat_0})}
            {r_{\rm diff} ^2} \right)$

    parameters :

        lon0 :

            desc : Longitude of the center of the source
            initial value : 0.0
            min : 0.0
            max : 360.0

        lat0 :

            desc : Latitude of the center of the source
            initial value : 0.0
            min : -90.0
            max : 90.0

        rdiff0 :

            desc : Projected diffusion radius. The maximum allowed value is used to
                    define the truncation radius.
            initial value : 1.0
            min : 0
            max : 20

        delta :

            desc : index for the diffusion coefficient
            initial value : 0.5
            min : 0.3
            max : 0.6
            fix : yes

        uratio :

            desc : ratio between u_cmb and u_B
            initial value : 0.5
            min : 0.01
            max : 100.
            fix : yes

        piv :

            desc : Pivot for the diffusion radius
            initial value : 2e10
            min : 0
            fix : yes

        piv2 :
            desc : Pivot for converting gamma energy to electron energy (always be 1
                    TeV)
            initial value : 1e9
            min : 0
            fix : yes

    """

    def _set_units(self, x_unit, y_unit, z_unit, w_unit):

        # lon0 and lat0 and rdiff have most probably all units of degrees. However,
        # let's set them up here just to save for the possibility of using the
        # formula with other units (although it is probably never going to happen)

        self.lon0.unit = x_unit
        self.lat0.unit = y_unit
        self.rdiff0.unit = x_unit

        # Delta is of course unitless

        self.delta.unit = u.dimensionless_unscaled
        self.uratio.unit = u.dimensionless_unscaled

        # Piv has the same unit as energy (which is z)

        self.piv.unit = z_unit
        self.piv2.unit = z_unit

    def evaluate(self, x, y, z, lon0, lat0, rdiff0, delta, uratio, piv, piv2):

        lon, lat = x, y
        energy = z

        # energy in kev -> TeV.
        # NOTE: the use of piv2 is necessary to preserve dimensional correctness: the
        # logarithm can only be taken of a dimensionless quantity, so there must be a
        # pivot there.

        e_energy_piv2 = 17.0 * np.power(
            energy / piv2,
            0.54 + 0.046 * np.log10(energy / piv2),
        )
        e_piv_piv2 = 17.0 * np.power(piv / piv2, 0.54 + 0.046 * np.log10(piv / piv2))

        try:

            rdiff = (
                rdiff0
                * np.power(
                    e_energy_piv2 / e_piv_piv2,
                    (delta - 1.0) / 2.0,
                )
                * np.sqrt(1.0 + uratio * np.power(1.0 + 0.0107 * e_piv_piv2, -1.5))
                / np.sqrt(1.0 + uratio * np.power(1.0 + 0.0107 * e_energy_piv2, -1.5))
            )

        except ValueError:

            # This happens when using units, because astropy.units fails with the
            # message: "ValueError: Quantities and Units may only be raised to a scalar
            # power"

            # Work around the problem with this loop, which is slow but using units is
            # only for testing purposes or single calls, so it shouldn't matter too much
            rdiff = (
                np.array(
                    [
                        (rdiff0 * np.power(e_energy_piv2 / e_piv_piv2, x)).value
                        for x in (delta - 1.0)
                        / 2.0
                        * np.sqrt(
                            1.0 + uratio * np.power(1.0 + 0.0107 * e_piv_piv2, -1.5)
                        )
                        / np.sqrt(
                            1.0 + uratio * np.power(1.0 + 0.0107 * e_energy_piv2, -1.5)
                        )
                    ]
                )
                * rdiff0.unit
            )

        angsep = angular_distance_fast(lon, lat, lon0, lat0)

        pi = np.pi

        rdiffs, angseps = np.meshgrid(rdiff, angsep)

        return (
            np.power(180.0 / pi, 2)
            * 1.2154
            / (pi * np.sqrt(pi) * rdiffs * (angseps + 0.06 * rdiffs))
            * np.exp(-np.power(angseps, 2) / rdiffs**2)
        )

    def get_boundaries(self):

        # Truncate the function at the max of rdiff allowed

        maximum_rdiff = self.rdiff0.max_value

        min_latitude = max(-90.0, self.lat0.value - maximum_rdiff)
        max_latitude = min(90.0, self.lat0.value + maximum_rdiff)

        max_abs_lat = max(np.absolute(min_latitude), np.absolute(max_latitude))

        if (
            max_abs_lat > 89.0
            or maximum_rdiff / np.cos(max_abs_lat * np.pi / 180.0) >= 180.0
        ):

            min_longitude = 0.0
            max_longitude = 360.0

        else:

            min_longitude = self.lon0.value - maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            max_longitude = self.lon0.value + maximum_rdiff / np.cos(
                max_abs_lat * np.pi / 180.0
            )

            if min_longitude < 0.0:

                min_longitude += 360.0

            elif max_longitude > 360.0:

                max_longitude -= 360.0

        return (min_longitude, max_longitude), (min_latitude, max_latitude)

    def get_total_spatial_integral(self, z=None):
        """Returns the total integral (for 2D functions) or the integral over
        the spatial components (for 3D functions). needs to be implemented in
        subclasses.

        :return: an array of values of the integral (same dimension as
            z).
        """

        if isinstance(z, u.Quantity):
            z = z.value
        return np.ones_like(z)


class GalPropTemplate_3D(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        Use a 3D template that has morphology and flux information.
        GalProp, DRAGON or a similar model in fits format would work.
        Only parameter is a normalization factor.

    latex : $ K $

    parameters :

        K :

            desc : normalization
            initial value : 1
            fix : yes

        hash :

            desc : hash of model map [needed for memoization]
            initial value : 1
            fix : yes

    """

    #__metaclass__ = FunctionMeta

    def _set_units(self, x_unit, y_unit, z_unit, w_unit):

        self.K.unit = (u.MeV * u.cm**2 * u.s * u.sr) ** (-1)

    def _setup(self):

        self._frame = ICRS()
        self._map = None
        self._fitsfile = None
        self._interpmap = None

    def set_frame(self, new_frame):
        """Set a new frame for the coordinates (the default is ICRS J2000)

        :param new_frame: a coordinate frame from astropy
        :return: (none)
        """
        assert isinstance(new_frame, BaseCoordinateFrame)

        self._frame = new_frame

    def load_file(self, fitsfile, phi1, phi2, theta1, theta2, galactic=False, ihdu=0):

        if fitsfile is None:
            raise RuntimeError("Need to specify a fits file with a template map.")

        self._fitsfile = fitsfile
        p1, p2, t1, t2 = self.define_region(phi1, phi2, theta1, theta2, galactic)
        self.ramin = p1
        self.ramax = p2
        self.decmin = t1
        self.decmax = t2

        with fits.open(self._fitsfile) as f:

            self._delLon = f[ihdu].header["CDELT1"]
            self._delLat = f[ihdu].header["CDELT2"]
            self._delEn = f[ihdu].header["CDELT3"]
            self._refLon = f[ihdu].header["CRVAL1"]
            self._refLat = f[ihdu].header["CRVAL2"]
            self._refEn = f[ihdu].header["CRVAL3"]  # values in log10
            self._map = f[ihdu].data
            self._nl = f[ihdu].header["NAXIS1"]  # longitude
            self._nb = f[ihdu].header["NAXIS2"]  # latitude
            self._ne = f[ihdu].header["NAXIS3"]  # energy

            # Create the function for the interpolation
            self._L = np.linspace(
                self._refLon,
                self._refLon + (self._nl - 1) * self._delLon,
                self._nl,
            )
            self._B = np.linspace(
                self._refLat,
                self._refLat + (self._nb - 1) * self._delLat,
                self._nb,
            )
            self._E = np.linspace(
                self._refEn,
                self._refEn + (self._ne - 1) * self._delEn,
                self._ne,
            )
            for i in range(len(self._E)):
                # Map units in Mev / cm^2 s sr, changing to 1 / MeV cm^2 s sr
                self._map[i] = self._map[i] / (
                    np.power(10, self._E[i]) * np.power(10, self._E[i])
                )
                self._map[i] = np.fliplr(self._map[i])
            self._F = RegularGridInterpolator(
                (self._E, self._B, self._L), self._map, bounds_error=False
            )

            h = hashlib.sha224()
            h.update(self._map)
            self.hash = int(h.hexdigest(), 16)

    def to_dict(self, minimal=False):

        data = super(Function3D, self).to_dict(minimal)

        if not minimal:

            data["extra_setup"] = {
                "_fitsfile": self._fitsfile,
                "_frame": self._frame,
                "ramin": self.ramin,
                "ramax": self.ramax,
                "decmin": self.decmin,
                "decmax": self.decmax,
            }

        return data

    def which_model_file(self):
        return self._fitsfile

    def evaluate(self, x, y, z, K, hash):

        if self._map is None:

            self.load_file(
                self._fitsfile,
                self.ramin,
                self.ramax,
                self.decmin,
                self.decmax,
                False,
                ihdu=0,
            )

        # Interpolated values can be cached since we are fitting the constant K
        if self._interpmap is None:

            # We assume x and y are R.A. and Dec
            _coord = SkyCoord(ra=x, dec=y, frame=self._frame, unit="deg")
            lat = _coord.transform_to("galactic").b.value
            lon = _coord.transform_to("galactic").l.value

            # transform energy from keV to MeV. Galprop Model starts at 100 MeV
            energy = np.log10(z) - np.log10((u.MeV.to("keV") / u.keV).value)

            if lon.size != lat.size:
                raise AttributeError("Lon and Lat should be the same size")
            f = np.zeros([lon.size, energy.size])
            # E0 = self._refEn
            # Ef = self._refEn + (self._ne - 1) * self._delEn

            # fix longitude
            shift = np.where(lon > 180.0)
            lon[shift] = 180 - lon[shift]

            for i in range(energy.size):
                e = np.repeat(energy[i], len(lon))
                try:
                    f[:, i] = self._F(zip(e, lat, lon))
                except ValueError:
                    pass
            bad_idx = np.isnan(f)
            f[bad_idx] = 0
            bad_idx = np.isinf(f)
            f[bad_idx] = 0
            assert np.all(np.isfinite(f)), "some interpolated values are wrong"
            self._interpmap = f

        # (1000 is to change from MeV to KeV)
        A = np.multiply(K, self._interpmap / 1000.0)
        print("#############")
        print("TEST")
        print(A)
        return A

    def define_region(self, a, b, c, d, galactic=False):
        if galactic:
            lmin = a
            lmax = b
            bmin = c
            bmax = d

            _coord = SkyCoord(
                l=[lmin, lmin, lmax, lmax],
                b=[bmin, bmax, bmax, bmin],
                frame="galactic",
                unit="deg",
            )

            ramin = min(_coord.transform_to("icrs").ra.value)
            ramax = max(_coord.transform_to("icrs").ra.value)
            decmin = min(_coord.transform_to("icrs").dec.value)
            decmax = max(_coord.transform_to("icrs").dec.value)

        else:
            ramin = a
            ramax = b
            decmin = c
            decmax = d
        return ramin, ramax, decmin, decmax

    def get_boundaries(self):
        min_longitude = self.ramin
        max_longitude = self.ramax
        min_latitude = self.decmin
        max_latitude = self.decmax
        return (min_longitude, max_longitude), (min_latitude, max_latitude)

    def get_total_spatial_integral(self, z=None):

        if isinstance(z, u.Quantity):
            z = z.value

        return np.multiply(self.K.value, np.ones_like(z))


class GalpropMap(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        GALPROP 3D spatial and spectral template.

        The model supports two input formats

        1. A WCS FITS mapcube with shape (energy, latitude, longitude).
           This format is compatible with the Fermi-LAT MapCubeFunction.

        2. A GALPROP HEALPix FITS file containing SKYMAP and ENERGIES
           extensions. This format is intended for COSIPy evaluation.

    latex : $ K \times \mathrm{GALPROP}(l,b,E) $

    parameters :

        K :
            desc : Multiplicative normalization factor
            initial value : 1.0
            min : 0.0
            max : 1.0e3
            delta : 0.01
            is_normalization : True

        hash :
            desc : Hash of model map, needed for memoization
            initial value : 1
            fix : yes
    """

    def _setup(self):

        self._fitsfile = None
        self._file_loaded = False

        # Historically this class only supported WCS mapcubes.
        # Keeping "wcs" as the default preserves compatibility with
        # previously saved YAML models.
        self._map_type = "wcs"

        # The frame of coordinates passed to evaluate().
        # 3ML normally uses celestial coordinates.
        self._frame = ICRS()

        # --------------------------------------------------------------
        # WCS mapcube state
        # --------------------------------------------------------------

        self._map = None
        self._wcs = None
        self._F = None

        self._L = None
        self._B = None
        self._E = None

        self._nl = None
        self._nb = None
        self._ne = None

        # --------------------------------------------------------------
        # HEALPix state
        # --------------------------------------------------------------

        self._healpix_table = None
        self._healpix_energy = None

        self._n_pixels = None
        self._n_energies = None
        self._nside = None

        self._galprop_version = 57

        # --------------------------------------------------------------
        # File-loading configuration
        # --------------------------------------------------------------

        self._ihdu = 0

        self._map_is_e2_dnde = False

        self._input_energy_unit = u.keV
        self._fits_energy_unit = u.MeV

        self._energy_axis_is_log10 = True

        # --------------------------------------------------------------
        # Spatial boundaries and optional region
        # --------------------------------------------------------------

        self._ramin = 0.0
        self._ramax = 360.0
        self._decmin = -90.0
        self._decmax = 90.0

        self._region = None


    def _set_units(self, x_unit, y_unit, z_unit, w_unit):

        self.K.unit = u.dimensionless_unscaled


    def set_frame(self, new_frame):

        if not isinstance(new_frame, BaseCoordinateFrame):

            raise TypeError(
                "new_frame must be an astropy BaseCoordinateFrame"
            )

        self._frame = new_frame


    def set_region(
        self,
        lon_min=0.0,
        lon_max=360.0,
        lat_min=-90.0,
        lat_max=90.0,
        region_frame="galactic",
    ):
        """
        Restrict the template to a spatial region.

        For now, region_frame='galactic' is the intended use:
        lon_min/lon_max are Galactic longitude bounds,
        lat_min/lat_max are Galactic latitude bounds.

        Longitude wrapping is supported, for example:
        lon_min=350, lon_max=10.
        """

        self._region = {
            "lon_min": float(lon_min),
            "lon_max": float(lon_max),
            "lat_min": float(lat_min),
            "lat_max": float(lat_max),
            "frame": region_frame,
        }


    def clear_region(self):

        self._region = None


    # ==================================================================
    # WCS FITS MAPCUBE
    # ==================================================================

    def load_file(
        self,
        fitsfile,
        ihdu=0,
        map_is_e2_dnde=False,
        input_energy_unit=u.keV,
        fits_energy_unit=u.MeV,
        energy_axis_is_log10=True,
        use_region=False,
        lon_min=0.0,
        lon_max=360.0,
        lat_min=-90.0,
        lat_max=90.0,
    ):
        """
        Load a GALPROP WCS FITS mapcube.

        The cube must have shape:

            (energy, latitude, longitude)

        This is the format used by the Fermi-LAT MapCubeFunction.
        """

        self._fitsfile = fitsfile
        self._file_loaded = False

        self._map_type = "wcs"

        # Save the exact loading configuration.
        self._ihdu = ihdu
        self._map_is_e2_dnde = map_is_e2_dnde

        self._input_energy_unit = u.Unit(input_energy_unit)
        self._fits_energy_unit = u.Unit(fits_energy_unit)

        self._energy_axis_is_log10 = energy_axis_is_log10

        # Clear any previous HEALPix state.
        self._healpix_table = None
        self._healpix_energy = None

        self._n_pixels = None
        self._n_energies = None
        self._nside = None

        if use_region:

            self.set_region(
                lon_min,
                lon_max,
                lat_min,
                lat_max,
            )

        else:

            self.clear_region()

        with fits.open(self._fitsfile) as hdul:

            hdu = hdul[self._ihdu]
            header = hdu.header

            self._map = np.asarray(
                hdu.data,
                dtype=float,
            )

            if self._map.ndim == 4:

                self._map = self._map[0]

            if self._map.ndim != 3:

                raise RuntimeError(
                    "Expected 3D cube with shape "
                    f"(energy, lat, lon), got {self._map.shape}"
                )

            self._wcs = wcs.WCS(header)

            self._nl = header["NAXIS1"]
            self._nb = header["NAXIS2"]
            self._ne = header["NAXIS3"]

            pix_l = np.arange(self._nl) + 1
            pix_b = np.arange(self._nb) + 1
            pix_e = np.arange(self._ne) + 1

            self._L = (
                header["CRVAL1"]
                + (
                    pix_l - header["CRPIX1"]
                )
                * header["CDELT1"]
            )

            self._B = (
                header["CRVAL2"]
                + (
                    pix_b - header["CRPIX2"]
                )
                * header["CDELT2"]
            )

            self._E = (
                header["CRVAL3"]
                + (
                    pix_e - header["CRPIX3"]
                )
                * header["CDELT3"]
            )

            # Put Galactic longitude on [0, 360).
            self._L = np.mod(
                self._L,
                360.0,
            )

            # Sort longitude.
            l_sort = np.argsort(self._L)

            self._L = self._L[l_sort]
            self._map = self._map[:, :, l_sort]

            # Sort latitude if necessary.
            if np.any(np.diff(self._B) < 0):

                b_sort = np.argsort(self._B)

                self._B = self._B[b_sort]
                self._map = self._map[:, b_sort, :]

            # Sort energy if necessary.
            if np.any(np.diff(self._E) < 0):

                e_sort = np.argsort(self._E)

                self._E = self._E[e_sort]
                self._map = self._map[e_sort, :, :]

            # Convert E^2 dN/dE to dN/dE if needed.
            if self._map_is_e2_dnde:

                if self._energy_axis_is_log10:

                    e = 10.0 ** self._E

                else:

                    e = self._E

                for i, ei in enumerate(e):

                    self._map[i, :, :] /= ei**2

            # Convert:
            #
            #     ph / (cm2 s sr fits_energy_unit)
            #
            # to:
            #
            #     ph / (cm2 s sr input_energy_unit)
            #
            self._map = (
                self._map
                / self._fits_energy_unit.to(
                    self._input_energy_unit
                )
            )

            # ----------------------------------------------------------
            # Make Galactic longitude periodic.
            #
            # RegularGridInterpolator does not know that:
            #
            #     l = 0 deg == l = 360 deg
            #
            # Extend the map by one longitude slice on each side.
            # ----------------------------------------------------------

            interp_L = np.concatenate(
                (
                    [
                        self._L[-1] - 360.0
                    ],
                    self._L,
                    [
                        self._L[0] + 360.0
                    ],
                )
            )

            interp_map = np.concatenate(
                (
                    self._map[:, :, -1:],
                    self._map,
                    self._map[:, :, :1],
                ),
                axis=2,
            )

            self._F = RegularGridInterpolator(
                (
                    self._E,
                    self._B,
                    interp_L,
                ),
                interp_map,
                bounds_error=False,
                fill_value=0.0,
            )

            # Update the model hash.
            h = hashlib.sha224()

            h.update(
                np.ascontiguousarray(
                    self._map
                ).tobytes()
            )

            h.update(
                repr(
                    self._wcs
                ).encode("utf-8")
            )

            self.hash = int(
                h.hexdigest(),
                16,
            )

        self._file_loaded = True

        self._set_boundaries_from_region_or_wcs()


    # ==================================================================
    # HEALPIX FITS FILE
    # ==================================================================

    def load_healpix_file(
        self,
        fitsfile,
        galprop_version=57,
        map_is_e2_dnde=False,
        input_energy_unit=u.keV,
        fits_energy_unit=u.MeV,
        use_region=False,
        lon_min=0.0,
        lon_max=360.0,
        lat_min=-90.0,
        lat_max=90.0,
    ):
        """
        Load a GALPROP HEALPix FITS file.

        This loader supports the same GALPROP v54 and v57 formats used
        by the COSIPy GalpropHealpixModel.

        The HEALPix path is intended for direct astromodels/COSIPy
        evaluation. It is not compatible with the Fermi-LAT
        MapCubeFunction.
        """

        import healpy as hp

        if galprop_version not in [54, 57]:

            raise ValueError(
                "GALPROP version must be 54 or 57."
            )

        self._fitsfile = fitsfile
        self._file_loaded = False

        self._map_type = "healpix"

        self._galprop_version = galprop_version

        self._map_is_e2_dnde = map_is_e2_dnde

        self._input_energy_unit = u.Unit(
            input_energy_unit
        )

        self._fits_energy_unit = u.Unit(
            fits_energy_unit
        )

        # The HEALPix ENERGIES extension contains physical energies,
        # not a log10 WCS axis.
        self._energy_axis_is_log10 = False

        # Clear any previous WCS state.
        self._map = None
        self._wcs = None
        self._F = None

        self._L = None
        self._B = None
        self._E = None

        self._nl = None
        self._nb = None
        self._ne = None

        if use_region:

            self.set_region(
                lon_min,
                lon_max,
                lat_min,
                lat_max,
            )

        else:

            self.clear_region()

        with fits.open(self._fitsfile) as hdul:

            skymap_hdu = hdul["SKYMAP"]
            energy_hdu = hdul["ENERGIES"]

            # ----------------------------------------------------------
            # GALPROP v57
            # ----------------------------------------------------------

            if self._galprop_version == 57:

                self._healpix_table = np.stack(
                    [
                        skymap_hdu.data[col]
                        for col
                        in skymap_hdu.columns.names
                    ],
                    axis=1,
                )

                self._healpix_energy = np.asarray(
                    energy_hdu.data["ENERGY"],
                    dtype=float,
                )

            # ----------------------------------------------------------
            # GALPROP v54
            # ----------------------------------------------------------

            else:

                self._healpix_table = np.stack(
                    [
                        skymap_hdu.data[s]
                        for s
                        in range(
                            skymap_hdu.data.shape[0]
                        )
                    ],
                    axis=1,
                )[0]

                self._healpix_energy = np.asarray(
                    energy_hdu.data["MeV"],
                    dtype=float,
                )

        self._healpix_table = np.asarray(
            self._healpix_table,
            dtype=float,
        )

        if self._healpix_table.ndim != 2:

            raise RuntimeError(
                "Expected HEALPix table with shape "
                "(n_pixels, n_energies), got "
                f"{self._healpix_table.shape}"
            )

        if (
            self._healpix_table.shape[1]
            != self._healpix_energy.size
        ):

            raise RuntimeError(
                "The number of HEALPix energy columns does not "
                "match the ENERGIES extension."
            )

        # Sort energy if necessary.
        if np.any(
            np.diff(
                self._healpix_energy
            ) < 0
        ):

            e_sort = np.argsort(
                self._healpix_energy
            )

            self._healpix_energy = (
                self._healpix_energy[e_sort]
            )

            self._healpix_table = (
                self._healpix_table[:, e_sort]
            )

        # Convert E^2 dN/dE to dN/dE if needed.
        if self._map_is_e2_dnde:

            self._healpix_table /= (
                self._healpix_energy[
                    np.newaxis,
                    :
                ]
                ** 2
            )

        # Convert:
        #
        #     ph / (cm2 s sr fits_energy_unit)
        #
        # to:
        #
        #     ph / (cm2 s sr input_energy_unit)
        #
        self._healpix_table = (
            self._healpix_table
            / self._fits_energy_unit.to(
                self._input_energy_unit
            )
        )

        self._n_pixels = (
            self._healpix_table.shape[0]
        )

        self._n_energies = (
            self._healpix_table.shape[1]
        )

        self._nside = hp.npix2nside(
            self._n_pixels
        )

        # Update the model hash.
        h = hashlib.sha224()

        h.update(
            np.ascontiguousarray(
                self._healpix_table
            ).tobytes()
        )

        h.update(
            np.ascontiguousarray(
                self._healpix_energy
            ).tobytes()
        )

        h.update(
            str(
                self._galprop_version
            ).encode("utf-8")
        )

        self.hash = int(
            h.hexdigest(),
            16,
        )

        self._file_loaded = True

        if self._region is not None:

            self._set_boundaries_from_region()

        else:

            self._set_all_sky_boundaries()


    # ==================================================================
    # SERIALIZATION / LAZY RELOADING
    # ==================================================================

    def _reload_file(self):
        """
        Reload the original input file using the settings restored from
        the serialized astromodels model.
        """

        region_kwargs = {
            "use_region": (
                self._region is not None
            )
        }

        if self._region is not None:

            region_kwargs.update(
                {
                    "lon_min": (
                        self._region["lon_min"]
                    ),
                    "lon_max": (
                        self._region["lon_max"]
                    ),
                    "lat_min": (
                        self._region["lat_min"]
                    ),
                    "lat_max": (
                        self._region["lat_max"]
                    ),
                }
            )

        if self._map_type == "wcs":

            self.load_file(
                self._fitsfile,
                ihdu=self._ihdu,
                map_is_e2_dnde=(
                    self._map_is_e2_dnde
                ),
                input_energy_unit=u.Unit(
                    self._input_energy_unit
                ),
                fits_energy_unit=u.Unit(
                    self._fits_energy_unit
                ),
                energy_axis_is_log10=(
                    self._energy_axis_is_log10
                ),
                **region_kwargs,
            )

        elif self._map_type == "healpix":

            self.load_healpix_file(
                self._fitsfile,
                galprop_version=(
                    self._galprop_version
                ),
                map_is_e2_dnde=(
                    self._map_is_e2_dnde
                ),
                input_energy_unit=u.Unit(
                    self._input_energy_unit
                ),
                fits_energy_unit=u.Unit(
                    self._fits_energy_unit
                ),
                **region_kwargs,
            )

        else:

            raise RuntimeError(
                "Unknown GALPROP map type: "
                f"{self._map_type}"
            )


    # ==================================================================
    # BOUNDARIES
    # ==================================================================

    def _set_boundaries_from_region_or_wcs(self):

        if self._region is not None:

            self._set_boundaries_from_region()

        else:

            self._set_boundaries_from_wcs()


    def _set_boundaries_from_region(self):

        lon_min = self._region["lon_min"]
        lon_max = self._region["lon_max"]

        lat_min = self._region["lat_min"]
        lat_max = self._region["lat_max"]

        corners = SkyCoord(
            l=[
                lon_min,
                lon_min,
                lon_max,
                lon_max,
            ]
            * u.deg,
            b=[
                lat_min,
                lat_max,
                lat_max,
                lat_min,
            ]
            * u.deg,
            frame="galactic",
        ).icrs

        self._ramin = np.nanmin(
            corners.ra.deg
        )

        self._ramax = np.nanmax(
            corners.ra.deg
        )

        self._decmin = np.nanmin(
            corners.dec.deg
        )

        self._decmax = np.nanmax(
            corners.dec.deg
        )


    def _set_boundaries_from_wcs(self):

        try:

            xpix = np.array(
                [
                    0,
                    0,
                    self._nl - 1,
                    self._nl - 1,
                ]
            )

            ypix = np.array(
                [
                    0,
                    self._nb - 1,
                    self._nb - 1,
                    0,
                ]
            )

            epix = np.zeros_like(
                xpix
            )

            world = self._wcs.pixel_to_world(
                xpix,
                ypix,
                epix,
            )

            sky = (
                world[0]
                if isinstance(
                    world,
                    tuple,
                )
                else world
            )

            sky_icrs = sky.transform_to(
                ICRS()
            )

            self._ramin = np.nanmin(
                sky_icrs.ra.deg
            )

            self._ramax = np.nanmax(
                sky_icrs.ra.deg
            )

            self._decmin = np.nanmin(
                sky_icrs.dec.deg
            )

            self._decmax = np.nanmax(
                sky_icrs.dec.deg
            )

        except Exception:

            self._set_all_sky_boundaries()


    def _set_all_sky_boundaries(self):

        self._ramin = 0.0
        self._ramax = 360.0

        self._decmin = -90.0
        self._decmax = 90.0


    # ==================================================================
    # ENERGY CONVERSION
    # ==================================================================

    def _convert_energy_to_fits_unit(self, z):
        """
        Convert input energies to numerical values in the physical
        energy unit used by the input GALPROP file.
        """

        if isinstance(z, u.Quantity):

            z_fits = z.to_value(
                self._fits_energy_unit
            )

        else:

            z_fits = (
                np.asarray(z)
                * self._input_energy_unit
            ).to_value(
                self._fits_energy_unit
            )

        return np.atleast_1d(
            z_fits
        )


    def _convert_energy_to_fits_axis(self, z):
        """
        Convert input energies to the numerical coordinate used by the
        WCS FITS energy axis.
        """

        z_fits = (
            self._convert_energy_to_fits_unit(
                z
            )
        )

        if self._energy_axis_is_log10:

            z_fits = np.log10(
                z_fits
            )

        return z_fits


    # ==================================================================
    # REGION MASK
    # ==================================================================

    def _region_mask(self, lon, lat):

        if self._region is None:

            return np.ones_like(
                lon,
                dtype=bool,
            )

        lon_min = self._region["lon_min"]
        lon_max = self._region["lon_max"]

        lat_min = self._region["lat_min"]
        lat_max = self._region["lat_max"]

        lon = np.mod(
            lon,
            360.0,
        )

        if lon_min <= lon_max:

            lon_mask = (
                (lon >= lon_min)
                & (lon <= lon_max)
            )

        else:

            lon_mask = (
                (lon >= lon_min)
                | (lon <= lon_max)
            )

        lat_mask = (
            (lat >= lat_min)
            & (lat <= lat_max)
        )

        return (
            lon_mask
            & lat_mask
        )


    # ==================================================================
    # INTERNAL EVALUATION METHODS
    # ==================================================================

    def _evaluate_wcs(self, lon, lat, z):

        energy_axis_values = (
            self._convert_energy_to_fits_axis(
                z
            )
        )

        result = np.zeros(
            (
                lon.size,
                energy_axis_values.size,
            )
        )

        for i, e in enumerate(
            energy_axis_values
        ):

            points = np.column_stack(
                [
                    np.full(
                        lon.size,
                        e,
                    ),
                    lat,
                    lon,
                ]
            )

            result[:, i] = self._F(
                points
            )

        return result


    def _evaluate_healpix(
        self,
        lon,
        lat,
        z,
    ):

        import healpy as hp

        energy_values = (
            self._convert_energy_to_fits_unit(
                z
            )
        )

        # This reproduces the RING-order logic used by the existing
        # COSIPy GalpropHealpixModel.
        theta = np.radians(
            90.0 - lat
        )

        phi = np.radians(
            lon
        )

        pix = hp.ang2pix(
            self._nside,
            theta,
            phi,
        )

        result = np.zeros(
            (
                lon.size,
                energy_values.size,
            )
        )

        for i, p in enumerate(pix):

            spectrum = (
                self._healpix_table[p]
            )

            interp_func = interp1d(
                self._healpix_energy,
                spectrum,
                bounds_error=False,
                fill_value="extrapolate",
            )

            result[i] = interp_func(
                energy_values
            )

        return result


    # ==================================================================
    # MAIN EVALUATION
    # ==================================================================

    def evaluate(
        self,
        x,
        y,
        z,
        K,
        hash,
    ):

        if self._fitsfile is None:

            raise RuntimeError(
                "Need to call load_file() or "
                "load_healpix_file() before evaluation."
            )

        if not self._file_loaded:

            self._reload_file()

        x = np.atleast_1d(
            np.asarray(x)
        )

        y = np.atleast_1d(
            np.asarray(y)
        )

        if x.shape != y.shape:

            raise ValueError(
                "x and y must have the same shape"
            )

        # --------------------------------------------------------------
        # Determine the coordinate frame expected for x and y.
        #
        # _frame can be:
        #
        #     Galactic()
        #
        # for a live model, or:
        #
        #     "galactic"
        #
        # after a YAML round trip.
        # --------------------------------------------------------------

        if isinstance(
            self._frame,
            str,
        ):

            frame_name = (
                self._frame.lower()
            )

        else:

            frame_name = (
                self._frame.name.lower()
            )

        if frame_name == "galactic":

            lon = x.astype(float)
            lat = y.astype(float)

        else:

            coord = SkyCoord(
                x,
                y,
                frame=self._frame,
                unit="deg",
            )

            gal = coord.transform_to(
                Galactic()
            )

            lon = gal.l.deg
            lat = gal.b.deg

        lon = np.mod(
            lon,
            360.0,
        )

        mask = self._region_mask(
            lon,
            lat,
        )

        # --------------------------------------------------------------
        # Evaluate the selected input format.
        # --------------------------------------------------------------

        if self._map_type == "wcs":

            result = self._evaluate_wcs(
                lon,
                lat,
                z,
            )

        elif self._map_type == "healpix":

            result = self._evaluate_healpix(
                lon,
                lat,
                z,
            )

        else:

            raise RuntimeError(
                "Unknown GALPROP map type: "
                f"{self._map_type}"
            )

        result[~mask, :] = 0.0

        result[
            ~np.isfinite(result)
        ] = 0.0

        output_unit = (
            self._input_energy_unit
            * u.cm**2
            * u.s
            * u.sr
        ) ** (-1)

        return (
            K
            * result
            * output_unit
        )


    # ==================================================================
    # ASTROMODELS INTERFACE
    # ==================================================================

    def get_boundaries(self):

        return (
            (
                self._ramin,
                self._ramax,
            ),
            (
                self._decmin,
                self._decmax,
            ),
        )


    def get_total_spatial_integral(
        self,
        z=None,
        avg_int=False,
    ):

        if z is None:

            return self.K.value

        if isinstance(z, u.Quantity):

            z = z.value

        return np.multiply(
            self.K.value,
            np.ones_like(z),
        )


    def which_model_file(self):
        """
        Return the WCS mapcube used by Fermipy.

        A GALPROP HEALPix file cannot be passed directly to the
        Fermi-LAT MapCubeFunction.
        """

        if self._map_type != "wcs":

            raise RuntimeError(
                "Fermipy requires the WCS GALPROP mapcube. "
                "A HEALPix GALPROP file can only be evaluated "
                "directly, for example by COSIPy."
            )

        return self._fitsfile


    # ==================================================================
    # SERIALIZATION
    # ==================================================================

    def to_dict(
        self,
        minimal=False,
    ):

        data = super(
            Function3D,
            self,
        ).to_dict(
            minimal
        )

        if not minimal:

            if isinstance(
                self._frame,
                str,
            ):

                frame_name = self._frame

            else:

                frame_name = (
                    self._frame.name
                )

            data["extra_setup"] = {

                "_fitsfile":
                    self._fitsfile,

                "_map_type":
                    self._map_type,

                "_frame":
                    frame_name,

                "_ramin":
                    self._ramin,

                "_ramax":
                    self._ramax,

                "_decmin":
                    self._decmin,

                "_decmax":
                    self._decmax,

                "_region":
                    self._region,

                "_ihdu":
                    self._ihdu,

                "_map_is_e2_dnde":
                    self._map_is_e2_dnde,

                "_input_energy_unit":
                    u.Unit(
                        self._input_energy_unit
                    ).to_string(),

                "_fits_energy_unit":
                    u.Unit(
                        self._fits_energy_unit
                    ).to_string(),

                "_energy_axis_is_log10":
                    self._energy_axis_is_log10,

                "_galprop_version":
                    self._galprop_version,
            }

        return data

class Hermes(Function3D, metaclass=FunctionMeta):
    r"""
    description :

        Use a 3D template that has morphology and flux information
        created using the HERMES sky-maps in fits format.
        Only parameter is the normalization scale factor N.

    latex : $ N $

    parameters :

        N :

            desc : normalization scale factor
            initial value : 1
            fix : yes

        hash :

            desc : hash of model map [needed for memoization]
            initial value : 1
            fix : yes

        ihdu:
            desc: header unit index of fits file
            initial value: 0
            fix: True
            min: 0

    properties:
        fits_file:
            desc: fits file to load
            defer: True
            function: _load_file
        frame:
            desc: coordinate frame
            initial value: icrs
            allowed values:
                - icrs
                - galactic
                - fk5
                - fk4
                - fk4_no_e
    """

    def _set_units(self, x_unit, y_unit, z_unit, w_unit):
        # self.N*K.unit = (u.keV * u.cm**2 * u.s * u.sr) ** (-1)
        # The spectrum and morphology are embedded in the template.
        # The normalization scale factor N is for scaling the normalization
        # of the template to fit the data.
        self.N.unit = w_unit

    def _setup(self):
        self._frame = "icrs"
        self._intmap = None

    def set_frame(self, new_frame):
        """
        Set a new frame for the coordinates (the default is ICRS J2000)

        :param new_frame: a coordinate frame from astropy
        :return: (none)
        """
        assert isinstance(new_frame, BaseCoordinateFrame)

        self._frame = new_frame

    def _load_file(self):

        if self.fits_file is None:
            raise RuntimeError("Need to specify a fits file with a template map.")

        self._fitsfile = self.fits_file.value

        with fits.open(self._fitsfile) as f:

            self._delLon = f[int(self.ihdu.value)].header["CDELT1"]
            self._delLat = f[int(self.ihdu.value)].header["CDELT2"]
            self._delEn = f[int(self.ihdu.value)].header["CDELT3"]
            self._refLon = f[int(self.ihdu.value)].header["CRVAL1"]
            self._refLat = f[int(self.ihdu.value)].header["CRVAL2"]
            self._refEn = f[int(self.ihdu.value)].header["CRVAL3"]  # values in log10
            self._map = f[int(self.ihdu.value)].data
            self._wcs = wcs.WCS(header=f[int(self.ihdu.value)].header)
            if len(self._map.shape) == 4:
                self._map = self._map[0]
            self._nl = f[int(self.ihdu.value)].header["NAXIS1"]  # longitude
            self._nb = f[int(self.ihdu.value)].header["NAXIS2"]  # latitude
            self._ne = f[int(self.ihdu.value)].header["NAXIS3"]  # energy

            # Create the function for the interpolation
            self._L = np.linspace(
                self._refLon, self._refLon - (self._nl - 1) * self._delLon, self._nl
            )
            self._B = np.linspace(
                self._refLat, self._refLat + (self._nb - 1) * self._delLat, self._nb
            )
            self._E = np.linspace(
                self._refEn, self._refEn + (self._ne - 1) * self._delEn, self._ne
            )
            for i in range(len(self._E)):
                self._map[i] = np.fliplr(self._map[i])
            self._F = RegularGridInterpolator(
                (self._E, self._B, self._L), self._map, bounds_error=False
            )

            h = hashlib.sha224()
            h.update(self._map)
            h.update(repr(self._wcs).encode("utf-8"))
            self.hash = int(h.hexdigest(), 16)

    def evaluate(self, x, y, z, N, hash, ihdu):

        if self._map is None:
            self._load_file(self._fitsfile)

        if self._intmap is None:
            _coord = SkyCoord(ra=x, dec=y, frame=self._frame, unit="deg")
            b = _coord.transform_to("galactic").b.value
            l = _coord.transform_to("galactic").l.value
            lon = l
            lat = b
            energy = np.log10(z)

            if lon.size != lat.size:
                raise AttributeError("Lon and Lat should be the same size")
            f = np.zeros([lon.size, energy.size])
            # E0 = self._refEn
            # Ef = self._refEn + (self._ne-1)*self._delEn

            # Update for the galactic center
            mask = (lon < 6) & (lon >= 0)
            lon[mask] += 360

            for i in range(energy.size):
                e = np.repeat(energy[i], len(lon))
                f[:, i] = self._F(np.array([e, lat, lon]).T)

            bad_idx = np.isnan(f)
            f[bad_idx] = 0
            bad_idx = np.isinf(f)
            f[bad_idx] = 0
            assert np.all(np.isfinite(f)), "some interpolated values are wrong"
            self._intmap = f

        A = np.multiply(N, self._intmap)
        return A

    def get_boundaries(self):
        # Same as SpatialTemplate_2D
        Xcorners = np.array([0, 0, self._nl, self._nl])
        Ycorners = np.array([0, self._nb, 0, self._nb])

        corners = SkyCoord.from_pixel(
            Xcorners, Ycorners, wcs=self._wcs, origin=0
        ).transform_to(self._frame)

        min_lon = min(corners.ra.degree)
        max_lon = max(corners.ra.degree)

        min_lat = min(corners.dec.degree)
        max_lat = max(corners.dec.degree)

        return (min_lon, max_lon), (min_lat, max_lat)

    def get_total_spatial_integral(self, z=None):
        if isinstance(z, u.Quantity):
            z = z.value
        return np.multiply(self.K.value, np.ones_like(z))
