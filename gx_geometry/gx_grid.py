import numpy as np
from scipy.interpolate import interp1d, CubicSpline, splrep, PPoly

from .util import mu_0

try:
    from desc.backend import jnp as _jnp
except ImportError:
    _jnp = None

try:
    import jax
    _JAX_AVAILABLE = True
except Exception:
    jax = None
    _JAX_AVAILABLE = False

if _jnp is None and _JAX_AVAILABLE:
    from jax import numpy as _jnp

__all__ = ["uniform_arclength", "add_gx_definitions", "cut_field_line", "resample"]


def _is_jax_array(value):
    if not _JAX_AVAILABLE:
        return False
    if isinstance(value, jax.core.Tracer):
        return True
    return hasattr(value, "__jax_array__")


def _use_jax(fl):
    for value in fl.__dict__.values():
        if hasattr(value, "shape") and _is_jax_array(value):
            return True
    return False


def _copy_struct(fl):
    fl2 = fl.__class__()
    for key, value in fl.__dict__.items():
        setattr(fl2, key, value)
    return fl2


def _should_interp(value, n):
    return hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == n


def _interp1d_linear_jax(x, y, x_new):
    if _jnp is None:
        raise RuntimeError("JAX backend requested but not available.")
    if y.ndim == 1:
        return _jnp.interp(x_new, x, y)
    y_flat = y.reshape((y.shape[0], -1))
    if not _JAX_AVAILABLE:
        cols = [_jnp.interp(x_new, x, y_flat[:, i]) for i in range(y_flat.shape[1])]
        y_new_flat = _jnp.stack(cols, axis=1)
    else:
        from jax import vmap

        interp_col = vmap(
            lambda col: _jnp.interp(x_new, x, col), in_axes=1, out_axes=1
        )
        y_new_flat = interp_col(y_flat)
    return y_new_flat.reshape((x_new.shape[0],) + y.shape[1:])


def _interp1d(x, y, x_new, use_jax):
    if use_jax:
        return _interp1d_linear_jax(x, y, x_new)
    interpolator = interp1d(x, y, kind="cubic", fill_value="extrapolate", axis=0)
    return interpolator(x_new)


def _find_root_linear(theta, values, which_crossing, min_theta, xp):
    y0 = values[:-1]
    y1 = values[1:]
    sign_change = xp.sign(y0) * xp.sign(y1) <= 0
    denom = y1 - y0
    safe_denom = xp.where(denom == 0, xp.ones_like(denom), denom)
    t = -y0 / safe_denom
    root = theta[:-1] + t * (theta[1:] - theta[:-1])
    root = xp.where(sign_change, root, xp.inf)
    if min_theta is not None:
        root = xp.where(root > min_theta, root, xp.inf)
    root_sorted = xp.sort(root)
    cut = root_sorted[which_crossing]
    return xp.where(xp.isfinite(cut), cut, xp.nan)


def _find_aspect_root(theta, jtwist, vals, vals_mask, which_crossing, min_theta, xp):
    y0 = jtwist[:-1] - vals[:, None]
    y1 = jtwist[1:] - vals[:, None]
    sign_change = xp.sign(y0) * xp.sign(y1) <= 0
    denom = y1 - y0
    safe_denom = xp.where(denom == 0, xp.ones_like(denom), denom)
    t = -y0 / safe_denom
    theta0 = theta[:-1]
    theta1 = theta[1:]
    root = theta0[None, :] + t * (theta1 - theta0)[None, :]
    root = xp.where(sign_change, root, xp.inf)
    if min_theta is not None:
        root = xp.where(root > min_theta, root, xp.inf)
    if vals_mask is not None:
        root = xp.where(vals_mask[:, None], root, xp.inf)
    root_flat = root.reshape(-1)
    root_sorted = xp.sort(root_flat)
    cut = root_sorted[which_crossing]
    return xp.where(xp.isfinite(cut), cut, xp.nan)


def _apply_cut(fl, cut, use_jax):
    xp = _jnp if use_jax else np
    theta_cut = xp.linspace(fl.theta0 - (cut - fl.theta0), cut, fl.nl)
    fl2 = _copy_struct(fl)
    fl2.theta_pest = theta_cut
    n = fl.theta_pest.shape[0]
    for name, value in fl.__dict__.items():
        if name == "theta_pest":
            continue
        if _should_interp(value, n):
            setattr(fl2, name, _interp1d(fl.theta_pest, value, theta_cut, use_jax))
    return fl2


def uniform_arclength(fl1, verbose=True):
    """
    Given data along fieldlines, interpolate the data onto a parallel coordinate
    in which the differential arclength is uniform.

    The new parallel coordinate runs from -pi to pi.

    Args:
        fl1: Input field line structure, as computed by ``vmec_fieldline``
    """
    use_jax = _use_jax(fl1)
    xp = _jnp if use_jax else np

    nl = int(fl1.nl)
    inv_gradpar1 = 0.5 * (
        1 / fl1.gradpar_theta_pest[1:] + 1 / fl1.gradpar_theta_pest[:-1]
    )
    dz1 = fl1.theta_pest[1] - fl1.theta_pest[0]
    zeros = xp.zeros(1)
    if hasattr(fl1.gradpar_theta_pest, "dtype"):
        zeros = xp.zeros(1, dtype=fl1.gradpar_theta_pest.dtype)
    arclength = dz1 * xp.concatenate([zeros, xp.cumsum(inv_gradpar1)])
    L = arclength[-1]
    gradpar2 = 2 * xp.pi / L
    gradpar = xp.full((nl,), gradpar2)
    z_old = arclength * (2 * xp.pi / L) - xp.pi
    z_new = xp.linspace(-xp.pi, xp.pi, nl)
    domain_scaling_factor = -(fl1.theta_pest[0] - fl1.theta_pest[-1]) / (2 * xp.pi)

    fl2 = _copy_struct(fl1)
    for name, value in fl1.__dict__.items():
        if name in ("z", "gradpar", "arclength"):
            continue
        if _should_interp(value, nl):
            setattr(fl2, name, _interp1d(z_old, value, z_new, use_jax))

    fl2.z = z_new
    fl2.gradpar = gradpar
    fl2.arclength = arclength
    fl2.domain_scaling_factor = domain_scaling_factor

    if verbose and not use_jax:
        print(
            f"Final (unscaled) theta grid goes from [{fl1.theta_pest[0]}, {fl1.theta_pest[-1]}]"
        )
        print(
            f"domain_scaling_factor = {fl2.domain_scaling_factor} so that scaled theta grid is [-pi, pi]"
        )

    return fl2


def add_gx_definitions(fl, sigma_Bxy):
    r"""
    Add the quantities gds21, gbdrift, gbdrift0, cvdrift, and cvdrift0 to a
    field line structure

    Args:
        fl: A structure with data on a field line.
        sigma_Bxy: (1 / |B|^2) \vec{B} \cdot \nabla x \times \nabla y
    """
    use_jax = _use_jax(fl)
    xp = _jnp if use_jax else np
    sigma_Bxy = xp.asarray(sigma_Bxy)

    fl2 = _copy_struct(fl)
    fl2.sigma_Bxy = sigma_Bxy
    fl2.kxfac = sigma_Bxy

    fl2.gds21 = sigma_Bxy * fl.grad_alpha_dot_grad_psi * fl.shat / fl.B_reference

    fl2.gbdrift = (
        2
        * sigma_Bxy
        * fl.toroidal_flux_sign
        * fl.B_reference
        * fl.L_reference
        * fl.L_reference
        * fl.sqrt_s
        * fl.B_cross_grad_B_dot_grad_alpha
        / (fl.modB**3)
    )

    fl2.cvdrift = (
        fl2.gbdrift
        + 2
        * mu_0
        * sigma_Bxy
        * fl.toroidal_flux_sign
        * fl.B_reference
        * fl.L_reference
        * fl.L_reference
        * fl.sqrt_s
        * fl.d_pressure_d_s
        / (fl.edge_toroidal_flux_over_2pi * fl.modB * fl.modB)
    )

    fl2.gbdrift0 = (
        2
        * fl.toroidal_flux_sign
        * fl.shat
        * fl.B_cross_grad_B_dot_grad_psi
        / (fl.modB * fl.modB * fl.modB * fl.sqrt_s)
    )

    fl2.cvdrift0 = fl2.gbdrift0

    fl2.twist_shift_geo_fac = 2.0 * fl.shat * fl2.gds21 / fl.gds22
    # fl.jtwist = (twist_shift_geo_fac)/y0*x0

    return fl2


def cut_field_line(fl, **params):
    geometry_params = params.get("Geometry", {})
    domain_params = params.get("Domain", {})
    verbose = params.get("verbose", True)

    boundary = domain_params.get("boundary", "linked")
    y0 = domain_params.get("y0", 10.0)
    x0 = domain_params.get("x0", y0)

    jtwist_in = domain_params.get("jtwist", None)
    jtwist_max = domain_params.get("jtwist_max", None)

    if boundary == "exact periodic":
        flux_tube_cut = "gds21"
    elif boundary == "continuous drifts":
        flux_tube_cut = "gbdrift0"
    elif boundary == "fix aspect":
        flux_tube_cut = "aspect"
    else:
        flux_tube_cut = "none"

    npol_min = geometry_params.get("npol_min", None)
    default = 0 if npol_min is not None else -1
    which_crossing = geometry_params.get("which_crossing", default)

    if flux_tube_cut == "none":
        return _copy_struct(fl)

    use_jax = _use_jax(fl)
    xp = _jnp if use_jax else np
    min_theta = None
    if npol_min is not None:
        min_theta = npol_min * xp.pi + fl.theta0

    if use_jax:
        if flux_tube_cut == "gds21":
            cut = _find_root_linear(
                fl.theta_pest, fl.gds21, which_crossing, min_theta, xp
            )
        elif flux_tube_cut == "gbdrift0":
            cut = _find_root_linear(
                fl.theta_pest, fl.gbdrift0, which_crossing, min_theta, xp
            )
        elif flux_tube_cut == "aspect":
            jtwist = fl.twist_shift_geo_fac / y0 * x0
            if jtwist_in is not None:
                vals = xp.asarray([-jtwist_in, jtwist_in])
            elif jtwist_max is not None:
                vals = xp.arange(-int(jtwist_max), int(jtwist_max))
            else:
                vals = xp.arange(-30, 30)
            vals_mask = xp.abs(vals) > 0.1
            cut = _find_aspect_root(
                fl.theta_pest,
                jtwist,
                vals,
                vals_mask,
                which_crossing,
                min_theta,
                xp,
            )
        else:
            raise RuntimeError(f"Should not get here. flux_tube_cut: {flux_tube_cut}")
        return _apply_cut(fl, cut, use_jax)

    if flux_tube_cut == "gds21":
        if verbose:
            print("***************************************************************************")
            print(
                "You have chosen to cut the flux tube to enforce exact periodicity (gds21=0)"
            )
            print("***************************************************************************")

        tck = splrep(fl.theta_pest, fl.gds21, s=0)
        ppoly = PPoly.from_spline(tck)
        gds21_roots = ppoly.roots(extrapolate=False)

        if npol_min is not None:
            gds21_roots = gds21_roots[gds21_roots > npol_min * np.pi + fl.theta0]

        cut = gds21_roots[which_crossing]
    elif flux_tube_cut == "gbdrift0":
        if verbose:
            print("***************************************************************************************")
            print(
                "You have chosen to cut the flux tube to enforce continuous magnetic drifts (gbdrift0=0)"
            )
            print("***************************************************************************************")

        tck = splrep(fl.theta_pest, fl.gbdrift0, s=0)
        ppoly = PPoly.from_spline(tck)
        gbdrift0_roots = ppoly.roots(extrapolate=False)

        if npol_min is not None:
            gbdrift0_roots = gbdrift0_roots[gbdrift0_roots > npol_min * np.pi + fl.theta0]

        cut = gbdrift0_roots[which_crossing]
    elif flux_tube_cut == "aspect":
        if verbose:
            print("*************************************************************************")
            print("You have chosen to cut the flux tube to enforce y0/x0 = ", y0 / x0)
            print("*************************************************************************")

        jtwist = fl.twist_shift_geo_fac / y0 * x0
        jtwist_spl = CubicSpline(fl.theta_pest, jtwist)

        if jtwist_in is not None:
            vals = np.array([-jtwist_in, jtwist_in])
        elif jtwist_max is not None:
            vals = np.arange(-jtwist_max, jtwist_max)
        else:
            vals = np.arange(-30, 30)
        vals = vals[(vals < -0.1) | (vals > 0.1)]
        crossings = [jtwist_spl.solve(i, extrapolate=False) for i in vals]
        crossings = np.concatenate(crossings)
        crossings.sort()

        if npol_min is not None:
            crossings = crossings[crossings > npol_min * np.pi + fl.theta0]

            if len(crossings) == 0:
                vals = np.arange(-30, 30)
                vals = vals[(vals < -0.1) | (vals > 0.1)]
                crossings = [jtwist_spl.solve(i, extrapolate=False) for i in vals]
                crossings = np.concatenate(crossings)
                crossings.sort()
                crossings = crossings[crossings > npol_min * np.pi + fl.theta0]
                print(
                    f"Warning: could not satisfy jtwist constraint with npol_min = {npol_min}. Final jtwist = {abs(int(jtwist_spl(crossings[which_crossing])))}."
                )

        cut = crossings[which_crossing]
    else:
        raise RuntimeError(f"Should not get here. flux_tube_cut: {flux_tube_cut}")

    return _apply_cut(fl, cut, use_jax=False)


def resample(fl, nz):
    """Resample to a different number of z grid points."""
    use_jax = _use_jax(fl)
    xp = _jnp if use_jax else np
    z_new = xp.linspace(-xp.pi, xp.pi, nz)

    fl2 = _copy_struct(fl)
    n = fl.z.shape[0]
    for name, value in fl.__dict__.items():
        if name == "z":
            continue
        if _should_interp(value, n):
            setattr(fl2, name, _interp1d(fl.z, value, z_new, use_jax))

    fl2.z = z_new
    fl2.nl = nz
    fl2.nphi = nz
    if hasattr(fl2, "gradpar"):
        gradpar_mean = xp.mean(fl2.gradpar)
        fl2.gradpar = xp.full_like(fl2.gradpar, gradpar_mean)

    return fl2
