try:
    from desc.backend import jnp
except ImportError:
    import numpy as jnp

try:
    from scipy.optimize import root_scalar
except Exception:
    root_scalar = None

try:
    from desc.grid import Grid, LinearGrid
    from desc.utils import cross, dot
except ImportError:
    pass

from .util import Struct

_JAX_BACKEND = getattr(jnp, "__name__", "").startswith("jax")
if _JAX_BACKEND:
    try:
        from jax import lax
    except Exception:
        lax = None
else:
    lax = None

__all__ = [
    "desc_fieldline",
    "desc_fieldline_from_center",
    "desc_fieldline_specified_length",
]


def _bisection_root(func, a, b, maxiter=50):
    fa = func(a)
    fb = func(b)

    def body(_, state):
        left, right, f_left, f_right = state
        mid = 0.5 * (left + right)
        f_mid = func(mid)
        same_sign = jnp.sign(f_left) * jnp.sign(f_mid) > 0
        left = jnp.where(same_sign, mid, left)
        f_left = jnp.where(same_sign, f_mid, f_left)
        right = jnp.where(same_sign, right, mid)
        f_right = jnp.where(same_sign, f_right, f_mid)
        return (left, right, f_left, f_right)

    state = (a, b, fa, fb)
    if lax is None:
        for _ in range(maxiter):
            state = body(None, state)
    else:
        state = lax.fori_loop(0, maxiter, body, state)
    left, right, _, _ = state
    return 0.5 * (left + right)


def desc_fieldline(eq, s, alpha, theta1d, zeta0=0.0):
    s = jnp.asarray(s)
    alpha = jnp.asarray(alpha)
    theta1d = jnp.asarray(theta1d)
    zeta0 = jnp.asarray(zeta0)

    phi_center = zeta0
    nfp = int(eq.NFP)
    psi = eq.Psi / (2 * jnp.pi)
    toroidal_flux_sign = jnp.sign(psi)
    rho = jnp.sqrt(s)
    sqrt_s = rho
    edge_toroidal_flux_over_2pi = psi

    global_quantities = eq.compute(["a", "R0"])

    # Compute flux functions on the surface of interest:
    flux_function_keys = ["iota", "iota_r", "p_r"]
    linear_grid = LinearGrid(rho=rho, M=34, N=35, NFP=eq.NFP)
    flux_functions = eq.compute(flux_function_keys, grid=linear_grid)

    iota = jnp.asarray(linear_grid.compress(flux_functions["iota"])).squeeze()
    iota_r = jnp.asarray(linear_grid.compress(flux_functions["iota_r"])).squeeze()
    shat = -(rho / iota) * iota_r
    d_pressure_d_s = (
        jnp.asarray(linear_grid.compress(flux_functions["p_r"])).squeeze()
        / (2 * rho)
    )

    nl = theta1d.shape[0]
    theta = theta1d
    theta_pest = theta
    # alpha = theta - iota * (zeta - zeta0)
    # zeta = zeta0 + (theta - alpha) / iota
    zeta = zeta0 + (theta - alpha) / iota
    phi = zeta
    rhoa = jnp.full((nl,), rho)
    coords = jnp.stack([rhoa, theta, zeta], axis=1)
    coords = jnp.asarray(eq.compute_theta_coords(coords, tol=1e-10, maxiter=50))
    theta_desc = jnp.asarray(coords[:, 1])

    # desc's compute_theta_coords forces the resulting theta to lie in [0, 2pi].
    # Undo this by assuming that |theta - theta_desc| is < pi.
    multiples_of_2pi_to_shift = jnp.round((theta - theta_desc) / (2 * jnp.pi))
    theta_desc = theta_desc + 2 * jnp.pi * multiples_of_2pi_to_shift

    theta_vmec = theta_desc
    # In next line, if we don't set sort=False, desc flips the direction of the
    # grid when iota < 0!
    grid = Grid(coords, sort=False)

    field_line_keys = [
        "|B|",
        "|grad(psi)|^2",
        "grad(|B|)",
        "grad(alpha)",
        "grad(psi)",
        "B",
        "grad(|B|)",
        "kappa",
        "B^theta",
        "B^zeta",
        "lambda_t",
        "lambda_z",
        "iota_r",
        "e^rho",
    ]
    data = eq.compute(field_line_keys, grid=grid)

    L_reference = jnp.asarray(global_quantities["a"]).squeeze()
    B_reference = 2 * jnp.abs(psi) / (L_reference**2)
    Rmajor_p = jnp.asarray(global_quantities["R0"]).squeeze()

    # Desc's grad alpha does not include zeta0, so shift it appropriately
    grad_alpha_shifted = (
        data["grad(alpha)"] + zeta0 * data["iota_r"][:, None] * data["e^rho"]
    )

    modB = data["|B|"]
    bmag = modB / B_reference
    gradpar_theta_pest = (
        L_reference
        * (data["B^theta"] * (1 + data["lambda_t"]) + data["B^zeta"] * data["lambda_z"])
        / data["|B|"]
    )
    length = jnp.abs(jnp.trapz(1 / gradpar_theta_pest, theta_pest))

    grad_psi_dot_grad_psi = data["|grad(psi)|^2"]
    grad_alpha_dot_grad_psi = dot(grad_alpha_shifted, data["grad(psi)"])
    grad_alpha_dot_grad_alpha = dot(grad_alpha_shifted, grad_alpha_shifted)

    grho = jnp.sqrt(
        grad_psi_dot_grad_psi
        / (L_reference * L_reference * B_reference * B_reference * s)
    )
    gds2 = grad_alpha_dot_grad_alpha * L_reference * L_reference * s
    gds22 = (
        grad_psi_dot_grad_psi
        * shat
        * shat
        / (L_reference * L_reference * B_reference * B_reference * s)
    )

    B_cross_grad_B_dot_grad_psi = dot(
        cross(data["B"], data["grad(|B|)"]), data["grad(psi)"]
    )
    B_cross_grad_B_dot_grad_alpha = dot(
        cross(data["B"], data["grad(|B|)"]), grad_alpha_shifted
    )
    B_cross_kappa_dot_grad_psi = dot(
        cross(data["B"], data["kappa"]), data["grad(psi)"]
    )
    B_cross_kappa_dot_grad_alpha = dot(
        cross(data["B"], data["kappa"]), grad_alpha_shifted
    )

    fl = Struct()
    fl.s = s
    fl.rho = rho
    fl.alpha = alpha
    fl.nl = nl
    fl.theta_pest = theta_pest
    fl.theta_desc = theta_desc
    fl.theta_vmec = theta_vmec
    fl.zeta = zeta
    fl.phi = phi
    fl.phi_center = phi_center
    fl.edge_toroidal_flux_over_2pi = edge_toroidal_flux_over_2pi
    fl.Rmajor_p = Rmajor_p
    fl.iota = iota
    fl.shat = shat
    fl.B_reference = B_reference
    fl.L_reference = L_reference
    fl.toroidal_flux_sign = toroidal_flux_sign
    fl.sqrt_s = sqrt_s
    fl.modB = modB
    fl.bmag = bmag
    fl.gradpar_theta_pest = gradpar_theta_pest
    fl.length = length
    fl.d_pressure_d_s = d_pressure_d_s
    fl.grad_psi_dot_grad_psi = grad_psi_dot_grad_psi
    fl.grad_alpha_dot_grad_psi = grad_alpha_dot_grad_psi
    fl.grad_alpha_dot_grad_alpha = grad_alpha_dot_grad_alpha
    fl.grho = grho
    fl.gds2 = gds2
    fl.gds22 = gds22
    fl.B_cross_grad_B_dot_grad_psi = B_cross_grad_B_dot_grad_psi
    fl.B_cross_grad_B_dot_grad_alpha = B_cross_grad_B_dot_grad_alpha
    fl.B_cross_kappa_dot_grad_psi = B_cross_kappa_dot_grad_psi
    fl.B_cross_kappa_dot_grad_alpha = B_cross_kappa_dot_grad_alpha
    fl.nfp = nfp
    return fl


def desc_fieldline_from_center(eq, s, theta0, zeta0, poloidal_turns, nl):
    """Create a field line similar to desc_fieldline, but taking the arguments
    in a different form.
    """
    theta1d = jnp.linspace(
        theta0 - jnp.pi * poloidal_turns, theta0 + jnp.pi * poloidal_turns, nl
    )
    alpha = theta0
    fl = desc_fieldline(eq, s, alpha, theta1d=theta1d, zeta0=zeta0)
    fl.theta0 = theta0
    fl.poloidal_turns = poloidal_turns
    return fl


def _length_residual(
    poloidal_turns, target_length_over_L_ref, eq, s, theta0, zeta0, nl, verbose
):
    fl = desc_fieldline_from_center(eq, s, theta0, zeta0, poloidal_turns, nl)
    if verbose and not _JAX_BACKEND:
        print("poloidal_turns:", poloidal_turns, "length:", fl.length)
    return fl.length - target_length_over_L_ref


def desc_fieldline_specified_length(eq, s, theta0, zeta0, nl, length, verbose=True):
    """Solve for the number of poloidal turns to match a specified length.

    The length argument is (physical length) / L_reference.
    """
    if _JAX_BACKEND and lax is not None:
        length = jnp.asarray(length)

        def residual(poloidal_turns):
            return _length_residual(
                poloidal_turns, length, eq, s, theta0, zeta0, nl, verbose
            )

        poloidal_turns = _bisection_root(residual, jnp.asarray(0.05), jnp.asarray(10.0))
    else:
        if root_scalar is None:
            raise RuntimeError("scipy is required for root finding in this backend.")
        soln = root_scalar(
            _length_residual,
            args=(length, eq, s, theta0, zeta0, nl, verbose),
            bracket=[0.05, 10],
        )
        poloidal_turns = soln.root

    fl = desc_fieldline_from_center(eq, s, theta0, zeta0, poloidal_turns, nl)
    return fl
