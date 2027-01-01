"""Public entry point for the vectorized Python RK2-AR model."""
import python_sparse_ar
from python_vector_route import route_pair


def simulate(f, z, a, p, plus=False, reltol=0.001, abstol=0.001,
             jacobian=True):
    """Integrate daily CaRT or CaRT+ with the measured routing kernel.

    INPUT ARGUMENTS:
    f : N-by-4 precipitation, temperature, PET and training flag.
    z, a : Five elevation-band heights (m) and area fractions.
    p : Ten CaRT or 42 packed CaRT+ native coordinates.
    plus : True for CaRT+; False for CaRT.
    reltol, abstol : Integration error tolerances.
    jacobian : True to calculate analytical forward sensitivities.

    OUTPUT ARGUMENTS:
    q : N simulated interval discharge depths (mm).
    J : Native analytical discharge Jacobian, empty when disabled.
    """
    python_sparse_ar.route_pair = route_pair
    return python_sparse_ar.simulate(f, z, a, p, plus=plus,
        rtol=reltol, atol=abstol, jacobian=jacobian)
