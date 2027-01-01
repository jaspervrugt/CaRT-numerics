function [q,J] = cart_matrix_sim(f,z,a,p,plus,rtol,atol,jacobian)
    % Dispatch to the vectorized coupled CaRT or CaRT+ RK2-AR model.
    %
    % INPUT ARGUMENTS:
    % f : N-by-4 daily forcing (P, T, PET, training indicator).
    % z, a : Five band elevations (m) and area fractions.
    % p : Ten CaRT or 42 CaRT+ native coordinates.
    % plus : True for CaRT+, false for CaRT.
    % rtol, atol : Relative and absolute integration tolerances.
    % jacobian : True to calculate analytical forward sensitivities.
    %
    % OUTPUT ARGUMENTS:
    % q : N-by-1 daily discharge (mm).
    % J : Native analytical discharge Jacobian; empty if disabled.

    if plus
        [q,J] = cartplus_vector_ar(f,z,a,p,jacobian,rtol,atol);
    else
        [q,J] = cart_vector_ar(f,z,a,p,jacobian,rtol,atol);
    end
end
