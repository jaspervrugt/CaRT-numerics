# ========================================================================
# SAGEhydrology | Model source
# File: Python/sequential/cartplus_python.py
#
# CaRT / CaRT+ numerical model and supporting routines.
#
# SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
# Upstream model: Xia (2026). Preserve the adjacent license notices.
# ========================================================================

"""
Shared forward-mode arithmetic for the sequential models.
"""


from math import ceil

import numpy as np


















def primal(value):
    """
    Extract the real/primal value without derivative lanes.

    SYNOPSIS:
        primal(...)

    INPUT ARGUMENTS:
    value : Primal scalar or numerical operand.

    OUTPUT ARGUMENTS:
    Primal scalar value without forward derivative lanes.
    """
    return value.value if isinstance(value, Tangent) else value


class Tangent:
    'Scalar forward-mode value and ' 'its parameter gradient.'

    def __init__(self, value, slope=0.):
        """
        Construct a scalar with primal value and derivative lanes.

        SYNOPSIS:
            __init__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        value : Primal scalar or numerical operand.
        slope : Forward derivative or vector of parameter-direction
            derivatives.

        OUTPUT ARGUMENTS:
        None. Updates the supplied object or checks the stated conditions.
        """
        self.value = value
        self.slope = slope

    @staticmethod
    def lift(value):
        """
        Promote an ordinary value to a zero-derivative tangent.

        SYNOPSIS:
            lift(...)

        INPUT ARGUMENTS:
        value : Primal scalar or numerical operand.

        OUTPUT ARGUMENTS:
        value if isinstance(value, Tangent) else Tangent(value) : computed
        result in the operand units.
        """
        return value if isinstance(value, Tangent) else Tangent(value)

    def __add__(self, other):
        """
        Add operands and propagate forward derivatives.

        SYNOPSIS:
            __add__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        other = self.lift(other)
        return Tangent(self.value+other.value, self.slope+other.slope)

    __radd__ = __add__

    def __neg__(self):
        """
        Negate the primal value and its forward derivatives.

        SYNOPSIS:
            __neg__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return Tangent(-self.value, -self.slope)

    def __sub__(self, other):
        """
        Subtract operands and propagate forward derivatives.

        SYNOPSIS:
            __sub__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        return self + -self.lift(other)

    def __rsub__(self, other):
        """
        Evaluate the reversed arithmetic operation with forward derivatives.

        SYNOPSIS:
            __rsub__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return -self + other

    def __mul__(self, other):
        """
        Multiply operands using the forward product rule.

        SYNOPSIS:
            __mul__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        other = self.lift(other)
        return Tangent(self.value*other.value,
                       self.slope*other.value+self.value*other.slope)

    __rmul__ = __mul__

    def __truediv__(self, other):
        """
        Divide operands using the forward quotient rule.

        SYNOPSIS:
            __truediv__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        other = self.lift(other)
        value = self.value/other.value
        return Tangent(value, (self.slope-value*other.slope)/other.value)

    def __rtruediv__(self, other):
        """
        Evaluate the reversed arithmetic operation with forward derivatives.

        SYNOPSIS:
            __rtruediv__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        return self.lift(other)/self

    def __pow__(self, other):
        """
        Raise an operand to a power with forward derivatives.

        SYNOPSIS:
            __pow__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        if isinstance(other, np.ndarray):
            return NotImplemented
        other = self.lift(other)
        if self.value == 0 and other.value > 1:
            return Tangent(0., self.slope*0.)
        value = self.value**other.value
        slope = other.value*self.value**(other.value-1)*self.slope
        if np.any(other.slope):
            slope += value*np.log(self.value)*other.slope
        return Tangent(value, slope)

    def __rpow__(self, other):
        """
        Evaluate the reversed arithmetic operation with forward derivatives.

        SYNOPSIS:
            __rpow__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return self.lift(other)**self

    def __lt__(self, other):
        """
        Compare primal values without differentiating the branch.

        SYNOPSIS:
            __lt__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return self.value < primal(other)

    def __le__(self, other):
        """
        Compare primal values without differentiating the branch.

        SYNOPSIS:
            __le__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return self.value <= primal(other)

    def __gt__(self, other):
        """
        Compare primal values without differentiating the branch.

        SYNOPSIS:
            __gt__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return self.value > primal(other)

    def __ge__(self, other):
        """
        Compare primal values without differentiating the branch.

        SYNOPSIS:
            __ge__(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.
        other : Second scalar/array operand, promoted when required.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return self.value >= primal(other)

    def exp(self):
        """
        Evaluate exp and propagate forward derivatives.

        SYNOPSIS:
            exp(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        value = np.exp(self.value)
        return Tangent(value, value*self.slope)

    def expm1(self):
        """
        Evaluate expm1 and propagate forward derivatives.

        SYNOPSIS:
            expm1(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return Tangent(np.expm1(self.value), np.exp(self.value)*self.slope)

    def log(self):
        """
        Evaluate log and propagate forward derivatives.

        SYNOPSIS:
            log(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return Tangent(np.log(self.value), self.slope/self.value)

    def log1p(self):
        """
        Evaluate log1p and propagate forward derivatives.

        SYNOPSIS:
            log1p(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        return Tangent(np.log1p(self.value), self.slope/(1+self.value))

    def tanh(self):
        """
        Evaluate tanh and propagate forward derivatives.

        SYNOPSIS:
            tanh(...)

        INPUT ARGUMENTS:
        self : Current forward-mode scalar, including its derivative lanes.

        OUTPUT ARGUMENTS:
        Numerical result with propagated derivative lanes; comparisons
        return bool.
        """
        value = np.tanh(self.value)
        return Tangent(value, (1-value*value)*self.slope)
