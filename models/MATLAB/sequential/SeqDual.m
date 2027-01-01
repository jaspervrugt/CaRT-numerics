classdef SeqDual
    % Scalar forward tangent used by the independent sequential MATLAB port.
    properties
        v
        d
    end
    methods
        % Construct a forward tangent.
        % INPUT: v: primal scalar; d: derivative row.
        % OUTPUT: x: initialized SeqDual object.
        function x = SeqDual(v,d)
            if nargin<1
                v = 0;
            end;
            if nargin<2
                d = 0;
            end;
            x.v = v;
            x.d = d;
        end
        % Addition with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = plus(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v+b.v,a.d+b.d);
        end
        % Subtraction with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = minus(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v-b.v,a.d-b.d);
        end
        % Negation with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = uminus(a)
            z = SeqDual(-a.v,-a.d);
        end
        % Product with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = mtimes(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v*b.v,a.d*b.v+b.d*a.v);
        end
        % Elementwise product with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = times(a,b)
            z = mtimes(a,b);
        end
        % Quotient with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = mrdivide(a,b)
            [a,b] = SeqDual.pair(a,b);
            v = a.v/b.v;
            z = SeqDual(v,(a.d-v*b.d)/b.v);
        end
        % Elementwise quotient with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = rdivide(a,b)
            z = mrdivide(a,b);
        end
        % Power with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = mpower(a,b)
            if isa(b,'SeqDual')
                [a,b] = SeqDual.pair(a,b);
                v = a.v^b.v;
                z = SeqDual(v,v*(b.d*log(a.v)+b.v*a.d/a.v));
            else
                v = a.v^b;
                z = SeqDual(v,b*a.v^(b-1)*a.d);
            end
        end
        % Elementwise power with the analytical chain rule.
        % INPUT: a,b: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = power(a,b)
            z = mpower(a,b);
        end
        % Exponential with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = exp(a)
            v = exp(a.v);
            z = SeqDual(v,v*a.d);
        end
        % Exponential minus one with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = expm1(a)
            z = SeqDual(expm1(a.v),exp(a.v)*a.d);
        end
        % Natural logarithm with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = log(a)
            z = SeqDual(log(a.v),a.d/a.v);
        end
        % Logarithm of one plus the value with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = log1p(a)
            z = SeqDual(log1p(a.v),a.d/(1+a.v));
        end
        % Hyperbolic tangent with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = tanh(a)
            v = tanh(a.v);
            z = SeqDual(v,(1-v*v)*a.d);
        end
        % Square root with the analytical chain rule.
        % INPUT: a: numeric or SeqDual operand(s).
        % OUTPUT: z: primal result and derivative row.
        function z = sqrt(a)
            v = sqrt(a.v);
            z = SeqDual(v,a.d/(2*v));
        end
        % Compare primal values.
        % INPUT: a,b: numeric or SeqDual operands.
        % OUTPUT: z: logical comparison used for branching.
        function z = lt(a,b)
            z = SeqDual.pr(a)<SeqDual.pr(b);
        end
        % Compare primal values.
        % INPUT: a,b: numeric or SeqDual operands.
        % OUTPUT: z: logical comparison used for branching.
        function z = le(a,b)
            z = SeqDual.pr(a)<=SeqDual.pr(b);
        end
        % Compare primal values.
        % INPUT: a,b: numeric or SeqDual operands.
        % OUTPUT: z: logical comparison used for branching.
        function z = gt(a,b)
            z = SeqDual.pr(a)>SeqDual.pr(b);
        end
        % Compare primal values.
        % INPUT: a,b: numeric or SeqDual operands.
        % OUTPUT: z: logical comparison used for branching.
        function z = ge(a,b)
            z = SeqDual.pr(a)>=SeqDual.pr(b);
        end
    end
    methods (Static)
        % Promote ordinary operands to zero-derivative tangents.
        % INPUT: a,b: numeric or SeqDual operands.
        % OUTPUT: a,b: conformable SeqDual operands.
        function [a,b] = pair(a,b)
            if ~isa(a,'SeqDual')
                a = SeqDual(a,0);
            end;
            if ~isa(b,'SeqDual')
                b = SeqDual(b,0);
            end;
        end
        % Extract the primal value.
        % INPUT: a: numeric or SeqDual scalar.
        % OUTPUT: v: numeric primal.
        function v = pr(a)
            if isa(a,'SeqDual')
                v = a.v;
            else
                v = a;
            end;
        end
    end
end
