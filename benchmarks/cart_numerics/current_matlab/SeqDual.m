classdef SeqDual
    % Scalar forward tangent used by the independent sequential MATLAB port.
    properties
        v
        d
    end
    methods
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
        function z = plus(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v+b.v,a.d+b.d);
        end
        function z = minus(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v-b.v,a.d-b.d);
        end
        function z = uminus(a)
            z = SeqDual(-a.v,-a.d);
        end
        function z = mtimes(a,b)
            [a,b] = SeqDual.pair(a,b);
            z = SeqDual(a.v*b.v,a.d*b.v+b.d*a.v);
        end
        function z = times(a,b)
            z = mtimes(a,b);
        end
        function z = mrdivide(a,b)
            [a,b] = SeqDual.pair(a,b);
            v = a.v/b.v;
            z = SeqDual(v,(a.d-v*b.d)/b.v);
        end
        function z = rdivide(a,b)
            z = mrdivide(a,b);
        end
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
        function z = power(a,b)
            z = mpower(a,b);
        end
        function z = exp(a)
            v = exp(a.v);
            z = SeqDual(v,v*a.d);
        end
        function z = expm1(a)
            z = SeqDual(expm1(a.v),exp(a.v)*a.d);
        end
        function z = log(a)
            z = SeqDual(log(a.v),a.d/a.v);
        end
        function z = log1p(a)
            z = SeqDual(log1p(a.v),a.d/(1+a.v));
        end
        function z = tanh(a)
            v = tanh(a.v);
            z = SeqDual(v,(1-v*v)*a.d);
        end
        function z = sqrt(a)
            v = sqrt(a.v);
            z = SeqDual(v,a.d/(2*v));
        end
        function z = lt(a,b)
            z = SeqDual.pr(a)<SeqDual.pr(b);
        end
        function z = le(a,b)
            z = SeqDual.pr(a)<=SeqDual.pr(b);
        end
        function z = gt(a,b)
            z = SeqDual.pr(a)>SeqDual.pr(b);
        end
        function z = ge(a,b)
            z = SeqDual.pr(a)>=SeqDual.pr(b);
        end
    end
    methods (Static)
        function [a,b] = pair(a,b)
            if ~isa(a,'SeqDual')
                a = SeqDual(a,0);
            end;
            if ~isa(b,'SeqDual')
                b = SeqDual(b,0);
            end;
        end
        function v = pr(a)
            if isa(a,'SeqDual')
                v = a.v;
            else
                v = a;
            end;
        end
    end
end
