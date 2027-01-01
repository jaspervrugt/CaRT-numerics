function [y,next_h] = integrate_vector_ar(y,rhs,dt,next_h,rate,eta9, ...
        eta1,offset,ns,pilot,plus,rtol,atol)
    % Integrate primal states and analytical tangents as numeric matrices.
    %
    % INPUT ARGUMENTS:
    % y : State matrix, primal column followed by native tangents.
    % rhs : Function returning rates and two cascade inlet rows.
    % dt,next_h : Segment duration and proposed step (days).
    % rate : Cascade rate and its tangents.
    % eta9,eta1 : Collector fractions of the two cascades.
    % offset,ns : Last nonrouting state and last routing state indices.
    % pilot,plus : Recharge pilot and CaRT+ flags.
    % rtol,atol : Relative and absolute integration tolerances.
    %
    % OUTPUT ARGUMENTS:
    % y : Advanced state and sensitivity matrix.
    % next_h : Proposed step for the following integration segment.
    t = 0;
    split = offset+numel(eta9);
    ix9 = offset+1:split;
    ix1 = split+1:ns;
    collectors = zeros(2,size(y,2));
    for trial = 1:100000
        endpoint = t+min(next_h,dt-t);
        h = endpoint-t;
        if pilot
            first = rhs(y,[]);
            e = y+h*first;
            second = rhs(e,[]);
            q = y+.5*h*first+.5*h*second;
        else
            [first,left] = rhs(y,collectors);
            e = y+h*first;
            [~,right] = rhs(e,collectors);
            [e9,q9,c9,d9] = route_pair(y(ix9,:),eta9,left(1,:),  right( ...
                1,:),h,rate);
            [e1,q1,c1,d1] = route_pair(y(ix1,:),eta1,left(2,:),  right( ...
                2,:),h,rate);
            first = rhs(y,[c9;c1]);
            e = y+h*first;
            e(ix9,:) = e9;
            e(ix1,:) = e1;
            first = rhs(y,[d9;d1]);
            saved = e(offset,:);
            if plus
                e(offset,:) = y(offset,:)+h*first(offset,:);
            end
            second = rhs(e,[d9;d1]);
            e(offset,:) = saved;
            q = y+.5*h*first+.5*h*second;
            q(ix9,:) = q9;
            q(ix1,:) = q1;
        end
        scaled = (q-e)./(atol+rtol*abs(q));
        err = sqrt(sum(scaled.^2,'all')/numel(y));
        if isfinite(err)
            next_h = h*min(5,max(.2,.9/sqrt(err)));
        else
            next_h = .2*h;
        end
        if err<=1
            y = q;
            t = endpoint;
            if dt-t<=10*eps*dt
                return;
            end
        end
    end
    error('RK2-AR step limit');
end

function [e,q,ue,uh] = route_pair(z,eta,left,right,h,rate)
    % Exact constant and linear-inlet cascade updates with matrix AD.
    % Rows of z are stores, columns contain primal and native tangents.
    % e,q : Euler-inlet and linear-inlet advanced stores (mm).
    % ue,uh : Corresponding mean collector fluxes (mm/day).
    m = size(z,1);
    eta = eta(:);
    [p,dp,a,da,b,db] = coeff(rate(1),h,m);
    % Construct the triangular transition and derivative matrices using
    % vectorized indexing, not one operation per pair of cascade stores.
    survival = [1;cumprod(1-eta(1:end-1))];
    lag = (1:m).'-(1:m);
    weights = tril(survival./survival.');
    ix = max(0,lag)+1;
    mat = weights.*p(ix);
    dm = weights.*dp(ix);
    aa = survival.*a(:);
    ad = survival.*da(:);
    bb = survival.*b(:);
    bd = survival.*db(:);
    l = left(1);
    r = right(1);
    e = mat*z+aa*left;
    e(:,2:end) = e(:,2:end)+(dm*z(:,1)+ad*l)*rate(2:end);
    q = e+bb*(right-left);
    q(:,2:end) = q(:,2:end)+bd*(r-l)*rate(2:end);
    ue = (h*left+sum(z-e,1))/h;
    uh = (h/2*(left+right)+sum(z-q,1))/h;
end
function [p,dp,a,da,b,db] = coeff(rate,h,m)
    % Exact linear-cascade coefficients and their rate derivatives.
    x = h*rate;
    p = zeros(1,m+1);
    p(1) = exp(-x);
    for j = 1:m
        p(j+1) = p(j)*x/j;
    end
    tail = zeros(1,m+1);
    cdf = 0;
    for j = 0:m
        cdf = cdf+p(j+1);
        if j<x
            tail(j+1) = max(0,1-cdf);
        else
            term = p(j+1)*x/(j+1);
            total = term;
            for k = j+2:10000
                term = term*x/k;
                total = total+term;
                if term<=eps*total
                    break;
                end
            end
            tail(j+1) = total;
        end
    end
    a = zeros(1,m);
    b = a;
    da = a;
    db = a;
    dp = a;
    for i = 1:m
        if i==1
            dv = -p(i);
        else
            dv = p(i-1)-p(i);
        end
        a(i) = h*tail(i)/x;
        b(i) = h*(tail(i)-i*tail(i+1)/x)/x;
        da(i) = h*(h*p(i)-a(i))/x;
        db(i) = h*(a(i)-2*b(i))/x;
        dp(i) = h*dv;
    end
    p = p(1:m);
end
