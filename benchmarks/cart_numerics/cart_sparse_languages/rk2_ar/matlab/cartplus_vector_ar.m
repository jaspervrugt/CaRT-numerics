function [q,J] = cartplus_vector_ar(f,z,a,p,withJac,rtol,atol)
    % Integrate the coupled CaRT+ model using RK2-AR.
    %
    % INPUT ARGUMENTS:
    % f : N-by-4 daily forcing (precipitation, temperature, PET,
    %     training indicator); depths are in mm and temperature in deg C.
    % z : Five snow-band elevations (m).
    % a : Five snow-band area fractions (sum to one).
    % p : Native model coordinates (42-by-1).
    % withJac : True to propagate analytical forward sensitivities.
    % rtol : Relative integration tolerance (dimensionless).
    % atol : Absolute integration tolerance.
    %
    % OUTPUT ARGUMENTS:
    % q : N-by-1 daily discharge depths (mm).
    % J : N-by-42 native analytical discharge Jacobian; empty
    %     (N-by-0) when withJac is false.
    %
    % Each augmented row stores its primal value and derivative lanes.
    % The linear routing cascades are advanced analytically.
    % Map the 42 native derivative lanes to 37 public coordinates
    % with the supplied parameter transformation outside this kernel.

    L = 1+42*withJac;
    p = p(:);
    P = zeros(42,L);
    P(:,1) = p;
    if withJac
        P(:,2:end) = eye(42);
    end
    % Primary and symmetric cascades have 16 and 32 stages.
    m = 16;
    ns = 14+3*m;
    n = size(f,1);
    z = z(:);
    a = a(:);
    off = (z-a.'*z)/1000;
    train = f(:,4)==1;
    nd = sum(train);
    mr = max(sum(f(train,1))/nd,.1);
    mt = sum(f(train,2))/nd;
    ground = mt*ones(n,1);
    dg = zeros(n,1);
    old = 0;
    dold = 0;
    tg = p(13);
    for lag = 1:min(n,365)
        v = erfc(sqrt(tg/lag));
        d = -exp(-tg/lag)/sqrt(pi*tg*lag);
        an = f(1:n-lag+1,2)-mt;
        ground(lag:end) = ground(lag:end)+(v-old)*an;
        dg(lag:end) = dg(lag:end)+(d-dold)*an;
        old = v;
        dold = d;
    end
    G = cons(ground);
    if withJac
        G(:,14) = dg;
    end
    vegetation = sig(div(cons(f(:,2))-P(23,:),P(24,:)));
    vego = mean(vegetation(1:min(n,365),:),1);
    upland = cons(1)-P(14,:);
    lambda = div(cons(m),P(34,:));
    avail = .02;
    trans = .01;
    % Construct unit-hydrograph collector fractions.
    t = (0:m)'/m;
    h = diff(t.^2.5);
    eta9 = h./flipud(cumsum(flipud(h)));
    t = (0:2*m)'/m;
    h = .5*min(t,1).^2.5;
    h(t>1) = 1-.5*(2-t(t>1)).^2.5;
    h = diff(h);
    eta1 = h./flipud(cumsum(flipud(h)));
    recharge = cons(0);
    ref = cons(0);
    % Pilot pass estimates the reference groundwater recharge.
    run(true);
    ref = mul(maxD(recharge/nd,cons(1e-6)),P(20,:));
    % Advance the full model with the estimated reference recharge.
    out = run(false);
    q = out(:,1);
    J = out(:,2:end);
    % Run the pilot recharge pass or full coupled simulation.
    %
    % INPUT ARGUMENTS:
    % pilot : True to calculate reference recharge.
    %
    % OUTPUT ARGUMENTS:
    % out : Result of the stated operator, including tangents when
    %   applicable.
    function out = run(pilot)
        N = ns+7;
        lim = n;
        if pilot
            N = 13;
            lim = find(train,1,'last');
        end
        y = zeros(N,L);
        y(6:12,:) = [.5*P(7,:);.7*P(9,:);.3*P(15,:);.3*P(26,:);.5*P(17, ...
            :); ...
            cons(mr);vego];
        if ~pilot
            y(13,:) = ref;
            y(14,:) = .5*P(35,:);
        end
        out = zeros(lim,L);
        next_h = .001;
        for i = 1:lim
            rain = f(i,1);
            temp = f(i,2);
            pet = cons(f(i,3));
            warm = cons(temp)-off*P(6,:)-P(1,:);
            cold = warm(:,1)<0;
            snow = double(cold)*P(3,:)*rain;
            melt = mul(warm,P(2,:))+mul(P(5,:),pet);
            melt(cold,:) = 0;
            liquid = cons(rain*sum(a(~cold)));
            effective = cons(rain)+(P(3,:)-cons(1))*rain*sum(a(cold));
            tk = maxD(G(i,:),cons(0))+cons(273.15);
            thermal = -log(10)*247.8*(div(cons(1),tk-cons(140))-cons(1/ ...
                153.15))-mul(P(40,:),sig(div(P(38,:)-cons(temp),P(39,:))));
            sub = mul(P(4,:),pet);
            veg = vegetation(i,:);
            prev = y;
            rhs = @(x,c)rates(x,pilot,pet,snow,melt,liquid,effective, ...
                thermal,sub,veg,c);
            [y,next_h] = integrate_vector_ar(y,rhs,1,next_h,lambda,eta9, ...
                eta1,14,ns,pilot,true,rtol,atol);
            if pilot
                if train(i)
                    recharge = recharge+y(13,:)-prev(13,:);
                end;
            else
                out(i,:) = y(ns+1,:)-prev(ns+1,:);
            end
        end
    end
    % Evaluate hydrological and cumulative-flux derivatives.
    %
    % INPUT ARGUMENTS:
    % x : Augmented state or operand, primal in column one.
    % pilot : True to calculate reference recharge.
    % pet : Potential evapotranspiration (mm).
    % snow : Snowfall or net snow rate.
    % melt_demand : Potential snowmelt rate.
    % liquid_rain : Liquid rain supply rate.
    % effective : Snowfall-corrected precipitation rate.
    % thermal : Temperature-dependent routing modifier.
    % sublimation : Potential sublimation demand.
    % veg : Vegetation forcing/memory response.
    %
    % OUTPUT ARGUMENTS:
    % dy : Result of the stated operator, including tangents when
    %   applicable.
    function [dy,inlets] = rates(x,pilot,pet,snow,melt_demand, ...
        liquid_rain, ...
            effective,thermal,sublimation,veg,collectors)
        inlets = [];
        water = maxD(x(1:5,:),cons(0))/avail;
        sub = minD(sublimation,water);
        melt = minD(maxD(water-sub,cons(0)),melt_demand);
        liquid = liquid_rain+a.'*melt;
        demand = mul(pet,cons(1)-mul(P(22,:),cons(1)-clipD(x(12,:)))) ;
        eh = minD(demand,maxD(x(6,:),cons(0))/avail);
        qh = div(maxD(x(6,:),cons(0)),P(8,:));
        fh = qh+mul(maxD(liquid-eh-qh,cons(0)),clipD((div(x(6,:),P(7, ...
            :))- ...
            cons(1-trans))/trans));
        ep = maxD(demand-eh,cons(0));
        qx = excess(maxD(fh-ep,cons(0)),P(12,:));
        ps = fh-qx;
        [qs,es,ds] = pareto(x(7,:),ps,ep,P(9,:),P(11,:),P(10,:),true);
        [qn,en,fn] = zone(x(8,:),ps,ep,P(15,:),P(16,:));
        [qw,ew,fw] = zone(x(9,:),ps,ep,P(26,:),P(27,:));
        ez = mul(upland,es)+mul(P(14,:),en);
        fast = qx+mul(upland,qs)+mul(P(14,:),qn);
        [qa,ea,da] = pareto(x(10,:),fast,maxD(ep-ez,cons(0)),P(17,:),P( ...
            18, ...
            :),P(19,:),false);
        dr = mul(upland,ds)+da;
        upstream = [snow-sub-melt;liquid-eh-fh;ps-qs-es-ds;ps-qn-en-fn; ...
            ps- ...
            qw-ew-fw;fast-qa-ea-da;cons(0);div(veg-x(12,:),P(25,:))];
        if pilot
            dy = [upstream;dr];
            return;
        end
        gw = maxD(x(13,:),cons(0));
        r = maxD(x(14,:),cons(0));
        qg = div(mul(gw,gw),mul(ref,P(20,:)));
        eg = div(mul(mul(P(21,:),gw),maxD(ep-ez-ea,cons(0))),gw+ref);
        c = P(28,:)+mul(cons(1)-P(28,:),sig(div(div(x(9,:),P(26,:))-P( ...
            29, ...
            :)+mul(P(31,:),clipD(div(x(7,:),P(9,:)))),P(30,:))));
        bypass = mul(mul(P(33,:),c),qa);
        inlets = [qa-bypass;bypass];
        dz9 = zeros(m,L);
        dz1 = zeros(2*m,L);
        if isempty(collectors)
            [dz9,u9] = cascade(x(15:14+m,:),inlets(1,:),eta9);
            [dz1,u1] = cascade(x(15+m:ns,:),inlets(2,:),eta1);
        else
            u9 = collectors(1,:);
            u1 = collectors(2,:);
        end
        ratio = div(r,P(35,:));
        exchange = mul(P(36,:),pow(ratio,3.5));
        ir = u9+.9*(P(37,:)+exchange);
        if r(1)<=0
            ir = maxD(ir,cons(0));
        end
        qb = maxD(u1+.1*(P(37,:)+exchange),cons(0));
        modulation = logD(maxD(c,cons(1e-12)))+thermal+mul(P(41,:),logD( ...
            div(maxD(r,cons(1e-3)),P(35,:))));
        qr = .25*mul(mul(r,pow(ratio,4)),expD(6*tanhD(modulation/6)));
        preloss = qr+qb+mul(P(14,:),fn)+qg;
        reported = excess(preloss,P(42,:));
        dy = [upstream;dr-qg-eg;ir-qr;dz9;dz1;reported;eh+ez+ea+eg+a.'* ...
            sub;ir+qb-u9-u1;effective;dr;preloss-reported;preloss];
    end
    % Evaluate routing-cascade derivatives and branch release.
    %
    % INPUT ARGUMENTS:
    % y : Augmented state or operand, primal in column one.
    % in : Inflow depth rate.
    % eta : Cascade exit fractions.
    %
    % OUTPUT ARGUMENTS:
    % [dy,out] : Result of the stated operator, including tangents when
    %   applicable.
    function [dy,out] = cascade(y,in,eta)
        rel = mul(y,lambda);
        dy = [in;(1-eta(1:end-1)).*rel(1:end-1,:)]-rel;
        out = eta.'*rel;
    end
    % Evaluate the Pareto soil/depression water-balance operator.
    %
    % INPUT ARGUMENTS:
    % store : Storage depth (mm).
    % rain : Precipitation/liquid supply (mm).
    % pet : Potential evapotranspiration (mm).
    % cap : Storage or channel-loss scale (mm).
    % shape : Dimensionless production shape.
    % perc : Percolation coefficient.
    % net : Apply rainfall/PET netting when true.
    %
    % OUTPUT ARGUMENTS:
    % [q,e,d] : Result of the stated operator, including tangents when
    %   applicable.
    function [q,e,d] = pareto(store,rain,pet,cap,shape,perc,net)
        s = clipD(div(store,cap));
        def = cons(1)-s;
        nu = div(shape,cons(1)+shape);
        inter = cons(0);
        if net
            inter = minD(rain,pet);
        end
        if def(1)<trans
            retain = mul(def/trans,expD(nu*log(trans)));
        else
            retain = expD(mul(nu,logD(def)));
        end
        q = mul(rain-inter,cons(1)-retain);
        e = inter+mul(pet-inter,cons(1)-pow(def,2));
        d = .25*mul(maxD(store,cons(0)),log1pD(mul(perc,pow(s,4))));
    end
    % Advance the near-stream reservoir and its fluxes.
    %
    % INPUT ARGUMENTS:
    % store : Storage depth (mm).
    % rain : Precipitation/liquid supply (mm).
    % pet : Potential evapotranspiration (mm).
    % cap : Storage or channel-loss scale (mm).
    % days : Drainage residence time (days).
    %
    % OUTPUT ARGUMENTS:
    % [q,e,d] : Result of the stated operator, including tangents when
    %   applicable.
    function [q,e,d] = zone(store,rain,pet,cap,days)
        s = clipD(div(store,cap));
        inter = minD(rain,pet);
        q = mul(rain-inter,pow(s,2));
        e = inter+mul(pet-inter,mul(s,cons(2)-s));
        d = div(maxD(store,cons(0)),days);
    end
    % Compute smooth infiltration-excess runoff.
    %
    % INPUT ARGUMENTS:
    % w : Available water depth.
    % cap : Storage or channel-loss scale (mm).
    %
    % OUTPUT ARGUMENTS:
    % q : Result of the stated operator, including tangents when applicable.
    function q = excess(w,cap)
        x = div(w,cap);
        if x(1)<.001
            q = mul(cap,mul(x,x)/2-pow(x,3)/6+pow(x,4)/24-pow(x,5)/120);
        else
            q = w+mul(cap,expm1D(-x));
        end
    end
    % Construct a constant primal/tangent matrix.
    %
    % INPUT ARGUMENTS:
    % v : Input numerical value or series.
    %
    % OUTPUT ARGUMENTS:
    % x : Result of the stated operator, including tangents when applicable.
    function x = cons(v)
        x = zeros(numel(v),L);
        x(:,1) = v(:);
    end
    % Clip the augmented scalar to the unit interval.
    %
    % INPUT ARGUMENTS:
    % x : Augmented state or operand, primal in column one.
    %
    % OUTPUT ARGUMENTS:
    % y : Result of the stated operator, including tangents when applicable.
    function y = clipD(x)
        y = minD(maxD(x,cons(0)),cons(1));
    end

end
% Multiply augmented operands with the product rule.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = mul(a,b)
    y = [a(:,1).*b(:,1),a(:,2:end).*b(:,1)+b(:,2:end).*a(:,1)];
end
% Divide augmented operands with the quotient rule.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = div(a,b)
    v = a(:,1)./b(:,1);
    y = [v,(a(:,2:end)-v.*b(:,2:end))./b(:,1)];
end
% Evaluate power and propagate derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% k : Exponent.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = pow(a,k)
    v = a(:,1).^k;
    y = [v,k*a(:,1).^(k-1).*a(:,2:end)];
end
% Evaluate exponential and propagate its derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = expD(a)
    v = exp(a(:,1));
    y = [v,v.*a(:,2:end)];
end
% Evaluate exp(x)-1 and propagate derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = expm1D(a)
    v = expm1(a(:,1));
    y = [v,exp(a(:,1)).*a(:,2:end)];
end
% Evaluate logarithm and propagate derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = logD(a)
    v = log(a(:,1));
    y = [v,a(:,2:end)./a(:,1)];
end
% Evaluate log(1+x) and propagate derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = log1pD(a)
    v = log1p(a(:,1));
    y = [v,a(:,2:end)./(1+a(:,1))];
end
% Evaluate tanh and propagate derivatives.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = tanhD(a)
    v = tanh(a(:,1));
    y = [v,(1-v.^2).*a(:,2:end)];
end
% Evaluate the logistic response with analytic tangents.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = sig(a)
    v = 1./(1+exp(-a(:,1)));
    y = [v,v.*(1-v).*a(:,2:end)];
end
% Select the smaller augmented operand.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = minD(a,b)
    n = max(size(a,1),size(b,1));
    a = a+zeros(n,size(a,2));
    b = b+zeros(n,size(b,2));
    y = a;
    idx = b(:,1)<a(:,1);
    y(idx,:) = b(idx,:);
end
% Select the larger augmented operand.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = maxD(a,b)
    n = max(size(a,1),size(b,1));
    a = a+zeros(n,size(a,2));
    b = b+zeros(n,size(b,2));
    y = a;
    idx = b(:,1)>a(:,1);
    y(idx,:) = b(idx,:);
end

