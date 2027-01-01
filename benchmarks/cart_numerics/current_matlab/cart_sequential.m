function [q,J] = cart_sequential(f,z,a,par,joint,seed)
    % Simulate the daily sequential CaRT or CaRT+ interval maps.
    %
    % INPUT ARGUMENTS:
    % f : N-by-4 daily forcing (P, T, PET, training indicator).
    % z : Five snow-band elevations (m).
    % a : Five snow-band area fractions (sum to one).
    % par : Ten encoded CaRT or 37 decoded CaRT+ coordinates.
    % joint : True to calculate analytical parameter sensitivities.
    % seed : Coordinate transformation derivative scales.
    %
    % OUTPUT ARGUMENTS:
    % q : N-by-1 daily discharge (mm).
    % J : N-by-10 or N-by-37 analytical Jacobian; empty if disabled.
    %
    % Compute the spin-up anchors once and detach them in the replay.

    p = num2cell(par(:));
    if numel(p)==10
        solve = @cart10;
    else
        solve = @cart27;
    end
    [v,anchors] = solve(f,z,a,p,{});
    q = cellfun(@SeqDual.pr,v);
    J = zeros(numel(q),0);
    if joint
        n = numel(p);
        for k = 1:n
            g = zeros(1,n);
            g(k) = 1;
            p{k} = SeqDual(p{k},g);
        end
        v = solve(f,z,a,p,anchors);
        J = zeros(numel(q),n);
        for k = 1:numel(q)
            if isa(v{k},'SeqDual')
                J(k,:) = v{k}.d;
            end;
        end
        J = J.*seed(:).';
    end
end
% Choose the larger primal operand and its tangent.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = mx(a,b)
    if a<b
        v = b;
    else
        v = a;
    end;
end
% Choose the smaller primal operand and its tangent.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = mn(a,b)
    if b<a
        v = b;
    else
        v = a;
    end;
end
% Restrict the scalar to the unit interval.
%
% INPUT ARGUMENTS:
% x : Augmented state or operand, primal in column one.
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = bound(x)
    v = mn(mx(x,0),1);
end
% Evaluate the logistic response with analytic tangents.
%
% INPUT ARGUMENTS:
% x : Augmented state or operand, primal in column one.
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = sig(x)
    if x>=0
        v = 1/(1+exp(-x));
    else
        e = exp(x);
        v = e/(1+e);
    end;
end
% Compute a stable nonlinear reservoir-release decrement.
%
% INPUT ARGUMENTS:
% s : Current storage (mm).
% c : Numerical operand, interval input or current model store.
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = rel(s,c)
    v = -s*expm1(-.25*log1p(c*s^4));
end
% Update snow stores and calculate area-weighted liquid supply.
%
% INPUT ARGUMENTS:
% f : Daily forcing [P,T,PET,training].
% z : Elevation bands (m) in public interfaces; near-stream storage in
%   internal operators.
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% tt : Rain/snow threshold (deg C).
% cf : Degree-day melt coefficient.
% sf : Snowfall correction.
% lapse : Temperature lapse rate.
% rp : PET-related melt coefficient.
%
% OUTPUT ARGUMENTS:
% out : Result of the stated operator, including tangents when applicable.
function out = snow(f,z,a,tt,cf,sf,lapse,rp)
    n = size(f,1);
    s = repmat({0},5,1);
    out = repmat({0},n,1);
    avg = sum(a(:).*z(:));
    for i = 1:n
        for k = 1:5
            warm = f(i,2)-lapse*((z(k)-avg)/1000)-tt;
            cold = warm<0;
            if cold
                s{k} = s{k}+sf*f(i,1);
                melt = 0;
                rain = 0;
            else
                melt = cf*warm+rp*f(i,3);
                rain = f(i,1);
            end
            if melt>s{k}
                flux = melt*(s{k}/melt);
            else
                flux = melt;
            end
            s{k} = mx(s{k}-flux,0);
            out{i} = out{i}+a(k)*(flux+rain);
        end
    end
end
% Convolve input depth with the integrated routing response.
%
% INPUT ARGUMENTS:
% v : Input numerical value or series.
% b : Second operand or routing time base (days).
% sym : Use symmetric unit hydrograph when true.
%
% OUTPUT ARGUMENTS:
% out : Result of the stated operator, including tangents when applicable.
function out = route(v,b,sym)
    n = numel(v);
    m = ceil(SeqDual.pr(b)*(1+sym))+1;
    w = cell(m,1);
    out = repmat({0},n,1);
    for i = 0:m-1
        w{i+1} = F(i+1)-2*F(i)+F(i-1);
    end
    for i = 1:n
        for k = 1:min(i,m)
            out{i} = out{i}+w{k}*v{i-k+1};
        end;
    end
    % Evaluate the integrated unit hydrograph at the specified time.
    %
    % INPUT ARGUMENTS:
    % t : Time (days).
    %
    % OUTPUT ARGUMENTS:
    % x : Result of the stated operator, including tangents when applicable.
    function x = F(t)
        if t<=0
            x = 0;
            return;
        end
        u = t/b;
        if ~sym
            if u>1
                x = t-b*(1-1/3.5);
            else
                x = b*u^3.5/3.5;
            end
        elseif u<=1
            x = b*u^3.5/7;
        elseif u<2
            x = t-b+b*(2-u)^3.5/7;
        else
            x = t-b;
        end
    end
end
% Advance the groundwater store and calculate baseflow.
%
% INPUT ARGUMENTS:
% s : Current storage (mm).
% g : Numerical operand, interval input or current model store.
% r : Numerical operand, interval input or current model store.
%
% OUTPUT ARGUMENTS:
% [s,q] : Result of the stated operator, including tangents when applicable.
function [s,q] = groundwater(s,g,r)
    g = mx(g,0);
    y = g*r;
    if y<.04
        comp = y*(1/3-y*(2/15-y*(17/315-y*62/2835)));
    else
        comp = 1-tanh(sqrt(y))/sqrt(y);
    end
    ratio = 1-comp;
    den = 1+r*s*ratio;
    q = (r*s*s*ratio+y*s*ratio+g*comp)/den;
    s = (s+g*ratio)/den;
end
% Evaluate sequential ten-coordinate CaRT interval maps.
%
% INPUT ARGUMENTS:
% f : Daily forcing [P,T,PET,training].
% z : Elevation bands (m) in public interfaces; near-stream storage in
%   internal operators.
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% p : Model coordinates, encoded or packed as specified by the caller.
% fixed : Detached spin-up anchors; empty to compute them.
%
% OUTPUT ARGUMENTS:
% [out,anchors] : Result of the stated operator, including tangents when
%   applicable.
function [out,anchors] = cart10(f,z,a,p,fixed)
    n = size(f,1);
    c = exp(p{1});
    x4 = p{2};
    x3 = exp(p{3});
    tau = exp(p{4});
    x2 = p{5};
    liquid = snow(f,z,a,p{7},exp(p{8}),p{9},exp(p{10}),0);
    half = .5*(4/9)^4*exp(p{6})/c^4;
    if isempty(fixed)
        [s0,~,~] = prodstore(.7*c,min(n,1460),true);
    else
        s0 = fixed{1};
    end
    [~,direct,g] = prodstore(s0,n,false);
    main = route(direct,x4,false);
    bypass = route(direct,x4,true);
    h = .5/x3^4;
    if isempty(fixed)
        r = .5*x3;
        for i = 1:min(n,730)
            [r,~] = quick(r,i);
        end;
        r0 = r;
    else
        r0 = fixed{2};
    end
    train = f(:,4)~=0;
    gb = 0;
    for i = find(train).'
        gb = gb+g{i};
    end;
    gb = mx(gb/sum(train),1e-6);
    rate = 1/(gb*tau*tau);
    if isempty(fixed)
        w0 = gb*tau;
    else
        w0 = fixed{3};
    end
    w = w0;
    r = r0;
    out = cell(n,1);
    for i = 1:n
        [r,q] = quick(r,i);
        [w,qg] = groundwater(w,g{i},rate);
        out{i} = q+qg;
    end
    anchors = {s0,r0,w0};
    % Advance soil storage, recharge and direct runoff.
    %
    % INPUT ARGUMENTS:
    % s : Current storage (mm).
    % steps : Number of intervals.
    % spin : Use spin-up split convention.
    %
    % OUTPUT ARGUMENTS:
    % [s,d,gg] : Result of the stated operator, including tangents when
    %   applicable.
    function [s,d,gg] = prodstore(s,steps,spin)
        d = cell(steps,1);
        gg = cell(steps,1);
        for ii = 1:steps
            if spin
                s = s-rel(s,half);
            end
            pn = mx(liquid{ii}-f(ii,3),0);
            en = mx(f(ii,3)-liquid{ii},0);
            v = s/c;
            tp = tanh(pn/c);
            te = tanh(en/c);
            add = c*(1-v*v)*tp/(1+v*tp);
            ev = s*(2-v)*te/(1+(1-v)*te);
            s = s-ev+add;
            if spin
                gg{ii} = rel(s,half);
            else
                gg{ii} = rel(s,2*half);
            end
            s = s-gg{ii};
            d{ii} = pn-add;
        end
    end
    % Advance the split quick-store and bypass substeps.
    %
    % INPUT ARGUMENTS:
    % s : Current storage (mm).
    % u : Numerical operand, interval input or current model store.
    % v : Input numerical value or series.
    % e : Numerical operand, interval input or current model store.
    % hh : Numerical operand, interval input or current model store.
    % ns : Number of substeps.
    %
    % OUTPUT ARGUMENTS:
    % [s,q,d] : Result of the stated operator, including tangents when
    %   applicable.
    function [s,q,d] = chain(s,u,v,e,hh,ns)
        q = 0;
        d = 0;
        for kk = 1:ns
            before = rel(s,hh);
            s = s-before;
            x = e*(s/x3)^3.5;
            m = mx(s+.5*(u+.9*x),0);
            x = e*(m/x3)^3.5;
            s = mx(s+u+.9*x,0);
            after = rel(s,hh);
            s = s-after;
            di = mx(v+(1-.9)*x,0);
            d = d+di;
            q = q+before+after+di;
        end
    end
    % Evaluate the daily quick-store update.
    %
    % INPUT ARGUMENTS:
    % s : Current storage (mm).
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % [s,q] : Result of the stated operator, including tangents when
    %   applicable.
    function [s,q] = quick(s,ii)
        u = .9*main{ii};
        v = (1-.9)*bypass{ii};
        [f1,f2,f3] = chain(s,u/4,v/4,x2/4,h/4,4);
        [c1,c2,c3] = chain(s,u/2,v/2,x2/2,h/2,2);
        nxt = (4*f1-c1)/3;
        q = (4*f2-c2)/3;
        d = (4*f3-c3)/3;
        if x2<=0 && (nxt<0||d<0||q<d||d>v||nxt+q-d>s+u)
            nxt = f1;
            q = f2;
        end
        s = mx(nxt,0);
    end
end
% Advance surface storage, drainage and evaporation.
%
% INPUT ARGUMENTS:
% s : Current storage (mm).
% rain : Precipitation/liquid supply (mm).
% demand : Potential evaporation demand (mm).
% cap : Storage or channel-loss scale (mm).
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% [s,rain,e] : Result of the stated operator, including tangents when
%   applicable.
function [s,rain,e] = surface(s,rain,demand,cap,b)
    net = rain-demand;
    eb = -expm1(-b);
    free = s*(1-eb)+net*eb/b;
    over = net>=0 && free>cap;
    spill = mx(net-b*cap,1e-12);
    tc = mn(log1p(b*mx(cap-s,0)/spill)/b,1);
    t0 = log1p(b*s/mx(-net,1e-12))/b;
    empty = net<0 && t0<1;
    if over
        t = tc;
    elseif empty
        t = t0;
    else
        t = 1;
    end
    x = b*t;
    if x<.05
        psi = x*(.5-x*(1/6-x*(1/24-x/120)));
    else
        psi = 1+expm1(-x)/x;
    end
    drainage = -s*expm1(-x)+net*t*psi;
    overflow = 0;
    if over
        drainage = drainage+b*cap*(1-tc);
        overflow = spill*(1-tc);
    end
    if empty
        ev = demand*t0+rain*(1-t0);
    else
        ev = demand;
    end
    rain = overflow+drainage;
    e = mx(demand-ev,0);
    if over
        s = cap;
    elseif empty
        s = 0;
    else
        s = free;
    end
end
% Evaluate the Pareto soil/depression water-balance operator.
%
% INPUT ARGUMENTS:
% s : Current storage (mm).
% rain : Precipitation/liquid supply (mm).
% demand : Potential evaporation demand (mm).
% cap : Storage or channel-loss scale (mm).
% perc : Percolation coefficient.
% shape : Dimensionless production shape.
% net : Apply rainfall/PET netting when true.
%
% OUTPUT ARGUMENTS:
% [s,run,g,ev] : Result of the stated operator, including tangents when
%   applicable.
function [s,run,g,ev] = pareto(s,rain,demand,cap,perc,shape,net)
    if net
        input = mx(rain-demand,0);
        pot = mx(demand-rain,0);
        inter = mn(rain,demand);
    else
        input = rain;
        pot = demand;
        inter = 0;
    end
    def = mx(1-bound(s/cap),1e-7);
    ex = shape+1;
    ratio = input/(ex*cap*exp(log(def)/ex));
    if ratio>=1
        retained = cap*def;
    else
        retained = -cap*def*expm1(ex*log1p(-ratio));
    end;
    retained = mn(retained,input);
    d2 = def*def;
    resp = tanh(pot/cap);
    ev = mn(cap*(1-d2)*resp/(1+d2/def*resp),s);
    s = s+retained-ev;
    g = rel(s,perc/cap^4);
    s = s-g;
    run = input-retained;
    ev = ev+inter;
end
% Compute a stable exponential decrement.
%
% INPUT ARGUMENTS:
% r : Numerical operand, interval input or current model store.
%
% OUTPUT ARGUMENTS:
% v : Result of the stated operator, including tangents when applicable.
function v = decay(r)
    if r<1e-3
        v = r*(1-r/2+r*r/6);
    else
        v = -expm1(-r);
    end;
end
% Advance the near-stream reservoir and its fluxes.
%
% INPUT ARGUMENTS:
% s : Current storage (mm).
% rain : Precipitation/liquid supply (mm).
% demand : Potential evaporation demand (mm).
% c : Numerical operand, interval input or current model store.
% t : Time (days).
%
% OUTPUT ARGUMENTS:
% [s,run,q,ev] : Result of the stated operator, including tangents when
%   applicable.
function [s,run,q,ev] = zone(s,rain,demand,c,t)
    v = s/c;
    rec = 1/t;
    inp = mx(rain-demand,0);
    if demand>rain
        d = (demand-rain)/c;
        rate = 2*d+rec;
        de = decay(rate);
        x = v*(d/rate)*de;
        nxt = v*(1-de)/(1-x);
        if abs(SeqDual.pr(x))<1e-3
            fac = 1+x/2+x*x/3;
        else
            fac = -log1p(-x)/x;
        end
        integ = v*(de/rate)*fac;
        run = 0;
    else
        wet = inp/c;
        rate = sqrt(rec*rec+4*wet*wet);
        eq = 2*wet/(rec+rate);
        den = 2*wet*v+rec+rate;
        ratio = 2*wet*(v-eq)/den;
        de = decay(rate);
        nxt = eq+(v-eq)*(1-ratio)*(1-de)/(1-ratio*(1-de));
        y = ratio*de/(1-ratio);
        if abs(SeqDual.pr(y))<1e-3
            fac = 1-y/2+y*y/3;
        else
            fac = log1p(y)/y;
        end
        integ = eq+2*(v-eq)*de/(den*(1-ratio))*fac;
        run = inp-c*(nxt-v)-c*rec*integ;
    end
    q = c*rec*integ;
    ev = rain-run-q-(c*nxt-s);
    s = c*nxt;
end
% Apply the smooth channel-loss function.
%
% INPUT ARGUMENTS:
% q : Discharge depth (mm).
% c : Numerical operand, interval input or current model store.
%
% OUTPUT ARGUMENTS:
% q : Result of the stated operator, including tangents when applicable.
function q = channel(q,c)
    if q<0
        return;
    end;
    x = q/c;
    if x<.001
        q = .5*q*x;
    else
        q = q+c*expm1(-x);
    end;
end
% Compute causal ground-temperature response.
%
% INPUT ARGUMENTS:
% f : Daily forcing [P,T,PET,training].
% tg : Ground-temperature time scale.
%
% OUTPUT ARGUMENTS:
% out : Result of the stated operator, including tangents when applicable.
function out = soilheat(f,tg)
    n = size(f,1);
    m = mean(f(f(:,4)~=0,2));
    g = repmat(m,n,1);
    d = zeros(n,1);
    old = 0;
    oldd = 0;
    t = SeqDual.pr(tg);
    for k = 1:min(n,365)
        v = erfc(sqrt(t/k));
        dv = -exp(-t/k)/sqrt(pi*t*k);
        an = f(1:n-k+1,2)-m;
        g(k:n) = g(k:n)+(v-old)*an;
        d(k:n) = d(k:n)+(dv-oldd)*an;
        old = v;
        oldd = dv;
    end
    out = num2cell(g);
    if isa(tg,'SeqDual')
        for k = 1:n
            out{k} = SeqDual(g(k),d(k)*tg.d);
        end;
    end
end
% Evaluate sequential CaRT+ interval maps.
%
% INPUT ARGUMENTS:
% f : Daily forcing [P,T,PET,training].
% z : Elevation bands (m) in public interfaces; near-stream storage in
%   internal operators.
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% p : Model coordinates, encoded or packed as specified by the caller.
% fixed : Detached spin-up anchors; empty to compute them.
%
% OUTPUT ARGUMENTS:
% [out,anchors] : Result of the stated operator, including tangents when
%   applicable.
function [out,anchors] = cart27(f,z,a,p,fixed)
    [c,x4,x3,tau,x2,kp,tt,cf,sfcf,w,cz,tz,kv,le,b,cu,tu,loss,cd,gamma,j, ...
        rp, ...
        pstar,af,ct,tth,lams,lapse,amin,thc,sth,tf,sf,tg,tv,sv,tauv] = p{:};
    kp = (4/9)^4*kp;
    n = size(f,1);
    spin = min(n,1460);
    year = min(n,365);
    veg = cell(n,1);
    start = 0;
    for i = 1:n
        veg{i} = sig((f(i,2)-tv)/sv);
        if i<=year
            start = start+veg{i}/year;
        end;
    end
    mem = 0;
    de = exp(-1/tauv);
    gain = 1-de;
    tail = gain*exp(-2048/tauv);
    demand = cell(n,1);
    for i = 1:n
        mem = de*mem+gain*(veg{i}-start);
        if i>2048
            mem = mem-tail*(veg{i-2048}-start);
        end
        demand{i} = f(i,3)*(1-kv*(1-bound(start+mem)));
    end
    liquid = snow(f,z,a,tt,cf,sfcf,lapse,rp);
    heat = soilheat(f,tg);
    if isempty(fixed)
        u = .5*cu;
        s = .7*c;
        zz = .3*cz;
        wet = .3*ct;
        for i = 1:spin
            [u,s,zz,wet] = upstream(u,s,zz,wet,i);
        end
        init = {u,mn(s,c),zz,wet};
    else
        init = fixed(1:4);
    end
    [u,s,zz,wet] = init{:};
    run = cell(n,1);
    g = cell(n,1);
    rem = cell(n,1);
    slow = cell(n,1);
    active = cell(n,1);
    for i = 1:n
        [u,s,zz,wet,run{i},g{i},rem{i},slow{i},active{i}] = upstream(u, ...
            s,zz,wet,i);
    end
    if isempty(fixed)
        d = .5*cd;
        for i = 1:spin
            [d,~,~,~] = dep(d,i);
        end;
        d0 = d;
    else
        d0 = fixed{5};
    end
    d = d0;
    for i = 1:n
        [d,run{i},add,ev] = dep(d,i);
        g{i} = g{i}+add;
        rem{i} = mx(rem{i}-ev,0);
    end
    train = f(:,4)~=0;
    gb = 0;
    for i = find(train).'
        gb = gb+g{i};
    end;
    gb = mx(gb/sum(train),1e-6);
    rate = 1/(gb*tau*tau);
    if isempty(fixed)
        gw0 = gb*tau;
    else
        gw0 = fixed{6};
    end;
    gw = gw0;
    for i = 1:n
        gw = gw-uptake(gw,i);
        [gw,q] = groundwater(gw,g{i},rate);
        gw = gw-uptake(gw,i);
        slow{i} = slow{i}+q;
    end
    bypass = cell(n,1);
    routed = cell(n,1);
    mult = cell(n,1);
    for i = 1:n
        bypass{i} = run{i}*gamma*active{i};
        routed{i} = run{i}-bypass{i};
        mult{i} = log(active{i})-log(10)*247.8*(1/(mx(heat{i},0)+ ...
            133.15)-1/ ...
            153.15)-af*sig((tf-f(i,2))/sf);
    end
    routed = route(routed,x4,false);
    direct = route(bypass,x4,true);
    release = .25/x3^4;
    exchange = x2*(30/x3)^3.5;
    if isempty(fixed)
        r = .5*x3;
        for i = 1:min(n,730)
            [r,~] = quick(r,i);
        end;
        r0 = r;
    else
        r0 = fixed{7};
    end
    r = r0;
    out = cell(n,1);
    for i = 1:n
        [r,q] = quick(r,i);
        out{i} = channel(q+slow{i},loss);
    end
    anchors = [init,{d0,gw0,r0}];
    % Advance surface, soil, near-stream and wetness operators.
    %
    % INPUT ARGUMENTS:
    % uu : Numerical operand, interval input or current model store.
    % ss : Numerical operand, interval input or current model store.
    % zs : Numerical operand, interval input or current model store.
    % wet0 : Numerical operand, interval input or current model store.
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % [uu,ss,zs,wet0,rr,gg,ee,qq,act] : Result of the stated operator,
    %   including tangents when applicable.
    function [uu,ss,zs,wet0,rr,gg,ee,qq,act] = upstream(uu,ss,zs,wet0,ii)
        [uu,rain,e] = surface(uu,liquid{ii},demand{ii},cu,1/tu);
        excess = channel(mx(rain-e,0),pstar);
        sb = ss;
        wb = wet0;
        [ss,rootrun,g0,ev0] = pareto(ss,rain-excess,e,c,kp,b,true);
        [zs,zr,zq,ze] = zone(zs,rain-excess,e,cz,tz);
        [wet0,~,~,~] = zone(wet0,rain-excess,e,ct,tth);
        act = amin+(1-amin)*sig((.5*(wb+wet0)/ct-thc+lams*bound(.5*(sb+ ...
            ss)/c))/sth);
        rr = (1-w)*rootrun+w*zr+excess;
        gg = (1-w)*g0;
        ee = mx(e-((1-w)*ev0+w*ze),0);
        qq = w*zq;
    end
    % Advance depression storage for the daily interval.
    %
    % INPUT ARGUMENTS:
    % dd : Numerical operand, interval input or current model store.
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % [dd,rr,gg,ee] : Result of the stated operator, including tangents when
    %   applicable.
    function [dd,rr,gg,ee] = dep(dd,ii)
        [dd,rr,gg,ee] = pareto(dd,run{ii},rem{ii},cd,0,1,false);
    end
    % Evaluate evaporative groundwater uptake.
    %
    % INPUT ARGUMENTS:
    % s0 : Numerical operand, interval input or current model store.
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % ev : Result of the stated operator, including tangents when
    %   applicable.
    function ev = uptake(s0,ii)
        ev = -s0*expm1(-.5*le*rem{ii}/(s0*exp(-.25*le*rem{ii}/(s0+gw0))+ ...
            gw0));
    end
    % Evaluate the daily quick-store update.
    %
    % INPUT ARGUMENTS:
    % ss : Numerical operand, interval input or current model store.
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % [ss,qq] : Result of the stated operator, including tangents when
    %   applicable.
    function [ss,qq] = quick(ss,ii)
        u0 = routed{ii}+.9*j;
        v0 = direct{ii}+.1*j;
        [f1,f2] = chain27(ss,4,u0,v0,ii);
        [c1,c2] = chain27(ss,2,u0,v0,ii);
        nxt = (4*f1-c1)/3;
        qq = (4*f2-c2)/3;
        ss = nxt+mx(-nxt,0);
    end
    % Advance the split CaRT+ quick-store substeps.
    %
    % INPUT ARGUMENTS:
    % ss : Numerical operand, interval input or current model store.
    % ns : Number of substeps.
    % u0 : Numerical operand, interval input or current model store.
    % v0 : Numerical operand, interval input or current model store.
    % ii : One-based daily interval index.
    %
    % OUTPUT ARGUMENTS:
    % [ss,qq] : Result of the stated operator, including tangents when
    %   applicable.
    function [ss,qq] = chain27(ss,ns,u0,v0,ii)
        qq = 0;
        a0 = u0/ns;
        b0 = v0/ns;
        e = exchange/ns;
        h = .5*release/ns;
        k0 = 4*h*exp(6*tanh(mult{ii}/6));
        for kk = 1:ns
            q1 = -ss*expm1(-log1p(k0*ss^4)/4);
            ss = ss-q1;
            e1 = e*(mx(ss,0)/30)^3.5;
            ex = e*(mx(ss+.5*(a0+.9*e1),0)/30)^3.5;
            nxt = mx(ss+a0+.9*ex,0);
            di = mx(b0+.1*ex,0);
            q2 = -nxt*expm1(-log1p(k0*nxt^4)/4);
            ss = nxt-q2;
            qq = qq+q1+q2+di;
        end
    end
end

