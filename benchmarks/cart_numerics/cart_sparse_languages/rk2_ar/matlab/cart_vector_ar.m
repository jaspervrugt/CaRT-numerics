function [q,J] = cart_vector_ar(f,z,a,p,withJac,rtol,atol)
    % Integrate the coupled CaRT model using RK2-AR.
    %
    % INPUT ARGUMENTS:
    % f : N-by-4 daily forcing (precipitation, temperature, PET,
    %     training indicator); depths are in mm and temperature in deg C.
    % z : Five snow-band elevations (m).
    % a : Five snow-band area fractions (sum to one).
    % p : Native model coordinates (10-by-1).
    % withJac : True to propagate analytical forward sensitivities.
    % rtol : Relative integration tolerance (dimensionless).
    % atol : Absolute integration tolerance.
    %
    % OUTPUT ARGUMENTS:
    % q : N-by-1 daily discharge depths (mm).
    % J : N-by-10 native analytical discharge Jacobian; empty
    %     (N-by-0) when withJac is false.
    %
    % Each augmented row stores its primal value and derivative lanes.
    % The linear routing cascades are advanced analytically.

    p = p(:);
    assert(numel(p)==10);
    % Primary and symmetric cascades have 16 and 32 stages.
    m = 16;
    ns = 8+3*m;
    L = 1+10*withJac;
    P = zeros(10,L);
    P(:,1) = p;
    if withJac
        P(:,2:end) = eye(10);
    end
    C = expD(P(1,:));
    X3 = expD(P(3,:));
    tau = expD(P(4,:));
    kp = (4/9)^4*expD(P(6,:));
    cf = expD(P(8,:));
    gamma = expD(P(10,:));
    rate = divideD(cons(m),P(2,:));
    z = z(:);
    a = a(:);
    offset = (z-a.'*z)/1000;
    % Construct unit-hydrograph collector fractions.
    t = (0:m)'/m;
    h = diff(t.^2.5);
    eta9 = h./flipud(cumsum(flipud(h)));
    t = (0:2*m)'/m;
    h = .5*min(t,1).^2.5;
    h(t>1) = 1-.5*(2-t(t>1)).^2.5;
    h = diff(h);
    eta1 = h./flipud(cumsum(flipud(h)));

    n = size(f,1);
    train = f(:,4)==1;
    gbar = cons(0);
    % Pilot pass estimates the reference groundwater recharge.
    run(true);
    gbar = choose(gbar/sum(train),cons(1e-6),false);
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
        N = ns+5;
        lim = n;
        if pilot
            N = 7;
            lim = find(train,1,'last');
        end
        y = zeros(N,L);
        y(6,:) = .7*C;
        if ~pilot
            y(7,:) = .5*X3;
            y(8,:) = multiplyD(gbar,tau);
        end
        out = zeros(lim,L);
        next_h = .001;
        for i = 1:lim
            rain = f(i,1);
            pet = cons(f(i,3));
            warm = cons(f(i,2))-offset*gamma-P(7,:);
            cold = warm(:,1)<0;
            snowfall = double(cold)*P(9,:)*rain;
            potential = multiplyD(choose(warm,cons(0),false),cf);
            active = y(1:5,1)>0|snowfall(:,1)-potential(:,1)>0;
            now = 0;
            prev = y;
            while now<1
                [snow,net,demand,atm] = forcing(active);
                hits = inf(5,1);
                draining = active&snow(:,1)<0;
                hits(draining) = max(0,y(find(draining),1))./(-snow( ...
                    draining,1));
                dt = min(1-now,min(hits));
                rhs = @(x,c)rates(x,pilot,snow,net,demand,atm,rain,cold,c);
                if dt>0
                    [y,next_h] = integrate_vector_ar(y,rhs,dt,next_h, ...
                        rate, ...
                        eta9,eta1,8,ns,pilot,false,rtol,atol);
                end;
                now = now+dt;
                for hit = find(hits<=dt).'
                    if withJac
                        [sn,pn,en,at] = forcing(active);
                        before = rates(y,pilot,sn,pn,en,at,rain,cold,[]);
                        event = -y(hit,2:end)/before(hit,1);
                    end
                    active(hit) = false;
                    y(hit,:) = 0;
                    if withJac
                        [sn,pn,en,at] = forcing(active);
                        after = rates(y,pilot,sn,pn,en,at,rain,cold,[]);
                        y(:,2:end) = y(:,2:end)+(before(:,1)-after(:, ...
                            1))* ...
                            event;
                        y(hit,:) = 0;
                    end
                end
                if 1-now<1e-14
                    now = 1;
                end
            end
            if pilot
                if train(i)
                    gbar = gbar+y(7,:)-prev(7,:);
                end;
            else
                out(i,:) = y(ns+1,:)-prev(ns+1,:);
            end
        end
        % Calculate snow, liquid supply and evaporation demand.
        %
        % INPUT ARGUMENTS:
        % active : Boolean mask of active snow bands.
        %
        % OUTPUT ARGUMENTS:
        % [snow,net,demand,atm] : Result of the stated operator, including
        %   tangents when applicable.
        function [snow,net,demand,atm] = forcing(active)
            melt = potential;
            melt(~active,:) = choose(melt(~active,:),choose(snowfall( ...
                ~active,:),cons(0),false),true);
            snow = snowfall-melt;
            liquid = a.'*(cons(double(~cold)*rain)+melt);
            e0 = choose(liquid,pet,true);
            net = liquid-e0;
            demand = pet-e0;
            atm = e0;
        end
    end
    % Evaluate hydrological and cumulative-flux derivatives.
    %
    % INPUT ARGUMENTS:
    % y : Augmented state or operand, primal in column one.
    % pilot : True to calculate reference recharge.
    % snow : Snowfall or net snow rate.
    % net : Apply rainfall/PET netting when true.
    % demand : Potential evaporation demand (mm).
    % atm : Immediate atmospheric loss.
    % rain : Precipitation/liquid supply (mm).
    % cold : Boolean mask of cold elevation bands.
    %
    % OUTPUT ARGUMENTS:
    % dy : Result of the stated operator, including tangents when
    %   applicable.
    function [dy,inlets] = rates(y,pilot,snow,net,demand,atm,rain,cold, ...
            collectors)
        inlets = [];
        dy = zeros(size(y));
        dy(1:5,:) = snow;
        soil = y(6,:);
        s = divideD(soil,C);
        s2 = multiplyD(s,s);
        infiltration = multiplyD(cons(1)-s2,net);
        evap = multiplyD(multiplyD(s,cons(2)-s),demand);
        recharge = .25*multiplyD(multiplyD(kp,soil),multiplyD(s2,s2));
        dy(6,:) = infiltration-evap-recharge;
        if pilot
            dy(7,:) = recharge;
            return;
        end
        direct = net-infiltration;
        inlets = [.9*direct;.1*direct];
        if isempty(collectors)
            [dy(9:8+m,:),u9] = cascade(y(9:8+m,:),inlets(1,:),eta9);
            [dy(9+m:ns,:),u1] = cascade(y(9+m:ns,:),inlets(2,:),eta1);
        else
            u9 = collectors(1,:);
            u1 = collectors(2,:);
        end
        R = choose(y(7,:),cons(0),false);
        W = choose(y(8,:),cons(0),false);
        r = divideD(R,X3);
        loss = -multiplyD(P(5,:),powerD(r,3.5));
        qr = .25*multiplyD(R,powerD(r,4));
        qb = choose(u1-.1*loss,cons(0),false);
        qg = divideD(multiplyD(W,W),multiplyD(gbar,multiplyD(tau,tau)));
        dy(7,:) = u9-qr-.9*loss;
        dy(8,:) = recharge-qg;
        dy(ns+1,:) = qr+qb+qg;
        dy(ns+2,:) = atm+evap;
        dy(ns+3,:) = .9*loss+choose(u1,.1*loss,true);
        dy(ns+4,:) = cons(rain)+(P(9,:)-cons(1))*rain*sum(a(cold));
        dy(ns+5,:) = recharge;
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
        release = multiplyD(y,rate);
        dy = [in;(1-eta(1:end-1)).*release(1:end-1,:)]-release;
        out = eta.'*release;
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
end
% Evaluate exponential and propagate its derivatives.
%
% INPUT ARGUMENTS:
% x : Augmented state or operand, primal in column one.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = expD(x)
    v = exp(x(:,1));
    y = [v,v.*x(:,2:end)];
end
% Evaluate a power and propagate its derivatives.
%
% INPUT ARGUMENTS:
% x : Augmented state or operand, primal in column one.
% k : Exponent.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = powerD(x,k)
    v = x(:,1).^k;
    if k==0
        d = zeros(size(v));
    else
        d = k*x(:,1).^(k-1);
    end;
    y = [v,d.*x(:,2:end)];
end
% Multiply two augmented values with the product rule.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = multiplyD(a,b)
    y = [a(:,1).*b(:,1),a(:,2:end).*b(:,1)+b(:,2:end).*a(:,1)];
end
% Divide two augmented values with the quotient rule.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = divideD(a,b)
    v = a(:,1)./b(:,1);
    y = [v,(a(:,2:end)-v.*b(:,2:end))./b(:,1)];
end
% Select the minimum or maximum primal with its tangents.
%
% INPUT ARGUMENTS:
% a : Area fractions in public interfaces; first operand in arithmetic
%   helpers.
% b : Second operand or routing time base (days).
% ismin : Select minimum if true; maximum otherwise.
%
% OUTPUT ARGUMENTS:
% y : Result of the stated operator, including tangents when applicable.
function y = choose(a,b,ismin)
    if isempty(a)||isempty(b)
        y = zeros(0,size(a,2));
        return;
    end
    rows = max(size(a,1),size(b,1));
    a = a+zeros(rows,size(a,2));
    b = b+zeros(rows,size(b,2));
    if ismin
        take = a(:,1)<=b(:,1);
    else
        take = a(:,1)>=b(:,1);
    end;
    y = a;
    y(~take,:) = b(~take,:);
end

