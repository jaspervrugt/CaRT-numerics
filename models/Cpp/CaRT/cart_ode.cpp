// ========================================================================
// SAGEhydrology | Model source
// File: Cpp/CaRT/cart_ode.cpp
//
// CaRT / CaRT+ numerical model and supporting routines.
//
// SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
// Upstream model: Xia (2026). Preserve the adjacent license notices.
// ========================================================================

// Native coupled CaRT with event-aware forward sensitivities.
#define CART_ODE_TANGENTS
#include "../CaRTPlus/cartplus_runge_kutta.hpp"
#ifdef CART_ANALYTIC_MODEL
#include "../CaRTPlus/cart_analytic_routing.hpp"
#endif

#ifdef CART_WATER_TRACKING
#include "../../../Private/Tracking/cart/water_tracking_ode.hpp"
#endif

namespace cartplus::continuous {

/**
 * run_cart: Integrate the selected CaRT equations and output buffers.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 10 CaRT calibration coordinates, including logarithmic entries.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * rtol : Positive relative integration-error tolerance (-).
 * atol : Positive absolute integration-error tolerance for augmented
 * states.
 * solver : Integration method or solver-control object.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * No return value; updates referenced states and output buffers.
 */
template<class S>
void run_cart(std::size_t n, const double* f, const double* z, const double*
    a,
              const S* p, const double* dt, const double* initial, int m,
              double rtol, double atol, int solver, double* q, double* jac,
              double* balance, std::size_t cutoff = full_sensitivities,
              const PrimalContinuation* continuation = nullptr,
              const PrimalTailSettings* tail_settings = nullptr) {
    const int ns = 8+3*m;
    int main_size=ns+5;
#ifdef CART_WATER_TRACKING
    const bool tracking=water_tracking::ode_output != nullptr;
    if(tracking)
        main_size=water_tracking::OdeLedger<S>::size(ns,ns+5);
#else
    constexpr bool tracking=false;
#endif
    const S fraction = .9;
    const S c = exp(p[0]), x3 = exp(p[2]), tau = exp(p[3]);
    const S kp = std::pow(4./9,4)*exp(p[5]), cf = exp(p[7]);
    const S gamma = exp(p[9]), lambda = m/p[1];
    const RoutingRelease<S> route_release(lambda);
#ifdef CART_CACHE_CONSTANTS
    const S inverse_c = 1./c;
#endif
    const auto eta9 = exits(m,false), eta1 = exits(m,true);
#ifdef CART_ANALYTIC_MODEL
    AnalyticCascade<S> exact_route(lambda,2*m);
#endif
    double elevation = 0, training_days = 0;
    for (int b = 0; b < 5; ++b)
        elevation += a[b]*z[b];
    const auto initialize = [&](bool pilot, S gbar) {
        std::vector<S> y(pilot ? 7 : ns+5);
        if (initial)
            std::copy(initial,initial+(pilot ? 6 : ns),y.begin());
        else {
            y[5] = .7*c;
            if (!pilot) {
                y[6] = .5*x3;
                y[7] = gbar*tau;
            }
        }
        return y;
    };
    Rk2Workspace<S> pilot_steps(solver == 1 ? 7 : 0);
    Rk2Workspace<S> main_steps(solver == 1 ? main_size : 0);
    const auto advance = [&](std::vector<S>& y, std::size_t i, bool pilot,
                             const S& aquifer_scale, double& next_step) {
        const double rain = f[4*i]/dt[i], pet = f[4*i+2]/dt[i];
        std::array<S,5> snowfall{}, melt{}, snow_rate{};
        std::array<bool,5> active{};
        const S sub_demand = 0;
            // Baseline snow loses water solely through melt.
        double liquid_rain = 0, cold_area = 0;
        for (int b = 0; b < 5; ++b) {
            const S warm = f[4*i+1]-gamma*((z[b]-elevation)/1000.)-p[6];
            if (warm < 0.) {
                snowfall[b] = p[8]*rain;
                cold_area += a[b];
            } else {
                melt[b] = cf*warm;
                liquid_rain += a[b]*rain;
            }
            active[b] = y[b] > 0. || snowfall[b]-sub_demand-melt[b] > 0.;
        }
        const S input = rain+(p[8]-1.)*rain*cold_area;
        S pn, en, atmospheric;
        const auto snow_rates = [&] {
            S liquid = liquid_rain, sub_total = 0;
            for (int b = 0; b < 5; ++b) {
                const S sub = active[b] ? sub_demand : minimum(sub_demand,
                    snowfall[b]);
                const S thaw = active[b] ? melt[b]
                    : minimum(melt[b],maximum(snowfall[b]-sub,0.));
                snow_rate[b] = snowfall[b]-sub-thaw;
                liquid += a[b]*thaw;
                sub_total += a[b]*sub;
            }
            const S e0 = minimum(liquid,pet);
            pn = liquid-e0;
            en = pet-e0;
            atmospheric = e0+sub_total;
        };
        snow_rates();
#ifdef CART_WATER_TRACKING
        // At a depletion event the final RK stage evaluates the left-hand
        // outflow at zero storage. Preserve its limiting source
        // composition.
        std::array<water_tracking::Bag<S>,5> snow_reference{};
        if(tracking && !pilot)
            for(int b=0;b<5;++b)
            for(int k=0;k<4;++k)
                snow_reference[b][k]=y[ns+5+4*b+k];
#endif
        // The analytic trial obtains inflows without evaluating the
        // cascades.
        const auto rhs = [&](const std::vector<S>& state, std::vector<S>&
            out, S* routing = nullptr, const S* releases = nullptr,
            std::array<std::array<S,4>,2>* tagged_in = nullptr,
            const std::array<std::array<S,4>,2>* tagged_out = nullptr) {
#ifdef CART_PROFILE_RHS
            RhsProfileScope profile;
#endif
            std::copy(snow_rate.begin(),snow_rate.end(),out.begin());
#ifdef CART_CACHE_CONSTANTS
            const S ratio = state[5]*inverse_c, ratio2 = ratio*ratio;
#else
            const S ratio = state[5]/c, ratio2 = ratio*ratio;
#endif
            const S infiltration = (1.-ratio2)*pn;
            const S evap = ratio*(2.-ratio)*en;
            const S recharge = .25*kp*state[5]*ratio2*ratio2;
            out[5] = infiltration-evap-recharge;
            if (pilot) {
                out[6] = recharge;
                return;
            }
            const auto cascade = [&](int offset, const auto& eta, S incoming
                ) {
                S collected = 0.;
                for (std::size_t j = 0; j < eta.size(); ++j) {
                    const S release = route_release(state[offset+j]);
                    out[offset+j] = incoming-release;
                    collected += eta[j]*release;
                    incoming = (1.-eta[j])*release;
                }
                return collected;
            };
            const S direct = pn-infiltration;
            if (routing) {
                *routing = direct;
                if (!tagged_in)
                    return;
            }
            const S u9 = routing ? S(0) : releases ? releases[0] :
                cascade(8,eta9,fraction*direct);
            const S u1 = routing ? S(0) : releases ? releases[1] :
                cascade(8+m,eta1,(1.-fraction)*direct);
            const S quick = maximum(state[6],0.), groundwater = maximum(
                state[7],0.);
#ifdef CART_PRECOMPUTE_EXACT
            const S quick_ratio = quick/x3;
            const S loss = -p[4]*pow(quick_ratio,3.5);
            const S qr = .25*quick*pow(quick_ratio,4.);
#else
            const S loss = -p[4]*pow(quick/x3,3.5);
            const S qr = .25*quick*pow(quick/x3,4.);
#endif
            const S qb = maximum(u1-(1.-fraction)*loss,0.);
            const S qg = groundwater*groundwater/aquifer_scale;
            out[6] = u9-qr-fraction*loss;
            out[7] = recharge-qg;
            out[ns] = qr+qb+qg;
            out[ns+1] = atmospheric+evap;
            out[ns+2] = fraction*loss+minimum(u1,(1.-fraction)*loss);
            out[ns+3] = input;
            out[ns+4] = recharge;
#ifdef CART_WATER_TRACKING
            if(tracking) {
                using namespace water_tracking;
                OdeLedger<S> t(ns,ns+5,state,out);
                Bag<S> liquid=origin<S>(0,S(liquid_rain));
                S melt_total=0;
                for(int b=0;b<5;++b) {
                    const S sub=active[b] ? sub_demand : minimum(sub_demand,
                        snowfall[b]);
                    const S thaw=active[b] ? melt[b] : minimum(melt[b],
                        maximum(snowfall[b]-sub,0.));
                    auto incoming=origin<S>(1,S(a[b])*snowfall[b]);
                    t.input(incoming);
                    t.deposit(b,incoming);
                    const auto snow_release=[&](S rate) {
                        if(snowfall[b]>0.)
                            return t.withdraw(b,rate,incoming
                            );
                        // With no snow input, complete mixing preserves the
                        // segment's composition exactly, even at S=0.
                        auto released=portion(snow_reference[b],rate);
                        t.deposit(b,scale(released,S(-1)));
                        return released;
                    };
                    t.et(snow_release(S(a[b])*sub));
                    liquid=add(liquid,snow_release(S(a[b])*thaw));
                    melt_total+=a[b]*thaw;
                }
                t.input(origin<S>(0,S(liquid_rain)));
                const S intercept=sum(liquid)-pn;
                t.et(portion(liquid,intercept));
                const auto net=portion(liquid,pn);
                t.deposit(5,portion(net,infiltration));
                t.et(t.withdraw(5,evap));
                t.deposit(7,t.withdraw(5,recharge));
                const auto direct_bag=portion(net,direct);
                if (tagged_in) {
                    (*tagged_in)[0]=scale(direct_bag,fraction);
                    (*tagged_in)[1]=scale(direct_bag,S(1)-fraction);
                    return;
                }
                const auto route_labels=[&](int offset,const auto& eta,Bag<S
                    > incoming) {
                    Bag<S> collected{};
                    for(std::size_t j=0;j<eta.size();++j) {
                        t.deposit(offset+j,incoming);
                        auto released=t.withdraw(offset+j,lambda*state[
                            offset+j],incoming);
                        collected=add(collected,scale(released,eta[j]));
                        incoming=scale(released,S(1)-eta[j]);
                    }
                    return collected;
                };
                auto main=tagged_out ? (*tagged_out)[0] : route_labels(8,
                    eta9,scale(direct_bag,fraction));
                auto bypass=tagged_out ? (*tagged_out)[1] : route_labels(
                    8+m,eta1,scale(direct_bag,S(1)-
                    fraction));
                t.deposit(6,main);
                t.loss(t.withdraw(6,fraction*loss,main));
                t.loss(portion(bypass,u1-qb));
                t.outlet(0,t.withdraw(6,qr,main));
                t.outlet(1,portion(bypass,qb));
                t.outlet(2,t.withdraw(7,qg))
                    ;
                t.process(0,melt_total);
                t.process(1,infiltration);
                t.
                    process(3,recharge);
                t.process(8,fraction*direct);
                t.process(9,(S(1)-fraction)*
                    direct);
                t.process(10,qr+qb);
                t.process(11,qg);
            }
#endif
        };
#ifdef CART_WATER_TRACKING
        water_tracking::PositivityScope positive(!pilot && tracking ? ns+5 :
            0,
                                                !pilot && tracking ? ns+5+4*
                                ns : 0);
#endif
        double time = 0;
        S elapsed = 0.;
        const bool fixed_method = solver == 10 || solver == 11;
        while (time < dt[i]) {
            std::array<double,5> candidates{};
            double segment = dt[i]-time;
            S duration = S(dt[i])-elapsed;
            for (int b = 0; b < 5; ++b) {
                candidates[b] = active[b] && snow_rate[b] < 0.
                    ? primal(y[b])/(-primal(snow_rate[b]))
                    : std::numeric_limits<double>::infinity();
                if (candidates[b] < segment) {
                    segment = candidates[b];
                    if (fixed_method)
                        duration = -y[b]/snow_rate[b];
                }
            }
            if (segment <= 0.)
                throw std::runtime_error(
                "Invalid CaRT snow event");
            if (fixed_method) {
                integrate_fixed_duration(y,rhs,duration,solver == 10);
                elapsed = elapsed+duration;
#ifdef CART_ANALYTIC_MODEL
            } else if (solver == 1 && !pilot) {
                const auto trial = [&](const std::vector<S>& start,
                                       auto& work, double h) {
                    auto& [first,second,euler,heun] = work;
                    S left,right;
                    std::array<std::array<S,4>,2> li{},ri{},eo{},ho{};
                    rhs(start,first,&left,nullptr,tracking ? &li : nullptr);
                    euler=start;
                    weighted_add(euler[5],h,first[5]);
                    #ifdef CART_WATER_TRACKING
                    if (tracking)
                        for (int j=ns+5;j<ns+5+4*8;++j)
                        weighted_add(euler[j],h,first[j]);
#endif
                    rhs(euler,second,&right,nullptr,tracking ? &ri :
                        nullptr);
                    exact_route.prepare(h);
                    S e[2],r[2];
                    exact_route.advance(start,8,eta9,fraction*left,
                        fraction*right,euler,heun,e[0],r[0]);
                    exact_route.advance(start,8+m,eta1,(1.-fraction)*left,
                        (1.-fraction)*right,euler,heun,e[1],r[1]);
                    #ifdef CART_WATER_TRACKING
                    if (tracking)
                        for (int k=0;k<4;++k) {
                        exact_route.advance(start,ns+5+4*8+k,eta9,
                            li[0][k],ri[0][k],euler,heun,eo[0][k],
                            ho[0][k],4);
                        exact_route.advance(start,ns+5+4*(8+m)+k,eta1,
                            li[1][k],ri[1][k],euler,heun,eo[1][k],
                            ho[1][k],4);
                    }
#endif
                    rhs(start,first,nullptr,e,nullptr,tracking ? &eo :
                        nullptr);
                    for (int j=0;j<ns+5;++j)
                        if (j<8 || j>=ns) {
                        euler[j]=start[j];
                        weighted_add(euler[j],h,first[j]);
                    }
                    #ifdef CART_WATER_TRACKING
                    if (tracking)
                        for (int j=ns+5;j<main_size;++j)
                        if (j<ns+5+4*8 || j>=ns+5+4*ns) {
                            euler[j]=start[j];
                        weighted_add(euler[j],h,first[j]);
                        }
#endif
                    rhs(start,first,nullptr,r,nullptr,tracking ? &ho :
                        nullptr);
                    rhs(euler,second,nullptr,r,nullptr,tracking ? &ho :
                        nullptr);
                    for (int j=0;j<ns+5;++j)
                        if (j<8 || j>=ns) {
                        heun[j]=start[j];
                        weighted_add(heun[j],.5*h,first[j]);
                        weighted_add(heun[j],.5*h,second[j]);
                    }
#ifdef CART_WATER_TRACKING
                    if (tracking)
                        for (int j=ns+5;j<main_size;++j)
                        if (j<ns+5+4*8 || j>=ns+5+4*ns) {
                            heun[j]=start[j];
                        weighted_add(heun[j],.5*h,first[j]);
                        weighted_add(heun[j],.5*h,second[j]);
                        }
#endif
                };
                integrate_rk2(y,rhs,segment,rtol,atol,next_step,main_steps,
                              0,Rk2NoExactUpdate{},trial);
#endif
            } else if (solver == 1)
                integrate_rk2(y,rhs,segment,rtol,atol,next_step,pilot ?
                    pilot_steps : main_steps);
            else
                integrate_segment(y,rhs,segment,rtol,atol,next_step,solver);
            time += segment;
            for (int b = 0; b < 5; ++b) {
                if (std::abs(candidates[b]-segment) >= 1e-11*std::max(1.,dt[
                    i]))
                    continue;
                // Snow is linear within a forcing segment. Correct each
                // tangent for the change of the snow-depletion time.
                if constexpr (std::is_same_v<S,Tangent>) {
                    if (fixed_method) {
                        active[b] = false;
                        y[b] = 0.;
                        snow_rates();
                        continue;
                    }
                    std::vector<S> before(y.size()), after(y.size());
                    rhs(y,before);
                    const auto slopes = y[b].slope;
                    active[b] = false;
                    y[b] = 0.;
                    snow_rates();
                    rhs(y,after);
                    for (std::size_t j = 0; j < y.size(); ++j) {
                        const double jump = primal(before[j])-primal(after[j
                            ]);
                        for (std::size_t k = 0; k < parameter_count; ++k)
                            y[j].slope[k] -= jump*slopes[k]/primal(before[b]
                                );
                    }
                    y[b] = 0.;
                } else {
                    active[b] = false;
                    y[b] = 0.;
                    snow_rates();
                }
            }
            if (dt[i]-time < 1e-14)
                break;
        }
        const double limit = std::max(1e-7,100*atol);
        for (int j = 0; j < (pilot ? 6 : ns); ++j)
            if (!std::isfinite(primal(y[j])) || primal(y[j]) < -limit)
                throw std::runtime_error("Invalid CaRT storage");
        if (primal(y[5]) > primal(c)+limit)
            throw std::runtime_error("CaRT soil exceeds capacity");
    };
    auto pilot = initialize(true,0.);
    S recharge = 0;
    double next_step = .001;
    // The pilot only supplies recharge over the training mask.
    std::size_t pilot_end = n;
    while (pilot_end > 0 && !f[4*(pilot_end-1)+3])
        --pilot_end;
    if (!continuation)
        for (std::size_t i = 0; i < pilot_end; ++i) {
        const S before = pilot[6];
        advance(pilot,i,true,0.,next_step);
        if (f[4*i+3]) {
            training_days += dt[i];
            recharge += pilot[6]-before;
        }
    }
    if (!continuation && training_days <= 0.)
        throw std::invalid_argument(
        "Empty CaRT training mask");
    const S gbar = continuation ? S(continuation->reference) : maximum(
        recharge/training_days,1e-6);
    auto y = initialize(false,gbar);
    const S aquifer_scale = gbar*tau*tau;
#ifdef CART_WATER_TRACKING
    std::vector<double> tracking_weights(ns,1.);
    if(tracking) {
        auto& weights=tracking_weights;
        for(int b=0;b<5;++b)
            weights[b]=a[b]
            ;
        water_tracking::OdeLedger<S>::initialize(y,ns,ns+5,weights);
    }
#endif
    if (continuation) {
        y.assign(continuation->state.begin(), continuation->state.end());
        next_step = continuation->next_step;
    } else
        next_step = .001;
    const auto ledger = [&] {
        double storage = 0.;
        for (int b = 0; b < 5; ++b)
            storage += a[b]*primal(y[b]);
        for (int k = 5; k < ns; ++k)
            storage += primal(y[k]);
        return storage-primal(y[ns+3]-y[ns+1]-y[ns+2]-y[ns]);
    };
    for (std::size_t i = continuation ? continuation->begin : 0; i < n;
        ++i) {
        if constexpr (std::is_same_v<S,Tangent>) {
            if (i == cutoff) {
                std::array<double,parameter_count> scalar_params;
                for (std::size_t k=0; k<parameter_count; ++k)
                    scalar_params[k] = primal(p[k]);
                PrimalContinuation tail{i, primal_values(y), primal(gbar),
                    0., next_step};
                // Tail rows are placeholders, not sensitivities.
                if (jac)
                    std::fill_n(jac+i*parameter_count,(n-i)*
                    parameter_count,0.);
                const int method = tail_settings ? tail_settings->solver :
                    solver;
                const double rel = tail_settings ? tail_settings->rtol :
                    rtol;
                const double abs = tail_settings ? tail_settings->atol :
                    atol;
                if (method != solver)
                    tail.next_step = .001;
                run_cart(n,f,z,a,scalar_params.data(),dt,initial,m,rel,abs,
                         method,q,nullptr,balance,full_sensitivities,&tail);
                return;
            }
        }
        const S before = y[ns];
        const double old_ledger = balance ? ledger() : 0.;
#ifdef CART_WATER_TRACKING
        auto tracked_before=tracking ? y : std::vector<S>{};
#endif
        advance(y,i,false,aquifer_scale,next_step);
#ifdef CART_WATER_TRACKING
        if(tracking)
            water_tracking::OdeLedger<S>::emit(i,tracked_before,y,
            ns,ns+5,tracking_weights);
#endif
        const S flow = y[ns]-before;
        q[i] = primal(flow);
        if constexpr (std::is_same_v<S,Tangent>)
            std::copy(flow.slope.begin(),flow.slope.end(),jac+
                parameter_count*i);
        if (balance)
            balance[i] = ledger()-old_ledger;
    }
}
} // namespace cartplus::continuous

extern "C" __declspec(dllexport) int cart_parameter_count() { return
    cartplus::parameter_count;
}

/**
 * cart_continuous_run: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 10 CaRT calibration coordinates, including logarithmic entries.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * rtol : Positive relative integration-error tolerance (-).
 * atol : Positive absolute integration-error tolerance for augmented
 * states.
 * solver : Integration method or solver-control object.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cart_continuous_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    double rtol, double atol, int solver, double* q, double* jac,
    double* balance) {
    try {
        using namespace cartplus;
        if (jac) {
            std::array<Tangent,parameter_count> params;
            for (std::size_t k = 0; k < params.size(); ++k) {
                params[k] = p[k];
                params[k].slope[k] = 1.;
            }
            continuous::run_cart(n,f,z,a,params.data(),dt,initial,m,rtol,
                atol,
                                 solver,q,jac,balance);
        } else {
            continuous::run_cart(n,f,z,a,p,dt,initial,m,rtol,atol,
                                 solver,q,jac,balance);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

/**
 * cart_configured_run: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 10 CaRT calibration coordinates, including logarithmic entries.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * rtol : Positive relative integration-error tolerance (-).
 * atol : Positive absolute integration-error tolerance for augmented
 * states.
 * solver : Integration method or solver-control object.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * max_step : Maximum/fixed solver step (days), or None for backend default.
 * min_step : Nonnegative lower solver-step bound (days).
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cart_configured_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    double rtol, double atol, int solver, double* q, double* jac,
    double* balance, double max_step, double min_step) {
    try {
        cartplus::continuous::StepLimits limits(max_step,min_step);
        return cart_continuous_run(n,f,z,a,p,dt,initial,m,rtol,atol,solver,q
            ,jac,balance);
    } catch (...) {
        return 1;
    }
}

#ifdef CART_WATER_TRACKING
/**
 * cart_tracking_ode: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 10 CaRT calibration coordinates, including logarithmic entries.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * rtol : Positive relative integration-error tolerance (-).
 * atol : Positive absolute integration-error tolerance for augmented
 * states.
 * solver : Integration method or solver-control object.
 * q : Discharge or flux values (mm per observation interval).
 * trace : Trace used by this numerical operator.
 * max_step : Maximum/fixed solver step (days), or None for backend default.
 * min_step : Nonnegative lower solver-step bound (days).
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cart_tracking_ode(
    std::size_t n,const double* f,const double* z,const double* a,const
        double* p,
    const double* dt,const double* initial,int m,double rtol,double atol,int
        solver,
    double* q,double* trace,double max_step,double min_step) {
    try {
        water_tracking::OdeScope scope(trace);
        cartplus::continuous::StepLimits limits(max_step,min_step);
        cartplus::continuous::run_cart(n,f,z,a,p,dt,initial,m,rtol,atol,
            solver,q,nullptr,nullptr);
        return 0;
    } catch (const std::exception& e) {
        water_tracking::error=e.what();
        return 1;
        }
      catch (...) {
          water_tracking::error="Unknown tracking failure";
      return 1
          ;
          }
}
/**
 * water_tracking_error: Return the last native water-tracking error
 * message.
 *
 * INPUT ARGUMENTS:
 * None.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
extern "C" __declspec(dllexport) const char* water_tracking_error() {return
    water_tracking::error.c_str();
    }
#endif

// Preserve the legacy ABI: only callers explicitly requesting training-only
// Jacobians may discard the sensitivity states after the training prefix.
extern "C" __declspec(dllexport) int cart_configured_training_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    double rtol, double atol, int solver, double* q, double* jac,
    double* balance, double max_step, double min_step,
    int tail_solver, double tail_rtol, double tail_atol) {
    try {
        using namespace cartplus;
        using namespace cartplus::continuous;
        StepLimits limits(max_step,min_step);
        if (!jac)
            return cart_continuous_run(n,f,z,a,p,dt,initial,m,rtol,
            atol,solver,q,jac,balance);
        const auto cutoff = last_training_end(n,f);
        if (!cutoff)
            return 1;
        std::array<Tangent,parameter_count> params;
        for (std::size_t k=0; k<params.size(); ++k) {
            params[k] = p[k];
            params[k].slope[k] = 1.;
        }
        if (!(tail_rtol > 0.) || !(tail_atol > 0.) ||
            !std::isfinite(tail_rtol) || !std::isfinite(tail_atol)) return
                1;
        PrimalTailSettings settings{tail_solver,tail_rtol,tail_atol};
        run_cart(n,f,z,a,params.data(),dt,initial,m,rtol,atol,
                 solver,q,jac,balance,cutoff,nullptr,&settings);
        return 0;
    } catch (...) {
        return 1;
    }
}

#ifdef CART_PROFILE_RHS
extern "C" __declspec(dllexport) void cart_profile_reset() {
    cartplus::continuous::rhs_calls = 0;
    cartplus::continuous::rhs_seconds = 0.;
}
extern "C" __declspec(dllexport) void cart_profile_read(double* result) {
    result[0] = static_cast<double>(cartplus::continuous::rhs_calls);
    result[1] = cartplus::continuous::rhs_seconds;
}
#endif
