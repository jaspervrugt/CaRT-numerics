// ========================================================================
// SAGEhydrology | Model source
// File: Native/models/CaRTPlus/cartplus_continuous.cpp
//
// CaRT / CaRT+ numerical model and supporting routines.
//
// SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
// Upstream model: Xia (2026). Preserve the adjacent license notices.
// ========================================================================

// Fully coupled CaRT+ reference, with the same rate laws as the Python
// port.
#include "cartplus_catchment.hpp"
#include "cartplus_runge_kutta.hpp"

#ifdef CART_WATER_TRACKING
#include "../../../Private/Tracking/cart/water_tracking_ode.hpp"
#endif

#ifdef CART_ANALYTIC_MODEL
#include "cart_analytic_routing.hpp"
#endif

namespace cartplus::continuous {

/**
 * excess_rate: Evaluate smooth infiltration-excess runoff.
 *
 * INPUT ARGUMENTS:
 * water : Available water or store depth (mm).
 * capacity : Store or infiltration capacity in this operator.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
template<class S>
S excess_rate(S water, S capacity) {
    const S x = water/capacity;
    if (x < .001)
        return capacity*(x*x/2.-pow(x,3.)/6.+pow(x,4.)/24.-pow(x,5.)/120.);
    return water+capacity*expm1(-x);
}

/**
 * production: Evaluate production-store runoff, evaporation, and recharge.
 *
 * INPUT ARGUMENTS:
 * store : Current water store (mm).
 * rain : Liquid input depth/rate on this operator time base.
 * pet : Potential evaporation depth/rate on this operator time base.
 * cap : Store capacity (mm).
 * shape : Dimensionless storage/infiltration shape parameter.
 * perc : Percolation coefficient in the model parameterization.
 * net : Whether to remove interception before the production update.
 * transition : Transition used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
template<class S>
std::array<S,3> production(S store, S rain, S pet, S cap, S shape, S perc,
                           bool net, double transition) {
    const S wet = bounded(store/cap,0.,1.);
    const S deficit = 1.-wet;
    const S intercept = net ? minimum(rain,pet) : S(0);
    const S nu = shape/(1.+shape);
    const S retain = deficit < transition
        ? deficit/transition*exp(nu*std::log(transition))
        : exp(nu*log(deficit));
    return {(rain-intercept)*(1.-retain),
        intercept+(pet-intercept)*(1.-deficit*deficit),
        .25*maximum(store,0.)*log1p(perc*pow(wet,4.))};
}

#ifdef CART_PRECOMPUTE_EXACT
template<class S>
struct ProductionShape {
    S nu;
    S transition_weight;
    ProductionShape(const S& shape,double transition)
        : nu(shape/(1.+shape)),
          transition_weight(exp(nu*std::log(transition))) {}
};

template<class S>
std::array<S,3> production_cached(S store,S rain,S pet,S cap,
    const ProductionShape<S>& shape,S perc,bool net,double transition) {
    const S wet = bounded(store/cap,0.,1.);
    const S deficit = 1.-wet;
    const S intercept = net ? minimum(rain,pet) : S(0);
    const S retain = deficit < transition
        ? deficit/transition*shape.transition_weight
        : exp(shape.nu*log(deficit));
    return {(rain-intercept)*(1.-retain),
        intercept+(pet-intercept)*(1.-deficit*deficit),
        .25*maximum(store,0.)*log1p(perc*pow(wet,4.))};
}
#endif

/**
 * zone: Evaluate near-stream runoff, evaporation, and drainage.
 *
 * INPUT ARGUMENTS:
 * store : Current water store (mm).
 * rain : Liquid input depth/rate on this operator time base.
 * pet : Potential evaporation depth/rate on this operator time base.
 * cap : Store capacity (mm).
 * days : Residence time (days).
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
template<class S>
std::array<S,3> zone(S store, S rain, S pet, S cap, S days) {
    const S wet = bounded(store/cap,0.,1.);
    const S intercept = minimum(rain,pet);
    return {(rain-intercept)*wet*wet,
        intercept+(pet-intercept)*wet*(2.-wet), maximum(store,0.)/days};
}

/**
 * sigmoid: Evaluate the dimensionless logistic response.
 *
 * INPUT ARGUMENTS:
 * x : Numerical operand; scalar, vector, or forward-mode scalar.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
template<class S>
S sigmoid(S x) {
    if (!(x < S(0))) return 1./(1.+exp(-x));
    const S e = exp(x);
    return e/(1.+e);
}

struct Rk2Mesh {
    std::vector<double> steps;
    std::vector<std::size_t> interval_ends;
    double rejected[2]{};
};

/**
 * simulate: Simulate model fluxes and optional discharge sensitivities.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * area : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * solver : Integration method or solver-control object.
 * record : Optional collector of accepted integration steps.
 * replay : Optional accepted-step sequence to replay.
 * stats : Optional integration-count and diagnostic output buffer.
 *
 * OUTPUT ARGUMENTS:
 * No return value; updates referenced states and output buffers.
 */
template<class S>
void simulate(std::size_t n, const double* f, const double* z,
              const double* area, const S* p, const double* durations,
              const double* initial, int m, const double* opt,
              double* q, double* jac, double* balance, int solver,
              Rk2Mesh* record = nullptr, const Rk2Mesh* replay = nullptr,
                  double* stats = nullptr, std::size_t cutoff =
                      full_sensitivities,
                  const PrimalContinuation* continuation = nullptr,
                  const PrimalTailSettings* tail_settings = nullptr) {
    const int ns = 14+3*m;
    int main_size=ns+7;
#ifdef CART_WATER_TRACKING
    const bool tracking=water_tracking::ode_output != nullptr;
    if(tracking) main_size=water_tracking::OdeLedger<S>::size(ns,ns+7);
#else
    constexpr bool tracking=false;
#endif
    const auto eta9 = exits(m,false), eta1 = exits(m,true);
    const S lambda = m/p[33], upland = 1.-p[13];
    const RoutingRelease<S> route_release(lambda);
    const double availability = opt[3], transition = opt[4];
#ifdef CART_PRECOMPUTE_EXACT
    const ProductionShape<S> soil_shape(p[10],transition);
    const ProductionShape<S> dep_shape(p[17],transition);
    const S connectivity_span = 1.-p[27];
#endif
#ifdef CART_CACHE_CONSTANTS
    const S inverse_surface_time = 1./p[7], inverse_vegetation_time = 1./p[
        24];
#endif
    double train_days = 0, rainfall = 0, elevation = 0;
    double time = 0, year = 0;
    S veg0 = 0;
    std::vector<S> vegetation(n);
    for (int b = 0; b < 5; ++b) elevation += area[b]*z[b];
    for (std::size_t i = 0; i < n; ++i) {
        const double dt = durations[i];
        if (f[4*i+3]) {
            train_days += dt;
            rainfall += f[4*i];
        }
        vegetation[i] = sigmoid((f[4*i+1]-p[22])/p[23]);
        const double w = std::min(dt,std::max(365.-time,0.));
        veg0 += w*vegetation[i];
        year += w;
        time += dt;
    }
    if (train_days <= 0) throw std::invalid_argument("Empty training mask");
#if defined(CART24_ODE) || defined(CART27_ODE)
#ifdef CART27_ODE
    const int intervals_per_day = static_cast<int>(std::lround(1./
        durations[0]));
    const int ground_time_slot = 12;
#else
    const int intervals_per_day = 1;
    const int ground_time_slot = 26;
#endif
    const std::size_t days = n / intervals_per_day;
    double mean_temp = 0.;
    for (std::size_t i = 0; i < days; ++i) {
        const auto row = 4*i*intervals_per_day;
        if (f[row+3]) mean_temp += f[row+1] / train_days;
    }
    std::vector<double> ground(days, mean_temp);
    std::vector<double> ground_derivative;
    if constexpr (std::is_same_v<S,Tangent>)
        ground_derivative.resize(days);
    double previous = 0., previous_derivative = 0.;
    const double tg = primal(p[ground_time_slot]);
    for (std::size_t lag = 1; lag <= std::min<std::size_t>(days,365);
        ++lag) {
        const double value = std::erfc(std::sqrt(tg/lag));
        const double weight = value-previous;
        double derivative = 0.;
        if constexpr (std::is_same_v<S,Tangent>)
            derivative = -std::exp(-tg/lag)/std::sqrt(std::acos(-1.)*tg*
                lag);
        const double derivative_weight = derivative-previous_derivative;
        for (std::size_t i = lag-1; i < days; ++i) {
            const double anomaly = f[4*(i-lag+1)*intervals_per_day+1]-
                mean_temp;
            ground[i] += weight*anomaly;
            if constexpr (std::is_same_v<S,Tangent>)
                ground_derivative[i] += derivative_weight*anomaly;
        }
        previous = value;
        previous_derivative = derivative;
    }
#endif
#ifdef CART24_ODE
    bool selecting_flow_scale = false;
    constexpr int slow_flow_index = 13;
    const bool compact_slow = !record && !replay &&
        (solver <= 2 || solver >= 9);
    const int slow_accumulator = compact_slow ? slow_flow_index : ns+6;
    Rk2Workspace<S> slow_work(solver == 1 && compact_slow ?
        slow_flow_index+1 : 0);
    S flow_scale = 1.;
#endif
    const double mean_rain = std::max(rainfall/train_days,.1);
    const auto initialize = [&](bool pilot, S reference) {
        std::vector<S> y(pilot ? 13 : ns+7);
        if (initial) {
            std::copy(initial,initial+(pilot ? 12 : ns),y.begin());
        } else {
            y[5]=.5*p[6];
            y[6]=.7*p[8];
            y[7]=.3*p[14];
            y[9]=.5*p[16];
            y[11]=veg0/year;
#ifndef CART24_ODE
            y[8]=.3*p[25];
            y[10]=mean_rain;
#endif
            if (!pilot) { y[12]=reference;
            y[13]=.5*p[34];
            }
        }
        return y;
    };
    const auto storage = [&](const std::vector<S>& y) {
        double value = primal(y[5]+upland*y[6]+p[13]*y[7]+y[9]+y[12]+y[13]);
        for (int b = 0; b < 5; ++b) value += area[b]*primal(y[b]);
        for (int k = 14; k < ns; ++k) value += primal(y[k]);
        return value;
    };
    double next_step = .001;
    const bool exact_vegetation = solver == 4;
    #ifdef CART_ANALYTIC_MODEL
    const bool analytic_routing = solver == 1 || solver == 5;
    AnalyticCascade<S> exact_route(lambda,2*m);
#else
    const bool analytic_routing = solver == 5;
#endif
    const bool analytic_quick = solver == 8;
    std::vector<S> routing_terms(analytic_routing ? 2*m : 0);
    struct QuickStage { S coefficient, release;
    };
    struct RoutingStage {
        S inlet, bypass, connectivity, groundwater, near_release;
    };
    Rk2Workspace<S> pilot_work(solver == 1 || solver >= 3 ? 13 : 0);
    Rk2Workspace<S> full_work(solver == 1 || solver >= 3 ? main_size : 0);
    std::size_t mesh_interval = 0, mesh_step = 0;
    const double state_floor = -std::max(1e-7,100*opt[1]);
    // Apply step admissibility to an independent scalar DOP853 prediction.
    // This leaves the verified tangent and training-tail paths unchanged.
    const bool guard_prediction = std::is_same_v<S,double>
        && solver == 0 && !continuation;
    const std::vector<double> pilot_floor(guard_prediction ? 12 : 0,
                                          state_floor);
    const std::vector<double> main_floor(guard_prediction ? ns : 0,
                                         state_floor);
    // The scalar continuation inherits the accepted RK2 state. A tighter
    // tail tolerance must not reject an inherited, tiny negative store.
    // Keep the exact state and ledger; allow only the inherited deficit,
    // tightening its bound as the store recovers. No clipping or reset.
    std::vector<double> continuation_floor;
    if (continuation) {
        continuation_floor.resize(ns,state_floor);
        for (int j = 0; j < ns; ++j)
            continuation_floor[j] = std::min(state_floor,
                                             continuation->state[j]);
    }
    const auto advance = [&](std::vector<S>& y, std::size_t i,
                             bool pilot, S reference) {
        const double dt = durations[i], precip = f[4*i]/dt;
        const double temp = f[4*i+1], pet = f[4*i+2]/dt;
        std::array<S,5> snowfall{}, melt_demand{};
        double liquid_rain = 0, cold_area = 0;
        for (int b = 0; b < 5; ++b) {
            const S warm = temp-p[5]*((z[b]-elevation)/1000.)-p[0];
            if (warm < 0.) {
                snowfall[b] = p[2]*precip;
                cold_area += area[b];
            } else {
                melt_demand[b] = p[1]*warm+p[4]*pet;
                liquid_rain += area[b]*precip;
            }
        }
        const S effective = precip+(p[2]-1.)*precip*cold_area;
        const S sub_demand = p[3]*pet;
#if defined(CART24_ODE) || defined(CART27_ODE)
        const auto day = i / intervals_per_day;
        S ground_temp = ground[day];
        if constexpr (std::is_same_v<S,Tangent>)
            ground_temp = Tangent::chain(ground[day],p[ground_time_slot],
                ground_derivative[day]);
        const S tk = maximum(ground_temp,0.)+273.15;
#else
        const double tk = std::max(temp,0.)+273.15;
#endif
        const S thermal = -std::log(10.)*247.8*(1./(tk-140.)-1./153.15)
            -p[39]*sigmoid((p[37]-temp)/p[38]);
#ifdef CART_PRECOMPUTE_EXACT
        const S gw_scale = reference*p[19];
#endif
        const auto downstream = [&](const S& storage, const RoutingStage&
            stage,
                                     const S& u9, const S& u1, std::vector<S
                                >& out,
                                     QuickStage* quick_stage = nullptr) {
            const S quick = maximum(storage,0.);
            const S exchange = p[35]*pow(quick/p[34],3.5);
            S ir = u9+.9*(p[36]+exchange);
            if (quick <= 0.) ir = maximum(ir,0.);
            const S qb = maximum(u1+.1*(p[36]+exchange),0.);
            const S modulation = log(maximum(stage.connectivity,1e-12))+
                thermal
                +p[40]*log(maximum(quick,1e-3)/p[34]);
            const S qr = .25*quick*pow(quick/p[34],4.)*exp(6.*tanh(
                modulation/6.));
            if (quick_stage)
                *quick_stage = {.25*exp(6.*tanh(modulation/6.))/pow(p[34],4.
                    ),qr};
            const S preloss = qr+qb+stage.near_release+stage.groundwater;
            const S reported = excess_rate(preloss,p[41]);
            out[13]=ir-qr;
            out[ns]=reported;
            out[ns+2]=ir+qb-u9-u1;
            out[ns+5]=preloss-reported;
            out[ns+6]=preloss;
        };
        const auto rhs = [&](const std::vector<S>& x, std::vector<S>& out,
                             RoutingStage* routing = nullptr, QuickStage*
                                quick_stage = nullptr, const S* releases =
                                    nullptr,
            std::array<std::array<S,4>,2>* tagged_in = nullptr,
            const std::array<std::array<S,4>,2>* tagged_out = nullptr) {
#ifdef CART_PROFILE_RHS
            RhsProfileScope profile;
#endif
            S liquid = liquid_rain, snow_et = 0;
            for (int b = 0; b < 5; ++b) {
                const S available = maximum(x[b],0.)/availability;
                const S sub = minimum(sub_demand,available);
                const S melt = minimum(maximum(available-sub,0.),melt_demand
                    [b]);
                out[b] = snowfall[b]-sub-melt;
                liquid += area[b]*melt;
                snow_et += area[b]*sub;
            }
            const S demand = pet*(1.-p[21]*(1.-bounded(x[11],0.,1.)));
            const S eh = minimum(demand,maximum(x[5],0.)/availability);
#ifdef CART_CACHE_CONSTANTS
            const S qh = maximum(x[5],0.)*inverse_surface_time;
#else
            const S qh = maximum(x[5],0.)/p[7];
#endif
            const S fh = qh+maximum(liquid-eh-qh,0.)
                *bounded((x[5]/p[6]-(1.-transition))/transition,0.,1.);
            const S ep = maximum(demand-eh,0.);
#if defined(CART24_ODE) || defined(CART27_ODE)
            const S capacity = p[11];
#else
            const S capacity = maximum(
                p[11]*exp(-p[12]*maximum(x[10],0.)/mean_rain),
                std::max(opt[2],1e-12));
#endif
            const S qx = excess_rate(maximum(fh-ep,0.),capacity);
            const S ps = fh-qx;
#ifdef CART_PRECOMPUTE_EXACT
            const auto soil = production_cached(x[6],ps,ep,p[8],
                                               soil_shape,p[9],true,
                                                   transition);
#else
            const auto soil = production(x[6],ps,ep,p[8],p[10],p[9],true,
                transition);
#endif
            const auto near = zone(x[7],ps,ep,p[14],p[15]);
#ifndef CART24_ODE
            const auto wet = zone(x[8],ps,ep,p[25],p[26]);
#endif
            const S ez = upland*soil[1]+p[13]*near[1];
            const S fast = qx+upland*soil[0]+p[13]*near[0];
#ifdef CART_PRECOMPUTE_EXACT
            const auto dep = production_cached(x[9],fast,maximum(ep-ez,0.),
                                               p[16],dep_shape,p[18],
                                                   false,transition);
#else
            const auto dep = production(x[9],fast,maximum(ep-ez,0.),
                                        p[16],p[17],p[18],false,transition);
#endif
            const S recharge = upland*soil[2]+dep[2];
            out[5]=liquid-eh-fh;
            out[6]=ps-soil[0]-soil[1]-soil[2];
            out[7]=ps-near[0]-near[1]-near[2];
            out[9]=fast-dep[0]-dep[1]-dep[2];
#ifdef CART24_ODE
            out[8]=0.;
            out[10]=0.;
#elif defined(CART27_ODE)
            out[8]=ps-wet[0]-wet[1]-wet[2];
            out[10]=0.;
#else
            out[8]=ps-wet[0]-wet[1]-wet[2];
            out[10]=(fh-x[10])/3.;
#endif
#ifdef CART_CACHE_CONSTANTS
            out[11]=exact_vegetation ? S(0) : (vegetation[i]-x[11])*
                inverse_vegetation_time;
#else
            out[11]=exact_vegetation ? S(0) : (vegetation[i]-x[11])/p[24];
#endif
            if (pilot) { out[12]=recharge;
            return;
            }
            const S gw = maximum(x[12],0.);
#ifdef CART_PRECOMPUTE_EXACT
            const S qg = gw*gw/gw_scale;
#else
            const S qg = gw*gw/(reference*p[19]);
#endif
            const S eg = p[20]*gw*maximum(ep-ez-dep[1],0.)/(gw+reference);
#ifdef CART24_ODE
            const S slow = qg+p[13]*near[2];
            out[12]=recharge-qg-eg;
            if (selecting_flow_scale) {
                out[slow_accumulator]=slow;
                return;
            }
            const S c = maximum(pow(bounded(slow/flow_scale,1e-6,1.),.27),
                p[27]);
#elif defined(CART27_ODE)
#ifdef CART_PRECOMPUTE_EXACT
            const S c = p[27]+connectivity_span*sigmoid((x[8]/p[25]-p[28]
                +p[30]*bounded(x[6]/p[8],0.,1.))/p[29]);
#else
            const S c = p[27]+(1.-p[27])*sigmoid((x[8]/p[25]-p[28]
                +p[30]*bounded(x[6]/p[8],0.,1.))/p[29]);
#endif
#else
            const S c = p[27]+(1.-p[27])*sigmoid((x[8]/p[25]-p[28]
                +p[30]*bounded(x[6]/p[8],0.,1.)+p[31]*(gw/reference-1.))/p[
                    29]);
#endif
            const S bypass = p[32]*c*dep[0];
            const RoutingStage stage{dep[0]-bypass,bypass,c,qg,p[13]*near[2]
                };
            out[12]=recharge-qg-eg;
            out[ns+1]=eh+ez+dep[1]+eg+snow_et;
            out[ns+3]=effective;
            out[ns+4]=recharge;
            if (routing) {
                *routing = stage;
                if (!tagged_in) return;
            }
            const auto cascade = [&](int offset, const auto& eta, S incoming
                ) {
                S collected = 0;
                for (std::size_t j = 0; j < eta.size(); ++j) {
                    const S release = route_release(x[offset+j]);
                    out[offset+j] = incoming-release;
                    collected += eta[j]*release;
                    incoming = (1.-eta[j])*release;
                }
                return collected;
            };
            const S u9 = routing ? S(0) : releases ? releases[0] :
                cascade(14,eta9,stage.inlet);
            const S u1 = routing ? S(0) : releases ? releases[1] :
                cascade(14+m,eta1,stage.bypass);
            downstream(x[13],stage,u9,u1,out,quick_stage);
#ifdef CART_WATER_TRACKING
            if(tracking) {
                using namespace water_tracking;
                OdeLedger<S> t(ns,ns+7,x,out);
                Bag<S> liquid=origin<S>(0,S(liquid_rain));
                S melt_total=0;
                for(int b=0;b<5;++b) {
                    const S available=maximum(x[b],0.)/availability;
                    const S sub=minimum(sub_demand,available);
                    const S thaw=minimum(maximum(available-sub,0.),
                        melt_demand[b]);
                    auto incoming=origin<S>(1,S(area[b])*snowfall[b]);
                    t.input(incoming);
                    t.deposit(b,incoming);
                    t.et(t.withdraw(b,S(area[b])*sub,incoming));
                    liquid=add(liquid,t.withdraw(b,S(area[b])*thaw,incoming)
                        );
                    melt_total+=area[b]*thaw;
                }
                t.input(origin<S>(0,S(liquid_rain)));
                t.deposit(5,liquid);
                t.et(t.withdraw(5,eh,liquid));
                auto surface=t.withdraw(5,fh,
                    liquid);
                auto excess=portion(surface,qx), infiltrated=portion(surface
                    ,ps);
                const S interception=minimum(ps,ep);
                auto soil_input=scale(infiltrated,upland);
                t.et(portion(soil_input,upland*interception));
                t.deposit(6,portion(soil_input,upland*(ps-interception-soil[
                    0])));
                auto soil_run=portion(soil_input,upland*soil[0]);
                t.et(t.withdraw(6,upland*(soil[1]-interception)));
                auto recharge_bag=t.withdraw(6,upland*soil[2]);
                auto near_input=scale(infiltrated,p[13]);
                t.et(portion(near_input,p[13]*interception));
                t.deposit(7,portion(near_input,p[13]*(ps-interception-near[0
                    ])));
                auto near_run=portion(near_input,p[13]*near[0]);
                t.et(t.withdraw(7,p[13]*(near[1]-interception)));
                auto near_out=t.withdraw(7,p[13]*near[2]);
                auto fast_bag=add(excess,add(soil_run,near_run));
                auto dep_run=portion(fast_bag,dep[0]);
                t.deposit(9,portion(fast_bag,fast-dep[0]));
                t.et(t.withdraw(9,dep[1]));
                recharge_bag=add(recharge_bag,t.
                    withdraw(9,dep[2]));
                t.deposit(12,recharge_bag);
                t.et(t.withdraw(12,eg));
                auto
                    gw_out=t.withdraw(12,qg);
                if (tagged_in) {
                    (*tagged_in)[0]=portion(dep_run,stage.inlet);
                    (*tagged_in)[1]=portion(dep_run,stage.bypass);
                    return;
                }
                const auto route_labels=[&](int offset,const auto& eta,Bag<S
                    > incoming) {
                    Bag<S> collected{};
                    for(std::size_t j=0;j<eta.size();++j) {
                        t.deposit(offset+j,incoming);
                        auto released=t.withdraw(offset+j,lambda*x[offset+j]
                            ,incoming);
                        collected=add(collected,scale(released,eta[j]));
                        incoming=scale(released,S(1)-eta[j]);
                    }
                    return collected;
                };
                auto main=tagged_out ? (*tagged_out)[0] : route_labels(14,
                    eta9,portion(dep_run,stage.inlet))
                    ;
                auto direct=tagged_out ? (*tagged_out)[1] : route_labels(
                    14+m,eta1,portion(dep_run,stage.
                    bypass));
                const S quick=maximum(x[13],0.);
                const S exchange=p[35]*pow(quick/p[34],3.5);
                S ir=u9+.9*(p[36]+exchange);
                if(quick<=0.) ir=maximum(ir,0.)
                    ;
                const S qb=maximum(u1+.1*(p[36]+exchange),0.);
                const S qr=ir-out[13], preloss=qr+qb+qg+p[13]*near[2];
                auto ext_main=origin<S>(3,S(.9)*p[36]),ext_direct=origin<S>(
                    3,S(.1)*p[36]);
                t.input(add(ext_main,ext_direct));
                main=add(main,ext_main);
                    direct=add(direct,ext_direct);
                t.deposit(13,main);
                t.loss(t.withdraw(13,u9+.9*p[36]-ir,main
                    ));
                t.loss(portion(direct,u1+.1*p[36]-qb));
                auto qr_bag=t.withdraw(13,qr,main),qb_bag=portion(direct,qb)
                    ;
                const S survive=preloss>0. ? out[ns]/preloss : S(0);
                std::array<Bag<S>,4> branches{qr_bag,qb_bag,gw_out,near_out}
                    ;
                for(int path=0;path<4;++path) {
                    t.outlet(path,scale(branches[path],survive));
                    t.loss(scale(branches[path],S(1)-survive));
                }
                t.process(0,melt_total);
                t.process(1,ps);
                t.process(2,qx);
                t.process(3,upland*soil[2]);
                t.process(4,p[13]*near[0]);
                t.process(5,p[13]*near[2]);
                t.process(6,dep[0]);
                t.process(7
                    ,dep[2]);
                t.process(8,stage.inlet);
                t.process(9,stage.bypass);
                t.process(10,qr+qb);
                t.process(11,qg);
            }
#endif
        };
#ifdef CART24_ODE
        if (selecting_flow_scale && compact_slow) {
            // The removed states contributed zero error. Keep the original
            // denominator so the adaptive step controller sees the same
            // norm.
            const auto norm_size = static_cast<std::size_t>(ns+7);
            if (solver == 1)
                integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,slow_work,
                              0,Rk2NoExactUpdate{},Rk2DefaultTrial{},
                                  nullptr,
                              nullptr,nullptr,norm_size);
            else if (solver == 2)
                integrate_rk23(y,rhs,dt,opt[0],opt[1],next_step,
                    slow_flow_index,norm_size);
            else if (solver == 9)
                integrate_rk45(y,rhs,dt,opt[0],opt[1],next_step,norm_size);
            else if (solver == 10 || solver == 11)
                integrate_fixed(y,rhs,dt,solver == 10);
            else
                integrate(y,rhs,dt,opt[0],opt[1],norm_size);
            for (int j = 0; j < slow_flow_index; ++j)
                if (!std::isfinite(primal(y[j])) || primal(y[j]) < -
                    std::max(1e-7,100*opt[1]))
                    throw std::runtime_error(
                        "Invalid CaRT24 slow-flow state");
            return;
        }
#endif
#ifdef CART_WATER_TRACKING
        water_tracking::PositivityScope positive(!pilot && tracking ? ns+7 :
            0,
                                                !pilot && tracking ? ns+7+4*
                                ns : 0);
#endif
        if (replay) {
            const auto stop = replay->interval_ends.at(mesh_interval++);
            replay_rk2(y,rhs,pilot ? pilot_work : full_work,
                       replay->steps.data()+mesh_step,replay->steps.data()+
                           stop);
            mesh_step = stop;
        } else if (record) {
            integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,
                          pilot ? pilot_work : full_work,0,Rk2NoExactUpdate{
                              },
                          Rk2DefaultTrial{},&record->steps,&record->rejected
                              [!pilot]);
            record->interval_ends.push_back(record->steps.size());
        } else if (analytic_routing && !pilot) {
            const auto trial = [&](const std::vector<S>& start, auto& work,
                double h) {
                auto& [first, second, euler, heun] = work;
                RoutingStage at_start, at_end;
                std::array<std::array<S,4>,2> li{},ri{},eo{},ho{};
                rhs(start,first,&at_start,nullptr,nullptr,tracking ? &li :
                    nullptr);
                for (int j = 0; j < 13; ++j)
                    euler[j] = start[j]+h*first[j];
                #ifdef CART_WATER_TRACKING
                if (tracking) for (int j=ns+7;j<ns+7+4*14;++j)
                    euler[j]=start[j]+h*first[j];
#endif
                rhs(euler,second,&at_end,nullptr,nullptr,tracking ? &ri :
                    nullptr);

#ifdef CART_ANALYTIC_MODEL
                exact_route.prepare(h);
                S e9,e1,r9,r1;
                exact_route.advance(start,14,eta9,at_start.inlet,
                    at_end.inlet,euler,heun,e9,r9);
                exact_route.advance(start,14+m,eta1,at_start.bypass,
                    at_end.bypass,euler,heun,e1,r1);
#ifdef CART_WATER_TRACKING
                if (tracking) for (int k=0;k<4;++k) {
                    exact_route.advance(start,ns+7+4*14+k,eta9,li[0][k],
                        ri[0][k],euler,heun,eo[0][k],ho[0][k],4);
                    exact_route.advance(start,ns+7+4*(14+m)+k,eta1,
                        li[1][k],ri[1][k],euler,heun,eo[1][k],ho[1][k],4);
                }
#endif
#else
                const auto route = [&](int offset, const auto& eta, const S&
                    u0,
                                       const S& u1, std::vector<S>& target)
                                {
                    const S volume = .5*h*(u0+u1);
                    S released = volume;
                    const double pieces = std::ceil(h*primal(lambda)/.5);
                    if (!std::isfinite(pieces) || pieces > 100000)
                        throw std::runtime_error(
                            "Analytic CaRT+ routing step too large");
                    const int parts = std::max(1,static_cast<int>(pieces));
                    const double substep = h/parts;
                    const S rate = substep*lambda;
                    const S change = (u1-u0)/parts;
                    for (std::size_t j = 0; j < eta.size(); ++j)
                        target[offset+j] = start[offset+j];
                    for (int part = 0; part < parts; ++part) {
                        const S input = u0+part*change;
                        for (std::size_t j = 0; j < eta.size(); ++j) {
                            const S incoming = j == 0 ? substep*input
                                : (1.-eta[j-1])*rate*target[offset+j-1];
                            routing_terms[j] = incoming-rate*target[offset+j
                                ];
                        }
                        for (std::size_t j = 0; j < eta.size(); ++j) {
                            target[offset+j] += routing_terms[j];
                            released -= routing_terms[j];
                        }
                        // The scaled cascade generator has row norm at most
                        // one.
                        // Sum its exponential action with the linear inlet
                        // term.
                        for (int degree = 2; degree <= 18; ++degree) {
                            const S coefficient = rate/degree;
                            for (std::size_t j = eta.size()-1; j > 0; --j)
                                routing_terms[j] = coefficient*((1.-eta[j-1]
                                )*routing_terms[j-1]-routing_terms[j]);
                            routing_terms[0] = -coefficient*routing_terms[0]
                                ;
                            if (degree == 2) routing_terms[0] += .5*substep*
                                change;
                            for (std::size_t j = 0; j < eta.size(); ++j) {
                                target[offset+j] += routing_terms[j];
                                released -= routing_terms[j];
                            }
                        }
                    }
                    return released/h;
                };

                const S e9 = route(14,eta9,at_start.inlet,at_start.inlet,
                    euler);
                const S e1 = route(14+m,eta1,at_start.bypass,at_start.bypass
                    ,euler);
#endif
#if defined(CART_WATER_TRACKING) && defined(CART_ANALYTIC_MODEL)
                if (tracking) {const S rel[2]={e9,e1};
                rhs(start,first,nullptr,nullptr,rel,nullptr,&eo);
                }
#endif
                downstream(start[13],at_start,e9,e1,first);
                euler[13] = start[13]+h*first[13];
                for (int j = ns; j < ns+7; ++j)
                    euler[j] = start[j]+h*first[j];

#ifndef CART_ANALYTIC_MODEL
                const S r9 = route(14,eta9,at_start.inlet,at_end.inlet,heun)
                    ;
                const S r1 = route(14+m,eta1,at_start.bypass,at_end.bypass,
                    heun);
#endif
                // Use the exact mean cascade releases in both downstream
                // stages.
                // Their trapezoidal integrals then match the cascade water
                // loss.
#if defined(CART_WATER_TRACKING) && defined(CART_ANALYTIC_MODEL)
                if (tracking) {
                    for (int j=ns+7;j<main_size;++j)
                        if (j<ns+7+4*14 || j>=ns+7+4*ns) euler[j]=
                            start[j]+h*first[j];
                    const S rel[2]={r9,r1};
                    rhs(start,first,nullptr,nullptr,rel,nullptr,&ho);
                    auto stage=euler;
                    stage[13]=start[13]+h*first[13];
                    for (int k=0;k<4;++k) stage[ns+7+4*13+k]=start[ns+7+4*
                        13+k]+h*first[ns+7+4*13+k];
                    rhs(stage,second,nullptr,nullptr,rel,nullptr,&ho);
                    for (int j=ns+7;j<main_size;++j) if (j<ns+7+4*14 ||
                        j>=ns+7+4*ns) {
                        heun[j]=start[j];
                        weighted_add(heun[j],.5*h,first[j]);
                        weighted_add(heun[j],.5*h,second[j]);
                    }
                }
#endif
                downstream(start[13],at_start,r9,r1,first);
                downstream(start[13]+h*first[13],at_end,r9,r1,second);
                for (int j = 0; j < ns+7; ++j) {
                    if (j >= 14 && j < ns) continue;
                    heun[j] = start[j];
                    weighted_add(heun[j],.5*h,first[j]);
                    weighted_add(heun[j],.5*h,second[j]);
                }
            };
            integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,full_work,0,
                          Rk2NoExactUpdate{},trial);
        } else if (analytic_quick && !pilot) {
            const auto trial = [&](const std::vector<S>& start, auto& work,
                double h) {
                auto& [first, second, euler, heun] = work;
                QuickStage left, right;
                rhs(start,first,nullptr,&left);
                for (std::size_t j = 0; j < start.size(); ++j) {
                    euler[j] = start[j];
                    weighted_add(euler[j],h,first[j]);
                }
                rhs(euler,second,nullptr,&right);
                for (std::size_t j = 0; j < start.size(); ++j) {
                    heun[j] = start[j];
                    weighted_add(heun[j],.5*h,first[j]);
                    weighted_add(heun[j],.5*h,second[j]);
                }
                // Split the mean non-recession flow around the exact
                // power-law recession.
                const S half_input = .25*h*(first[13]+left.release+second[13
                    ]+right.release);
                const S available = start[13]+half_input;
                if (available < 0.) return;
                const S coefficient = .5*(left.coefficient+right.coefficient
                    );
                const S square = available*available;
                const S release = -available*expm1(-.25*log1p(4.*h*
                    coefficient*square*square));
                if (available-release+half_input < 0.) return;
                const S p0 = first[ns+6]-left.release+release/h;
                const S p1 = second[ns+6]-right.release+release/h;
                const S q0 = excess_rate(p0,p[41]), q1 = excess_rate(p1,p[41
                    ]);
                heun[13] = available-release+half_input;
                heun[ns] = start[ns]+.5*h*(q0+q1);
                heun[ns+5] = start[ns+5]+.5*h*(p0-q0+p1-q1);
                heun[ns+6] = start[ns+6]+.5*h*(p0+p1);
            };
            integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,full_work,0,
                          Rk2NoExactUpdate{},trial,nullptr,stats ? stats+3 :
                              nullptr,
                          stats ? stats+2 : nullptr);
        } else if (exact_vegetation) {
            const auto exact_vegetation_step = [&](const S& start, double h)
                {
                return start + (start-vegetation[i])*expm1(-h/p[24]);
            };
            integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,
                          pilot ? pilot_work : full_work,11,
                              exact_vegetation_step);
        } else if (solver == 1 || (solver >= 3 && solver <= 8)) {
            double* counts = stats ? stats+2*(!pilot) : nullptr;
            integrate_rk2(y,rhs,dt,opt[0],opt[1],next_step,pilot ?
                pilot_work : full_work,
                          0,Rk2NoExactUpdate{},Rk2DefaultTrial{},nullptr,
                          counts ? counts+1 : nullptr,counts);
        } else {
            integrate_segment(y,rhs,dt,opt[0],opt[1],next_step,solver,
                pilot ? 12 : ns, guard_prediction
                ? (pilot ? &pilot_floor : &main_floor) : nullptr);
        }
        for (int j = 0; j < (pilot ? 12 : ns); ++j) {
            const double value = primal(y[j]);
            double floor = state_floor;
            if (continuation) floor = continuation_floor[j];
            // Permit only rounding noise below an inherited deficit.
            const double rounding = floor < state_floor
                ? 64*std::numeric_limits<double>::epsilon()
                    *std::max(1.,std::abs(floor)) : 0.;
            if (!std::isfinite(value) || value < floor-rounding)
                throw std::runtime_error("Invalid coupled CaRT+ state");
            if (continuation)
                continuation_floor[j] = std::max(floor,
                                             std::min(state_floor,value));
        }
    };
    auto pilot = initialize(true,0.);
    S recharge = 0;
    std::size_t pilot_end = n;
#ifndef CART24_ODE
    // The historical DOP853 pilot also visited the unscored suffix. Its
    // post-training recharge is never used; omit it in the explicit split.
    if (solver == 1 || solver >= 7 || cutoff != full_sensitivities)
#endif
        while (pilot_end > 0 && !f[4*(pilot_end-1)+3]) --pilot_end;
    if (!continuation) for (std::size_t i = 0; i < pilot_end; ++i) {
        const S before = pilot[12];
        advance(pilot,i,true,0.);
        if (f[4*i+3]) recharge += pilot[12]-before;
    }
    const S reference = continuation ? S(continuation->reference) :
        maximum(recharge/train_days,1e-6)*p[19];
#ifdef CART24_ODE
    // Estimate the training-only slow-flow scale before routing. Since the
    // routing stores do not feed upstream, this pass can omit their fluxes.
    if (continuation) flow_scale = continuation->flow_scale;
    else {
    auto slow_pilot = initialize(false,reference);
    if (compact_slow) slow_pilot.resize(slow_flow_index+1);
    std::vector<S> training_slow;
    selecting_flow_scale = true;
    next_step = .001;
    for (std::size_t i = 0; i < pilot_end; ++i) {
        slow_pilot[slow_accumulator] = 0.;
        advance(slow_pilot,i,false,reference);
        if (f[4*i+3]) training_slow.push_back(slow_pilot[slow_accumulator]);
    }
    selecting_flow_scale = false;
    const double rank = .9*(training_slow.size()-1);
    const auto lower = training_slow.begin()+static_cast<std::size_t>(rank);
    const auto less = [](const S& lhs, const S& rhs) { return primal(lhs)
        <primal(rhs);
    };
    std::nth_element(training_slow.begin(),lower,training_slow.end(),less);
    const double fraction = rank-std::floor(rank);
    flow_scale = maximum(fraction == 0. ? *lower :
        (1.-fraction)*(*lower)+fraction*(*std::min_element(lower+1,
            training_slow.end(),less)),
        1e-4);
    }
#endif
    auto y = initialize(false,reference);
#ifdef CART_WATER_TRACKING
    std::vector<double> tracking_weights(ns,1.);
    if(tracking) {
        auto& weights=tracking_weights;
        for(int b=0;b<5;++b) weights[b]=area
            [b];
        weights[6]=primal(upland);
        weights[7]=primal(p[13]);
        // Wetness and memories are not water stocks.
        weights[8]=weights[10]=weights[11]=0.;
        water_tracking::OdeLedger<S>::initialize(y,ns,ns+7,weights);
    }
#endif
    if (continuation) {
        y.assign(continuation->state.begin(), continuation->state.end());
        next_step = continuation->next_step;
    } else next_step = .001;
    for (std::size_t i = continuation ? continuation->begin : 0; i < n;
        ++i) {
        if constexpr (std::is_same_v<S,Tangent>) {
            if (i == cutoff) {
                std::array<double,42> scalar_params;
                for (std::size_t k=0; k<42; ++k) scalar_params[k] =
                    primal(p[k]);
                PrimalContinuation tail{i, primal_values(y), primal(
                    reference), 0., next_step};
#ifdef CART24_ODE
                tail.flow_scale = primal(flow_scale);
#endif
                if (jac) std::fill_n(jac+i*parameter_count,(n-i)*
                    parameter_count,0.);
                const int method = tail_settings ? tail_settings->solver :
                    solver;
                std::array<double,5> tail_opt;
                std::copy_n(opt,5,tail_opt.begin());
                if (tail_settings) {
                    tail_opt[0] = tail_settings->rtol;
                    tail_opt[1] = tail_settings->atol;
                }
                if (method != solver) tail.next_step = .001;
                simulate(n,f,z,area,scalar_params.data(),durations,
                    initial,m,tail_opt.data(),
                         q,nullptr,balance,method,nullptr,nullptr,nullptr,
                         full_sensitivities,&tail);
                return;
            }
        }
        const S before = y[ns];
        const double volume = storage(y);
        const auto ledger = [&] { return primal(y[ns+3]+y[ns+2]-y[ns+1]-y[ns
            +5]-y[ns]); };
        const double old_ledger = ledger();
#ifdef CART_WATER_TRACKING
        auto tracked_before=tracking ? y : std::vector<S>{};
#endif
        advance(y,i,false,reference);
#ifdef CART_WATER_TRACKING
        if(tracking) water_tracking::OdeLedger<S>::emit(i,tracked_before,y,
            ns,ns+7,tracking_weights);
#endif
        if (q) q[i] = primal(y[ns])-primal(before);
        if constexpr (std::is_same_v<S,Tangent>)
            if (jac)
                for (std::size_t k = 0; k < parameter_count; ++k)
                    jac[parameter_count*i+k] = y[ns].slope[k]-
                        before.slope[k];
        if (balance) balance[i] = storage(y)-volume-(ledger()-old_ledger);
    }
}
} // namespace cartplus::continuous

/**
 * run_continuous: Dispatch the coupled CaRT+ primal/tangent integrator.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * solver : Integration method or solver-control object.
 * stats : Optional integration-count and diagnostic output buffer.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
static int run_continuous(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance, int solver, double* stats = nullptr,
    bool keep_tangents = false,
    std::size_t cutoff = cartplus::continuous::full_sensitivities,
    const cartplus::continuous::PrimalTailSettings* tail_settings =
        nullptr) {
    try {
        if (stats && solver >= 7) std::fill_n(stats,4,0.);
        cartplus::continuous::Rk2Mesh mesh;
        const bool record = solver == 6 && (jac || stats || keep_tangents);
        if (record) {
            mesh.interval_ends.reserve(2*n);
            cartplus::continuous::simulate(n,f,z,a,p,durations,initial,m,opt
                ,
                                            q,nullptr,balance,solver,&mesh);
            if (stats) {
                stats[0] = static_cast<double>(mesh.interval_ends[n-1]);
                stats[1] = mesh.rejected[0];
                stats[2] = static_cast<double>(mesh.steps.size()-mesh.
                    interval_ends[n-1]);
                stats[3] = mesh.rejected[1];
            }
        }
        if (jac || keep_tangents) {
            std::array<cartplus::Tangent,42> params;
            std::size_t column = 0;
            for (int k = 0; k < 42; ++k) {
                params[k] = p[k];
#ifdef CARTPLUS_CALIBRATED_ONLY
                if (k == 22 || k == 23 || k == 24 || k == 28 ||
                    k == 29 || k == 37 || k == 38) continue;
#endif
                params[k].slope[column++] = seed[k];
            }
            cartplus::continuous::simulate(n,f,z,a,params.data(),durations,
                                            initial,m,opt,record ? nullptr :
                                q,jac,
                                            record ? nullptr : balance,
                                solver,nullptr,
                                            record ? &mesh : nullptr,solver
                                >= 7 ? stats : nullptr,cutoff,nullptr,
                                    tail_settings);
        } else if (!record) {
            cartplus::continuous::simulate(n,f,z,a,p,durations,initial,m,opt
                ,
                                            q,jac,balance,solver,nullptr,
                                nullptr,
                                            solver >= 7 ? stats : nullptr);
        }
        return 0;
    } catch (...) { return 1;
    }
}

/**
 * cartplus_continuous_run: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,0);
}

/**
 * cartplus_continuous_rk2_run: Native model entry point for interval fluxes
 * and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_rk2_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,1);
}

/**
 * cartplus_continuous_rk23_run: Native model entry point for interval
 * fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_rk23_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,2);
}

/**
 * cartplus_continuous_rk2_workspace_run: Native model entry point for
 * interval fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_rk2_workspace_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,3);
}

/**
 * cartplus_continuous_rk2_exact_vegetation_run: Native model entry point
 * for interval fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int
    cartplus_continuous_rk2_exact_vegetation_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,4);
}

/**
 * cartplus_continuous_rk2_analytic_routing_run: Native model entry point
 * for interval fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int
    cartplus_continuous_rk2_analytic_routing_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,5);
}

/**
 * cartplus_continuous_rk2_replay_run: Native model entry point for interval
 * fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * stats : Optional integration-count and diagnostic output buffer.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_rk2_replay_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance, double* stats) {
    if (!n) return 1;
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,6,stats);
}

/**
 * cartplus_continuous_rk2_optimized_run: Native model entry point for
 * interval fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * stats : Optional integration-count and diagnostic output buffer.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_continuous_rk2_optimized_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance, double* stats) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,7,stats);
}

/**
 * cartplus_continuous_rk2_analytic_quick_run: Native model entry point for
 * interval fluxes and requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * durations : Positive observation interval durations (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * stats : Optional integration-count and diagnostic output buffer.
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int
    cartplus_continuous_rk2_analytic_quick_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* durations, const double* initial,
    int m, const double* opt, const double* seed, double* q, double* jac,
    double* balance, double* stats) {
    return run_continuous(n,f,z,a,p,durations,initial,m,opt,seed,q,jac,
        balance,8,stats);
}

/**
 * cartplus_configured_run: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
 * seed : Primal-to-parameter derivative seed vector.
 * q : Discharge or flux values (mm per observation interval).
 * jac : Discharge Jacobian in the selected parameter coordinates.
 * balance : Balance used by this numerical operator.
 * solver : Integration method or solver-control object.
 * max_step : Maximum/fixed solver step (days), or None for backend default.
 * min_step : Nonnegative lower solver-step bound (days).
 *
 * OUTPUT ARGUMENTS:
 * Status code (0 success, nonzero failure); supplied output buffers are
 * filled in observation order.
 */
extern "C" __declspec(dllexport) int cartplus_configured_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    const double* opt, const double* seed, double* q, double* jac,
    double* balance, int solver, double max_step, double min_step) {
    try {
        cartplus::continuous::StepLimits limits(max_step,min_step);
        return run_continuous(n,f,z,a,p,dt,initial,m,opt,seed,q,jac,balance,
            solver);
    } catch (...) { return 1;
    }
}

// Advance the same augmented state used by training, with discharge as
// the only required output. The adaptive error norm still sees tangents.
extern "C" __declspec(dllexport) int cartplus_configured_predict(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    const double* opt, const double* seed, double* q, double* jac,
    double* balance, int solver, double max_step, double min_step) {
    try {
        cartplus::continuous::StepLimits limits(max_step,min_step);
        return run_continuous(n,f,z,a,p,dt,initial,m,opt,seed,q,jac,balance,
            solver,nullptr,true);
    } catch (...) { return 1;
    }
}

#ifdef CART_WATER_TRACKING
/**
 * cartplus_tracking_ode: Native model entry point for interval fluxes and
 * requested derivatives.
 *
 * INPUT ARGUMENTS:
 * n : Number of intervals or state entries in this helper.
 * f : Forcing [P, T, PET, training] in the caller layout.
 * z : Five elevation-band heights (m).
 * a : Five nonnegative band fractions, summing to one.
 * p : 42 physical CaRT+ parameters in native order.
 * dt : Integration or observation interval duration (days).
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * m : Positive routing refinement: stages per X4 time base.
 * opt : Native numerical-option array in the wrapper order.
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
extern "C" __declspec(dllexport) int cartplus_tracking_ode(
    std::size_t n,const double* f,const double* z,const double* a,const
        double* p,
    const double* dt,const double* initial,int m,const double* opt,int
        solver,
    double* q,double* trace,double max_step,double min_step) {
    try {
        water_tracking::OdeScope scope(trace);
        cartplus::continuous::StepLimits limits(max_step,min_step);
        cartplus::continuous::simulate(n,f,z,a,p,dt,initial,m,opt,q,nullptr,
            nullptr,solver);
        return 0;
    } catch (const std::exception& e) {water_tracking::error=e.what();
        return 1;
        }
      catch (...) {water_tracking::error="Unknown tracking failure";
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

extern "C" __declspec(dllexport) int cartplus_configured_training_run(
    std::size_t n, const double* f, const double* z, const double* a,
    const double* p, const double* dt, const double* initial, int m,
    const double* opt, const double* seed, double* q, double* jac,
    double* balance, int solver, double max_step, double min_step,
    int tail_solver, double tail_rtol, double tail_atol) {
    try {
        using namespace cartplus::continuous;
        StepLimits limits(max_step,min_step);
        // No mesh replay or instrumented experimental solvers in this ABI.
        if (solver != 0 && solver != 1 && solver != 2 &&
            solver != 9 && solver != 10 && solver != 11) return 1;
        const auto cutoff = last_training_end(n,f);
        if (!cutoff) return 1;
        if (!(tail_rtol > 0.) || !(tail_atol > 0.) ||
            !std::isfinite(tail_rtol) || !std::isfinite(tail_atol)) return
                1;
        if (tail_solver != 0 && tail_solver != 1 && tail_solver != 2 &&
            tail_solver != 9 && tail_solver != 10 && tail_solver != 11)
                return 1;
        PrimalTailSettings settings{tail_solver,tail_rtol,tail_atol};
        return run_continuous(n,f,z,a,p,dt,initial,m,opt,seed,q,jac,balance,
                              solver,nullptr,false,cutoff,&settings);
    } catch (...) { return 1;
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
