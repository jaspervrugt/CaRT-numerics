// Shared uniform daily/hourly solver. Compile with -DCART27 for CaRT+
// (cartplus27.py).
// Six store anchors and either hillslope wetness or the slow-flow quantile
// are detached.
#define CART24_TANGENTS
#define CART_FAST_POWERS
#include "../CaRTPlus/cart27_uniform.hpp"
#ifdef CART_WATER_TRACKING
#include "../../../Private/Tracking/cart/water_tracking_tape.hpp"
#endif
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>

namespace cart24 {
using namespace cartplus;
enum Par { C, X4, X3, TAU, X2, KP, TT, CF, SFCF, W, CZ, TZ, KV, LE, B, CU,
    TU,
           LOSS, CD, GAMMA, J, RP, PSTAR, AF,
#ifdef CART27
           CT, TTH, LAMS, LAPSE, AMIN, THC, STH, TF, SF, TG, TV, SV, TAUV,
               COUNT };
enum Anchor { U0,S0,Z0,D0,W0,R0,TH0 };
#else
           LAPSE, TF, SF, TG, L0, TV, SV, TAUV, COUNT };
enum Anchor { U0,S0,Z0,D0,W0,R0,QREF };
#endif
static_assert(COUNT == parameter_count);
struct Heat { double t, slope;
};

template<int spd>
std::vector<Heat> ground(const double* weather, int n, double tg) {
    double mean=0.;
    int count=0;
    for(int i=0;i<n;++i) if(weather[4*spd*i+3]) {mean+=weather[4*spd*i+1];
    ++count;
    }
    if(!count) throw std::invalid_argument("Empty training mask");
    mean/=count;
    std::vector<Heat> h(n, {mean,0.});
    double previous=0., previous_slope=0.;
    for(int k=1;k<=std::min(n,365);++k){
        double cumulative=std::erfc(std::sqrt(tg/k));
        double slope=-std::exp(-tg/k)/std::sqrt(std::acos(-1.)*tg*k);
        for(int i=k-1;i<n;++i){
            const double anomaly=weather[4*spd*(i-k+1)+1]-mean;
            h[i].t+=(cumulative-previous)*anomaly;
            h[i].slope+=(slope-previous_slope)*anomaly;
        }
        previous=cumulative;
        previous_slope=slope;
    }
    return h;
}
inline double heat_value(Heat h,double){return h.t;
}
inline Tangent heat_value(Heat h,const Tangent& tg){return Tangent::chain(
    h.t,tg,h.slope);
}

double reference(std::vector<float>& values){
    const float rank=.9f*float(values.size()-1);
    const std::size_t k=static_cast<std::size_t>(rank);
    auto at=values.begin()+k;
    std::nth_element(values.begin(),at,values.end());
    const float lower=*at;
    const float upper=rank==k?lower:*std::min_element(at+1,values.end());
    return std::max(1.e-4f,lower+(rank-k)*(upper-lower));
}

template<int spd, class T>
void solve(int n,const double* weather,const std::array<double,5>& zband,
           const std::array<double,5>& area,const T* p,const
               std::vector<Heat>& heat,
           double* init,bool replay,double* fluxes,double* jac, double*
               thermal=nullptr, double* thermal_jac=nullptr){
    constexpr double dt=1./spd;
    const int days=n/spd, spin=std::min(n,1460*spd),year=std::min(days,365);
    std::vector<T> vegetation(days),liquid(n),demand(n),runoff(n),
        recharge(n),remaining(n),slow(n);
    std::vector<double> et(n),external(n),storage(n);
    const T kp=std::pow(4./9.,4)*p[KP];
    T start=0.,memory=0.;
    const T decay=exp(-1./p[TAUV]),gain=1.-decay,tail=gain*exp(-2048./
        p[TAUV]);
    for(int i=0;i<days;++i){
        vegetation[i]=logistic((weather[4*spd*i+1]-p[TV])/p[SV]);
        if(i<year) start+=vegetation[i]/double(year);
    }
    SnowParameters<T> sp{p[TT],p[CF],p[SFCF],T(0.),p[RP],p[LAPSE]};
    std::array<T,5> snow{};
    double last_snow=0.;
#ifdef CART_WATER_TRACKING
    double mean_z=0.;
    for(int k=0;k<5;++k) mean_z+=area[k]*zband[k];
#endif
    for(int i=0;i<n;++i){
        if(i%spd==0){
            const int day=i/spd;
            memory=decay*memory+gain*(vegetation[day]-start);
            if(day>=2048) memory-=tail*(vegetation[day-2048]-start);
        }
        demand[i]=weather[4*i+2]*(1.-p[KV]*(1.-bounded(start+memory,0.,1.)
            ));
        const auto f=uniform_snow(snow,zband,area,sp,weather[4*i],
            weather[4*i+1],weather[4*i+2],dt);
        liquid[i]=f.liquid;
        if constexpr(std::is_same_v<T,double>){
            et[i]=f.sublimation;
            external[i]=f.snowfall_adjustment;
            double total=0.;
            for(int j=0;j<5;++j) total+=area[j]*snow[j];
#ifdef CART_WATER_TRACKING
            double snowfall=0.,rainfall=0.;
            for(int k=0;k<5;++k){
                const bool cold=weather[4*i+1]-p[LAPSE]*((zband[k]-mean_z)
                    /1000.)-p[TT]<0.;
                if(cold) snowfall+=area[k]*weather[4*i]*p[SFCF];
                else rainfall+=area[k]*weather[4*i];
            }
            CART_TRACE(i,RAIN,rainfall);
            CART_TRACE(i,SNOW_INPUT,snowfall);
            CART_TRACE(i,MELT,f.liquid-rainfall);
            CART_TRACE(i,SNOW_END,total);
            CART_TRACE(i,SNOW_ET,f.sublimation);
#endif
            storage[i]=total-last_snow;
            last_snow=total;
        }
    }
#ifdef CART27
    std::vector<T> active_fraction(n);
    T wetness=replay ? T(init[TH0]) : .3*p[CT];
#endif
    auto upstream=[&](int i,T& u,T& s,T& z,bool warm){
        T before_u=u,before_s=s,before_z=z;
        const auto top=uniform_surface(u,liquid[i],demand[i],p[CU],dt/
            p[TU]);
        const T rain=top.overflow+top.drainage, e=maximum(demand[i]-
            top.evaporation,0.);
        const T excess=uniform_channel_flow(maximum(rain-e,0.),dt*p[PSTAR]);
        const auto root=uniform_pareto(s,rain-excess,e,p[C],kp,p[B],2.,
            true,dt,warm);
        const auto zone=advance_zone(z,rain-excess,e,p[CZ],p[TZ],dt);
#ifdef CART27
        const T previous=wetness;
        advance_zone(wetness,rain-excess,e,p[CT],p[TTH],dt);
        if(!warm){
            const T theta=.5*(previous+wetness)/p[CT];
            const T soil=bounded(.5*(before_s+s)/p[C],0.,1.);
            active_fraction[i]=p[AMIN]+(1.-p[AMIN])*logistic((theta-
                p[THC]+p[LAMS]*soil)/p[STH]);
        }
#endif
        if(!warm){
            const T evap=(1.-p[W])*root.evaporation+p[W]*zone.evaporation;
            runoff[i]=(1.-p[W])*root.runoff+p[W]*zone.runoff+excess;
            recharge[i]=(1.-p[W])*root.recharge;
            remaining[i]=maximum(e-evap,0.);
            slow[i]=p[W]*zone.discharge;
            if constexpr(std::is_same_v<T,double>){
#ifdef CART_WATER_TRACKING
                const double intercepted=std::min(rain-excess,e);
                CART_TRACE(i,SURFACE_END,u);
                CART_TRACE(i,SURFACE_OUT,rain);
                CART_TRACE(i,SURFACE_ET,top.evaporation);
                CART_TRACE(i,INFILTRATION_EXCESS,excess);
                CART_TRACE(i,SOIL_END,s);
                CART_TRACE(i,SOIL_RUNOFF,root.runoff);
                CART_TRACE(i,SOIL_RECHARGE,root.recharge);
                CART_TRACE(i,SOIL_ET,root.evaporation);
                CART_TRACE(i,SOIL_INPUT,rain-excess);
                CART_TRACE(i,SOIL_INTERCEPTION,intercepted);
                CART_TRACE(i,NEAR_END,z);
                CART_TRACE(i,NEAR_RUNOFF,zone.runoff);
                CART_TRACE(i,NEAR_Q,zone.discharge);
                CART_TRACE(i,NEAR_ET,zone.evaporation);
                CART_TRACE(i,NEAR_INTERCEPTION,intercepted);
#endif
                et[i]+=top.evaporation+evap;
                storage[i]+=u-before_u+(1.-p[W])*(s-before_s)+p[W]*(z-
                    before_z);
            }
        }
    };
    if(!replay){
        T u=.5*p[CU],s=.7*p[C],z=.3*p[CZ];
        for(int i=0;i<spin;++i) upstream(i,u,s,z,true);
#ifdef CART27
        init[TH0]=primal(wetness);
        wetness=init[TH0];
#endif
        init[U0]=primal(u);
        init[S0]=std::min(primal(s),primal(p[C]));
        init[Z0]=primal(z);
    }
    T u=init[U0],s=init[S0],z=init[Z0];
    for(int i=0;i<n;++i) upstream(i,u,s,z,false);
#ifdef CART27
    constexpr double depression_shape=1.;
#else
    constexpr double depression_shape=.99999976;
#endif
    auto depression=[&](int i,T& d,bool warm){
        return uniform_pareto(d,runoff[i],remaining[i],p[CD],T(0.),T(
            depression_shape),2.,false,dt,warm);
    };
    if(!replay){
        T d=.5*p[CD];
        for(int i=0;i<spin;++i) depression(i,d,true);
        init[D0]=primal(d);
    }
    T d=init[D0],mean=0.;
    int count=0;
    for(int i=0;i<n;++i){
        const T before=d;
        const auto f=depression(i,d,false);
        runoff[i]=f.runoff;
        recharge[i]+=f.recharge;
        remaining[i]=maximum(remaining[i]-f.evaporation,0.);
        if(weather[4*i+3]) {mean+=recharge[i];
        ++count;
        }
        if constexpr(std::is_same_v<T,double>){
#ifdef CART_WATER_TRACKING
            CART_TRACE(i,DEP_END,d);
            CART_TRACE(i,DEP_RUNOFF,f.runoff);
            CART_TRACE(i,DEP_RECHARGE,f.recharge);
            CART_TRACE(i,DEP_ET,f.evaporation);
#endif
            et[i]+=f.evaporation;
            storage[i]+=d-before;
        }
    }
    mean=maximum(mean/(double(count)*dt),1e-6);
    const T rate=dt/(mean*p[TAU]*p[TAU]);
    if(!replay) init[W0]=primal(mean*p[TAU]);
    T gw=init[W0];
#ifndef CART27
    std::vector<float> training;
    if(!replay) training.reserve(count);
#endif
    for(int i=0;i<n;++i){
        const T before=gw;
        const auto f=uniform_groundwater(gw,recharge[i],remaining[i],rate,
            p[LE],T(init[W0]));
        slow[i]+=f.discharge;
#ifndef CART27
        if(!replay && weather[4*i+3]) training.push_back(float(std::max(
            primal(slow[i]),0.)));
#endif
        if constexpr(std::is_same_v<T,double>){
#ifdef CART_WATER_TRACKING
            CART_TRACE(i,GW_END,gw);
            CART_TRACE(i,GW_Q,f.discharge);
            CART_TRACE(i,GW_ET,f.uptake);
#endif
            et[i]+=f.uptake;
            storage[i]+=gw-before;
        }
    }
#ifndef CART27
    if(!replay) init[QREF]=reference(training);
#endif
    UniformHydrograph<6,T> uh1(p[X4],dt,spd>1);
    UniformHydrograph<13,T> uh2(p[X4],dt,spd>1);
    // These series are exhausted. Reuse their buffers for long hourly
    // Jacobians.
    auto& inflow=liquid;
    auto& direct=demand;
    auto& mult=remaining;
    for(int i=0;i<n;++i){
#ifdef CART27
        const T active=active_fraction[i];
#else
        // q90 is selected in float32. Its ranked sample takes the inclusive
        // clamp derivative, even when a double-precision slow flow rounds
        // up/down to q90.
        const T ratio=slow[i]/init[QREF];
        const T fraction=float(primal(slow[i]))==float(init[QREF])
            ? ratio + (std::min(primal(ratio),1.)-primal(ratio)) :
                bounded(ratio,1e-6,1.);
        const T power=pow(fraction,.27);
        const T active=primal(power)==primal(p[L0]) ? (power+p[L0])*.5 : (
            power>p[L0]?power:p[L0]);
#endif
        const T bypass=runoff[i]*p[GAMMA]*active, routed=runoff[i]-bypass;
        const T r1=uh1.advance(routed),r2=uh2.advance(bypass);
#ifdef CART_WATER_TRACKING
        CART_TRACE(i,ROUTE_IN,routed);
        CART_TRACE(i,BYPASS_IN,bypass);
        CART_TRACE(i,ROUTE_OUT,r1);
        CART_TRACE(i,BYPASS_OUT,r2);
#endif
        inflow[i]=r1+.9*(dt*p[J]);
        direct[i]=r2+.1*(dt*p[J]);
        const T visc=-std::log(10.)*247.8*(1./(maximum(heat_value(heat[i/
            spd],p[TG]),0.)+133.15)-1./153.15);
        mult[i]=log(active)+visc-p[AF]*logistic((p[TF]-weather[4*i+1])/
            p[SF]);
        if constexpr(std::is_same_v<T,double>) storage[i]+=routed-r1+
            bypass-r2;
    }
    const T release=dt*.25*pow(p[X3],-4.),exchange=dt*p[X2]*pow(30./p[X3],
        3.5);
    auto quick=[&](T& r,int i,T* bypass=nullptr){
        return uniform_quick(r,inflow[i],direct[i],release,exchange,p[X3],
            mult[i],T(0),bypass);
    };
    if(!replay){T r=.5*p[X3];
    for(int i=0;i<std::min(730*spd,n);++i) quick(r,i);
    init[R0]=primal(r);
    }
    T r=init[R0];
    for(int i=0;i<n;++i){
        const T before=r;
#ifdef CART_WATER_TRACKING
        T direct_q=0.;
        auto f=quick(r,i,&direct_q);
        CART_TRACE(i,QUICK_END,r);
        CART_TRACE(i,QUICK_Q,f.discharge-direct_q);
        CART_TRACE(i,DIRECT_Q,direct_q);
        CART_TRACE(i,EXTERIOR,dt*p[J]);
#else
        auto f=quick(r,i);
#endif
        const T gross=f.discharge+slow[i],q=uniform_channel_flow(gross,dt*
            p[LOSS]);
        // Allocate channel transmission losses proportionally to both
        // pathways.
        if(thermal || thermal_jac){
            const T fraction=primal(gross)>0. ? q/gross : T(0.);
            const T values[]={fraction*f.discharge/dt,fraction*slow[i]/dt,
                heat_value(heat[i/spd],p[TG])};
            for(int j=0;j<3;++j){
                if constexpr(std::is_same_v<T,double>){if(thermal)
                    thermal[3*i+j]=values[j];
                }
                else if(thermal_jac) std::copy_n(values[j].slope.begin(),
                    COUNT,thermal_jac+(3*i+j)*COUNT);
            }
        }
        if constexpr(std::is_same_v<T,double>){
            fluxes[4*i]=q;
            fluxes[4*i+1]=et[i];
            fluxes[4*i+2]=external[i]+(dt*p[J])+f.exchange-(gross-q);
            fluxes[4*i+3]=storage[i]+(r-before);
        }else std::copy_n(q.slope.begin(),COUNT,jac+i*COUNT);
    }
}
}

#ifdef _WIN32
#define CART24_API extern "C" __declspec(dllexport)
#else
#define CART24_API extern "C" __attribute__((visibility("default")))
#endif
template<int spd>
static int cart_steps(size_t n,const double* w,const double* z,const
    double* a,const double* p,
                           double* out,double* jac,double* init,int
                               replay,double* thermal=nullptr,double*
                               thermal_jac=nullptr){
    using namespace cart24;
    try{
        if(!n || n%spd || n>INT32_MAX || !w || !z || !a || !p || !out ||
            !init) return 1;
        std::array<double,5> heights,area;
        std::copy_n(z,5,heights.begin());
        std::copy_n(a,5,area.begin());
        auto heat=ground<spd>(w,(int)n/spd,p[TG]);
        solve<spd>((int)n,w,heights,area,p,heat,init,replay!=0,out,
            nullptr,thermal,nullptr);
        if(jac){
            std::array<Tangent,COUNT> seeded;
            for(int i=0;i<COUNT;++i){seeded[i]=p[i];
            seeded[i].slope[i]=1.;
            }
            solve<spd>((int)n,w,heights,area,seeded.data(),heat,init,true,
                nullptr,jac,nullptr,thermal_jac);
        }
        return 0;
    }catch(const std::exception&){return 2;
    }
}

#ifdef CART27
CART24_API int cart27_hourly(size_t n,const double* w,const double* z,
    const double* a,const double* p,
                            double* out,double* jac,double* init,int
                                replay){
    return cart_steps<24>(n,w,z,a,p,out,jac,init,replay);
}
// Quarter-hour API: use the same sequential maps with dt = 1/96 day.
// Inputs, outputs, parameter order and detached anchors match
// cart27_hourly.
CART24_API int cart27_15min(size_t n,const double* w,const double* z,const
    double* a,const double* p,
                            double* out,double* jac,double* init,int
                                replay){
    return cart_steps<96>(n,w,z,a,p,out,jac,init,replay);
}
// Separate API: existing discharge binaries and callers retain their ABI.
CART24_API int cart27_thermal(size_t n,const double* w,const double* z,
    const double* a,const double* p,
                            double* out,double* jac,double* init,int
                                replay,double* thermal,double*
                                thermal_jac,int resolution){
    if(!thermal || (thermal_jac && !jac)) return 1;
    if(resolution==1) return cart_steps<1>(n,w,z,a,p,out,jac,init,replay,
        thermal,thermal_jac);
    if(resolution==24) return cart_steps<24>(n,w,z,a,p,out,jac,init,
        replay,thermal,thermal_jac);
    return 1;
}
#define CART_DAILY cart27_daily
#else
#define CART_DAILY cart24_daily
#endif
CART24_API int CART_DAILY(size_t n,const double* w,const double* z,const
    double* a,const double* p,
                          double* out,double* jac,double* init,int replay){
    return cart_steps<1>(n,w,z,a,p,out,jac,init,replay);
}

#if defined(CART_WATER_TRACKING) && defined(CART27)
CART24_API int cart27_tracking(size_t n,const double* w,const double* z,
        const double* a,const double* p,double* flux,double* tape,double*
            starts,int resolution){
    if(resolution!=1 && resolution!=24 && resolution!=96) return 1;
    double anchors[7]{};
    water_tracking::Scope scope(tape,nullptr);
    const int status=resolution==96
        ? cart_steps<96>(n,w,z,a,p,flux,nullptr,anchors,0)
        : resolution==24
        ? cart_steps<24>(n,w,z,a,p,flux,nullptr,anchors,0)
        : cart_steps<1>(n,w,z,a,p,flux,nullptr,anchors,0);
    const double stores[]={anchors[0],anchors[1],anchors[2],0.,anchors[3],
        anchors[4],anchors[5]};
    std::copy_n(stores,7,starts);
    return status;
}
#endif
