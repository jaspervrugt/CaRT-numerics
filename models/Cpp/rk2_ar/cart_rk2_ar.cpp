// CaRT coupled ODE with statically sized forward sensitivities.
// INPUT ARGUMENTS:
// n, f : Number of intervals and N-by-4 row-major forcing.
// z, a : Elevation-band heights and fractions; dt : interval days.
// p : 10 native coordinates; m : primary cascade stage count.
// Tolerance, solver and step-limit arguments configure integration.
// initial : Optional initial-state replay; null uses spin-up.
// OUTPUT ARGUMENTS:
// q : Discharge depth (mm); jac : optional analytical derivatives.
// balance : Water-balance residual (mm); return 0 on success.

// Fixed-size CaRT RK2-AR with analytical event sensitivities.
#ifdef CART_STATIC_HYBRID
#define cart_configured_run dense_cart_configured_run
#define cart_configured_training_run dense_cart_configured_training_run
#define cart_parameter_count dense_cart_parameter_count
#include "../CaRT/cart_ode.cpp"
#undef cart_configured_run
#undef cart_configured_training_run
#undef cart_parameter_count
#endif
#define CART_ODE_TANGENTS
#include "static_jet.hpp"
#include "cartplus_runge_kutta.hpp"
#include <cstring>
#include <tuple>
#include <cstdio>
namespace cartstatic {
using cartplus::continuous::StepLimits;
using cartplus::continuous::bounded_step;
using cartplus::continuous::minimum_step;
using cartplus::continuous::exits;
constexpr Mask snow=slots<6,7,8,9>;
constexpr Mask soil=snow|slots<0,5>;
constexpr Mask inlet=soil, routing=soil|slots<1>;
constexpr Mask quick=routing|slots<2,4>, ground=soil|slots<3>;
constexpr Mask reported=quick|ground;
constexpr int m9=16,m1=32,ns=56;
struct Upper {
    std::array<Jet<snow>,5> I;
Jet<soil> S;
};
struct Pilot:Upper {
    Jet<soil> recharge;
};
struct Full:Upper {
    Jet<quick> R;
    Jet<ground> G;
    std::array<Jet<routing>,m9> Z9;
    std::array<Jet<routing>,m1> Z1;
    Jet<reported> Q;
    Jet<soil> ET;
    Jet<quick> loss;
    #ifdef CART_STATIC_NUMERIC
    // Event-duration tangents also enter the precipitation ledger.
    Jet<snow> P;
#else
    Jet<slots<8>> P;
#endif
    Jet<soil> recharge;
};
static_assert(5*count(snow)+count(soil)+count(quick)+count(ground)+
    48*count(routing)+count(reported)==388);
#ifndef CART_STATIC_NUMERIC
static_assert(388+count(soil)+count(quick)+1+count(soil)==410);
#endif
template<class T> auto upper(T& x) {
    return std::tie(x.I[0],x.I[1],x.I[2],x.I[3],x.I[4],x.S);
}
template<class T> auto lower(T& x) {
    return std::tie(x.Q,x.ET,x.loss,x.P,x.recharge);
}
template<class T> auto all(T& x) {
    if constexpr(std::is_same_v<std::remove_const_t<T>,Pilot>)
        return std::tuple_cat(upper(x),std::tie(x.recharge));
    else
        return std::tuple_cat(upper(x),std::tie(x.R,x.G),lower(x));
}
template<class F,class T,class... U,std::size_t... I>
void zip_impl(F&& f,std::index_sequence<I...>,T&& t,U&&... u) {
    auto apply=[&](auto index) {
        constexpr auto k=decltype(index)::value;
        f(std::get<k>(t),std::get<k>(u)...);
    };
    (apply(std::integral_constant<std::size_t,I>{}),...);
}
template<class F,class T,class... U> void zip(F&& f,T&& t,U&&... u) {
    zip_impl(f,std::make_index_sequence<std::tuple_size_v<
        std::remove_reference_t<T>>>{},t,u...);
}
template<class T> struct Workspace {
    T a,b,first,second,euler;
    T* y=&a;
    T* heun=&b;
};
template<int K> auto parameter(const double* p) {
    Jet<slots<K>> x(p[K]);
    x.d[0]=1.;
    return x;
}

class Cascade {
    Jet<slots<1>> lambda;
    std::array<double,m1> p,dp,a,da,b,db;
    double h_=0.;
public:
    explicit Cascade(Jet<slots<1>> rate):lambda(rate) {}
    void prepare(double h) {
        if(h==h_)
            return;
        h_=h;
        const long double x=h*lambda.value;
        if (!(x>0.) || !std::isfinite(x))
            throw std::runtime_error("Invalid routing rate");
        std::array<long double,m1+1> pp{},tail{};
        pp[0]=std::exp(-x);
        for(int j=1;j<=m1;++j)
            pp[j]=pp[j-1]*x/j;
        long double cdf=0;
        for(int j=0;j<=m1;++j) {
            cdf+=pp[j];
            if(j<x)
                tail[j]=std::max(0.L,1.L-cdf);
            else {
                long double term=pp[j]*x/(j+1),total=term;
                for(int k=j+2;k<j+10000;++k) {
                    term*=x/k;
                    total+=term;
                    if(term<=total*1e-19L)
                        break;
                }
                tail[j]=total;
            }
        }
        for(int j=0;j<m1;++j) {
            p[j]=static_cast<double>(pp[j]);
            dp[j]=static_cast<double>(j?pp[j-1]-pp[j]:-pp[j]);
            const long double aa=h*tail[j]/x;
            const long double bb=h*(tail[j]-(j+1)*tail[j+1]/x)/x;
            a[j]=static_cast<double>(aa);
            b[j]=static_cast<double>(bb);
            da[j]=static_cast<double>((h*pp[j]-aa)/x);
            db[j]=static_cast<double>((aa-2*bb)/x);
        }
    }
    template<std::size_t N> void advance(
        const std::array<Jet<routing>,N>& start,
        const std::vector<double>& eta,const Jet<inlet>& input0,
        const Jet<inlet>& input1,std::array<Jet<routing>,N>& euler,
        std::array<Jet<routing>,N>& heun,Jet<routing>& er,
        Jet<routing>& hr) const {
        const Jet<routing> u0=input0,u1=input1,change=u1-u0;
        Jet<routing> ev=h_*u0,hv=.5*h_*(u0+u1);
        double inlet_survival=1.;
        constexpr int lane=count(routing&(slots<1>-1));
        for(int j=0;j<static_cast<int>(N);++j) {
            Jet<routing> base=0.;
            double d=0.,survival=1.;
            for(int k=j;k>=0;--k) {
                const int lag=j-k;
                weighted_add(base,survival*p[lag],start[k]);
                d+=survival*dp[lag]*start[k].value;
                if(k)
                    survival*=1.-eta[k-1];
            }
            weighted_add(base,inlet_survival*a[j],u0);
            d+=inlet_survival*da[j]*u0.value;
            base.d[lane]+=d*h_*lambda.d[0];
            euler[j]=base;
            weighted_add(base,inlet_survival*b[j],change);
            base.d[lane]+=inlet_survival*db[j]*change.value*h_*lambda.d[0];
            heun[j]=base;
            ev+=start[j]-euler[j];
            hv+=start[j]-heun[j];
            inlet_survival*=1.-eta[j];
        }
        er=ev/h_;
        hr=hv/h_;
    }
};

struct Parameters {
    const Jet<slots<0>> c;
    const Jet<slots<2>> x3;
    const Jet<slots<3>> tau;
    const Jet<slots<5>> kp;
    const Jet<slots<4>> exchange;
    const Jet<slots<7>> cf;
    const Jet<slots<9>> gamma;
    const Jet<slots<1>> lambda;
    const Jet<slots<6>> ts;
    const Jet<slots<8>> correction;
    explicit Parameters(const double* p):c(exp(parameter<0>(p))),
        x3(exp(parameter<2>(p))),tau(exp(parameter<3>(p))),
        kp(std::pow(4./9,4)*exp(parameter<5>(p))),
        exchange(parameter<4>(p)),cf(exp(parameter<7>(p))),
        gamma(exp(parameter<9>(p))),lambda(m9/parameter<1>(p)),
        ts(parameter<6>(p)),correction(parameter<8>(p)) {}
};

// Daily snowfall/melt and net liquid forcing; recomputed at snow events.
struct Day {
    const Parameters& p;
    double pet,liquid_rain=0.;
    std::array<Jet<slots<8>>,5> snowfall;
    std::array<Jet<slots<6,7,9>>,5> melt;
    std::array<Jet<snow>,5> snow_rate;
    std::array<bool,5> active{};
    Jet<slots<8>> input;
    Jet<snow> pn,en,atmospheric;
    const double* area;
    Jet<ground> aquifer;
    const std::vector<double>& eta9;
    const std::vector<double>& eta1;
    template<class T> Day(const Parameters& par,const T& y,
        const double* f,const double* z,const double* a,double elev,
        Jet<ground> g,const std::vector<double>& e9,
        const std::vector<double>& e1,double dt):p(par),pet(f[2]/dt),area(
            a),
        aquifer(g),eta9(e9),eta1(e1) {
        const double rain=f[0]/dt;
        double cold_area=0.;
        for(int b=0;b<5;++b) {
            const auto warm=f[1]-p.gamma*((z[b]-elev)/1000.)-p.ts;
            if(warm.value<0.) {
                snowfall[b]=p.correction*rain;
                cold_area+=a[b];
            } else {
                melt[b]=p.cf*warm;
            liquid_rain+=a[b]*rain;
            }
            active[b]=y.I[b].value>0. ||
                snowfall[b].value-melt[b].value>0.;
        }
        input=rain+(p.correction-1.)*rain*cold_area;
        snow_rates();
    }
    void snow_rates() {
        Jet<snow> liquid=liquid_rain;
        for(int b=0;b<5;++b) {
            const Jet<snow> thaw=active[b]?Jet<snow>(melt[b]):
                minimum(melt[b],maximum(snowfall[b],0.));
            snow_rate[b]=snowfall[b]-thaw;
            liquid+=area[b]*thaw;
        }
        const auto e0=minimum(liquid,pet);
        pn=liquid-e0;
        en=pet-e0;
        atmospheric=e0;
    }
    // Evaluate the local soil balance and, for full runs, direct runoff.
    template<class T> Jet<soil> upstream(const T& y,T& out) const {
        out.I=snow_rate;
        const auto ratio=y.S/p.c, ratio2=ratio*ratio;
        const auto infiltration=(1.-ratio2)*pn;
        const auto evap=ratio*(2.-ratio)*en;
        const auto recharge=.25*p.kp*y.S*ratio2*ratio2;
        out.S=infiltration-evap-recharge;
        out.recharge=recharge;
        if constexpr(std::is_same_v<T,Full>)
            out.ET=atmospheric+evap;
        return pn-infiltration;
    }
    // Evaluate downstream rates for prescribed analytical collector rates.
    void downstream(const Full& y,Full& out,const Jet<routing>& u9,
                    const Jet<routing>& u1) const {
        const auto r=maximum(y.R,0.);
        const auto g=maximum(y.G,0.);
        const auto ratio=r/p.x3;
        const auto loss=-p.exchange*pow(ratio,3.5);
        const auto qr=.25*r*pow(ratio,4.);
        const auto qb=maximum(u1-(1.-.9)*loss,0.);
        const auto qg=g*g/aquifer;
        out.R=u9-qr-.9*loss;
        out.G=out.recharge-qg;
        out.Q=qr+qb+qg;
        out.loss=.9*loss+minimum(u1,(1.-.9)*loss);
        out.P=input;
    }
    // Instantaneous routing rates are needed for the snow-event jump.
    template<std::size_t N> auto cascade(
        const std::array<Jet<routing>,N>& y,
        std::array<Jet<routing>,N>& out,const std::vector<double>& eta,
        Jet<routing> incoming) const {
        Jet<routing> collected=0.;
        for(std::size_t j=0;j<N;++j) {
            const auto release=p.lambda*y[j];
            out[j]=incoming-release;
            collected+=eta[j]*release;
            incoming=(1.-eta[j])*release;
        }
        return collected;
    }
    template<class T> void rhs(const T& y,T& out) const {
        const auto direct=upstream(y,out);
        if constexpr(std::is_same_v<T,Full>) {
            const auto u9=cascade(y.Z9,out.Z9,eta9,.9*direct);
            const auto u1=cascade(y.Z1,out.Z1,eta1,(1.-.9)*direct);
            downstream(y,out,u9,u1);
        }
    }
};
inline thread_local std::uint64_t fingerprint=0,accepted=0,rejected=0;
void record(double h) {
    std::uint64_t bits;
    std::memcpy(&bits,&h,sizeof(h));
    fingerprint=(fingerprint^bits)*1099511628211ULL;
    ++accepted;
}

#ifdef CART_STATIC_NUMERIC
} // namespace cartstatic
#include "sparse_runge_kutta.hpp"
namespace cartstatic {
// Visit physical stores and ledgers in the dense native row order.
struct NumericRows {
    template<class F,class T,class... U>
    void operator()(F f,T& x,U&... u) const {
        zip(f,upper(x),upper(u)...);
        if constexpr(std::is_same_v<std::remove_const_t<T>,Pilot>)
            f(x.recharge,u.recharge...);
        else {
            f(x.R,u.R...);
            f(x.G,u.G...);
            for(int j=0;j<m9;++j)
                f(x.Z9[j],u.Z9[j]...);
            for(int j=0;j<m1;++j)
                f(x.Z1[j],u.Z1[j]...);
            zip(f,lower(x),lower(u)...);
        }
    }
};
inline thread_local int numeric_method=1;
#endif

// Integrate a segment using the original dense RMS denominator.
template<class T> void integrate(Workspace<T>& w,Day& day,Cascade& route,
    double dt,double tol,double atol,double& next) {
    constexpr bool pilot=std::is_same_v<T,Pilot>;
    auto& first=w.first;
    auto& second=w.second;
    auto& euler=w.euler;
    if constexpr(pilot)
        day.rhs(*w.y,first);
    double t=0.;
    next=std::max(next,minimum_step);
    for(int trial=0;t<dt;++trial) {
        const double end=t+bounded_step(next,dt-t),h=end-t;
        if(trial==100000||h<=0.)
            throw std::runtime_error("Step limit");
        const auto& start=*w.y;
        auto& heun=*w.heun;
        auto predictor=[&](auto& e,const auto& y,const auto& f) {
            e=y;
            weighted_add(e,h,f);
        };
        if constexpr(pilot) {
            zip(predictor,all(euler),all(start),all(first));
            day.rhs(euler,second);
        } else {
            const auto left=day.upstream(start,first);
            euler.S=start.S;
            weighted_add(euler.S,h,first.S);
            const auto right=day.upstream(euler,second);
            route.prepare(h);
            Jet<routing> e9,e1,r9,r1;
            route.advance(start.Z9,day.eta9,.9*left,.9*right,
                          euler.Z9,heun.Z9,e9,r9);
            route.advance(start.Z1,day.eta1,(1.-.9)*left,(1.-.9)*right,
                          euler.Z1,heun.Z1,e1,r1);
            day.downstream(start,first,e9,e1);
            zip(predictor,all(euler),all(start),all(first));
            day.downstream(start,first,r9,r1);
            day.upstream(euler,second);
            day.downstream(euler,second,r9,r1);
        }
        double squared=0.;
        auto acc=[&](double v,double e) {
            const double scale=atol+tol*std::abs(v);
            const double error=(v-e)/scale;
            squared+=error*error;
        };
        auto err=[&](const auto& y,const auto& e) {
            acc(y.value,e.value);
            for(int k=0;k<y.width;++k)
                acc(y.d[k],e.d[k]);
        };
        auto update=[&](auto& y,const auto& x,const auto& f,
                       const auto& s,const auto& e) {
            y=x;
            weighted_add(y,.5*h,f);
            weighted_add(y,.5*h,s);
            err(y,e);
        };
        zip(update,upper(heun),upper(start),upper(first),upper(second),
            upper(euler));
        if constexpr(pilot)
            update(heun.recharge,start.recharge,
            first.recharge,second.recharge,euler.recharge);
        else {
            update(heun.R,start.R,first.R,second.R,euler.R);
            update(heun.G,start.G,first.G,second.G,euler.G);
            for(int j=0;j<m9;++j)
                err(heun.Z9[j],euler.Z9[j]);
            for(int j=0;j<m1;++j)
                err(heun.Z1[j],euler.Z1[j]);
            zip(update,lower(heun),lower(start),lower(first),lower(second),
                lower(euler));
        }
        const double error=std::sqrt(squared/((pilot?7:61)*11));
        const double factor=std::isfinite(error)?
            std::clamp(.9/std::sqrt(error),.2,5.):.2;
        next=h*factor;
        if(error<=1.) {
            record(h);
            std::swap(w.y,w.heun);
            t=end;
            if(dt-t<=10*std::numeric_limits<double>::epsilon()*dt)
                break;
            if constexpr(pilot)
                day.rhs(*w.y,first);
        } else
            ++rejected;
    }
}

// Advance a daily interval, applying the dense snow-depletion saltation
// correction on every retained lane at the same event time.
template<class T> void advance(Workspace<T>& w,Day& day,Cascade& route,
    double tol,double atol,double& next,double duration) {
    double time=0.;
#ifdef CART_STATIC_NUMERIC
    Jet<snow> elapsed=0.;
    const bool fixed=numeric_method==10 || numeric_method==11;
#endif
    while(time<duration) {
        std::array<double,5> candidates{};
        double segment=duration-time;
        #ifdef CART_STATIC_NUMERIC
        Jet<snow> span=duration-elapsed;
#endif
        for(int b=0;b<5;++b) {
            candidates[b]=day.active[b]&&day.snow_rate[b].value<0. ?
                w.y->I[b].value/(-day.snow_rate[b].value):
                std::numeric_limits<double>::infinity();
            if(candidates[b]<segment) {
                segment=candidates[b];
#ifdef CART_STATIC_NUMERIC
                if(fixed)
                    span=-w.y->I[b]/day.snow_rate[b];
#endif
            }
        }
        if(segment<=0.)
            throw std::runtime_error("Invalid snow event");
        #ifdef CART_STATIC_NUMERIC
        const auto rhs=[&](const T& y,T& out){
            day.rhs(y,out);
        };
        if(fixed) {
            fixed_sparse(*w.y,span,numeric_method==10,rhs,NumericRows{});
            elapsed=elapsed+span;
        } else
            adaptive_sparse(*w.y,segment,tol,atol,next,numeric_method,
            std::is_same_v<T,Pilot>?7:61,11,0,rhs,NumericRows{});
#else
        integrate(w,day,route,segment,tol,atol,next);
#endif
        time+=segment;
        for(int b=0;b<5;++b) {
            if(std::abs(candidates[b]-segment)>=1e-11*std::max(1.,
                duration)) continue;
            #ifdef CART_STATIC_NUMERIC
            if(fixed) {
                day.active[b]=false;
                w.y->I[b]=0.;
                day.snow_rates();
                continue;
            }
#endif
            T before,after;
            day.rhs(*w.y,before);
            const auto slopes=w.y->I[b];
            day.active[b]=false;
            w.y->I[b]=0.;
            day.snow_rates();
            day.rhs(*w.y,after);
            auto correct=[&](auto& y,const auto& a,const auto& c) {
                const double jump=a.value-c.value;
                for(int k=0;k<y.width;++k) {
                    const int lane=y.keys[k];
                    const double v=(lane>=6&&lane<=9)?slopes.d[lane-6]:0.;
                    y.d[k]-=jump*v/before.I[b].value;
                }
            };
            zip(correct,all(*w.y),all(before),all(after));
            if constexpr(std::is_same_v<T,Full>) {
                for(int j=0;j<m9;++j)
                    correct(w.y->Z9[j],before.Z9[j],
                    after.Z9[j]);
                for(int j=0;j<m1;++j)
                    correct(w.y->Z1[j],before.Z1[j],
                    after.Z1[j]);
            }
            w.y->I[b]=0.;
        }
        if(duration-time<1e-14)
            break;
    }
    const double limit=std::max(1e-7,100*atol);
    auto check=[&](double v) {if(!std::isfinite(v)||v< -limit)
                              throw std::runtime_error("Invalid storage");
                              };
    for(const auto& x:w.y->I)
        check(x.value);
    check(w.y->S.value);
    if(w.y->S.value>day.p.c.value+limit)
        throw std::runtime_error(
        "Soil capacity");
    if constexpr(std::is_same_v<T,Full>) {
        check(w.y->R.value);
        check(w.y->G.value);
        for(const auto& x:w.y->Z9)
            check(x.value);
        for(const auto& x:w.y->Z1)
            check(x.value);
    }
}

// Preserve pilot-derived groundwater initialization and native outputs.
void simulate(std::size_t n,const double* f,const double* z,const double* a,
    const double* params,const double* dt,double rtol,double atol,
    double* q,double* jac,double* balance
#ifdef CART_STATIC_HYBRID
    ,bool split=false,int tail_method=1,double tail_rtol=1e-3,double
        tail_atol=1e-3
#endif
    ) {
    Parameters p(params);
    Cascade route(p.lambda);
    const auto eta9=exits(m9,false),eta1=exits(m9,true);
    double elevation=0.,nd=0.,next=.001;
    for(int b=0;b<5;++b)
        elevation+=a[b]*z[b];
    for(std::size_t i=0;i<n;++i)
        if(!std::isfinite(dt[i]) || dt[i]<=0.)
        throw std::runtime_error("Invalid duration");
    Workspace<Pilot> pilot;
    pilot.y->S=.7*p.c;
    Jet<soil> recharge=0.;
    std::size_t end=n;
    while(end>0&&!f[4*(end-1)+3])
        --end;
    for(std::size_t i=0;i<end;++i) {
        auto before=pilot.y->recharge;
        Day day(p,*pilot.y,f+4*i,z,a,elevation,0.,eta9,eta1,dt[i]);
        advance(pilot,day,route,rtol,atol,next,dt[i]);
        if(f[4*i+3]) {
            nd+=dt[i];
        recharge+=pilot.y->recharge-before;
        }
    }
    if(nd<=0.)
        throw std::runtime_error("Empty training mask");
    const auto gbar=maximum(recharge/nd,1e-6);
    const auto scale=gbar*p.tau*p.tau;
    Workspace<Full> full;
    full.y->S=.7*p.c;
    full.y->R=.5*p.x3;
    full.y->G=gbar*p.tau;
    next=.001;
    auto ledger=[&](const Full& y) {
        double storage=0.;
        for(int b=0;b<5;++b)
            storage+=a[b]*y.I[b].value;
        storage+=y.S.value;
        storage+=y.R.value;
        storage+=y.G.value;
        for(auto& x:y.Z9)
            storage+=x.value;
        for(auto& x:y.Z1)
            storage+=x.value;
        return storage-(y.P.value-y.ET.value-y.loss.value-y.Q.value);
    };
    for(std::size_t i=0;i<n;++i) {
#ifdef CART_STATIC_HYBRID
        if(split && i==end) {
            std::vector<double> state;
            auto append=[&](auto& x){
                state.push_back(x.value);
            };
            zip(append,upper(*full.y));
            append(full.y->R);
            append(full.y->G);
            for(auto& x:full.y->Z9)
                append(x);
            for(auto& x:full.y->Z1)
                append(x);
            zip(append,lower(*full.y));
            cartplus::continuous::PrimalContinuation tail{i,state,
                gbar.value,0.,
                tail_method==1?next:.001};
            std::fill_n(jac+i*10,(n-i)*10,0.);
            cartplus::continuous::run_cart(n,f,z,a,params,dt,nullptr,16,
                tail_rtol,tail_atol,tail_method,q,nullptr,balance,
                cartplus::continuous::full_sensitivities,&tail);
            return;
        }
#endif
        const auto before=full.y->Q;
        const double old=ledger(*full.y);
        Day day(p,*full.y,f+4*i,z,a,elevation,scale,eta9,eta1,dt[i]);
        advance(full,day,route,rtol,atol,next,dt[i]);
        const auto flow=full.y->Q-before;
        q[i]=flow.value;
        std::copy(flow.d.begin(),flow.d.end(),jac+10*i);
        if(balance)
            balance[i]=ledger(*full.y)-old;
    }
}
} // namespace cartstatic
extern "C" __declspec(dllexport) int cart_parameter_count(){
    return 10;
}
extern "C" __declspec(dllexport) int cart_configured_run(
    std::size_t n,const double* f,const double* z,const double* a,
    const double* p,const double* dt,const double* initial,int m,double
        rtol,
    double atol,int solver,double* q,double* jac,double* balance,
    double max_step,double min_step) {
    try {
        #ifdef CART_STATIC_NUMERIC
        if(initial||m!=16||!jac || (solver!=0 && solver!=1 && solver!=2 &&
            solver!=9 && solver!=10 && solver!=11)) return 1;
        cartstatic::numeric_method=solver;
#else
        if(initial||m!=16||solver!=1||!jac)
            return 1;
#endif
        cartstatic::StepLimits limits(max_step,min_step);
        cartstatic::simulate(n,f,z,a,p,dt,rtol,atol,q,jac,balance);
        return 0;
    } catch(const std::exception& e){
        std::fprintf(stderr,"%s\n",e.what());
    return 1;
    }
}
extern "C" __declspec(dllexport) void cart_sparse_reset() {
    cartstatic::fingerprint=cartstatic::accepted=cartstatic::rejected=0;
}
extern "C" __declspec(dllexport) void cart_sparse_read(std::uint64_t* out) {
    out[0]=cartstatic::fingerprint;
    out[1]=cartstatic::accepted;
    out[2]=cartstatic::rejected;
}

#ifdef CART_STATIC_HYBRID
extern "C" __declspec(dllexport) int cart_configured_training_run(
    std::size_t n,const double* f,const double* z,const double* a,
    const double* p,const double* dt,const double* initial,int m,double
        rtol,
    double atol,int solver,double* q,double* jac,double* balance,
    double max_step,double min_step,int tail_solver,double tail_rtol,
        double tail_atol) {
    try {
        #ifdef CART_STATIC_NUMERIC
        if(initial||m!=16||!jac || (solver!=0 && solver!=1 && solver!=2 &&
            solver!=9 && solver!=10 && solver!=11)) return 1;
        cartstatic::numeric_method=solver;
#else
        if(initial||m!=16||solver!=1||!jac)
            return 1;
#endif
        cartstatic::StepLimits limits(max_step,min_step);
        cartstatic::simulate(n,f,z,a,p,dt,rtol,atol,q,jac,balance,true,
            tail_solver,tail_rtol,tail_atol);
            return 0;
    } catch(...) {
        return 1;
    }
}
#endif
