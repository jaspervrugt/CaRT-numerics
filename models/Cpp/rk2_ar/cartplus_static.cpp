// CaRT+ coupled ODE with statically sized forward sensitivities.
// INPUT ARGUMENTS:
// n, f : Number of intervals and N-by-4 row-major forcing.
// z, a : Elevation-band heights and fractions; dt : interval days.
// p : 42 native coordinates; m : primary cascade stage count.
// Tolerance, solver and step-limit arguments configure integration.
// initial : Optional initial-state replay; null uses spin-up.
// OUTPUT ARGUMENTS:
// q : Discharge depth (mm); jac : optional analytical derivatives.
// balance : Water-balance residual (mm); return 0 on success.

#ifdef CART_STATIC_HYBRID
#define cartplus_configured_run dense_cartplus_configured_run
#define cartplus_configured_training_run \
    dense_cartplus_configured_training_run
#include "../CaRTPlus/cartplus_continuous.cpp"
#undef cartplus_configured_run
#undef cartplus_configured_training_run
#endif
// CaRT+ RK2-AR using statically sized, state-specific sensitivities.
// Daily forcing, m9=16, all 42 native seed directions.
// The production C++ equations and operation order are retained.
#include "static_jet.hpp"
#include "cartplus_runge_kutta.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <tuple>
#include <vector>

namespace cartstatic {
using cartplus::continuous::StepLimits;
using cartplus::continuous::bounded_step;
using cartplus::continuous::minimum_step;
using cartplus::continuous::exits;

// Conservative all-branches parameter support (native coordinate slots).
constexpr Mask snow=slots<0,1,2,3,4,5>;
constexpr Mask memory=slots<22,23,24>;
constexpr Mask surface=snow|memory|slots<6,7,21>;
constexpr Mask infil=surface|slots<11>;
constexpr Mask soil=infil|slots<8,9,10>;
constexpr Mask near=infil|slots<14,15>;
constexpr Mask wet=infil|slots<25,26>;
constexpr Mask depression=soil|near|slots<13,16,17,18>;
constexpr Mask groundwater=depression|slots<19,20>;
constexpr Mask connectivity=wet|soil|slots<25,27,28,29,30>;
constexpr Mask inlet=depression|connectivity|slots<32>;
constexpr Mask routing=inlet|slots<33>;
constexpr Mask quick=routing|slots<12,34,35,36,37,38,39,40>;
constexpr Mask preloss=quick|groundwater|near|slots<13>;
constexpr Mask reported=preloss|slots<41>;
constexpr Mask et=depression|groundwater|surface|near|slots<13>;
constexpr int m9=16,m1=32,ns=62;

// The pilot has only 13 rows; the production pass has 69 rows, each
// with its own statically allocated derivative array.
template<bool Pilot> struct Upper {
    std::array<Jet<snow>,5> I;
    Jet<surface> U;
    Jet<soil> S;
    Jet<near> V;
    Jet<wet> W;
    Jet<depression> D;
    Jet<0> reserved;
    Jet<memory> M;
    Jet<Pilot?depression:groundwater> G;
};
using Pilot=Upper<true>;
struct Full:Upper<false> {
    Jet<quick> R;
    std::array<Jet<routing>,m9> Z9;
    std::array<Jet<routing>,m1> Z1;
    Jet<reported> Q;
    Jet<et> ET;
    Jet<quick> exchange;
    Jet<slots<2>> precipitation;
    Jet<depression> recharge;
    Jet<reported> loss;
    Jet<preloss> before_loss;
};
static_assert(count(snow)*5+count(surface)+count(soil)+count(near)+
    count(wet)+count(depression)+count(memory)+count(groundwater)+
    count(quick)+(m9+m1)*count(routing)==1615);

// Tuple views do not copy any derivatives; all indices are compile-time.
template<class T> auto upper(T& x) {
    return std::tie(x.I[0],x.I[1],x.I[2],x.I[3],x.I[4],x.U,x.S,x.V,
                    x.W,x.D,x.reserved,x.M,x.G);
}
template<class T> auto lower(T& x) {
    return std::tie(x.Q,x.ET,x.exchange,x.precipitation,x.recharge,
                    x.loss,x.before_loss);
}
template<class F,class T,class... U,std::size_t... I>
void zip_impl(F&& f,std::index_sequence<I...>,T&& t,U&&... u) {
    // Bind one index at a time; the inner expansion traverses tuples.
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

template<class State> struct Workspace {
    State a,b,first,second,euler;
    State* y=&a;
    State* heun=&b;
};

// Same analytic production and near-stream laws as the dense solver.
template<Mask H> struct Shape {
    Jet<H> nu,transition_weight;
    Shape(const Jet<H>& h,double transition):nu(h/(1.+h)),
        transition_weight(exp(nu*std::log(transition))) {}
};
template<bool Net,class S,class R,class E,class C,Mask H,class P>
auto production(const S& store,const R& rain,const E& pet,const C& cap,
                const Shape<H>& shape,const P& perc,double transition) {
    const auto wetness=bounded(store/cap,0.,1.);
    const auto deficit=1.-wetness;
    const auto intercept=Net ? minimum(rain,pet) :
        decltype(minimum(rain,pet))(0.);
    const auto retain=deficit.value<transition
        ? decltype(deficit/transition*shape.transition_weight)(
            deficit/transition*shape.transition_weight)
        : exp(shape.nu*log(deficit));
    return std::make_tuple((rain-intercept)*(1.-retain),
        intercept+(pet-intercept)*(1.-deficit*deficit),
        .25*maximum(store,0.)*log1p(perc*pow(wetness,4.)));
}
template<class S,class R,class E,class C,class T>
auto zone(const S& store,const R& rain,const E& pet,const C& cap,
          const T& time) {
    const auto w=bounded(store/cap,0.,1.);
    const auto intercept=minimum(rain,pet);
    return std::make_tuple((rain-intercept)*w*w,
        intercept+(pet-intercept)*w*(2.-w),maximum(store,0.)/time);
}
template<class W,class C> auto excess(const W& water,const C& capacity) {
    const auto x=water/capacity;
    if (x.value<.001)
        return capacity*(x*x/2.-pow(x,3.)/6.+pow(x,4.)/24.-pow(x,5.)/120.);
    return water+capacity*expm1(-x);
}

// Exact exponential routing: same coefficient construction and triangular
// sum as the installed RK2-AR, now over 30 contiguous native derivatives.
class Cascade {
    Jet<slots<33>> lambda;
    std::array<double,m1> p,dp,a,da,b,db;
    double h_=0.;
public:
    explicit Cascade(Jet<slots<33>> rate):lambda(rate) {}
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
        constexpr int lane=count(routing&(slots<33>-1));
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
    const double* value;
    const double* seed;
    template<int K> auto get() const {
        Jet<slots<K>> p(value[K]);
        p.d[0]=seed[K];
        return p;
    }
};
struct Stage {
    Jet<inlet> main,bypass;
    Jet<connectivity> c;
    Jet<groundwater> qg;
    Jet<near|slots<13>> qv;
};
struct Daily {
    const Parameters& p;
    double dt,pet,liquid_rain,availability,transition;
    Jet<slots<22,23>> vegetation;
    Jet<slots<2>> effective;
    Jet<slots<3>> sub_demand;
    std::array<Jet<slots<2>>,5> snowfall;
    std::array<Jet<slots<0,1,4,5>>,5> melt_demand;
    Jet<slots<12,37,38,39>> thermal;
    Jet<depression|slots<19>> reference;
    Jet<depression|slots<19>> gw_scale;
    const double* area;
    const Shape<slots<10>>& soil_shape;
    const Shape<slots<17>>& dep_shape;

    /** Evaluate upstream local rates and the prospective cascade inputs. */
    template<class T> Stage rhs(const T& x,T& out) const {
#define P(k) p.get<k>()
        Jet<snow> liquid=liquid_rain,snow_et=0.;
        for(int b=0;b<5;++b) {
            const auto available=maximum(x.I[b],0.)/availability;
            const auto sub=minimum(sub_demand,available);
            const auto melt=minimum(maximum(available-sub,0.),
                melt_demand[b]);
            out.I[b]=snowfall[b]-sub-melt;
            liquid+=area[b]*melt;
            snow_et+=area[b]*sub;
        }
        const auto demand=pet*(1.-P(21)*(1.-bounded(x.M,0.,1.)));
        const auto eh=minimum(demand,maximum(x.U,0.)/availability);
        const auto qh=maximum(x.U,0.)/P(7);
        const auto fh=qh+maximum(liquid-eh-qh,0.)*
            bounded((x.U/P(6)-(1.-transition))/transition,0.,1.);
        const auto ep=maximum(demand-eh,0.);
        const auto qx=excess(maximum(fh-ep,0.),P(11));
        const auto ps=fh-qx;
        const auto [sr,se,sc]=production<true>(x.S,ps,ep,P(8),
                                              soil_shape,P(9),transition);
        const auto [vr,ve,vc]=zone(x.V,ps,ep,P(14),P(15));
        const auto [wr,we,wc]=zone(x.W,ps,ep,P(25),P(26));
        const auto upland=1.-P(13);
        const auto ez=upland*se+P(13)*ve;
        const auto fast=qx+upland*sr+P(13)*vr;
        const auto [dr,de,dc]=production<false>(x.D,fast,
            maximum(ep-ez,0.),P(16),dep_shape,P(18),transition);
        const auto recharge=upland*sc+dc;
        out.U=liquid-eh-fh;
        out.S=ps-sr-se-sc;
        out.V=ps-vr-ve-vc;
        out.D=fast-dr-de-dc;
        out.W=ps-wr-we-wc;
        out.reserved=0.;
        out.M=(vegetation-x.M)/P(24);
        if constexpr(std::is_same_v<T,Pilot>) {
            out.G=recharge;
            return {};
        } else {
            const auto gw=maximum(x.G,0.);
            const auto qg=gw*gw/gw_scale;
            const auto eg=P(20)*gw*maximum(ep-ez-de,0.)/(gw+reference);
            const auto c=P(27)+(1.-P(27))*sigmoid((x.W/P(25)-P(28)
                +P(30)*bounded(x.S/P(8),0.,1.))/P(29));
            const auto bypass=P(32)*c*dr;
            out.G=recharge-qg-eg;
            out.ET=eh+ez+de+eg+snow_et;
            out.precipitation=effective;
            out.recharge=recharge;
            return {dr-bypass,bypass,c,qg,P(13)*vc};
        }
    }
    /** Evaluate the downstream quick store and discharge ledger. */
    void downstream(const Jet<quick>& storage,const Stage& stage,
                    const Jet<routing>& u9,const Jet<routing>& u1,
                    Full& out) const {
        const auto r=maximum(storage,0.);
        const auto exchange=P(35)*pow(r/P(34),3.5);
        auto ir=u9+.9*(P(36)+exchange);
        if(r.value<=0.)
            ir=maximum(ir,0.);
        const auto qb=maximum(u1+.1*(P(36)+exchange),0.);
        const auto modulation=log(maximum(stage.c,1e-12))+thermal
            +P(40)*log(maximum(r,1e-3)/P(34));
        const auto qr=.25*r*pow(r/P(34),4.)*exp(6.*tanh(modulation/6.));
        const auto pre=qr+qb+stage.qv+stage.qg;
        const auto q=excess(pre,P(41));
        out.R=ir-qr;
        out.Q=q;
        out.exchange=ir+qb-u9-u1;
        out.loss=pre-q;
        out.before_loss=pre;
    }
#undef P
};

#ifdef CART_STATIC_NUMERIC
// Evaluate numerical routing derivatives, with the same sparse masks as
// analytical routing. The cascades do not feed the upstream stores.
template<class T>
void numerical_rhs(const Daily& day,const T& y,T& out,
                   const std::vector<double>& eta9,
                   const std::vector<double>& eta1) {
    const auto stage=day.rhs(y,out);
    if constexpr(!std::is_same_v<T,Pilot>) {
        const auto lambda=m9/day.p.get<33>();
        auto cascade=[&](const auto& z,auto& dz,const auto& eta,
                         Jet<routing> incoming) {
            Jet<routing> collected=0.;
            for(std::size_t j=0;j<z.size();++j) {
                const auto release=lambda*z[j];
                dz[j]=incoming-release;
                collected+=eta[j]*release;
                incoming=(1.-eta[j])*release;
            }
            return collected;
        };
        const auto u9=cascade(y.Z9,out.Z9,eta9,stage.main);
        const auto u1=cascade(y.Z1,out.Z1,eta1,stage.bypass);
        day.downstream(y.R,stage,u9,u1,out);
    }
}
struct NumericRows {
    template<class F,class T,class... U>
    void operator()(F f,T& x,U&... u) const {
        zip(f,upper(x),upper(u)...);
        if constexpr(!std::is_same_v<std::remove_const_t<T>,Pilot>) {
            f(x.R,u.R...);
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

// Step fingerprint matches the separately instrumented dense baseline.
inline thread_local std::uint64_t fingerprint=0,accepted=0,rejected=0;
inline void record(double h) {
    std::uint64_t bits;
    std::memcpy(&bits,&h,sizeof(h));
    fingerprint=(fingerprint^bits)*1099511628211ULL;
    ++accepted;
}

#ifdef CART_STATIC_NUMERIC
} // namespace cartstatic
#include "sparse_runge_kutta.hpp"
namespace cartstatic {
#endif

// Integrate in exactly the native state/parameter order. Missing, finite
// structural-zero entries contribute zero to the original RMS numerator;
// the denominator retains all 43 lanes (primal + 42 native tangents).
template<class T> void integrate(Workspace<T>& w,const Daily& day,
    double& next,double rtol,double atol,Cascade& route,
    const std::vector<double>& eta9,const std::vector<double>& eta1) {
    constexpr bool pilot=std::is_same_v<T,Pilot>;
    #ifdef CART_STATIC_NUMERIC
    const auto rhs=[&](const T& y,T& out){numerical_rhs(day,y,out,eta9,
        eta1);
    };
    if(numeric_method==10 || numeric_method==11)
        fixed_sparse(*w.y,Jet<0>(day.dt),numeric_method==10,rhs,
            NumericRows{});
    else
        adaptive_sparse(*w.y,day.dt,rtol,atol,next,numeric_method,
        pilot?13:69,43,pilot?12:62,rhs,NumericRows{});
#else
    auto& first=w.first;
    auto& second=w.second;
    auto& euler=w.euler;
    if constexpr(pilot)
        day.rhs(*w.y,first);
    double t=0.;
    next=std::max(next,minimum_step);
    for(int trial=0;t<day.dt;++trial) {
        const double end=t+bounded_step(next,day.dt-t),h=end-t;
        if(trial==100000||h<=0.)
            throw std::runtime_error("RK2 step limit");
        const auto& start=*w.y;
        auto& heun=*w.heun;
        if constexpr(pilot) {
            zip([&](auto& e,const auto& y,const auto& f) {
                e=y;
                weighted_add(e,h,f);
            },upper(euler),upper(start),upper(first));
            day.rhs(euler,second);
        } else {
            const auto at_start=day.rhs(start,first);
            zip([&](auto& e,const auto& y,const auto& f) {
                e=y+h*f;
            },
                upper(euler),upper(start),upper(first));
            const auto at_end=day.rhs(euler,second);
            route.prepare(h);
            Jet<routing> e9,e1,r9,r1;
            route.advance(start.Z9,eta9,at_start.main,at_end.main,
                          euler.Z9,heun.Z9,e9,r9);
            route.advance(start.Z1,eta1,at_start.bypass,at_end.bypass,
                          euler.Z1,heun.Z1,e1,r1);
            day.downstream(start.R,at_start,e9,e1,first);
            euler.R=start.R+h*first.R;
            zip([&](auto& e,const auto& y,const auto& f) {
                e=y+h*f;
            },
                lower(euler),lower(start),lower(first));
            day.downstream(start.R,at_start,r9,r1,first);
            day.downstream(start.R+h*first.R,at_end,r9,r1,second);
        }
        double squared=0.;
        const auto acc=[&](double candidate,double estimate) {
            const double scale=atol+rtol*std::abs(candidate);
            const double error=(candidate-estimate)/scale;
            squared+=error*error;
        };
        const auto err=[&](const auto& y,const auto& e) {
            acc(y.value,e.value);
            for(int i=0;i<y.width;++i)
                acc(y.d[i],e.d[i]);
        };
        const auto update=[&](auto& y,const auto& start,const auto& f,
                              const auto& s,const auto& e) {
            y=start;
            weighted_add(y,.5*h,f);
            weighted_add(y,.5*h,s);
            err(y,e);
        };
        zip(update,upper(heun),upper(start),upper(first),upper(second),
            upper(euler));
        if constexpr(!pilot) {
            update(heun.R,start.R,first.R,second.R,euler.R);
            for(int j=0;j<m9;++j)
                err(heun.Z9[j],euler.Z9[j]);
            for(int j=0;j<m1;++j)
                err(heun.Z1[j],euler.Z1[j]);
            zip(update,lower(heun),lower(start),lower(first),lower(second),
                lower(euler));
        }
        const double error=std::sqrt(squared/((pilot?13:69)*43));
        const double factor=std::isfinite(error)
            ? std::clamp(.9/std::sqrt(error),.2,5.) : .2;
        next=h*factor;
        if(error<=1.) {
            record(h);
            std::swap(w.y,w.heun);
            t=end;
            if(day.dt-t<=10*std::numeric_limits<double>::epsilon()*day.dt)
                break;
            if constexpr(pilot)
                day.rhs(*w.y,first);
        } else
            ++rejected;
    }
    #endif
    const double floor=-std::max(1e-7,100*atol);
    auto check=[&](double v){if(!std::isfinite(v)||v<floor)
                              throw std::runtime_error("Invalid state");
                              };
    const auto& y=*w.y;
    int index=0;
    zip([&](const auto& x){
        if(!pilot||index<12)
            check(x.value);
    ++index;
    },
        upper(y));
    if constexpr(!pilot) {
        check(y.R.value);
        for(const auto& x:y.Z9)
            check(x.value);
        for(const auto& x:y.Z1)
            check(x.value);
    }
}

// Set up the daily forcing, derive the same recharge and vegetation
// initialization, then run the full trajectory and export native Q/J.
void simulate(std::size_t n,const double* f,const double* z,
    const double* area,const Parameters& p,const double* dt,
    const double* initial,const double* opt,double* q,double* jac,
    double* balance
#ifdef CART_STATIC_HYBRID
    ,bool split=false,int tail_method=1,double tail_rtol=1e-3,double
        tail_atol=1e-3
#endif
    ) {
#define P(k) p.get<k>()
    const auto eta9=exits(m9,false),eta1=exits(m9,true);
    Cascade route(m9/P(33));
    const Shape<slots<10>> soil_shape(P(10),opt[4]);
    const Shape<slots<17>> dep_shape(P(17),opt[4]);
    double train_days=0,rainfall=0,elevation=0,time=0,year=0;
    Jet<slots<22,23>> veg0=0.;
    std::vector<Jet<slots<22,23>>> vegetation(n);
    for(int b=0;b<5;++b)
        elevation+=area[b]*z[b];
    for(std::size_t i=0;i<n;++i) {
        if(!std::isfinite(dt[i]) || dt[i]<=0. || dt[i]!=dt[0])
            throw std::runtime_error("Invalid or nonuniform duration");
        if(f[4*i+3]) {
            train_days+=dt[i];
        rainfall+=f[4*i];
        }
        vegetation[i]=sigmoid((f[4*i+1]-P(22))/P(23));
        const double w=std::min(dt[i],std::max(365.-time,0.));
        veg0+=w*vegetation[i];
        year+=w;
        time+=dt[i];
    }
    if(train_days<=0.)
        throw std::runtime_error("Empty training mask");
    const int intervals=static_cast<int>(std::lround(1./dt[0]));
    if(intervals<1 || n%intervals || std::abs(intervals*dt[0]-1.)>1e-12)
        throw std::runtime_error("Incomplete or nonuniform day");
    const std::size_t days=n/intervals;
    double mt=0.;
    for(std::size_t i=0;i<days;++i) {
        const auto row=4*i*intervals;
        if(f[row+3])
            mt+=f[row+1]/train_days;
    }
    std::vector<double> ground(days,mt),dg(days);
    double previous=0.,previous_derivative=0.;
    const double tg=p.value[12];
    for(std::size_t lag=1;lag<=std::min<std::size_t>(days,365);++lag) {
        const double value=std::erfc(std::sqrt(tg/lag));
        const double weight=value-previous;
        const double derivative=-std::exp(-tg/lag)/std::sqrt(std::acos(-
            1.)*tg*lag);
        const double dw=derivative-previous_derivative;
        for(std::size_t i=lag-1;i<days;++i) {
            const double anomaly=f[4*(i-lag+1)*intervals+1]-mt;
            ground[i]+=weight*anomaly;
            dg[i]+=dw*anomaly;
        }
        previous=value;
        previous_derivative=derivative;
    }
    const double mean_rain=std::max(rainfall/train_days,.1);
    const auto make_day=[&](std::size_t i,Jet<depression|slots<19>> ref) {
        Daily day{p,dt[i],f[4*i+2]/dt[i],0.,opt[3],opt[4],vegetation[i],
                  {},{}, {},{}, {},ref,ref*P(19),area,soil_shape,dep_shape};
        const double precip=f[4*i]/dt[i],temp=f[4*i+1];
        double cold_area=0.;
        for(int b=0;b<5;++b) {
            const auto warm=temp-P(5)*((z[b]-elevation)/1000.)-P(0);
            if(warm.value<0.) {
                day.snowfall[b]=P(2)*precip;
            cold_area+=area[b];
            }
            else {
                day.melt_demand[b]=P(1)*warm+P(4)*day.pet;
                  day.liquid_rain+=area[b]*precip;
                  }
        }
        day.effective=precip+(P(2)-1.)*precip*cold_area;
        day.sub_demand=P(3)*day.pet;
        const auto gt=chain(ground[i/intervals],P(12),dg[i/intervals]);
        const auto tk=maximum(gt,0.)+273.15;
        day.thermal=-std::log(10.)*247.8*(1./(tk-140.)-1./153.15)
            -P(39)*sigmoid((P(37)-temp)/P(38));
        return day;
    };
    const auto init_upper=[&](auto& y) {
        if(initial) {
            std::size_t k=0;
            zip([&](auto& x){
                if(k<12)
                    x=initial[k];
            ++k;
            },upper(y));
        } else {
            y.U=.5*P(6);
            y.S=.7*P(8);
            y.V=.3*P(14);
            y.D=.5*P(16);
            y.M=veg0/year;
            y.W=.3*P(25);
            y.reserved=mean_rain;
        }
    };
    Workspace<Pilot> pilot;
    init_upper(*pilot.y);
    double next=.001;
    Jet<depression> recharge=0.;
    std::size_t end=n;
    while(end>0&&!f[4*(end-1)+3])
        --end;
    std::size_t pilot_end=end;
#ifdef CART_STATIC_NUMERIC
    if(numeric_method==0 || numeric_method==2) {
#ifdef CART_STATIC_HYBRID
        if(!split)
            pilot_end=n;
#else
        pilot_end=n;
#endif
    }
#endif
    for(std::size_t i=0;i<pilot_end;++i) {
        const auto before=pilot.y->G;
        const auto day=make_day(i,0.);
        integrate(pilot,day,next,opt[0],opt[1],route,eta9,eta1);
        if(f[4*i+3])
            recharge+=pilot.y->G-before;
    }
    const auto reference=maximum(recharge/train_days,1e-6)*P(19);
    Workspace<Full> full;
    init_upper(*full.y);
    next=.001;
    if(initial) {
        full.y->G=initial[12];
        full.y->R=initial[13];
        for(int j=0;j<m9;++j)
            full.y->Z9[j]=initial[14+j];
        for(int j=0;j<m1;++j)
            full.y->Z1[j]=initial[14+m9+j];
    } else {
        full.y->G=reference;
    full.y->R=.5*P(34);
    }
    const auto storage=[&](const Full& y) {
        double v=y.U.value+(1.-p.value[13])*y.S.value+
                 p.value[13]*y.V.value+y.D.value+y.G.value+y.R.value;
        for(int b=0;b<5;++b)
            v+=area[b]*y.I[b].value;
        for(auto& x:y.Z9)
            v+=x.value;
        for(auto& x:y.Z1)
            v+=x.value;
        return v;
    };
    const auto ledger=[](const Full& y) {
        return y.precipitation.value+y.exchange.value-y.ET.value-
            y.loss.value-y.Q.value;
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
            for(auto& x:full.y->Z9)
                append(x);
            for(auto& x:full.y->Z1)
                append(x);
            zip(append,lower(*full.y));
            cartplus::continuous::PrimalContinuation tail{i,state,
                reference.value,0.,
                tail_method==1?next:.001};
            std::fill_n(jac+i*42,(n-i)*42,0.);
            std::array<double,5> tail_opt;
            std::copy_n(opt,5,tail_opt.begin());
            tail_opt[0]=tail_rtol;
            tail_opt[1]=tail_atol;
            cartplus::continuous::simulate(n,f,z,area,p.value,dt,initial,16,
                tail_opt.data(),q,nullptr,balance,tail_method,nullptr,
                    nullptr,
                nullptr,cartplus::continuous::full_sensitivities,&tail);
            return;
        }
#endif
        const auto before=full.y->Q;
        const double volume=storage(*full.y),old_ledger=ledger(*full.y);
        const auto day=make_day(i,reference);
        integrate(full,day,next,opt[0],opt[1],route,eta9,eta1);
        if(q)
            q[i]=full.y->Q.value-before.value;
        if(jac) {
            std::fill_n(jac+i*42,42,0.);
            for(int k=0;k<before.width;++k)
                jac[i*42+before.keys[k]]=full.y->Q.d[k]-before.d[k];
        }
        if(balance)
            balance[i]=storage(*full.y)-volume-(ledger(*full.y)-
            old_ledger);
    }
#undef P
}
} // namespace cartstatic

extern "C" __declspec(dllexport) int cartplus_configured_run(
    std::size_t n,const double* f,const double* z,const double* area,
    const double* p,const double* dt,const double* initial,int m,
    const double* opt,const double* seed,double* q,double* jac,
    double* balance,int solver,double max_step,double min_step) {
    try {
        #ifdef CART_STATIC_NUMERIC
        if(m!=16||!seed||!jac || (solver!=0 && solver!=1 && solver!=2 &&
            solver!=9 && solver!=10 && solver!=11)) return 1;
        cartstatic::numeric_method=solver;
#else
        if(m!=16||solver!=1||!seed||!jac)
            return 1;
#endif
        cartstatic::StepLimits limits(max_step,min_step);
        cartstatic::simulate(n,f,z,area,{p,seed},dt,initial,opt,q,jac,
            balance);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"static: %s\n",
        e.what());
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
    out[3]=0;
}


#ifdef CART_STATIC_HYBRID
extern "C" __declspec(dllexport) int cartplus_configured_training_run(
    std::size_t n,const double* f,const double* z,const double* area,
    const double* p,const double* dt,const double* initial,int m,
    const double* opt,const double* seed,double* q,double* jac,
    double* balance,int solver,double max_step,double min_step,
    int tail_solver,double tail_rtol,double tail_atol) {
    try {
        #ifdef CART_STATIC_NUMERIC
        if(m!=16||!seed||!jac || (solver!=0 && solver!=1 && solver!=2 &&
            solver!=9 && solver!=10 && solver!=11)) return 1;
        cartstatic::numeric_method=solver;
#else
        if(m!=16||solver!=1||!seed||!jac)
            return 1;
#endif
        cartstatic::StepLimits limits(max_step,min_step);
        cartstatic::simulate(n,f,z,area,{p,seed},dt,initial,opt,q,jac,
            balance,
            true,tail_solver,tail_rtol,tail_atol);
            return 0;
    } catch(...) {
        return 1;
    }
}
#endif
