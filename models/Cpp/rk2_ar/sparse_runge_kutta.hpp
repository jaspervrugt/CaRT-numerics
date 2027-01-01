// Runge-Kutta integration of state-specific, statically sparse tangents.
// The row visitor traverses states in the original dense order. Omitted
// structural zeros contribute zero; all native lanes remain in the RMS
// denominator. Solver coefficients and controllers match the dense code.
#pragma once

namespace cartstatic {

// Advance fixed Euler or Heun, including derivatives of event duration.
// State is modified in place; rows visits corresponding state components.
template<class T, class Duration, class Rhs, class Rows>
void fixed_sparse(T& y, const Duration& duration, bool heun,
                  const Rhs& rhs, const Rows& rows) {
    const double steps = std::ceil(duration.value /
                                   cartplus::continuous::maximum_step);
    if (steps < 1 || steps > 1000000)
        throw std::runtime_error("Invalid fixed-step count");
    const auto h = duration / static_cast<int>(steps);
    T first, second, stage;
    for (int step = 0; step < static_cast<int>(steps); ++step) {
        rhs(y,first);
        rows([&](auto& s,const auto& x,const auto& f) {
            s=x+h*f;
        },
             stage,y,first);
        if (heun) {
            rhs(stage,second);
            rows([&](auto& x,const auto& f,const auto& g) {
                x=x+(h*.5)*(f+g);
            },y,first,second);
        } else
            y=stage;
        record(h.value);
    }
}

// Advance one forcing/event segment with a numerical routing RHS.
// method: 0 DOP853; 1 RK2; 2 RK23; 9 RK45. next is the proposed step.
// nrows and width specify the original dense error norm dimensions.
template<class T, class Rhs, class Rows>
void adaptive_sparse(T& y, double dt, double rtol, double atol,
                     double& next, int method, int nrows, int width,
                     int stores, const Rhs& rhs, const Rows& rows) {
    using namespace cartplus::continuous;
    constexpr double a45[7][7] = {{}, {1./5}, {3./40,9./40},
        {44./45,-56./15,32./9},
        {19372./6561,-25360./2187,64448./6561,-212./729},
        {9017./3168,-355./33,46732./5247,49./176,-5103./18656},
        {35./384,0,500./1113,125./192,-2187./6784,11./84}};
    constexpr double b4[7] = {5179./57600,0,7571./16695,393./640,
                              -92097./339200,187./2100,1./40};
    std::array<T,13> k;
    T stage, candidate, error3, error5;
    auto add = [&](T& target,double weight,const T& source) {
        rows([&](auto& x,const auto& f){
            weighted_add(x,weight,f);
        },
             target,source);
    };
    auto zero = [&](T& target){
        rows([](auto& x) {
            x=0.;
        },target);
    };
    zero(error3);
    rhs(y,k[0]);
    double t=0.;
    double h = method==0 ? std::min(dt,std::max(.001,minimum_step))
                         : std::max(next,minimum_step);
    bool was_rejected=false;
    for (int trial=0; t<dt; ++trial) {
        if (method==0 && h<10*(std::nextafter(t,dt+1)-t))
            throw std::runtime_error("Sparse DOP853 step limit");
        const double end = t+bounded_step(h,dt-t);
        h = method==9 ? bounded_step(h,dt-t) : end-t;
        if (trial>=100000 || h<=0. || t+h<=t)
            throw std::runtime_error("Sparse adaptive step limit");
        double sq=0., norm3=0.;
        auto accumulate = [&](double e,double old,double proposed) {
            const double scale=atol+rtol*std::max(std::abs(old),
                                                  std::abs(proposed));
            sq+=(e/scale)*(e/scale);
        };
        if (method==1) {
            stage=y;
            add(stage,h,k[0]);
            rhs(stage,k[1]);
            candidate=y;
            add(candidate,.5*h,k[0]);
            add(candidate,.5*h,k[1]);
            rows([&](const auto& c,const auto& e) {
                const auto acc=[&](double v,double u) {
                    const double r=(v-u)/(atol+rtol*std::abs(v));
                    sq+=r*r;
                };
                acc(c.value,e.value);
                for(int j=0;j<c.width;++j)
                    acc(c.d[j],e.d[j]);
            },candidate,stage);
        } else if (method==2) {
            stage=y;
            add(stage,h*.5,k[0]);
            rhs(stage,k[1]);
            stage=y;
            add(stage,h*.75,k[1]);
            rhs(stage,k[2]);
            candidate=y;
            add(candidate,h*(2./9),k[0]);
            add(candidate,h/3,k[1]);
            add(candidate,h*(4./9),k[2]);
            int j=0;
            bool admissible=true;
            const double floor=-std::max(1e-7,100*atol);
            rows([&](const auto& x){if(j++<stores)
                admissible &= x.value>=floor;
                },candidate);
            if(!admissible) {
                h*=.5;
            next=h;
            ++rejected;
            continue;
            }
            rhs(candidate,k[3]);
            zero(error5);
            add(error5,h*(5./72),k[0]);
            add(error5,-h/12,k[1]);
            add(error5,-h/9,k[2]);
            add(error5,h/8,k[3]);
        } else if (method==9) {
            for(int s=1;s<7;++s) {
                stage=y;
                for(int l=0;l<s;++l)
                    if(a45[s][l])
                    add(stage,h*a45[s][l],k[l]);
                rhs(stage,k[s]);
            }
            candidate=stage;
            zero(error5);
            for(int s=0;s<7;++s)
                add(error5,h*(a45[6][s]-b4[s]),k[s]);
        } else if(method==0) {
            for(int s=1;s<=12;++s) {
                zero(stage);
                const double* weights=
                    s==12?cartplus::dop853::b:cartplus::dop853::a[s];
                for(int l=0;l<s;++l)
                    if(weights[l])
                    add(stage,weights[l],k[l]);
                candidate=y;
                add(candidate,h,stage);
                rhs(candidate,k[s]);
            }
            zero(error5);
            zero(error3);
            for(int s=0;s<=12;++s) {
                if(cartplus::dop853::e5[s])
                    add(error5,
                    cartplus::dop853::e5[s],k[s]);
                if(cartplus::dop853::e3[s])
                    add(error3,
                    cartplus::dop853::e3[s],k[s]);
            }
        } else
            throw std::runtime_error("Unsupported sparse solver");
        if(method!=1) {
            rows([&](const auto& e,const auto& e3,const auto& old,
                     const auto& c) {
                auto acc=[&](double d5,double d3,double x,double v) {
                    accumulate(d5,x,v);
                    if(method==0) {
                        const double scale=atol+rtol*std::max(std::abs(x),
                                                              std::abs(v));
                        norm3+=(d3/scale)*(d3/scale);
                    }
                };
                acc(e.value,e3.value,old.value,c.value);
                for(int j=0;j<e.width;++j)
                    acc(e.d[j],e3.d[j],old.d[j],c.d[j]);
            },error5,error3,y,candidate);
        }
        const double error=method==0
            ? (sq==0. && norm3==0. ? 0. :
                h*sq/std::sqrt((sq+.01*norm3)*nrows*width))
            : std::sqrt(sq/(nrows*width));
        const double exponent=method==0?-.125:method==2?-1./3:-.2;
        const double factor=std::isfinite(error) ? std::clamp(
            method==1?.9/std::sqrt(error):.9*std::pow(error,exponent),
            .2,method==0?10.:5.) : .2;
        const bool accept=method==0?error<1.:error<=1.;
        const double following=h*(method==0 && accept && was_rejected
                                  ? std::min(factor,1.) : factor);
        if(accept) {
            record(h);
            y=candidate;
            t=method==9?t+h:end;
            if(method==2)
                k[0]=k[3];
            else if(method==9)
                k[0]=k[6];
            else if(method==0)
                k[0]=k[12];
            else if(dt-t>10*std::numeric_limits<double>::epsilon()*dt)
                rhs(y,k[0]);
        } else
            ++rejected;
        h=following;
        next=h;
        was_rejected=!accept;
        if(accept && (method==1 || method==2) &&
           dt-t<=10*std::numeric_limits<double>::epsilon()*dt) break;
    }
}
} // namespace cartstatic
