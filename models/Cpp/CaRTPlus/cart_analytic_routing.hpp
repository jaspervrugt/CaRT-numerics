// Analytical routing for CaRTA and CaRTA+: exact exponential action with
// affine inflow. Exit probabilities are fixed; only lambda has tangents.
#pragma once
#include "cartplus_runge_kutta.hpp"

namespace cartplus::continuous {

template<class S> class AnalyticCascade {
    const S lambda_;
    std::vector<double> p_, dp_, a_, da_, b_, db_;
    double h_ = 0.;
public:
    AnalyticCascade(const S& lambda, int n) : lambda_(lambda), p_(n+1),
        dp_(n), a_(n), da_(n), b_(n), db_(n) {}

    // p_j is Poisson(x); A and B integrate constant and linear inflow.
    // Upper tails are summed positively when subtraction would cancel.
    void prepare(double h) {
        if (h == h_)
            return;
        h_ = h;
        const long double x = h*primal(lambda_);
        if (!(x > 0) || !std::isfinite(x))
            throw std::runtime_error("Invalid analytic routing rate");
        const int n = static_cast<int>(a_.size());
        std::vector<long double> p(n+1), tail(n+1);
        p[0] = std::exp(-x);
        for (int j=1; j<=n; ++j)
            p[j] = p[j-1]*x/j;
        long double cdf=0;
        for (int j=0; j<=n; ++j) {
            cdf += p[j];
            if (j < x)
                tail[j] = std::max(0.L,1.L-cdf);
            else {
                long double term = p[j]*x/(j+1), total=term;
                for (int k=j+2; k<j+10000; ++k) {
                    term *= x/k;
                    total += term;
                    if (term <= total*1e-19L)
                        break;
                }
                tail[j]=total;
            }
        }
        for (int j=0; j<n; ++j) {
            p_[j]=static_cast<double>(p[j]);
            dp_[j]=static_cast<double>(j ? p[j-1]-p[j] : -p[j]);
            const long double aa = h*tail[j]/x;
            const long double bb = h*(tail[j]-(j+1)*tail[j+1]/x)/x;
            a_[j]=static_cast<double>(aa);
            b_[j]=static_cast<double>(bb);
            da_[j]=static_cast<double>((h*p[j]-aa)/x);
            db_[j]=static_cast<double>((aa-2*bb)/x);
        }
    }

    // Exact state for piecewise constant (Euler) and affine (Heun) input.
    // Both share the homogeneous action. Outlet volume follows
    // conservation.
    void advance(const std::vector<S>& start, int off,
                 const std::vector<double>& eta, const S& u0, const S& u1,
                 std::vector<S>& euler, std::vector<S>& heun,
                 S& e_release, S& h_release, int stride=1) const {
        const S change=u1-u0;
        S ev=h_*u0, hv=.5*h_*(u0+u1);
        double inlet_survival=1.;
        for (int j=0; j<static_cast<int>(eta.size()); ++j) {
            S base=0.;
            double d=0., survival=1.;
            for (int k=j; k>=0; --k) {
                const int lag=j-k;
                weighted_add(base,survival*p_[lag],start[off+stride*k]);
                d += survival*dp_[lag]*primal(start[off+stride*k]);
                if (k)
                    survival *= 1.-eta[k-1];
            }
            weighted_add(base,inlet_survival*a_[j],u0);
            d += inlet_survival*da_[j]*primal(u0);
            if constexpr (std::is_same_v<S,Tangent>)
                for (std::size_t k=0;k<parameter_count;++k)
                    base.slope[k] += d*h_*lambda_.slope[k];
            euler[off+stride*j]=base;
            weighted_add(base,inlet_survival*b_[j],change);
            if constexpr (std::is_same_v<S,Tangent>)
                for (std::size_t k=0;k<parameter_count;++k)
                    base.slope[k] += inlet_survival*db_[j]*
                        primal(change)*h_*lambda_.slope[k];
            heun[off+stride*j]=base;
            ev += start[off+stride*j]-euler[off+stride*j];
            hv += start[off+stride*j]-heun[off+stride*j];
            inlet_survival *= 1.-eta[j];
        }
        e_release=ev/h_;
        h_release=hv/h_;
    }
};
} // namespace cartplus::continuous
