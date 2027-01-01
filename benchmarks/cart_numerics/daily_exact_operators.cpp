// Exact-solution checks of production header routines and their tangents.
#include "../../Native/models/CaRTPlus/cart27_uniform.hpp"
#include "../../Native/models/CaRTPlus/cartplus_runge_kutta.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <complex>

template<class T> T exact_discharge(T k1, T k2) {
    using std::exp;
    const T first=30.0*exp(-2.0*k1);
    const T second=10.0*exp(-2.0*k2)
        +30.0*k1*(exp(-2.0*k1)-exp(-2.0*k2))/(k2-k1);
    return 40.0-first-second;
}

int main() {
    double state_error=0, flow_error=0, derivative_error=0, surface_error=0;
    for (int i=0; i<100; ++i) {
        const double initial=std::pow(10.0,-3.0+6.0*i/99.0);
        const double coefficient=std::pow(10.0,-8.0+7.0*(99-i)/99.0);
        const double denominator=1.0+coefficient*initial;
        const double exact=initial/denominator;
        double water=initial;
        const auto flux=cartplus::advance_groundwater(water,0.,0.,coefficient,0.,1.);
        state_error=std::max(state_error,std::abs(water-exact));
        flow_error=std::max(flow_error,std::abs(flux.discharge-(initial-exact)));
        cartplus::Tangent w(initial), k(coefficient);
        w.slope[0]=1.; k.slope[1]=1.;
        const auto tangent=cartplus::advance_groundwater(
            w,cartplus::Tangent(0),cartplus::Tangent(0),k,
            cartplus::Tangent(0),cartplus::Tangent(1));
        const double dw=1.0/(denominator*denominator);
        const double dk=-initial*initial/(denominator*denominator);
        derivative_error=std::max({derivative_error,std::abs(w.slope[0]-dw),
            std::abs(w.slope[1]-dk)/std::max(1.,std::abs(dk)),
            std::abs(tangent.discharge.slope[0]-(1.-dw)),
            std::abs(tangent.discharge.slope[1]+dk)/std::max(1.,std::abs(dk))});
        const double b=std::pow(10.,-6.+5.*i/99.);
        water=initial;
        const auto surface=cartplus::uniform_surface(water,5.,1.,1e9,b);
        const double expected=initial*std::exp(-b)+4.*(-std::expm1(-b))/b;
        surface_error=std::max(surface_error,std::abs(water-expected));
        if (water<0 || flux.discharge<0 || surface.drainage<0) return 2;
    }
    std::cout << std::setprecision(17)
              << "{\"cases\":100,\"groundwater_state_max_mm\":" << state_error
              << ",\"groundwater_flow_max_mm\":" << flow_error
              << ",\"groundwater_scaled_derivative_max\":" << derivative_error
              << ",\"surface_state_max_mm\":" << surface_error
              << ",\"integrator\":[";
    const double exact=exact_discharge(.7,.2);
    const double first_derivative=std::imag(exact_discharge(
        std::complex<double>(.7,1e-20),std::complex<double>(.2,0)))/1e-20;
    const double second_derivative=std::imag(exact_discharge(
        std::complex<double>(.7,0),std::complex<double>(.2,1e-20)))/1e-20;
    bool first=true;
    for (int method=0; method<2; ++method) {
        for (int steps=8; steps<=512; steps*=2) {
            cartplus::continuous::StepLimits limits(2.0/steps,0.);
            cartplus::Tangent k1(.7),k2(.2);
            k1.slope[0]=1.;k2.slope[1]=1.;
            std::vector<cartplus::Tangent> y={30.,10.,0.};
            const auto rhs=[&](const auto& x, auto& rate) {
                rate[0]=-k1*x[0];
                rate[1]=k1*x[0]-k2*x[1];
                rate[2]=k2*x[1];
            };
            cartplus::continuous::integrate_fixed(y,rhs,2.,method==1);
            const double jerror=std::hypot(y[2].slope[0]-first_derivative,
                                             y[2].slope[1]-second_derivative);
            if (!first) std::cout << ',';
            first=false;
            std::cout << "{\"method\":\"" << (method==1 ? "Heun" : "Euler")
                      << "\",\"h\":" << 2.0/steps
                      << ",\"q_error\":" << std::abs(y[2].value-exact)
                      << ",\"j_error\":" << jerror << '}';
        }
    }
    std::cout << "]}\n";
    return 0;
}
