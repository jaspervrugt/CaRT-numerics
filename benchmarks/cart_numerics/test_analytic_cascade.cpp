// Standalone numerical test driver for the analytical cascade kernel.
#define CART_ODE_TANGENTS
#include "../../Native/models/CaRTPlus/cart_analytic_routing.hpp"
#include <iostream>
#include <iomanip>
using namespace cartplus;
using namespace cartplus::continuous;
int main() {
    const int m=16;
    auto eta=exits(m,true);
    for (double rate: {0.01,1.,16.,195.,384.}) {
        for (double h: {0.001,0.1,1.}) {
            Tangent l(rate);l.slope[0]=1.;
            AnalyticCascade<Tangent> route(l,2*m);route.prepare(h);
            std::vector<Tangent> start(2*m),e(2*m),r(2*m);
            for(int j=0;j<2*m;++j)start[j]=.5+.01*j;
            Tangent u0(1.7),u1(3.2),er,hr;u0.slope[1]=1.;u1.slope[2]=1.;
            route.advance(start,0,eta,u0,u1,e,r,er,hr);
            std::cout<<std::setprecision(17)<<rate<<' '<<h;
            for (auto v:r)std::cout<<' '<<v.value<<' '<<v.slope[0]<<' '<<v.slope[1]<<' '<<v.slope[2];
            std::cout<<' '<<hr.value<<' '<<hr.slope[0]<<' '<<hr.slope[1]<<' '<<hr.slope[2]<<'\n';
        }
    }
}
