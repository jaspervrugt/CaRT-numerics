// Fixed-size forward derivatives for CaRT+.
// A type carries its immutable structural support, not a runtime mask.
#pragma once
#include <array>
#include <cstdint>
#include <cmath>
#include <type_traits>
#include <utility>

namespace cartstatic {
using Mask = std::uint64_t;
template<int... K> constexpr Mask slots = ((Mask(1)<<K) | ... | Mask(0));
// INPUT: bit mask m. OUTPUT: number of active parameter slots.
constexpr int count(Mask m) {
    int n=0;
    for (;m;m&=m-1)
        ++n;
    return n;
}
// INPUT: compile-time mask M. OUTPUT: ordered native slot indices.
template<Mask M> constexpr auto indices() {
    std::array<int,count(M)> out{};
    int j=0;
    for (int k=0;k<42;++k)
        if (M&(Mask(1)<<k))
            out[j++]=k;
    return out;
}

// A primal and exactly count(M) derivative doubles, in native slot order.
// Conversion widens support only; narrowing is a compile-time error.
template<Mask M> struct Jet {
    static constexpr Mask support=M;
    static constexpr int width=count(M);
    static constexpr auto keys=indices<M>();
    double value=0.;
    std::array<double,width> d{};
    Jet()=default;
    Jet(double v):value(v) {}
    template<int K> double lane() const {
        if constexpr (M&(Mask(1)<<K))
            return d[count(M&((Mask(1)<<K)-1))];
        else
            return 0.;
    }
    template<Mask N,std::size_t... I>
    void widen(const Jet<N>& x,std::index_sequence<I...>) {
        ((d[I]=x.template lane<keys[I]>()),...);
    }
    template<Mask N> Jet(const Jet<N>& x):value(x.value) {
        static_assert((N&~M)==0,"Missing structural dependency");
        widen(x,std::make_index_sequence<width>{});
    }
    template<Mask N> Jet& operator=(const Jet<N>& x) {
        static_assert((N&~M)==0,"Missing structural dependency");
        value=x.value;
        widen(x,std::make_index_sequence<width>{});
        return *this;
    }
    Jet& operator=(double v) {
        value=v;
        d.fill(0.);
        return *this;
    }
};

// Chain rule. The union is resolved at compile time. Equal supports use a
// contiguous loop; distinct supports use constant-index generated lanes.
template<Mask A,Mask B,std::size_t... I>
auto combine(double value,const Jet<A>& a,double da,const Jet<B>& b,
             double db,std::index_sequence<I...>) {
    Jet<A|B> r(value);
    ((r.d[I]=da*a.template lane<Jet<A|B>::keys[I]>()+
              db*b.template lane<Jet<A|B>::keys[I]>()),...);
    return r;
}
template<Mask A,Mask B>
auto chain(double value,const Jet<A>& a,double da,const Jet<B>& b,
           double db) {
    if constexpr(A==B) {
        Jet<A> r(value);
        for (int i=0;i<r.width;++i)
            r.d[i]=da*a.d[i]+db*b.d[i];
        return r;
    } else
        return combine(value,a,da,b,db,
                          std::make_index_sequence<count(A|B)>{});
}
template<Mask M> auto chain(double value,const Jet<M>& x,double dx) {
    Jet<M> r(value);
    for (int i=0;i<r.width;++i)
        r.d[i]=dx*x.d[i];
    return r;
}

// Arithmetic overloads take numeric or Jet operands a and b.
// OUTPUT: primal result with the exact union of derivative supports.
template<Mask A,Mask B> auto operator+(const Jet<A>& a,const Jet<B>& b) {
    return chain(a.value+b.value,a,1.,b,1.);
}
template<Mask A,Mask B> auto operator-(const Jet<A>& a,const Jet<B>& b) {
    return chain(a.value-b.value,a,1.,b,-1.);
}
template<Mask A,Mask B> auto operator*(const Jet<A>& a,const Jet<B>& b) {
    return chain(a.value*b.value,a,b.value,b,a.value);
}
template<Mask A,Mask B> auto operator/(const Jet<A>& a,const Jet<B>& b) {
    const double q=a.value/b.value, inv=1./b.value;
    return chain(q,a,inv,b,-q*inv);
}
template<Mask M> auto operator-(const Jet<M>& a) {
    return chain(-a.value,a,-1.);
}
template<Mask M> auto operator+(Jet<M> a,double b) {
    a.value+=b;
    return a;
}
template<Mask M> auto operator+(double a,Jet<M> b) {
    return b+a;
}
template<Mask M> auto operator-(const Jet<M>& a,double b) {
    return a+(-b);
}
template<Mask M> auto operator-(double a,const Jet<M>& b) {
    auto r=-b;
    r.value+=a;
    return r;
}
template<Mask M> auto operator*(const Jet<M>& a,double b) {
    return chain(a.value*b,a,b);
}
template<Mask M> auto operator*(double a,const Jet<M>& b) {
    return b*a;
}
template<Mask M> auto operator/(const Jet<M>& a,double b) {
    return chain(a.value/b,a,1./b);
}
template<Mask M> auto operator/(double a,const Jet<M>& b) {
    const double q=a/b.value;
    return chain(q,b,-q/b.value);
}
template<Mask A,Mask B> Jet<A>& operator+=(Jet<A>& a,const Jet<B>& b) {
    a=a+b;
    return a;
}
// Unary functions take Jet a (and scalar exponent b for pow).
// OUTPUT: transformed primal and chain-rule derivatives.
template<Mask M> auto exp(const Jet<M>& a) {
    const double v=std::exp(a.value);
    return chain(v,a,v);
}
template<Mask M> auto expm1(const Jet<M>& a) {
    return chain(std::expm1(a.value),a,std::exp(a.value));
}
template<Mask M> auto log(const Jet<M>& a) {
    return chain(std::log(a.value),a,1./a.value);
}
template<Mask M> auto log1p(const Jet<M>& a) {
    return chain(std::log1p(a.value),a,1./(1.+a.value));
}
template<Mask M> auto tanh(const Jet<M>& a) {
    const double v=std::tanh(a.value);
    return chain(v,a,1.-v*v);
}
template<Mask M> auto pow(const Jet<M>& a,double b) {
    return chain(std::pow(a.value,b),a,b*std::pow(a.value,b-1.));
}
// Branch selection takes numeric or Jet operands a and b.
// OUTPUT: selected primal and its active branch derivatives.
template<Mask M> auto maximum(const Jet<M>& a,double b) {
    return a.value<b ? Jet<M>(b) : a;
}
template<Mask M> auto minimum(const Jet<M>& a,double b) {
    return b<a.value ? Jet<M>(b) : a;
}
template<Mask A,Mask B> auto maximum(const Jet<A>& a,const Jet<B>& b) {
    return a.value<b.value ? Jet<A|B>(b) : Jet<A|B>(a);
}
template<Mask A,Mask B> auto minimum(const Jet<A>& a,const Jet<B>& b) {
    return b.value<a.value ? Jet<A|B>(b) : Jet<A|B>(a);
}
template<Mask M> auto bounded(const Jet<M>& a,double lo,double hi) {
    return minimum(maximum(a,lo),hi);
}
template<Mask M> auto sigmoid(const Jet<M>& a) {
    if (!(a.value<0.))
        return 1./(1.+exp(-a));
    const auto e=exp(a);
    return e/(1.+e);
}

// In-place weighted addition preserves the RK2-AR operation order.
template<Mask M> void weighted_add(Jet<M>& a,double w,const Jet<M>& b) {
    a.value+=w*b.value;
    for (int k=0;k<a.width;++k)
        a.d[k]+=w*b.d[k];
}
} // namespace cartstatic
