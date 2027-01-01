// Packed cascade tangent action. Used only in the experimental build.
// A common union of dependencies is gathered once for both RK2 estimates.
// The triangular routing action then runs over contiguous active lanes.
#ifdef CART_PACKED_ROUTING
    static constexpr std::size_t packed_width = (parameter_count+3)/4*4;
    using Packed = std::array<double,packed_width>;
    mutable std::vector<Packed> packed_start_;

    /**
     * advance_packed: Advance a cascade using a compact tangent block.
     *
     * INPUT ARGUMENTS:
     * start : Incoming complete augmented state vector.
     * off   : Offset of the first store of this cascade.
     * eta   : Fixed exit fractions.
     * u0,u1 : Initial and Euler-predicted inlet rates and sensitivities.
     *
     * OUTPUT ARGUMENTS:
     * euler,heun : Updated state/derivatives in the original coordinates.
     * e_release,h_release : Conservative mean outlet rates.
     * Returns false if nonfinite arithmetic requires the dense fallback.
     */
    bool advance_packed(const std::vector<Tangent>& start, int off,
                        const std::vector<double>& eta,
                        const Tangent& u0, const Tangent& u1,
                        std::vector<Tangent>& euler,
                        std::vector<Tangent>& heun,
                        Tangent& e_release, Tangent& h_release) const {
        if constexpr (!std::is_same_v<S,Tangent>) return false;
        else {
            for (std::size_t j=0;j<eta.size();++j)
                if (!std::isfinite(p_[j]) || !std::isfinite(dp_[j]) ||
                    !std::isfinite(a_[j]) || !std::isfinite(da_[j]) ||
                    !std::isfinite(b_[j]) || !std::isfinite(db_[j]))
                    return false;

            const Tangent change=u1-u0;
            Dependency mask=u0.dependencies | u1.dependencies |
                            lambda_.dependencies;
            for (std::size_t j=0;j<eta.size();++j)
                mask |= start[off+j].dependencies;
            std::array<unsigned,parameter_count> lanes{};
            std::size_t active=0;
            for (auto rem=mask; rem; rem &= rem-1)
                lanes[active++]=__builtin_ctzll(rem);
            const std::size_t width=(active+3)/4*4;

            // Gather only once; pad to a multiple of the SIMD width.
            packed_start_.resize(eta.size());
            const auto gather=[&](Packed& dest,const Tangent& src) {
                for (std::size_t k=0;k<active;++k)
                    dest[k]=src.slope[lanes[k]];
                for (std::size_t k=active;k<width;++k) dest[k]=0.;
            };
            for (std::size_t j=0;j<eta.size();++j)
                gather(packed_start_[j],start[off+j]);
            Packed input{},delta{},rate{};
            gather(input,u0); gather(delta,change); gather(rate,lambda_);

            const auto add=[width](Packed& target,double w,
                                   const Packed& source) {
                const auto weight=_mm256_set1_pd(w);
                for (std::size_t k=0;k<width;k+=4) {
                    const auto a=_mm256_loadu_pd(target.data()+k);
                    const auto b=_mm256_loadu_pd(source.data()+k);
                    _mm256_storeu_pd(target.data()+k,
                        _mm256_add_pd(a,_mm256_mul_pd(weight,b)));
                }
            };
            const auto scatter=[&](double value,const Packed& compact,
                                   Dependency support) {
                Tangent out(value);
                out.dependencies=support;
                for (std::size_t k=0;k<active;++k)
                    out.slope[lanes[k]]=compact[k];
                return out;
            };

            Tangent ev=h_*u0,hv=.5*h_*(u0+u1);
            double inlet_survival=1.;
            Dependency support=u0.dependencies | lambda_.dependencies;
            for (int j=0;j<static_cast<int>(eta.size());++j) {
                Packed base{};
                double value=0.,d=0.,survival=1.;
                support |= start[off+j].dependencies;
                for (int k=j;k>=0;--k) {
                    const int lag=j-k;
                    const double weight=survival*p_[lag];
                    value += weight*primal(start[off+k]);
                    add(base,weight,packed_start_[k]);
                    d += survival*dp_[lag]*primal(start[off+k]);
                    if (k) survival *= 1.-eta[k-1];
                }
                const double w=inlet_survival*a_[j];
                value += w*primal(u0);
                add(base,w,input);
                d += inlet_survival*da_[j]*primal(u0);
                if (!std::isfinite(d*h_)) return false;
                add(base,d*h_,rate);
                euler[off+j]=scatter(value,base,support);

                const double v=inlet_survival*b_[j];
                value += v*primal(change);
                add(base,v,delta);
                const double dr=inlet_survival*db_[j]*primal(change)*h_;
                if (!std::isfinite(dr)) return false;
                add(base,dr,rate);
                heun[off+j]=scatter(value,base,support|change.dependencies);
                ev += start[off+j]-euler[off+j];
                hv += start[off+j]-heun[off+j];
                inlet_survival *= 1.-eta[j];
            }
            e_release=ev/h_; h_release=hv/h_;
            return true;
        }
    }
#endif
