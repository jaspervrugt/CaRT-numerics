"""Build isolated structural-sensitivity experiments using unchanged model laws.

Each tangent records the union of parameter dependencies through the
selected analytic operations. No small derivative is ever discarded.
The dense backing array and original adaptive RMS denominator are retained.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'Native/models/CaRTPlus'
OUT = ROOT / 'results/cart_sparse_experimental'
OUT.mkdir(exist_ok=True)
FLAGS = ['-std=c++17', '-O3', '-march=x86-64-v3', '-ffp-contract=off',
         '-DCART_FAST_SCALAR', '-DCART_REUSE_STAGES', '-DCART_UNINIT_CHAIN',
         '-DCART_UNROLL_DOP', '-DCART_PRECOMPUTE_EXACT', '-DCART27_ODE',
         '-DCART_ANALYTIC_MODEL', '-shared', '-static']


def replace_once(text, old, new):
    """Replace a single verified source anchor; reject source drift."""
    if text.count(old) != 1:
        raise ValueError(f'Unexpected anchor count: {old[:80]}')
    return text.replace(old, new, 1)


def prepare():
    """Copy source into a private build directory and add sparse hooks."""
    for p in SRC.glob('*.hpp'):
        shutil.copy2(p, OUT / p.name)
    tangent = OUT / 'cartplus_tangent.hpp'
    s = tangent.read_text()
    s = s.replace('#include <cstddef>', '#include <cstddef>\n#include <cstdint>\n#include <algorithm>\n#include <immintrin.h>')
    s = replace_once(s, 'struct Tangent {', '''// Dependency sets represent analytic graph paths, not derivative magnitude.
#ifdef CART_STRUCTURAL
using Dependency = std::uint64_t;
inline constexpr Dependency all_dependencies = (Dependency(1)<<parameter_count)-1;
#endif

#ifdef CART_PREFIX
inline constexpr std::array<unsigned,42> parameter_lane = {0,1,2,3,4,5,10,11,13,14,15,12,32,20,16,17,21,22,23,30,31,6,7,8,9,18,19,24,25,26,27,41,28,29,36,37,38,33,34,35,39,40};
inline std::uint64_t native_mask(std::uint64_t mask) {
    std::uint64_t out=0;
    for (unsigned k=0;k<42;++k)
        if (mask & (std::uint64_t(1)<<parameter_lane[k]))
            out |= std::uint64_t(1)<<k;
    return out;
}
inline std::size_t active_prefix(Dependency mask) {
    return mask ? 64-__builtin_clzll(mask) : 0;
}
#endif
struct Tangent {
#ifdef CART_STRUCTURAL
    Dependency dependencies = 0;
#endif''')
    # The dense fallback is required for nonfinite chain factors: 0*Inf
    # must not silently become zero. Sparse kernels otherwise keep all
    # absent slots exactly zero for the legacy exporters and diagnostics.
    loc = s.index('    static Tangent chain(double value, const Tangent& x, double factor) {')
    i = s.index('        std::size_t j = 0;', loc)
    s = s[:i] + '''#ifdef CART_STRUCTURAL
        if (std::isfinite(factor)) {
            result.dependencies = x.dependencies;
#if defined(CART_LAZY)
            const auto v=_mm256_set1_pd(factor);
            for (auto mask=groups(x.dependencies);mask;mask&=mask-1) {
                const std::size_t k=__builtin_ctzll(mask);
                if (k+4<=parameter_count)
                    _mm256_storeu_pd(result.slope.data()+k,_mm256_mul_pd(v,_mm256_loadu_pd(x.slope.data()+k)));
                else for (std::size_t j=k;j<parameter_count;++j) result.slope[j]=factor*x.slope[j];
            }
#elif defined(CART_PREFIX)
            result.slope.fill(0.);
            const auto end=active_prefix(x.dependencies);
            for (std::size_t k=0;k<end;++k)
                result.slope[k]=factor*x.slope[k];
#elif defined(CART_SPARSE_LANES)
            result.slope.fill(0.);
            for (auto mask=x.dependencies; mask; mask &= mask-1) {
                const auto k = __builtin_ctzll(mask);
                result.slope[k] = factor*x.slope[k];
            }
#else
            const auto scale = _mm256_set1_pd(factor);
            const auto zero = _mm256_setzero_pd();
            for (std::size_t k=0; k+4<=parameter_count; k+=4) {
                const auto v = (x.dependencies & (Dependency(15)<<k))
                    ? _mm256_mul_pd(scale,_mm256_loadu_pd(x.slope.data()+k))
                    : zero;
                _mm256_storeu_pd(result.slope.data()+k,v);
            }
            for (std::size_t k=parameter_count/4*4; k<parameter_count; ++k)
                result.slope[k] = factor*x.slope[k];
#endif
            return result;
        }
        result.dependencies = all_dependencies;
#ifdef CART_LAZY
        for (std::size_t k=0;k<parameter_count;++k)
            result.slope[k]=factor*x.derivative(k);
        return result;
#endif
#endif
''' + s[i:]
    loc = s.index('    static Tangent chain(double value, const Tangent& x, double dx,')
    i = s.index('        std::size_t j = 0;', loc)
    s = s[:i] + '''#ifdef CART_STRUCTURAL
        if (std::isfinite(dx) && std::isfinite(dy)) {
            const auto mask = x.dependencies | y.dependencies;
            result.dependencies = mask;
#if defined(CART_LAZY)
            const auto ax=_mm256_set1_pd(dx),ay=_mm256_set1_pd(dy);
            const auto zero=_mm256_setzero_pd();
            for (auto blocks=groups(mask);blocks;blocks&=blocks-1) {
                const std::size_t k=__builtin_ctzll(blocks);
                const auto group=Dependency(15)<<k;
                if (k+4<=parameter_count) {
                    const auto a=x.dependencies&group ? _mm256_loadu_pd(x.slope.data()+k) : zero;
                    const auto b=y.dependencies&group ? _mm256_loadu_pd(y.slope.data()+k) : zero;
                    _mm256_storeu_pd(result.slope.data()+k,_mm256_add_pd(_mm256_mul_pd(ax,a),_mm256_mul_pd(ay,b)));
                } else for (std::size_t j=k;j<parameter_count;++j)
                    result.slope[j]=dx*x.derivative(j)+dy*y.derivative(j);
            }
#elif defined(CART_PREFIX)
            result.slope.fill(0.);
            const auto end=active_prefix(mask);
            for (std::size_t k=0;k<end;++k)
                result.slope[k]=dx*x.slope[k]+dy*y.slope[k];
#elif defined(CART_SPARSE_LANES)
            result.slope.fill(0.);
            for (auto remaining=mask; remaining; remaining &= remaining-1) {
                const auto k = __builtin_ctzll(remaining);
                result.slope[k] = dx*x.slope[k] + dy*y.slope[k];
            }
#else
            const auto ax = _mm256_set1_pd(dx), ay = _mm256_set1_pd(dy);
            const auto zero = _mm256_setzero_pd();
            for (std::size_t k=0; k+4<=parameter_count; k+=4) {
                const auto group = Dependency(15)<<k;
                auto v = zero;
                if (mask & group) {
                    const auto a = _mm256_loadu_pd(x.slope.data()+k);
                    const auto b = _mm256_loadu_pd(y.slope.data()+k);
                    v = _mm256_add_pd(_mm256_mul_pd(ax,a),_mm256_mul_pd(ay,b));
                }
                _mm256_storeu_pd(result.slope.data()+k,v);
            }
            for (std::size_t k=parameter_count/4*4; k<parameter_count; ++k)
                result.slope[k] = dx*x.slope[k]+dy*y.slope[k];
#endif
            return result;
        }
        result.dependencies = all_dependencies;
#ifdef CART_LAZY
        for (std::size_t k=0;k<parameter_count;++k)
            result.slope[k]=dx*x.derivative(k)+dy*y.derivative(k);
        return result;
#endif
#endif
''' + s[i:]
    s = replace_once(s, '        , slope{}\n#endif\n    {}\n', '#ifndef CART_LAZY\n        , slope{}\n#endif\n#endif\n    {}\n\n#ifdef CART_LAZY\n    // Four-lane blocks are allocated inline but only populated if their\n    // dependency set is nonempty. Every populated block has defined lanes.\n    static Dependency groups(Dependency mask) {\n        return (mask | (mask>>1) | (mask>>2) | (mask>>3)) &\n               0x1111111111111111ULL;\n    }\n    double derivative(std::size_t k) const {\n        return dependencies & (Dependency(1)<<k) ? slope[k] : 0.;\n    }\n    void add_derivative(std::size_t k, double v) {\n        const auto start=k/4*4;\n        if (!(dependencies & (Dependency(15)<<start)))\n            for (std::size_t j=start;j<std::min(start+4,parameter_count);++j)\n                slope[j]=0.;\n        slope[k]+=v;\n        dependencies |= Dependency(1)<<k;\n    }\n    Tangent(const Tangent& other) { *this=other; }\n    Tangent& operator=(const Tangent& other) {\n        if (this==&other) return *this;\n        value=other.value;\n        dependencies=other.dependencies;\n        for (auto mask=groups(dependencies);mask;mask&=mask-1) {\n            const std::size_t k=__builtin_ctzll(mask);\n            if (k+4<=parameter_count)\n                _mm256_storeu_pd(slope.data()+k,_mm256_loadu_pd(other.slope.data()+k));\n            else for (std::size_t j=k;j<parameter_count;++j) slope[j]=other.slope[j];\n        }\n        return *this;\n    }\n#endif\n')
    tangent.write_text(s)

    rk = OUT / 'cartplus_runge_kutta.hpp'
    s = rk.read_text()
    anchor = '    target.value += weight*source.value;\n'
    s = replace_once(s, anchor, anchor + '''#ifdef CART_STRUCTURAL
    if (std::isfinite(weight)) {
        const auto mask = source.dependencies;
#if defined(CART_LAZY)
        const auto scale=_mm256_set1_pd(weight),zero=_mm256_setzero_pd();
        for (auto blocks=Tangent::groups(mask);blocks;blocks&=blocks-1) {
            const std::size_t k=__builtin_ctzll(blocks);
            if (k+4<=parameter_count) {
                const auto a=target.dependencies&(Dependency(15)<<k) ? _mm256_loadu_pd(target.slope.data()+k) : zero;
                const auto b=_mm256_loadu_pd(source.slope.data()+k);
                _mm256_storeu_pd(target.slope.data()+k,_mm256_add_pd(a,_mm256_mul_pd(scale,b)));
            } else for (std::size_t j=k;j<parameter_count;++j)
                target.slope[j]=target.derivative(j)+weight*source.derivative(j);
        }
        target.dependencies |= mask;
#else
        target.dependencies |= mask;
#if defined(CART_PREFIX)
        const auto end=active_prefix(mask);
        for (std::size_t k=0;k<end;++k)
            target.slope[k] += weight*source.slope[k];
#elif defined(CART_SPARSE_LANES)
        for (auto remaining=mask; remaining; remaining &= remaining-1) {
            const auto k = __builtin_ctzll(remaining);
            target.slope[k] += weight*source.slope[k];
        }
#else
        const auto scale = _mm256_set1_pd(weight);
        for (std::size_t k=0; k+4<=parameter_count; k+=4) {
            if (!(mask & (Dependency(15)<<k))) continue;
            const auto a = _mm256_loadu_pd(target.slope.data()+k);
            const auto b = _mm256_loadu_pd(source.slope.data()+k);
            _mm256_storeu_pd(target.slope.data()+k,
                _mm256_add_pd(a,_mm256_mul_pd(scale,b)));
        }
        for (std::size_t k=parameter_count/4*4; k<parameter_count; ++k)
            target.slope[k] += weight*source.slope[k];
#endif
#endif
        return;
    }
#ifdef CART_LAZY
    for (std::size_t k=0;k<parameter_count;++k)
        target.slope[k]=target.derivative(k)+weight*source.derivative(k);
    target.dependencies = all_dependencies;
    return;
#else
    target.dependencies = all_dependencies;
#endif
#endif
''')
    # Record the same mesh fingerprint in both dense and sparse builds.
    s = s.replace('namespace cartplus::continuous {', '''namespace cartplus::continuous {

inline thread_local std::uint64_t mesh_hash=0, accepted=0, rejected=0;
inline thread_local std::uint64_t pilot_masks[13]{}, main_masks[256]{};
inline thread_local std::size_t main_mask_count=0;
''', 1)
    s = s.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>')
    # Use ordered lane loops so dropping zeros does not alter rounding order.
    anchor = '''                for (; k < parameter_count; ++k)
                    accumulate(heun[j].slope[k],euler[j].slope[k]);'''
    s = replace_once(s, anchor, '''#if defined(CART_PREFIX)
                const auto mask=heun[j].dependencies | euler[j].dependencies;
                if (mask & (Dependency(1)<<0)) accumulate(heun[j].slope[0],euler[j].slope[0]);
                if (mask & (Dependency(1)<<1)) accumulate(heun[j].slope[1],euler[j].slope[1]);
                if (mask & (Dependency(1)<<2)) accumulate(heun[j].slope[2],euler[j].slope[2]);
                if (mask & (Dependency(1)<<3)) accumulate(heun[j].slope[3],euler[j].slope[3]);
                if (mask & (Dependency(1)<<4)) accumulate(heun[j].slope[4],euler[j].slope[4]);
                if (mask & (Dependency(1)<<5)) accumulate(heun[j].slope[5],euler[j].slope[5]);
                if (mask & (Dependency(1)<<10)) accumulate(heun[j].slope[10],euler[j].slope[10]);
                if (mask & (Dependency(1)<<11)) accumulate(heun[j].slope[11],euler[j].slope[11]);
                if (mask & (Dependency(1)<<13)) accumulate(heun[j].slope[13],euler[j].slope[13]);
                if (mask & (Dependency(1)<<14)) accumulate(heun[j].slope[14],euler[j].slope[14]);
                if (mask & (Dependency(1)<<15)) accumulate(heun[j].slope[15],euler[j].slope[15]);
                if (mask & (Dependency(1)<<12)) accumulate(heun[j].slope[12],euler[j].slope[12]);
                if (mask & (Dependency(1)<<32)) accumulate(heun[j].slope[32],euler[j].slope[32]);
                if (mask & (Dependency(1)<<20)) accumulate(heun[j].slope[20],euler[j].slope[20]);
                if (mask & (Dependency(1)<<16)) accumulate(heun[j].slope[16],euler[j].slope[16]);
                if (mask & (Dependency(1)<<17)) accumulate(heun[j].slope[17],euler[j].slope[17]);
                if (mask & (Dependency(1)<<21)) accumulate(heun[j].slope[21],euler[j].slope[21]);
                if (mask & (Dependency(1)<<22)) accumulate(heun[j].slope[22],euler[j].slope[22]);
                if (mask & (Dependency(1)<<23)) accumulate(heun[j].slope[23],euler[j].slope[23]);
                if (mask & (Dependency(1)<<30)) accumulate(heun[j].slope[30],euler[j].slope[30]);
                if (mask & (Dependency(1)<<31)) accumulate(heun[j].slope[31],euler[j].slope[31]);
                if (mask & (Dependency(1)<<6)) accumulate(heun[j].slope[6],euler[j].slope[6]);
                if (mask & (Dependency(1)<<7)) accumulate(heun[j].slope[7],euler[j].slope[7]);
                if (mask & (Dependency(1)<<8)) accumulate(heun[j].slope[8],euler[j].slope[8]);
                if (mask & (Dependency(1)<<9)) accumulate(heun[j].slope[9],euler[j].slope[9]);
                if (mask & (Dependency(1)<<18)) accumulate(heun[j].slope[18],euler[j].slope[18]);
                if (mask & (Dependency(1)<<19)) accumulate(heun[j].slope[19],euler[j].slope[19]);
                if (mask & (Dependency(1)<<24)) accumulate(heun[j].slope[24],euler[j].slope[24]);
                if (mask & (Dependency(1)<<25)) accumulate(heun[j].slope[25],euler[j].slope[25]);
                if (mask & (Dependency(1)<<26)) accumulate(heun[j].slope[26],euler[j].slope[26]);
                if (mask & (Dependency(1)<<27)) accumulate(heun[j].slope[27],euler[j].slope[27]);
                if (mask & (Dependency(1)<<41)) accumulate(heun[j].slope[41],euler[j].slope[41]);
                if (mask & (Dependency(1)<<28)) accumulate(heun[j].slope[28],euler[j].slope[28]);
                if (mask & (Dependency(1)<<29)) accumulate(heun[j].slope[29],euler[j].slope[29]);
                if (mask & (Dependency(1)<<36)) accumulate(heun[j].slope[36],euler[j].slope[36]);
                if (mask & (Dependency(1)<<37)) accumulate(heun[j].slope[37],euler[j].slope[37]);
                if (mask & (Dependency(1)<<38)) accumulate(heun[j].slope[38],euler[j].slope[38]);
                if (mask & (Dependency(1)<<33)) accumulate(heun[j].slope[33],euler[j].slope[33]);
                if (mask & (Dependency(1)<<34)) accumulate(heun[j].slope[34],euler[j].slope[34]);
                if (mask & (Dependency(1)<<35)) accumulate(heun[j].slope[35],euler[j].slope[35]);
                if (mask & (Dependency(1)<<39)) accumulate(heun[j].slope[39],euler[j].slope[39]);
                if (mask & (Dependency(1)<<40)) accumulate(heun[j].slope[40],euler[j].slope[40]);
#elif defined(CART_STRUCTURAL)
                auto mask=heun[j].dependencies | euler[j].dependencies;
                for (; mask; mask &= mask-1) {
                    const auto lane=__builtin_ctzll(mask);
#ifdef CART_LAZY
                    accumulate(heun[j].derivative(lane),euler[j].derivative(lane));
#else
                    accumulate(heun[j].slope[lane],euler[j].slope[lane]);
#endif
                }
#else
''' + anchor + '\n#endif')
    anchor = '            if (accepted_count) ++*accepted_count;\n            y.swap(heun);'
    s = replace_once(s, anchor, '''            if (accepted_count) ++*accepted_count;
            std::uint64_t step_bits;
            std::memcpy(&step_bits,&h,sizeof(h));
            mesh_hash = (mesh_hash ^ step_bits)*1099511628211ULL;
            ++accepted;
            y.swap(heun);''')
    anchor = '''        } else if (rejected_steps) {
            ++*rejected_steps;
        }
    }
}

/**
 * integrate_rk2:'''
    s = replace_once(s, anchor, '''        } else {
            ++rejected;
            if (rejected_steps) ++*rejected_steps;
        }
    }
}

/**
 * integrate_rk2:''')
    rk.write_text(s)

    routing = OUT / 'cart_analytic_routing.hpp'
    s = routing.read_text()
    # Use weighted_add for lambda derivative, but do not modify primal.
    for expression in ['d*h_', 'inlet_survival*db_[j]*\n                        primal(change)*h_']:
        anchor = ('            if constexpr (std::is_same_v<S,Tangent>)\n'
                  '                for (std::size_t k=0;k<parameter_count;++k)\n'
                  '                    base.slope[k] += '+expression+'*lambda_.slope[k];')
        patch = '''            if constexpr (std::is_same_v<S,Tangent>) {
#ifdef CART_STRUCTURAL
                const double factor = '''+expression+''';
#ifdef CART_LAZY
                if (std::isfinite(factor)) {
                    for (auto mask=lambda_.dependencies; mask; mask &= mask-1) {
                        const auto k=__builtin_ctzll(mask);
                        base.add_derivative(k,factor*lambda_.derivative(k));
                    }
                } else {
                    for (std::size_t k=0;k<parameter_count;++k)
                        base.add_derivative(k,factor*lambda_.derivative(k));
                }
#else
                if (std::isfinite(factor)) {
                    base.dependencies |= lambda_.dependencies;
                    for (auto mask=lambda_.dependencies; mask; mask &= mask-1) {
                        const auto k=__builtin_ctzll(mask);
                        base.slope[k] += factor*lambda_.slope[k];
                    }
                } else {
                    base.dependencies = all_dependencies;
                    for (std::size_t k=0;k<parameter_count;++k)
                        base.slope[k] += factor*lambda_.slope[k];
                }
#endif
#else
                for (std::size_t k=0;k<parameter_count;++k)
                    base.slope[k] += '''+expression+'''*lambda_.slope[k];
#endif
            }'''
        s = replace_once(s, anchor, patch)
    code = (Path(__file__).parent/'packed_routing.inc').read_text(encoding='utf-8-sig')
    s = replace_once(s, 'public:\n', code+'\npublic:\n')
    anchor = '        const S change=u1-u0;'
    s = replace_once(s, anchor, '''#ifdef CART_PACKED_ROUTING
        if constexpr (std::is_same_v<S,Tangent>)
            if (advance_packed(start,off,eta,u0,u1,euler,heun,
                               e_release,h_release)) return;
#endif
''' + anchor)
    routing.write_text(s)

    s = (SRC / 'cartplus_continuous.cpp').read_text()
    s = replace_once(s, '                params[k].slope[column++] = seed[k];', '''#if defined(CART_LAZY)
                if (seed[k] != 0.) params[k].add_derivative(column,seed[k]);
                ++column;
#elif defined(CART_PREFIX)
                const auto lane=cartplus::parameter_lane[column++];
                if (seed[k] != 0.) params[k].dependencies = Dependency(1)<<lane;
                params[k].slope[lane] = seed[k];
#else
#ifdef CART_STRUCTURAL
                if (seed[k] != 0.) params[k].dependencies = Dependency(1)<<column;
#endif
                params[k].slope[column++] = seed[k];
#endif'''.replace('Dependency(1)', 'cartplus::Dependency(1)'))
    s = replace_once(s, 'jac[parameter_count*i+k] = y[ns].slope[k]-before.slope[k];', '''
#if defined(CART_LAZY)
                    jac[parameter_count*i+k]=y[ns].derivative(k)-before.derivative(k);
#elif defined(CART_PREFIX)
                    jac[parameter_count*i+k] = y[ns].slope[parameter_lane[k]]-before.slope[parameter_lane[k]];
#else
                    jac[parameter_count*i+k] = y[ns].slope[k]-before.slope[k];
#endif''')
    s = replace_once(s, '        if (stats && solver >= 7) std::fill_n(stats,4,0.);', '''
#ifdef CART_LAZY
        if (solver != 1) return 1;
#endif
        if (stats && solver >= 7) std::fill_n(stats,4,0.);''')
    # Collect state dependency unions along the actual accepted trajectory.
    anchor = '        advance(pilot,i,true,0.);'
    s = replace_once(s, anchor, anchor + '''
#ifdef CART_STRUCTURAL
        if constexpr (std::is_same_v<S,Tangent>)
            for (std::size_t k=0;k<pilot.size();++k)
                pilot_masks[k] |= pilot[k].dependencies;
#endif''')
    anchor = '        advance(y,i,false,reference);'
    s = replace_once(s, anchor, anchor + '''
#ifdef CART_STRUCTURAL
        if constexpr (std::is_same_v<S,Tangent>) {
            main_mask_count=y.size();
            if (y.size()<=256)
                for (std::size_t k=0;k<y.size();++k)
                    main_masks[k] |= y[k].dependencies;
        }
#endif''')
    s += '''
// Experimental diagnostics: reset before a native call, read afterwards.
extern "C" __declspec(dllexport) void cart_sparse_reset() {
    using namespace cartplus::continuous;
    mesh_hash=accepted=rejected=main_mask_count=0;
    std::fill_n(pilot_masks,13,0); std::fill_n(main_masks,256,0);
}
extern "C" __declspec(dllexport) void cart_sparse_read(std::uint64_t* out) {
    using namespace cartplus::continuous;
    out[0]=mesh_hash; out[1]=accepted; out[2]=rejected;
    out[3]=main_mask_count;
#ifdef CART_PREFIX
    for (int k=0;k<13;++k) out[4+k]=cartplus::native_mask(pilot_masks[k]);
    for (int k=0;k<256;++k) out[17+k]=cartplus::native_mask(main_masks[k]);
#else
    std::copy_n(pilot_masks,13,out+4);
    std::copy_n(main_masks,256,out+17);
#endif
}
'''
    (OUT / 'experimental.cpp').write_text(s)


if __name__ == '__main__':
    prepare()
    for name, defs in [('dense', []), ('sparse_blocks', ['CART_STRUCTURAL']),
                       ('sparse_lanes', ['CART_STRUCTURAL', 'CART_SPARSE_LANES']),
                       ('packed', ['CART_STRUCTURAL','CART_PACKED_ROUTING']),
                       ('sparse_prefix', ['CART_STRUCTURAL','CART_PREFIX']),
                       ('sparse_lazy', ['CART_STRUCTURAL','CART_LAZY'])]:
        if len(sys.argv)>1 and name not in sys.argv[1:]:
            continue
        print('Building', name, flush=True)
        subprocess.run(['g++', *FLAGS, *['-D'+d for d in defs],
                        '-I', str(SRC), str(OUT/'experimental.cpp'), '-o',
                        str(OUT/(name+'.dll'))], check=True)


