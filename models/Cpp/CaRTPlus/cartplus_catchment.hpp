// ========================================================================
// SAGEhydrology | Model source
// File: Cpp/CaRTPlus/cartplus_catchment.hpp
//
// CaRT / CaRT+ numerical model and supporting routines.
//
// SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
// Upstream model: Xia (2026). Preserve the adjacent license notices.
// ========================================================================

// Daily CAMELS-US CaRT+ forward pass based on Xia's MIT reference.
// Upstream revision 83682732728646669a190835d95ab3e60a8b5cb5.
// See LICENSE in this directory.
#pragma once

#include "cartplus_routing.hpp"
#include "cartplus_snow.hpp"
#include "cartplus_stores.hpp"
#include "cartplus_zone.hpp"
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "../diagnostic_hooks.hpp"

namespace cartplus {

struct ForcingDay {
    double precipitation, temperature_c, pet;
    bool training;
};

// Parameters here are physical values after Xia's mapping transforms.
template <typename Scalar>
struct CatchmentParametersT {
    SnowParameters<Scalar> snow;
    Scalar surface_capacity, surface_days;
    Scalar soil_capacity, soil_percolation, soil_shape;
    Scalar infiltration_capacity, infiltration_wetness;
    Scalar zone_fraction, zone_capacity, zone_days;
    Scalar depression_capacity, depression_shape, depression_percolation;
    Scalar groundwater_days, groundwater_uptake;
    Scalar vegetation_reduction, vegetation_temperature, vegetation_width,
        vegetation_days;
    Scalar wetness_capacity, wetness_days, connected_minimum,
        connectivity_center, connectivity_width, soil_connectivity,
        groundwater_connectivity;
    Scalar bypass_fraction, routing_days, quick_capacity, exchange,
        exterior_inflow, frost_temperature, frost_width, frost_reduction,
        quick_exponent, channel_loss_capacity;
};

template <typename Scalar>
struct CatchmentDayT {
    Scalar discharge, evaporation, external_flux, storage_change;
};

using CatchmentParameters = CatchmentParametersT<double>;

struct SpinupStates {
    double surface, soil, zone, wetness, depressions, groundwater, quick;
};

// Integrate normalized zone storage and its time integral over one step.
using ZoneIntegrator = int (*)(double, double, double, double, int, double*)
    ;

/**
 * zone_tangent: Combine zone-solver partials into forward derivatives.
 *
 * INPUT ARGUMENTS:
 * value : Primal scalar or numerical operand.
 * argument 2 : Reserved/unnamed positional argument.
 * argument 3 : Reserved/unnamed positional argument.
 * argument 4 : Reserved/unnamed positional argument.
 * argument 5 : Reserved/unnamed positional argument.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
inline double zone_tangent(double value, double, double, double,
                           const double*) {
    return value;
}

/**
 * zone_tangent: Combine zone-solver partials into forward derivatives.
 *
 * INPUT ARGUMENTS:
 * value : Primal scalar or numerical operand.
 * initial : Initial stores (mm), or None/empty to use the spin-up policy.
 * net : Whether to remove interception before the production update.
 * recession : Groundwater recession coefficient in the model time base.
 * partial : Local zone-solver derivative values.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
inline Tangent zone_tangent(double value, const Tangent& initial,
                            const Tangent& net, const Tangent& recession,
                            const double* partial) {
    return Tangent::chain(value, initial, partial[0], net, partial[2])
        + Tangent::chain(0.0, recession, partial[4]);
}

/**
 * logistic: Evaluate the logistic response with forward derivatives.
 *
 * INPUT ARGUMENTS:
 * x : Numerical operand; scalar, vector, or forward-mode scalar.
 *
 * OUTPUT ARGUMENTS:
 * Numerical result or flux structure in the argument time base; non-const
 * state references are advanced in place.
 */
template <typename Scalar>
inline Scalar logistic(Scalar x) {
    return 1.0 / (1.0 + exp(-x));
}

}  // namespace cartplus
