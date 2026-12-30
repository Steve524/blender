/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_nurbs.blood`: threading, and the mixing of attributes, which is a template
 * over all attribute types. */

#include <algorithm>

#include "BLI_task.hh"

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"

#include "blender_blood.h"

namespace blender::bke::curves::nurbs {

bool check_valid_eval_params(const int points_num,
                             const int8_t order,
                             const bool cyclic,
                             const KnotsMode knots_mode,
                             const int resolution)
{
  return bld_curve_nurbs_is_valid(points_num, order, cyclic, knots_mode, resolution);
}

int calculate_evaluated_num(const int points_num,
                            const int8_t order,
                            const bool cyclic,
                            const int resolution,
                            const KnotsMode knots_mode,
                            const Span<float> knots)
{
  return bld_curve_nurbs_evaluated_count(
      points_num, order, cyclic, resolution, knots_mode, knots.data(), knots.size());
}

void calculate_knots(const int points_num,
                     const KnotsMode mode,
                     const int8_t order,
                     const bool cyclic,
                     MutableSpan<float> knots)
{
  BLI_assert(knots.size() == knots_num(points_num, order, cyclic));
  UNUSED_VARS_NDEBUG(points_num);
  bld_curve_nurbs_fill_knots(mode, order, cyclic, knots.data(), knots.size());
}

void load_curve_knots(const KnotsMode mode,
                      const int points_num,
                      const int8_t order,
                      const bool cyclic,
                      const IndexRange curve_knots,
                      const Span<float> custom_knots,
                      MutableSpan<float> knots)
{
  if (mode == NURBS_KNOT_MODE_CUSTOM) {
    BLI_assert(!custom_knots.is_empty());
    BLI_assert(!curve_knots.is_empty());
    const Span<float> custom = custom_knots.slice(curve_knots);
    bld_curve_nurbs_copy_knots(
        order, cyclic, custom.data(), custom.size(), knots.data(), knots.size());
  }
  else {
    calculate_knots(points_num, mode, order, cyclic, knots);
  }
}

Vector<int> calculate_multiplicity_sequence(const Span<float> knots)
{
  Vector<int> multiplicity(std::max<int64_t>(knots.size(), 1));
  multiplicity.resize(bld_curve_nurbs_multiplicity(
      knots.data(), knots.size(), multiplicity.data(), multiplicity.size()));
  return multiplicity;
}

void calculate_basis_cache(const int points_num,
                           const int evaluated_num,
                           const int8_t order,
                           const int resolution,
                           const bool cyclic,
                           const KnotsMode knots_mode,
                           const Span<float> knots,
                           BasisCache &basis_cache)
{
  BLI_assert(points_num > 0);

  basis_cache.weights.resize(evaluated_num * order);
  basis_cache.start_indices.resize(evaluated_num);

  if (evaluated_num == 0) {
    return;
  }

  if (!check_valid_eval_params(points_num, order, cyclic, knots_mode, resolution)) {
    return;
  }

  const int degree = order - 1;
  const int wrapped_points_num = control_points_num(points_num, order, cyclic);
  MutableSpan<float> weights(basis_cache.weights);
  MutableSpan<int> start_indices(basis_cache.start_indices);

  Array<int, 20> spans((evaluated_num - !cyclic) / resolution);
  bld_curve_nurbs_find_spans(
      knots.data(), knots.size(), degree, wrapped_points_num, spans.data(), spans.size());

  threading::parallel_for(spans.index_range(), 4096, [&](const IndexRange range) {
    const IndexRange points(range.start() * resolution, range.size() * resolution);
    bld_curve_nurbs_basis(knots.data(),
                          knots.size(),
                          spans.data() + range.start(),
                          range.size(),
                          order,
                          resolution,
                          weights.data() + points.start() * order,
                          points.size() * order,
                          start_indices.data() + points.start(),
                          points.size());
  });
  if (!cyclic) {
    bld_curve_nurbs_point_basis(knots.data(),
                                knots.size(),
                                knots[wrapped_points_num],
                                spans.last(),
                                weights.take_back(order).data(),
                                order);
    start_indices.last() = spans.last() - degree;
  }
}

/** \param control_weights: Empty when the curve is not rational. */
template<typename T>
static void interpolate_to_evaluated(const BasisCache &basis_cache,
                                     const int8_t order,
                                     const Span<float> control_weights,
                                     const Span<T> src,
                                     MutableSpan<T> dst)
{
  attribute_math::DefaultMixer<T> mixer{dst};

  threading::parallel_for(dst.index_range(), 128, [&](const IndexRange range) {
    for (const int i : range) {
      const Span<float> point_weights = basis_cache.weights.as_span().slice(i * order, order);
      for (const int j : point_weights.index_range()) {
        const int point_index = (basis_cache.start_indices[i] + j) % src.size();
        if (control_weights.is_empty()) {
          mixer.mix_in(i, src[point_index], point_weights[j]);
        }
        else {
          mixer.mix_in(i, src[point_index], point_weights[j] * control_weights[point_index]);
        }
      }
    }
    mixer.finalize(range);
  });
}

void interpolate_to_evaluated(const BasisCache &basis_cache,
                              const int8_t order,
                              const Span<float> control_weights,
                              const GSpan src,
                              GMutableSpan dst)
{
  if (basis_cache.invalid) {
    dst.copy_from(src);
    return;
  }

  BLI_assert(dst.size() == basis_cache.start_indices.size());
  attribute_math::to_static_type(src.type(), [&]<typename T>() {
    if constexpr (!std::is_void_v<attribute_math::DefaultMixer<T>>) {
      interpolate_to_evaluated(
          basis_cache, order, control_weights, src.typed<T>(), dst.typed<T>());
    }
  });
}

}  // namespace blender::bke::curves::nurbs
