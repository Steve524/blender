/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `xpbd_constraints.blood`. The classes have the same names and arguments as the ones in
 * the `GEO_xpbd_constraint_*.hh` headers, which must not be included together with this one. */

#pragma once

#include "BLI_index_mask.hh"
#include "BLI_math_base.hh"
#include "BLI_math_base_c.hh"
#include "BLI_offset_indices.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "GEO_xpbd_constraint_coloring.hh"
#include "GEO_xpbd_constraint_coloring_utils.hh"
#include "GEO_xpbd_geometry_ref.hh"

#include "blender_blood.h"

namespace blender::xpbd {

using BloodError = blender_xpbd_Error;

/* Expands to a pointer and a size. */
#define BLOOD_FLOATS(span) (span).data(), size_t((span).size())
#define BLOOD_INTS(span) (span).data(), size_t((span).size())
#define BLOOD_VECTORS(span) blender::xpbd::blood_cast<blender_vec3_V3>(span), size_t((span).size())
#define BLOOD_ROTATIONS(span) blender::xpbd::blood_cast<blender_rotation_Quat>(span), size_t((span).size())
#define BLOOD_PAIRS(span) blender::xpbd::blood_cast<blender_xpbd_Pair>(span), size_t((span).size())

template<typename BloodT, typename T> inline const BloodT *blood_cast(const Span<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<const BloodT *>(span.data());
}

template<typename BloodT, typename T> inline BloodT *blood_cast(const MutableSpan<T> span)
{
  static_assert(sizeof(BloodT) == sizeof(T));
  return reinterpret_cast<BloodT *>(span.data());
}

struct ConstraintSetParams {
  Span<GeometryRef> geometry_refs;
  float delta_time;
  float compliance_term_factor;
  float dynamic_friction_factor;

  ConstraintSetParams(const Span<GeometryRef> geometry_refs, const float delta_time)
      : geometry_refs(geometry_refs),
        delta_time(delta_time),
        compliance_term_factor(math::safe_rcp(delta_time * delta_time)),
        dynamic_friction_factor(math::safe_rcp(delta_time))
  {
  }
};

/** Collects the errors. The constraints change the geometry themselves. */
struct GaussSeidelUpdater {
  BloodError error = {};

  GaussSeidelUpdater(const Span<GeometryRef> /*geometry_refs*/) {}

  float total_error_squared() const
  {
    return this->error.squared;
  }
  int total_error_count() const
  {
    return this->error.count;
  }
};

struct VelocityUpdater {
  VelocityUpdater(const Span<GeometryRef> /*geometry_refs*/) {}
};

class ConstraintSet {
 protected:
  int geo_i_;
  int constraints_num_;

 public:
  ConstraintSet(const int geo_i, const int constraints_num)
      : geo_i_(geo_i), constraints_num_(constraints_num)
  {
  }
  virtual ~ConstraintSet() = default;
  virtual void reset_forces() = 0;
  virtual ConstraintColoring color_constraints(LinearAllocator<> &memory) const = 0;

  void solve_sequential(const ConstraintSetParams &params,
                        GaussSeidelUpdater &updater,
                        const IndexMask &mask)
  {
    const GeometryRef &geometry = params.geometry_refs[geo_i_];
    mask.foreach_segment([&](const IndexMaskSegment segment) {
      this->solve(params, geometry, segment.offset(), segment.base_span(), updater.error);
    });
  }

  void solve_sequential_all(const ConstraintSetParams &params, GaussSeidelUpdater &updater)
  {
    this->solve_sequential(params, updater, IndexMask(constraints_num_));
  }

 private:
  virtual void solve(const ConstraintSetParams &params,
                     const GeometryRef &geometry,
                     int64_t offset,
                     Span<int16_t> indices,
                     BloodError &error) = 0;
};

class VelocityConstraintSet {
 public:
  virtual ~VelocityConstraintSet() = default;
  virtual void reset_forces() = 0;
  virtual void solve_sequential(const ConstraintSetParams &params, VelocityUpdater &updater) = 0;
};

class DistanceConstraintSet : public ConstraintSet {
 private:
  Span<int2> point_pairs_;
  Span<float> distances_;
  Span<float> compliances_;
  float error_scale_;
  MutableSpan<float> lambdas_;

 public:
  DistanceConstraintSet(const int geo_i,
                        const Span<int2> point_pairs,
                        const Span<float> distances,
                        const Span<float> compliances,
                        const float error_scale,
                        MutableSpan<float> lambdas)
      : ConstraintSet(geo_i, point_pairs.size()),
        point_pairs_(point_pairs),
        distances_(distances),
        compliances_(compliances),
        error_scale_(error_scale),
        lambdas_(lambdas)
  {
  }

  void reset_forces() override
  {
    lambdas_.take_front(constraints_num_).fill(0.0f);
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__binary(point_pairs_, memory);
  }

 private:
  void solve(const ConstraintSetParams &params,
             const GeometryRef &geometry,
             const int64_t offset,
             const Span<int16_t> indices,
             BloodError &error) override
  {
    bld_xpbd_solve_distance(BLOOD_PAIRS(point_pairs_),
                            BLOOD_FLOATS(distances_),
                            BLOOD_FLOATS(compliances_),
                            params.compliance_term_factor,
                            error_scale_,
                            BLOOD_FLOATS(geometry.inv_masses),
                            offset,
                            BLOOD_INTS(indices),
                            BLOOD_FLOATS(lambdas_),
                            BLOOD_VECTORS(geometry.positions),
                            &error);
  }
};

class PinPositionConstraintSet : public ConstraintSet {
 private:
  Span<int> point_indices_;
  Span<float3> pin_positions_;
  Span<float> compliances_;
  float error_scale_;
  MutableSpan<float> lambdas_;

 public:
  PinPositionConstraintSet(const int geo_i,
                           const Span<int> point_indices,
                           const Span<float3> pin_positions,
                           const Span<float> compliances,
                           const float error_scale,
                           const MutableSpan<float> lambdas)
      : ConstraintSet(geo_i, point_indices.size()),
        point_indices_(point_indices),
        pin_positions_(pin_positions),
        compliances_(compliances),
        error_scale_(error_scale),
        lambdas_(lambdas)
  {
  }

  void reset_forces() override
  {
    lambdas_.take_front(constraints_num_).fill(0.0f);
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__unary(point_indices_, memory);
  }

 private:
  void solve(const ConstraintSetParams &params,
             const GeometryRef &geometry,
             const int64_t offset,
             const Span<int16_t> indices,
             BloodError &error) override
  {
    bld_xpbd_solve_pin_position(BLOOD_INTS(point_indices_),
                                BLOOD_VECTORS(pin_positions_),
                                BLOOD_FLOATS(compliances_),
                                params.compliance_term_factor,
                                error_scale_,
                                BLOOD_FLOATS(geometry.inv_masses),
                                offset,
                                BLOOD_INTS(indices),
                                BLOOD_FLOATS(lambdas_),
                                BLOOD_VECTORS(geometry.positions),
                                &error);
  }
};

class PinRotationConstraintSet : public ConstraintSet {
 private:
  Span<int> point_indices_;
  Span<math::Quaternion> pin_rotations_;
  Span<float> compliances_;
  float error_scale_;
  MutableSpan<float4> lambdas_;

 public:
  PinRotationConstraintSet(const int geo_i,
                           const Span<int> point_indices,
                           const Span<math::Quaternion> pin_rotations,
                           const Span<float> compliances,
                           const float error_scale,
                           MutableSpan<float4> lambdas)
      : ConstraintSet(geo_i, point_indices.size()),
        point_indices_(point_indices),
        pin_rotations_(pin_rotations),
        compliances_(compliances),
        error_scale_(error_scale),
        lambdas_(lambdas)
  {
  }

  void reset_forces() override
  {
    lambdas_.take_front(constraints_num_).fill(float4(0.0f));
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__unary(point_indices_, memory);
  }

 private:
  void solve(const ConstraintSetParams &params,
             const GeometryRef &geometry,
             const int64_t offset,
             const Span<int16_t> indices,
             BloodError &error) override
  {
    bld_xpbd_solve_pin_rotation(BLOOD_INTS(point_indices_),
                                BLOOD_ROTATIONS(pin_rotations_),
                                BLOOD_FLOATS(compliances_),
                                params.compliance_term_factor,
                                error_scale_,
                                BLOOD_VECTORS(geometry.moments_of_inertia),
                                offset,
                                BLOOD_INTS(indices),
                                BLOOD_ROTATIONS(lambdas_),
                                BLOOD_ROTATIONS(geometry.rotations),
                                &error);
  }
};

/** Each curve is one constraint. */
class RodConstraintSet : public ConstraintSet {
 protected:
  IndexRange curves_range_;
  OffsetIndices<int> points_by_curve_;
  float error_scale_;

 public:
  RodConstraintSet(const int geo_i,
                   const IndexRange curves_range,
                   const OffsetIndices<int> points_by_curve,
                   const float error_scale)
      : ConstraintSet(geo_i, curves_range.size()),
        curves_range_(curves_range),
        points_by_curve_(points_by_curve),
        error_scale_(error_scale)
  {
  }

  ConstraintColoring color_constraints(LinearAllocator<> & /*memory*/) const override
  {
    return color_constraints__all_independent(constraints_num_);
  }

 protected:
  blender_xpbd_Rods rods(const ConstraintSetParams &params) const
  {
    return {int(curves_range_.start()), params.compliance_term_factor, error_scale_};
  }
};

class RodBendAndTwistConstraintSet : public RodConstraintSet {
 private:
  Span<math::Quaternion> rest_rotations_;
  /** Indexed from the first point of the constraint set. */
  Span<float> compliances_;
  MutableSpan<float4> lambdas_;

 public:
  RodBendAndTwistConstraintSet(const int geo_i,
                               const IndexRange curves_range,
                               const OffsetIndices<int> points_by_curve,
                               const Span<math::Quaternion> rest_rotations,
                               const Span<float> compliances,
                               const float error_scale,
                               MutableSpan<float4> lambdas)
      : RodConstraintSet(geo_i, curves_range, points_by_curve, error_scale),
        rest_rotations_(rest_rotations),
        compliances_(compliances),
        lambdas_(lambdas)
  {
  }

  void reset_forces() override
  {
    lambdas_.slice(points_by_curve_[curves_range_]).fill(float4(0.0f));
  }

 private:
  void solve(const ConstraintSetParams &params,
             const GeometryRef &geometry,
             const int64_t offset,
             const Span<int16_t> indices,
             BloodError &error) override
  {
    const blender_xpbd_Rods rods = this->rods(params);
    bld_xpbd_solve_rod_bend(&rods,
                            BLOOD_INTS(points_by_curve_.data()),
                            BLOOD_ROTATIONS(rest_rotations_),
                            BLOOD_FLOATS(compliances_),
                            BLOOD_VECTORS(geometry.moments_of_inertia),
                            offset,
                            BLOOD_INTS(indices),
                            BLOOD_ROTATIONS(lambdas_),
                            BLOOD_ROTATIONS(geometry.rotations),
                            &error);
  }
};

class RodStretchAndShearConstraintSet : public RodConstraintSet {
 private:
  Span<float> rest_lengths_;
  MutableSpan<float3> lambdas_pos_;
  MutableSpan<float3> lambdas_rot_;
  /** Indexed from the first point of the constraint set. */
  Span<float> compliances_;

 public:
  RodStretchAndShearConstraintSet(const int geo_i,
                                  const IndexRange curves_range,
                                  const OffsetIndices<int> points_by_curve,
                                  const Span<float> rest_lengths,
                                  const Span<float> compliances,
                                  const float error_scale,
                                  MutableSpan<float3> lambdas_pos,
                                  MutableSpan<float3> lambdas_rot)
      : RodConstraintSet(geo_i, curves_range, points_by_curve, error_scale),
        rest_lengths_(rest_lengths),
        lambdas_pos_(lambdas_pos),
        lambdas_rot_(lambdas_rot),
        compliances_(compliances)
  {
  }

  void reset_forces() override
  {
    lambdas_pos_.slice(points_by_curve_[curves_range_]).fill(float3(0.0f));
    lambdas_rot_.slice(points_by_curve_[curves_range_]).fill(float3(0.0f));
  }

 private:
  void solve(const ConstraintSetParams &params,
             const GeometryRef &geometry,
             const int64_t offset,
             const Span<int16_t> indices,
             BloodError &error) override
  {
    const blender_xpbd_Rods rods = this->rods(params);
    bld_xpbd_solve_rod_stretch(&rods,
                               BLOOD_INTS(points_by_curve_.data()),
                               BLOOD_FLOATS(rest_lengths_),
                               BLOOD_FLOATS(compliances_),
                               BLOOD_FLOATS(geometry.inv_masses),
                               BLOOD_VECTORS(geometry.moments_of_inertia),
                               offset,
                               BLOOD_INTS(indices),
                               BLOOD_VECTORS(lambdas_pos_),
                               BLOOD_VECTORS(lambdas_rot_),
                               BLOOD_VECTORS(geometry.positions),
                               BLOOD_ROTATIONS(geometry.rotations),
                               &error);
  }
};

class DampingConstraintSet : public VelocityConstraintSet {
 private:
  int geo_i_;
  IndexRange points_;
  Span<float> dampings_;
  MutableSpan<float> lambdas_;
  bool is_linear_;

 public:
  DampingConstraintSet(const int geo_i,
                       const IndexRange points,
                       const Span<float> dampings,
                       MutableSpan<float> lambdas,
                       const bool is_linear)
      : geo_i_(geo_i), points_(points), dampings_(dampings), lambdas_(lambdas), is_linear_(is_linear)
  {
  }

  void reset_forces() override
  {
    lambdas_.take_front(points_.size()).fill(0.0f);
  }

  void solve_sequential(const ConstraintSetParams &params, VelocityUpdater & /*updater*/) override
  {
    const GeometryRef &geometry = params.geometry_refs[geo_i_];
    const MutableSpan<float3> velocities = is_linear_ ? geometry.velocities :
                                                        geometry.angular_velocities;
    bld_xpbd_solve_damping(BLOOD_FLOATS(dampings_),
                           params.delta_time,
                           is_linear_,
                           BLOOD_FLOATS(lambdas_),
                           BLOOD_VECTORS(velocities.slice(points_)));
  }
};

class LinearDampingConstraintSet : public DampingConstraintSet {
 public:
  LinearDampingConstraintSet(const int geo_i,
                             const IndexRange points,
                             const Span<float> dampings,
                             MutableSpan<float> lambdas)
      : DampingConstraintSet(geo_i, points, dampings, lambdas, true)
  {
  }
};

class AngularDampingConstraintSet : public DampingConstraintSet {
 public:
  AngularDampingConstraintSet(const int geo_i,
                              const IndexRange points,
                              const Span<float> dampings,
                              MutableSpan<float> lambdas)
      : DampingConstraintSet(geo_i, points, dampings, lambdas, false)
  {
  }
};

}  // namespace blender::xpbd
