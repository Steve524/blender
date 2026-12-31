/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `erase.blood`: the operator, attributes and threads. */

#include <algorithm>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_task.hh"

#include "BKE_asset_edit.hh"
#include "BKE_attribute.hh"
#include "BKE_brush.hh"
#include "BKE_colortools.hh"
#include "BKE_context.hh"
#include "BKE_crazyspace.hh"
#include "BKE_curves.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_material.hh"
#include "BKE_paint.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_brush_enums.h"
#include "DNA_brush_types.h"
#include "DNA_material_types.h"

#include "ED_grease_pencil.hh"
#include "ED_view3d.hh"

#include "GEO_curves_remove_and_split.hh"

#include "WM_api.hh"
#include "WM_toolsystem.hh"
#include "WM_types.hh"

#include "grease_pencil_intern.hh"

#include "blender_blood.h"

namespace blender::ed::sculpt_paint::greasepencil {

class EraseOperation : public GreasePencilStrokeOperation {
  friend struct EraseOperationExecutor;

 private:
  Brush *eraser_brush_;
  /* Eraser is used by the draw tool temporarily. */
  bool temp_eraser_ = false;

  bool keep_caps_ = false;
  float radius_ = 0.0f;
  float strength_ = 0.1f;
  eGP_BrushEraserMode eraser_mode_ = GP_BRUSH_ERASER_HARD;
  bool active_layer_only_ = false;

  Set<GreasePencilDrawing *> affected_drawings_;

 public:
  EraseOperation(bool temp_use_eraser = false) : temp_eraser_(temp_use_eraser) {}
  ~EraseOperation() override = default;

  void on_stroke_begin(const bContext &C, const InputSample &start_sample) override;
  void on_stroke_extended(const bContext &C, const InputSample &extension_sample) override;
  void on_stroke_done(const bContext &C) override;
};

using EraserRing = blender_gp_erase_Ring;
using SegmentCircleIntersection = blender_gp_erase_Crossing;
using PointRing = blender_gp_erase_PointRing;
using ed::greasepencil::PointTransferData;

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_CAST(type, span) reinterpret_cast<const type *>((span).data()), size_t((span).size())
#define BLOOD_POINTS(span) BLOOD_CAST(blender_geom_V2, span)
#define BLOOD_TRANSFERS(span) BLOOD_CAST(blender_gp_erase_Transfer, span)

static_assert(sizeof(blender_gp_erase_Transfer) == sizeof(PointTransferData));
static_assert(offsetof(blender_gp_erase_Transfer, factor) == offsetof(PointTransferData, factor));
static_assert(offsetof(blender_gp_erase_Transfer, is_src) ==
              offsetof(PointTransferData, is_src_point));
static_assert(offsetof(blender_gp_erase_Transfer, is_cut) == offsetof(PointTransferData, is_cut));
static_assert(offsetof(blender_gp_erase_Transfer, opacity) ==
              offsetof(PointTransferData, opacity));

static blender_geom_V2 to_blood(const float2 &v)
{
  blender_geom_V2 result = {};
  result.x = v.x;
  result.y = v.y;
  return result;
}

/* Called by Blood with the new points, in order of the source points. `userdata` is an array with
 * a vector for each source point. */
static void set_transfers(const uint64_t userdata,
                          const blender_gp_erase_Transfer *data,
                          const size_t num)
{
  Array<Vector<PointTransferData>> &src_to_dst_points =
      *reinterpret_cast<Array<Vector<PointTransferData>> *>(userdata);
  const Span<PointTransferData> points(reinterpret_cast<const PointTransferData *>(data),
                                       int64_t(num));
  int64_t i = 0;
  while (i < points.size()) {
    const int64_t start = i;
    while (i < points.size() && points[i].src_point == points[start].src_point) {
      i++;
    }
    src_to_dst_points[points[start].src_point].extend(points.slice(start, i - start));
  }
}

/**
 * Utility class that actually executes the update when the stroke is updated. That's useful
 * because it avoids passing a very large number of parameters between functions.
 */
struct EraseOperationExecutor {

  float2 mouse_position;
  float eraser_radius;
  float eraser_strength;
  Brush *brush_;

  int2 mouse_position_pixels;
  int64_t eraser_squared_radius_pixels;

  EraseOperationExecutor(const bContext & /*C*/) {}

  /**
   * Compute intersections between the eraser and the input \a src Curves Geometry.
   *
   * \param r_point_ring: (output) for each point in the source, a pair of (ring index, side).
   *
   * \param r_intersections: (output) all the intersections found in the curves geometry. There are
   * `rings.size() * 2` for each point, with the valid ones first.
   */
  void curves_intersections_and_points_sides(
      const bke::CurvesGeometry &src,
      const Span<float2> screen_space_positions,
      const Span<EraserRing> rings,
      MutableSpan<PointRing> r_point_ring,
      MutableSpan<SegmentCircleIntersection> r_intersections) const
  {
    const VArraySpan<bool> cyclic(src.cyclic());
    const blender_geom_V2 mouse = to_blood(this->mouse_position);
    threading::parallel_for(src.curves_range(), 512, [&](const IndexRange curves) {
      bld_grease_pencil_erase_find_crossings(size_t(curves.start()),
                                             size_t(curves.one_after_last()),
                                             BLOOD_SPAN(src.offsets()),
                                             BLOOD_SPAN(cyclic),
                                             BLOOD_POINTS(screen_space_positions),
                                             &mouse,
                                             BLOOD_SPAN(rings),
                                             BLOOD_SPAN(r_point_ring),
                                             BLOOD_SPAN(r_intersections));
    });
  }

  static Array<bool> find_strokes_with_locked_material(Object &ob, const bke::CurvesGeometry &src)
  {
    const VArray<int> stroke_material = *src.attributes().lookup_or_default<int>(
        "material_index", bke::AttrDomain::Curve, 0);
    Array<bool> is_locked(src.curves_num());
    for (const int curve : src.curves_range()) {
      is_locked[curve] = BKE_gpencil_material_settings(&ob, stroke_material[curve] + 1)->flag &
                         GP_MATERIAL_LOCKED;
    }
    return is_locked;
  }

  /* The hard eraser cuts out the curves at their intersection with the eraser, and removes
   * everything that lies in-between two consecutive intersections. Note that intersections are
   * computed using integers (pixel-space) to avoid floating-point approximation errors. */

  bool hard_eraser(Object &ob,
                   const bke::CurvesGeometry &src,
                   const Span<float2> screen_space_positions,
                   bke::CurvesGeometry &dst,
                   const bool keep_caps) const
  {
    const int src_points_num = src.points_num();

    /* For the hard erase, we compute with a circle, so there can only be a maximum of two
     * intersection per segment. */
    EraserRing ring = {};
    ring.radius = this->eraser_radius;
    ring.squared_radius = this->eraser_squared_radius_pixels;
    ring.is_hard = true;

    /* Compute intersections between the eraser and the curves in the source domain. */
    Array<PointRing> src_point_ring(src_points_num, PointRing{-1, 0});
    Array<SegmentCircleIntersection> src_intersections(src_points_num * 2,
                                                       SegmentCircleIntersection{2.0f, false, -1});
    curves_intersections_and_points_sides(
        src, screen_space_positions, {ring}, src_point_ring, src_intersections);

    const Array<bool> is_locked = find_strokes_with_locked_material(ob, src);
    const VArraySpan<float> point_opacity = *src.attributes().lookup_or_default<float>(
        "opacity", bke::AttrDomain::Point, 1.0f);

    Array<Vector<PointTransferData>> src_to_dst_points(src_points_num);
    threading::parallel_for(src.curves_range(), 32, [&](const IndexRange curves) {
      bld_grease_pencil_erase_hard(size_t(curves.start()),
                                   size_t(curves.one_after_last()),
                                   BLOOD_SPAN(src.offsets()),
                                   BLOOD_SPAN(is_locked),
                                   BLOOD_SPAN(point_opacity),
                                   BLOOD_SPAN(src_point_ring),
                                   BLOOD_SPAN(src_intersections),
                                   uint64_t(set_transfers),
                                   uint64_t(&src_to_dst_points));
    });

    ed::greasepencil::compute_topology_change(src, dst, src_to_dst_points, keep_caps);

    return true;
  }

  Vector<EraserRing> compute_piecewise_linear_falloff() const
  {
    /* The changes in opacity implied by the soft eraser are described by a falloff curve
     * mapping. Abscissa of the curve is the normalized distance to the brush, and ordinate of
     * the curve is the strength of the eraser.
     *
     * To apply this falloff as precisely as possible, we compute a set of "rings" to the brush,
     * meaning a set of samples in the curve mapping in between which the strength of the eraser
     * is applied linearly.
     *
     * In other words, we compute a minimal set of samples that describe the falloff curve as a
     * polyline. */

    /* Distance-based sampling with a small pixel distance. */
    const int step_pixels = 2;
    const int nb_samples = math::round(this->eraser_radius / step_pixels);
    Array<float> strengths(nb_samples);
    for (const int sample_index : strengths.index_range()) {
      strengths[sample_index] = this->eraser_strength *
                                BKE_brush_curve_strength(this->brush_,
                                                         float((sample_index + 1) * step_pixels),
                                                         this->eraser_radius);
    }

    Vector<EraserRing> eraser_rings(nb_samples, EraserRing{});
    eraser_rings.resize(
        bld_grease_pencil_erase_make_rings(BLOOD_SPAN(strengths), BLOOD_SPAN(eraser_rings)));
    return eraser_rings;
  }

  /**
   * The soft eraser decreases the opacity of the points it hits.
   * The new opacity is computed as a minimum between the current opacity and
   * a falloff function of the distance of the point to the center of the eraser.
   * If the opacity of a point falls below a threshold, then the point is removed from the
   * curves.
   */
  bool soft_eraser(Object &ob,
                   const bke::CurvesGeometry &src,
                   const Span<float2> screen_space_positions,
                   bke::CurvesGeometry &dst,
                   const bool keep_caps)
  {
    using namespace blender::bke;
    const std::string opacity_attr = "opacity";

    /* The soft eraser changes the opacity of the strokes underneath it using a curve falloff. We
     * sample this curve to get a set of rings in the brush. */
    const Vector<EraserRing> eraser_rings = compute_piecewise_linear_falloff();
    const int intersections_max_per_segment = eraser_rings.size() * 2;

    /* Compute intersections between the source curves geometry and all the rings of the eraser.
     */
    const int src_points_num = src.points_num();
    Array<PointRing> src_point_ring(src_points_num, PointRing{-1, 0});
    Array<SegmentCircleIntersection> src_intersections(src_points_num *
                                                           intersections_max_per_segment,
                                                       SegmentCircleIntersection{2.0f, false, -1});
    curves_intersections_and_points_sides(
        src, screen_space_positions, eraser_rings, src_point_ring, src_intersections);

    threading::parallel_for(src.points_range(), 1024, [&](const IndexRange range) {
      for (const int src_point : range) {
        const MutableSpan<SegmentCircleIntersection> intersections =
            src_intersections.as_mutable_span().slice(src_point * intersections_max_per_segment,
                                                      intersections_max_per_segment);
        if (intersections.size() > 1 && intersections[1].ring != -1) {
          std::sort(intersections.begin(),
                    intersections.end(),
                    [](const SegmentCircleIntersection &a, const SegmentCircleIntersection &b) {
                      return a.factor < b.factor;
                    });
        }
      }
    });

    const VArraySpan<float> src_opacity = *src.attributes().lookup_or_default<float>(
        opacity_attr, bke::AttrDomain::Point, 1.0f);
    const Array<bool> is_locked = find_strokes_with_locked_material(ob, src);
    Array<float> brush_strengths(src_points_num);
    threading::parallel_for(src.points_range(), 1024, [&](const IndexRange range) {
      for (const int src_point : range) {
        const float distance = math::distance(screen_space_positions[src_point],
                                              this->mouse_position);
        brush_strengths[src_point] = this->eraser_strength *
                                     BKE_brush_curve_strength(
                                         this->brush_, distance, this->eraser_radius);
      }
    });

    /* Compute the map of points in the destination.
     * For each point in the source, we create a vector of destination points. Destination points
     * can either be directly a point of the source, or a point inside a segment of the source. A
     * destination point can also carry the role of a "cut", meaning it is going to be the first
     * point of a new curve split into the destination. */
    Array<Vector<PointTransferData>> src_to_dst_points(src_points_num);
    threading::parallel_for(src.curves_range(), 32, [&](const IndexRange curves) {
      bld_grease_pencil_erase_soft(size_t(curves.start()),
                                   size_t(curves.one_after_last()),
                                   BLOOD_SPAN(src.offsets()),
                                   BLOOD_SPAN(is_locked),
                                   BLOOD_SPAN(src_opacity),
                                   BLOOD_SPAN(brush_strengths),
                                   BLOOD_SPAN(eraser_rings),
                                   BLOOD_SPAN(src_point_ring),
                                   BLOOD_SPAN(src_intersections),
                                   uint64_t(set_transfers),
                                   uint64_t(&src_to_dst_points));
    });

    const Array<ed::greasepencil::PointTransferData> dst_points = compute_topology_change(
        src, dst, src_to_dst_points, keep_caps);

    /* Set opacity. */
    bke::MutableAttributeAccessor dst_attributes = dst.attributes_for_write();

    bke::SpanAttributeWriter<float> dst_opacity = dst_attributes.ensure_for_write_span<float>(
        opacity_attr, bke::AttrDomain::Point);
    SpanAttributeWriter<bool> opacity_modified = dst_attributes.ensure_for_write_span<bool>(
        "_eraser_opacity_modified", bke::AttrDomain::Point, bke::AttributeInitValue(false));
    BLI_assert(opacity_modified);

    threading::parallel_for(dst.points_range(), 4096, [&](const IndexRange range) {
      bld_grease_pencil_erase_set_opacities(size_t(range.start()),
                                            BLOOD_TRANSFERS(dst_points),
                                            BLOOD_SPAN(src_opacity),
                                            BLOOD_SPAN(dst_opacity.span.slice(range)),
                                            BLOOD_SPAN(opacity_modified.span.slice(range)));
    });
    dst_opacity.finish();
    opacity_modified.finish();

    SpanAttributeWriter<bool> dst_inserted = dst_attributes.ensure_for_write_span<bool>(
        "_eraser_inserted", bke::AttrDomain::Point);
    BLI_assert(dst_inserted);
    threading::parallel_for(dst.curves_range(), 4096, [&](const IndexRange curves) {
      bld_grease_pencil_erase_mark_new(size_t(curves.start()),
                                       size_t(curves.one_after_last()),
                                       BLOOD_SPAN(dst.offsets()),
                                       BLOOD_TRANSFERS(dst_points),
                                       BLOOD_SPAN(dst_inserted.span));
    });
    dst_inserted.finish();

    return true;
  }

  bool stroke_eraser(Object &ob,
                     const bke::CurvesGeometry &src,
                     const Span<float2> screen_space_positions,
                     bke::CurvesGeometry &dst) const
  {
    const OffsetIndices<int> src_points_by_curve = src.points_by_curve();
    const VArray<bool> src_cyclic = src.cyclic();
    const blender_geom_V2 mouse = to_blood(this->mouse_position);

    IndexMaskMemory memory;
    const VArray<int> &stroke_materials = *src.attributes().lookup_or_default<int>(
        "material_index", bke::AttrDomain::Curve, 0);
    const IndexMask strokes_to_keep = IndexMask::from_predicate(
        src.curves_range(), memory, [&](const int src_curve) {
          const MaterialGPencilStyle *mat = BKE_gpencil_material_settings(
              &ob, stroke_materials[src_curve] + 1);
          /* Keep strokes with locked material. */
          if (mat->flag & GP_MATERIAL_LOCKED) {
            return true;
          }

          const IndexRange src_curve_points = src_points_by_curve[src_curve];

          return !bld_grease_pencil_erase_touches(
              BLOOD_POINTS(screen_space_positions.slice(src_curve_points)),
              src_cyclic[src_curve],
              &mouse,
              this->eraser_radius);
        });

    if (strokes_to_keep.size() == src.curves_num()) {
      return false;
    }

    dst = bke::curves_copy_curve_selection(src, strokes_to_keep, {});
    return true;
  }

  void execute(EraseOperation &self, const bContext &C, const InputSample &extension_sample)
  {
    using namespace blender::bke::greasepencil;
    Scene *scene = CTX_data_scene(&C);
    Depsgraph *depsgraph = CTX_data_depsgraph_pointer(&C);
    ARegion *region = CTX_wm_region(&C);
    Object *obact = CTX_data_active_object(&C);
    Object *ob_eval = DEG_get_evaluated(depsgraph, obact);

    /* Get the brush data. */
    this->mouse_position = extension_sample.mouse_position;
    this->eraser_radius = self.radius_;
    this->eraser_strength = self.strength_;

    if (BKE_brush_use_size_pressure(self.eraser_brush_)) {
      this->eraser_radius *= BKE_curvemapping_evaluateF(
          self.eraser_brush_->gpencil_settings->curve_strength, 0, extension_sample.pressure);
    }
    if (BKE_brush_use_alpha_pressure(self.eraser_brush_)) {
      this->eraser_strength *= BKE_curvemapping_evaluateF(
          self.eraser_brush_->gpencil_settings->curve_strength, 0, extension_sample.pressure);
    }
    this->brush_ = self.eraser_brush_;

    this->mouse_position_pixels = int2(round_fl_to_int(this->mouse_position.x),
                                       round_fl_to_int(this->mouse_position.y));
    const int64_t eraser_radius_pixels = round_fl_to_int(this->eraser_radius);
    this->eraser_squared_radius_pixels = eraser_radius_pixels * eraser_radius_pixels;

    /* Get the grease pencil drawing. */
    GreasePencil &grease_pencil = *id_cast<GreasePencil *>(obact->data);

    bool changed = false;
    const auto execute_eraser_on_drawing = [&](const int layer_index, Drawing &drawing) {
      const Layer &layer = grease_pencil.layer(layer_index);
      const bke::CurvesGeometry &src = drawing.strokes();

      /* Evaluated geometry. */
      bke::crazyspace::GeometryDeformation deformation =
          bke::crazyspace::get_evaluated_grease_pencil_drawing_deformation(
              ob_eval, *obact, drawing);

      /* Compute screen space positions. */
      Array<float2> screen_space_positions(src.points_num());
      threading::parallel_for(src.points_range(), 4096, [&](const IndexRange src_points) {
        for (const int src_point : src_points) {
          const int result = ED_view3d_project_float_global(
              region,
              math::transform_point(layer.to_world_space(*ob_eval),
                                    deformation.positions[src_point]),
              screen_space_positions[src_point],
              V3D_PROJ_TEST_CLIP_NEAR | V3D_PROJ_TEST_CLIP_FAR);
          if (result != V3D_PROJ_RET_OK) {
            /* Set the screen space position to a impossibly far coordinate for all the points
             * that are outside near/far clipping planes, this is to prevent accidental
             * intersections with strokes not visibly present in the camera. */
            screen_space_positions[src_point] = float2(1e20);
          }
        }
      });

      /* Erasing operator. */
      bke::CurvesGeometry dst;
      bool erased = false;
      switch (self.eraser_mode_) {
        case GP_BRUSH_ERASER_STROKE:
          erased = stroke_eraser(*obact, src, screen_space_positions, dst);
          break;
        case GP_BRUSH_ERASER_HARD:
          erased = hard_eraser(*obact, src, screen_space_positions, dst, self.keep_caps_);
          break;
        case GP_BRUSH_ERASER_SOFT:
          erased = soft_eraser(*obact, src, screen_space_positions, dst, self.keep_caps_);
          break;
      }

      if (erased) {
        /* Set the new geometry. */
        drawing.strokes_for_write() = std::move(dst);
        drawing.tag_topology_changed();
        changed = true;
        self.affected_drawings_.add(&drawing);
      }
    };

    if (self.active_layer_only_) {
      /* Erase only on the drawing at the current frame of the active layer. */
      if (!grease_pencil.has_active_layer()) {
        return;
      }
      const Layer &active_layer = *grease_pencil.get_active_layer();
      Drawing *drawing = grease_pencil.get_editable_drawing_at(active_layer, scene->r.cfra);

      if (drawing == nullptr) {
        return;
      }

      execute_eraser_on_drawing(*grease_pencil.get_layer_index(active_layer), *drawing);
    }
    else {
      /* Erase on all editable drawings. */
      const Vector<ed::greasepencil::MutableDrawingInfo> drawings =
          ed::greasepencil::retrieve_editable_drawings(*scene, grease_pencil);
      for (const ed::greasepencil::MutableDrawingInfo &info : drawings) {
        execute_eraser_on_drawing(info.layer_index, info.drawing);
      }
    }

    if (changed) {
      DEG_id_tag_update(&grease_pencil.id, ID_RECALC_GEOMETRY);
      WM_event_add_notifier(&C, NC_GEOM | ND_DATA, &grease_pencil);
    }
  }
};

void EraseOperation::on_stroke_begin(const bContext &C, const InputSample & /*start_sample*/)
{
  Paint *paint = BKE_paint_get_active_from_context(&C);
  Brush *brush = BKE_paint_brush(paint);

  eraser_brush_ = brush;
  radius_ = BKE_brush_radius_get(paint, brush);

  /* If we're using the draw tool to erase (e.g. while holding ctrl), then we should use the
   * eraser brush instead. Find the last used eraser for this. */
  if (temp_eraser_) {
    Main *bmain = CTX_data_main(&C);
    Scene *scene = CTX_data_scene(&C);
    Object *object = CTX_data_active_object(&C);
    GreasePencil *grease_pencil = id_cast<GreasePencil *>(object->data);

    std::optional<AssetWeakReference> asset_reference =
        WM_toolsystem_last_brush_asset_from_brush_type(
            scene, GPAINT_BRUSH_TYPE_ERASE, PaintMode::GPencil);
    /* This should only fail in the case where the essential assets are not found. */
    if (asset_reference) {
      Brush *eraser_brush = reinterpret_cast<Brush *>(
          bke::asset_edit_id_from_weak_reference(*bmain, ID_BR, *asset_reference));
      if (eraser_brush) {
        eraser_brush_ = eraser_brush;
        radius_ = BKE_brush_radius_get(paint, eraser_brush_);
      }
    }

    grease_pencil->runtime->temp_eraser_radius = radius_;
    grease_pencil->runtime->temp_use_eraser = true;
  }

  if (eraser_brush_->gpencil_settings == nullptr) {
    BKE_brush_init_gpencil_settings(eraser_brush_);
  }
  BLI_assert(eraser_brush_->gpencil_settings != nullptr);

  BKE_curvemapping_init(eraser_brush_->curve_distance_falloff);
  BKE_curvemapping_init(eraser_brush_->gpencil_settings->curve_strength);

  eraser_mode_ = eGP_BrushEraserMode(eraser_brush_->gpencil_settings->eraser_mode);
  keep_caps_ = ((eraser_brush_->gpencil_settings->flag & GP_BRUSH_ERASER_KEEP_CAPS) != 0);
  active_layer_only_ = ((eraser_brush_->gpencil_settings->flag & GP_BRUSH_ACTIVE_LAYER_ONLY) != 0);
  strength_ = eraser_brush_->alpha;
}

void EraseOperation::on_stroke_extended(const bContext &C, const InputSample &extension_sample)
{
  EraseOperationExecutor executor{C};
  executor.execute(*this, C, extension_sample);
}

static void simplify_opacities(bke::CurvesGeometry &curves,
                               const VArray<float> &opacities,
                               const float epsilon)
{
  /* Simplify in between the ranges of inserted points. */
  const VArraySpan<bool> point_was_inserted = *curves.attributes().lookup<bool>(
      "_eraser_inserted", bke::AttrDomain::Point);
  const VArraySpan<float> opacities_span(opacities);
  Array<bool> dissolve_points(curves.points_num(), false);
  bld_grease_pencil_erase_simplify(BLOOD_CAST(blender_vec3_V3, curves.positions()),
                                   BLOOD_SPAN(opacities_span),
                                   BLOOD_SPAN(point_was_inserted),
                                   epsilon,
                                   BLOOD_SPAN(dissolve_points));

  IndexMaskMemory memory;
  /* Remove the points. */
  const IndexMask points_to_dissolve = IndexMask::from_bools(dissolve_points, memory);
  curves.remove_points(points_to_dissolve, {});
}

static void remove_points_with_low_opacity(bke::CurvesGeometry &curves,
                                           const VArray<float> &opacities,
                                           const float epsilon)
{
  const VArray<bool> point_was_modified = *curves.attributes().lookup<bool>(
      "_eraser_opacity_modified", bke::AttrDomain::Point);
  if (!point_was_modified) {
    return;
  }

  IndexMaskMemory memory;
  const IndexMask points_to_remove_and_split = IndexMask::from_predicate(
      curves.points_range(), memory, [&](const int64_t point) {
        return opacities[point] < epsilon && point_was_modified[point];
      });
  curves = geometry::grease_pencil_remove_points_and_split(curves, points_to_remove_and_split);
}

void EraseOperation::on_stroke_done(const bContext &C)
{
  Object *object = CTX_data_active_object(&C);
  GreasePencil &grease_pencil = *id_cast<GreasePencil *>(object->data);
  if (temp_eraser_) {
    /* If we're using the draw tool to temporarily erase, then we need to reset the
     * `temp_use_eraser` flag here. */
    grease_pencil.runtime->temp_use_eraser = false;
    grease_pencil.runtime->temp_eraser_radius = 0.0f;
  }

  for (GreasePencilDrawing *drawing_ : affected_drawings_) {
    bke::greasepencil::Drawing &drawing = drawing_->wrap();

    if (drawing.strokes().attributes().contains("_eraser_inserted")) {
      simplify_opacities(drawing.strokes_for_write(), drawing.opacities(), 0.01f);
    }

    if (this->eraser_mode_ == GP_BRUSH_ERASER_SOFT) {
      remove_points_with_low_opacity(drawing.strokes_for_write(), drawing.opacities(), 0.0001f);
      drawing.strokes_for_write().attributes_for_write().remove("_eraser_opacity_modified");
    }

    drawing.strokes_for_write().attributes_for_write().remove("_eraser_inserted");
    drawing.tag_topology_changed();
  }

  affected_drawings_.clear();

  DEG_id_tag_update(&grease_pencil.id, ID_RECALC_GEOMETRY);
  WM_event_add_notifier(&C, NC_GEOM | ND_DATA, &grease_pencil.id);
}

std::unique_ptr<GreasePencilStrokeOperation> new_erase_operation(const bool temp_eraser)
{
  return std::make_unique<EraseOperation>(temp_eraser);
}

}  // namespace blender::ed::sculpt_paint::greasepencil
