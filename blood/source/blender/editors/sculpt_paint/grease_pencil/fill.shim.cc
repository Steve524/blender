/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `fill.blood`: strokes, rendering, the triangulation and the new curves. */

#include "BLI_bounds.hh"
#include "BLI_color_types.hh"
#include "BLI_delaunay_2d.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_camera.h"
#include "BKE_context.hh"
#include "BKE_crazyspace.hh"
#include "BKE_curves.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_paint.hh"

#include "DNA_brush_types.h"
#include "DNA_curves_types.h"
#include "DNA_grease_pencil_types.h"
#include "DNA_material_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_view3d_types.h"

#include "DEG_depsgraph_query.hh"

#include "ED_grease_pencil.hh"
#include "ED_view3d.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "GPU_state.hh"

#include "grease_pencil_intern.hh"

#include "blender_blood.h"

#include <algorithm>
#include <optional>

namespace blender::ed::greasepencil {

/* -------------------------------------------------------------------- */
/** \name Color Values and Flags
 * \{ */

const ColorGeometry4f draw_boundary_color = {1, 0, 0, 1};
const ColorGeometry4f draw_seed_color = {0, 1, 0, 1};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Boundary from Pixel Buffer
 * \{ */

/* Utility class for access to pixel buffer data. */
class ImageBufferAccessor {
 private:
  Image *ima_ = nullptr;
  ImBuf *ibuf_ = nullptr;
  void *lock_ = nullptr;
  MutableSpan<ColorGeometry4b> data_;
  int2 size_ = int2(0);

 public:
  bool has_buffer() const
  {
    return ibuf_ != nullptr;
  }

  ~ImageBufferAccessor()
  {
    BLI_assert(!this->has_buffer());
  }

  void acquire(Image &ima)
  {
    BLI_assert(!this->has_buffer());
    ima_ = &ima;
    ibuf_ = BKE_image_acquire_ibuf(&ima, nullptr, &lock_);
    size_ = {ibuf_->x, ibuf_->y};
    data_ = MutableSpan<ColorGeometry4b>(
        reinterpret_cast<ColorGeometry4b *>(ibuf_->byte_data_for_write()), ibuf_->x * ibuf_->y);
  }

  void release()
  {
    BLI_assert(this->has_buffer());
    BKE_image_release_ibuf(ima_, ibuf_, lock_);
    lock_ = nullptr;
    ima_ = nullptr;
    ibuf_ = nullptr;
    data_ = {};
    size_ = int2(0);
  }

  int2 size() const
  {
    return this->size_;
  }

  int width() const
  {
    return this->size_.x;
  }

  int height() const
  {
    return this->size_.y;
  }

  bool is_valid_coord(const int2 &c) const
  {
    return c.x >= 0 && c.x < this->size_.x && c.y >= 0 && c.y < this->size_.y;
  }

  int2 coord_from_index(const int index) const
  {
    const div_t d = div(index, this->size_.x);
    return int2{d.rem, d.quot};
  }

  int index_from_coord(const int2 &c) const
  {
    return c.x + c.y * this->size_.x;
  }

  Span<ColorGeometry4b> pixels() const
  {
    return this->data_;
  }

  MutableSpan<ColorGeometry4b> pixels()
  {
    return this->data_;
  }

  ColorGeometry4b &pixel_from_coord(const int2 &c)
  {
    return this->data_[index_from_coord(c)];
  }

  const ColorGeometry4b &pixel_from_coord(const int2 &c) const
  {
    return this->data_[index_from_coord(c)];
  }
};

struct FillBoundary {
  /* Pixel or vertex indices making up boundary curves. */
  Vector<int> points;
  /* Offset index for each curve. */
  Vector<int> offset_indices;
};

/* Called by Blood when there is a closed area. */
static void set_boundary(const uint64_t userdata,
                         const int32_t *points,
                         const size_t points_num,
                         const int32_t *offsets,
                         const size_t offsets_num)
{
  std::optional<FillBoundary> &boundary = *reinterpret_cast<std::optional<FillBoundary> *>(
      userdata);
  boundary = FillBoundary{Span(points, int64_t(points_num)), Span(offsets, int64_t(offsets_num))};
}

/* Create curves geometry from boundary positions. */
static bke::CurvesGeometry boundary_to_curves(const FillBoundary &boundary,
                                              const ImageBufferAccessor &buffer,
                                              const ed::greasepencil::DrawingPlacement &placement,
                                              const float3x3 &image_to_region)
{
  /* Curve cannot have 0 points. */
  if (boundary.offset_indices.is_empty() || boundary.points.is_empty()) {
    return {};
  }

  bke::CurvesGeometry curves(boundary.points.size(), boundary.offset_indices.size() - 1);

  curves.offsets_for_write().copy_from(boundary.offset_indices);
  MutableSpan<float3> positions = curves.positions_for_write();

  curves.fill_curve_types(CURVE_TYPE_POLY);

  for (const int point_i : curves.points_range()) {
    const int pixel_index = boundary.points[point_i];
    const int2 pixel_coord = buffer.coord_from_index(pixel_index);
    const float2 region_coord =
        math::transform_point(image_to_region, float3(pixel_coord, 1.0f)).xy();
    const float3 position = placement.project_with_shift(region_coord);
    positions[point_i] = position;
  }

  return curves;
}

static bke::CurvesGeometry process_image(Image &ima,
                                         const Brush &brush,
                                         const ed::greasepencil::DrawingPlacement &placement,
                                         const float3x3 &image_to_region,
                                         const bool invert,
                                         const bool output_as_colors)
{
  ImageBufferAccessor buffer;
  buffer.acquire(ima);
  BLI_SCOPED_DEFER([&]() {
    if (output_as_colors) {
      /* For visual output convert bit flags back to colors. */
      const MutableSpan<uint32_t> pixels = buffer.pixels().cast<uint32_t>();
      bld_grease_pencil_fill_flags_to_colors(pixels.data(), size_t(pixels.size()));
    }
    buffer.release();
  });

  const MutableSpan<uint32_t> pixels = buffer.pixels().cast<uint32_t>();
  std::optional<FillBoundary> boundary;
  bld_grease_pencil_fill_image(pixels.data(),
                               size_t(pixels.size()),
                               size_t(buffer.width()),
                               invert,
                               brush.gpencil_settings->dilate_pixels,
                               uint64_t(set_boundary),
                               uint64_t(&boundary));
  if (!boundary) {
    return {};
  }

  return boundary_to_curves(*boundary, buffer, placement, image_to_region);
}

/** \} */

constexpr const char *attr_material_index = "material_index";
constexpr const char *attr_is_fill_guide = ".is_fill_guide";

static IndexMask get_visible_boundary_strokes(const Object &object,
                                              const DrawingInfo &info,
                                              const bool is_boundary_layer,
                                              IndexMaskMemory &memory)
{
  const bke::CurvesGeometry &strokes = info.drawing.strokes();
  const bke::AttributeAccessor attributes = strokes.attributes();
  const VArray<int> materials = *attributes.lookup_or_default<int>(
      attr_material_index, bke::AttrDomain::Curve, 0);

  auto is_visible_curve = [&](const int curve_i) {
    /* Check if stroke can be drawn. */
    const IndexRange points = strokes.points_by_curve()[curve_i];
    if (points.size() < 2) {
      return false;
    }

    /* Check if the material is visible. */
    const Material *material = BKE_object_material_get(const_cast<Object *>(&object),
                                                       materials[curve_i] + 1);
    const MaterialGPencilStyle *gp_style = material ? material->gp_style : nullptr;
    const bool is_hidden_material = (gp_style->flag & GP_MATERIAL_HIDE);
    if (gp_style == nullptr || is_hidden_material) {
      return false;
    }

    return true;
  };

  /* On boundary layers only boundary strokes are rendered. */
  if (is_boundary_layer) {
    const VArray<bool> fill_guides = *attributes.lookup_or_default<bool>(
        attr_is_fill_guide, bke::AttrDomain::Curve, false);

    return IndexMask::from_predicate(strokes.curves_range(), memory, [&](const int curve_i) {
      if (!is_visible_curve(curve_i)) {
        return false;
      }
      const bool is_boundary_stroke = fill_guides[curve_i];
      return is_boundary_stroke;
    });
  }

  return IndexMask::from_predicate(strokes.curves_range(), memory, is_visible_curve);
}

static VArray<ColorGeometry4f> get_stroke_colors(const Object &object,
                                                 const bke::CurvesGeometry &curves,
                                                 const VArray<float> &opacities,
                                                 const VArray<int> materials,
                                                 const ColorGeometry4f &tint_color,
                                                 const std::optional<float> opacity_threshold)
{
  if (!opacity_threshold) {
    return VArray<ColorGeometry4f>::from_single(tint_color, curves.points_num());
  }

  Array<ColorGeometry4f> colors(curves.points_num());
  threading::parallel_for(curves.curves_range(), 512, [&](const IndexRange range) {
    for (const int curve_i : range) {
      const Material *material = BKE_object_material_get(const_cast<Object *>(&object),
                                                         materials[curve_i] + 1);
      const float material_alpha = material && material->gp_style ?
                                       material->gp_style->stroke_rgba[3] :
                                       1.0f;
      const IndexRange points = curves.points_by_curve()[curve_i];
      for (const int point_i : points) {
        const float alpha = (material_alpha * opacities[point_i] > *opacity_threshold ? 1.0f :
                                                                                        0.0f);
        colors[point_i] = ColorGeometry4f(tint_color.r, tint_color.g, tint_color.b, alpha);
      }
    }
  });
  return VArray<ColorGeometry4f>::from_container(colors);
}

static Bounds<float2> get_region_bounds(const ARegion &region)
{
  /* Initialize maximum bound-box size. */
  return {float2(0), float2(region.winx, region.winy)};
}

/* Helper: Calc the maximum bounding box size of strokes to get the zoom level of the viewport.
 * For each stroke, the 2D projected bounding box is calculated and using this data, the total
 * object bounding box (all strokes) is calculated. */
static std::optional<Bounds<float2>> get_boundary_bounds(const ARegion &region,
                                                         const RegionView3D &rv3d,
                                                         const Object &object,
                                                         const Object &object_eval,
                                                         const VArray<bool> &boundary_layers,
                                                         const Span<DrawingInfo> src_drawings)
{
  using bke::greasepencil::Drawing;
  using bke::greasepencil::Layer;

  std::optional<Bounds<float2>> boundary_bounds;

  BLI_assert(object.type == OB_GREASE_PENCIL);
  GreasePencil &grease_pencil = *id_cast<GreasePencil *>(object.data);

  BLI_assert(grease_pencil.has_active_layer());

  for (const DrawingInfo &info : src_drawings) {
    const Layer &layer = *grease_pencil.layers()[info.layer_index];
    const float4x4 layer_to_world = layer.to_world_space(object);
    const bke::crazyspace::GeometryDeformation deformation =
        bke::crazyspace::get_evaluated_grease_pencil_drawing_deformation(
            &object_eval, object, info.drawing);
    const bool only_boundary_strokes = boundary_layers[info.layer_index];
    const VArray<float> radii = info.drawing.radii();
    const bke::CurvesGeometry &strokes = info.drawing.strokes();
    const bke::AttributeAccessor attributes = strokes.attributes();
    const VArray<int> materials = *attributes.lookup_or_default<int>(
        attr_material_index, bke::AttrDomain::Curve, 0);
    const VArray<bool> is_boundary_stroke = *attributes.lookup_or_default<bool>(
        attr_is_fill_guide, bke::AttrDomain::Curve, false);

    IndexMaskMemory curve_mask_memory;
    const IndexMask curve_mask = get_visible_boundary_strokes(
        object, info, only_boundary_strokes, curve_mask_memory);

    curve_mask.foreach_index(
        [&](const int curve_i) {
          const IndexRange points = strokes.points_by_curve()[curve_i];
          /* Check if stroke can be drawn. */
          if (points.size() < 2) {
            return;
          }
          /* Check if the color is visible. */
          const int material_index = materials[curve_i];
          Material *mat = BKE_object_material_get(const_cast<Object *>(&object),
                                                  material_index + 1);
          if (mat == nullptr || (mat->gp_style->flag & GP_MATERIAL_HIDE)) {
            return;
          }

          /* In boundary layers only boundary strokes should be rendered. */
          if (only_boundary_strokes && !is_boundary_stroke[curve_i]) {
            return;
          }

          for (const int point_i : points) {
            const float3 pos_world = math::transform_point(layer_to_world,
                                                           deformation.positions[point_i]);
            float2 pos_view;
            eV3DProjStatus result = ED_view3d_project_float_global(
                &region, pos_world, pos_view, V3D_PROJ_TEST_NOP);
            if (result == V3D_PROJ_RET_OK) {
              const float pixels = radii[point_i] / ED_view3d_pixel_size(&rv3d, pos_world);
              Bounds<float2> point_bounds = {pos_view - float2(pixels), pos_view + float2(pixels)};
              boundary_bounds = bounds::merge(boundary_bounds, {point_bounds});
            }
          }
        },
        exec_mode::grain_size(512));
  }

  return boundary_bounds;
}

static auto fit_strokes_to_view(const ViewContext &view_context,
                                const VArray<bool> &boundary_layers,
                                const Span<DrawingInfo> src_drawings,
                                const FillToolFitMethod fit_method,
                                const float2 fill_point,
                                const bool uniform_zoom,
                                const float max_zoom_factor,
                                const float2 margin,
                                const float pixel_scale)
{
  BLI_assert(max_zoom_factor >= 1.0f);
  const float min_zoom_factor = math::safe_rcp(max_zoom_factor);
  /* These values are copied from GPv2. */
  const int2 min_image_size = int2(128, 128);

  switch (fit_method) {
    case FillToolFitMethod::None:
      return std::make_tuple(float2(1.0f), float2(0.0f), min_image_size, float3x3::identity());

    case FillToolFitMethod::FitToView: {
      const Object &object_eval = *DEG_get_evaluated(view_context.depsgraph, view_context.obact);
      /* Zoom and offset based on bounds, to fit all strokes within the render. */
      const std::optional<Bounds<float2>> boundary_bounds = get_boundary_bounds(
          *view_context.region,
          *view_context.rv3d,
          *view_context.obact,
          object_eval,
          boundary_layers,
          src_drawings);
      if (!boundary_bounds) {
        return std::make_tuple(float2(1.0f), float2(0.0f), min_image_size, float3x3::identity());
      }

      /* Include fill point for computing zoom. */
      const Bounds<float2> fill_bounds = [&]() {
        Bounds<float2> result = bounds::merge(*boundary_bounds, Bounds<float2>(fill_point));
        result.pad(margin);
        return result;
      }();

      const Bounds<float2> region_bounds = get_region_bounds(*view_context.region);
      const int2 image_size = math::max(int2(region_bounds.size() * pixel_scale), min_image_size);
      const float2 zoom_factors = math::clamp(
          math::safe_divide(fill_bounds.size(), region_bounds.size()),
          float2(min_zoom_factor),
          float2(max_zoom_factor));
      /* Use the most zoomed out factor for uniform scale. */
      const float2 zoom = uniform_zoom ? float2(math::reduce_max(zoom_factors)) : zoom_factors;

      /* Actual rendered bounds based on the final zoom factor. */
      const Bounds<float2> render_bounds = {
          fill_bounds.center() - 0.5f * region_bounds.size() * zoom.x,
          fill_bounds.center() + 0.5f * region_bounds.size() * zoom.y};

      /* Center offset for View3d matrices (strokes to pixels). */
      const float2 offset = math::safe_divide(render_bounds.center() - region_bounds.center(),
                                              region_bounds.size());
      /* Corner offset for boundary transform (pixels to strokes). */
      const float3x3 image_to_region = math::from_loc_scale<float3x3>(
          render_bounds.min - region_bounds.min, zoom * math::safe_rcp(pixel_scale));

      return std::make_tuple(zoom, offset, image_size, image_to_region);
    }
  }

  return std::make_tuple(float2(1.0f), float2(0.0f), min_image_size, float3x3::identity());
}

static Image *render_strokes(const ViewContext &view_context,
                             const Brush &brush,
                             const Scene &scene,
                             const bke::greasepencil::Layer &layer,
                             const VArray<bool> &boundary_layers,
                             const Span<DrawingInfo> src_drawings,
                             const int2 &image_size,
                             const std::optional<float> opacity_threshold,
                             const float2 &fill_point,
                             const ExtensionData &extensions,
                             const ed::greasepencil::DrawingPlacement &placement,
                             const float2 &zoom,
                             const float2 &offset)
{
  using bke::greasepencil::Layer;

  ARegion &region = *view_context.region;
  RegionView3D &rv3d = *view_context.rv3d;
  Object &object = *view_context.obact;

  BLI_assert(object.type == OB_GREASE_PENCIL);
  GreasePencil &grease_pencil = *id_cast<GreasePencil *>(object.data);

  /* Scale stroke radius by half to hide gaps between filled areas and boundaries. */
  const float radius_scale = (brush.gpencil_settings->fill_draw_mode == GP_FILL_DMODE_CONTROL) ?
                                 0.0f :
                                 0.5f;

  /* Transform mouse coordinates into layer space for rendering alongside strokes. */
  const float3 fill_point_layer = placement.project(fill_point);

  /* Region size is used for DrawingPlacement projection. */
  image_render::RegionViewData region_view_data = image_render::region_init(region, image_size);
  /* Make sure the region is reset on exit. */
  BLI_SCOPED_DEFER([&]() { image_render::region_reset(region, region_view_data); });

  GPUOffScreen *offscreen_buffer = image_render::image_render_begin(image_size);
  if (offscreen_buffer == nullptr) {
    return {};
  }

  const bool use_xray = false;

  const float4x4 layer_to_world = layer.to_world_space(object);
  const float4x4 world_to_view = float4x4(rv3d.viewmat);
  const float4x4 layer_to_view = world_to_view * layer_to_world;

  GPU_blend(GPU_BLEND_ALPHA);
  GPU_depth_mask(true);
  image_render::compute_view_matrices(view_context, scene, image_size, zoom, offset);
  ed::greasepencil::image_render::set_projection_matrix(rv3d);

  /* Draw blue point where click with mouse. */
  const float mouse_dot_size = 4.0f;
  image_render::draw_dot(layer_to_view, fill_point_layer, mouse_dot_size, draw_seed_color);

  for (const DrawingInfo &info : src_drawings) {
    const Layer &layer = *grease_pencil.layers()[info.layer_index];
    if (!layer.is_visible()) {
      continue;
    }
    const float4x4 layer_to_world = layer.to_world_space(object);
    const bool is_boundary_layer = boundary_layers[info.layer_index];
    const bke::CurvesGeometry &strokes = info.drawing.strokes();
    const bke::AttributeAccessor attributes = strokes.attributes();
    const VArray<float> opacities = info.drawing.opacities();
    const VArray<int> materials = *attributes.lookup_or_default<int>(
        attr_material_index, bke::AttrDomain::Curve, 0);

    IndexMaskMemory curve_mask_memory;
    const IndexMask curve_mask = get_visible_boundary_strokes(
        object, info, is_boundary_layer, curve_mask_memory);

    const VArray<ColorGeometry4f> stroke_colors = get_stroke_colors(object,
                                                                    info.drawing.strokes(),
                                                                    opacities,
                                                                    materials,
                                                                    draw_boundary_color,
                                                                    opacity_threshold);

    image_render::draw_grease_pencil_strokes(rv3d,
                                             image_size,
                                             object,
                                             info.drawing,
                                             layer_to_world,
                                             curve_mask,
                                             stroke_colors,
                                             use_xray,
                                             radius_scale);

    /* Note: extension data is already in world space, only apply world-to-view transform here. */

    const IndexRange lines_range = extensions.lines.starts.index_range();
    if (!lines_range.is_empty()) {
      const VArray<ColorGeometry4f> line_colors = VArray<ColorGeometry4f>::from_single(
          draw_boundary_color, lines_range.size());
      const float line_width = 1.0f;

      image_render::draw_lines(world_to_view,
                               lines_range,
                               extensions.lines.starts,
                               extensions.lines.ends,
                               line_colors,
                               line_width);
    }
  }

  ed::greasepencil::image_render::clear_projection_matrix();
  GPU_depth_mask(false);
  GPU_blend(GPU_BLEND_NONE);

  return image_render::image_render_end(*view_context.bmain, offscreen_buffer);
}

bke::CurvesGeometry pixel_fill_strokes(const ViewContext &view_context,
                                       const Brush &brush,
                                       const Scene &scene,
                                       const bke::greasepencil::Layer &layer,
                                       const VArray<bool> &boundary_layers,
                                       const Span<DrawingInfo> src_drawings,
                                       const bool invert,
                                       const std::optional<float> opacity_threshold,
                                       const float2 &fill_point,
                                       const ExtensionData &extensions,
                                       const FillToolFitMethod fit_method,
                                       const bool keep_images)
{
  ARegion &region = *view_context.region;
  View3D &view3d = *view_context.v3d;
  Depsgraph &depsgraph = *view_context.depsgraph;
  Object &object = *view_context.obact;

  BLI_assert(object.type == OB_GREASE_PENCIL);
  const Object &object_eval = *DEG_get_evaluated(&depsgraph, &object);

  /* Zoom and offset based on bounds, to fit all strokes within the render. */
  const bool uniform_zoom = true;
  const float max_zoom_factor = 5.0f;
  const float2 margin = float2(20);
  /* Pixel scale (aka. "fill_factor", aka. "Precision") to reduce image size. */
  const float pixel_scale = brush.gpencil_settings->fill_factor;
  const auto [zoom, offset, image_size, image_to_region] = fit_strokes_to_view(view_context,
                                                                               boundary_layers,
                                                                               src_drawings,
                                                                               fit_method,
                                                                               fill_point,
                                                                               uniform_zoom,
                                                                               max_zoom_factor,
                                                                               margin,
                                                                               pixel_scale);

  ed::greasepencil::DrawingPlacement placement(scene, region, view3d, object_eval, &layer);
  if (placement.use_project_to_surface() || placement.use_project_to_stroke()) {
    placement.cache_viewport_depths(&depsgraph, &region, &view3d);
  }

  Image *ima = render_strokes(view_context,
                              brush,
                              scene,
                              layer,
                              boundary_layers,
                              src_drawings,
                              image_size,
                              opacity_threshold,
                              fill_point,
                              extensions,
                              placement,
                              zoom,
                              offset);
  if (!ima) {
    return {};
  }

  bke::CurvesGeometry fill_curves = process_image(
      *ima, brush, placement, image_to_region, invert, keep_images);

  if (!keep_images) {
    BKE_id_free(view_context.bmain, ima);
  }

  return fill_curves;
}

static Array<int3> get_all_triangle_edges(const Span<int2> edges, const Span<Vector<int>> tris)
{
  Array<int2> tri_vert_pairs(tris.size() * 3);
  threading::parallel_for(tris.index_range(), 512, [&](const IndexRange range) {
    for (const int64_t tri_index : range) {
      const Vector<int> &face = tris[tri_index];
      tri_vert_pairs[tri_index * 3 + 0] = int2(face[0], face[1]);
      tri_vert_pairs[tri_index * 3 + 1] = int2(face[1], face[2]);
      tri_vert_pairs[tri_index * 3 + 2] = int2(face[2], face[0]);
    }
  });

  Array<int3> tri_edges(tris.size());
  bke::mesh::find_edge_indices(edges, tri_vert_pairs, tri_edges.as_mutable_span().cast<int>());
  return tri_edges;
}

static std::optional<meshintersect::CDT_input<double>> get_input_from_drawings(
    const Span<DrawingInfo> src_drawings,
    const Object &object,
    const VArray<bool> &boundary_layers,
    const ARegion &region,
    const std::optional<float> opacity_threshold,
    Array<double2> &r_cdt_verts,
    Array<int2> &r_cdt_edges)
{
  using bke::greasepencil::Drawing;
  using bke::greasepencil::Layer;

  BLI_assert(object.type == OB_GREASE_PENCIL);
  GreasePencil &grease_pencil = *id_cast<GreasePencil *>(object.data);
  BLI_assert(grease_pencil.has_active_layer());

  Array<Vector<double2>> drawing_input_verts(src_drawings.size());
  Array<Vector<OrderedEdge>> drawing_input_edges(src_drawings.size());

  threading::parallel_for(src_drawings.index_range(), 1, [&](const IndexRange range) {
    for (const int drawing_i : range) {
      const DrawingInfo &info = src_drawings[drawing_i];

      const Layer &layer = *grease_pencil.layers()[info.layer_index];
      const float4x4 layer_to_world = layer.to_world_space(object);
      const bke::CurvesGeometry &curves = info.drawing.strokes();
      const Span<float3> evaluated_positions = curves.evaluated_positions();
      const OffsetIndices<int> eval_points_by_curve = curves.evaluated_points_by_curve();
      const bool only_boundary_strokes = boundary_layers[info.layer_index];
      const VArray<float> radii = info.drawing.radii();
      const VArray<float> opacities = info.drawing.opacities();

      Array<float> opacities_array(curves.points_num());
      array_utils::copy(opacities, opacities_array.as_mutable_span());

      Array<float> eval_opacities(eval_points_by_curve.total_size());
      curves.interpolate_to_evaluated(opacities_array.as_span(), eval_opacities.as_mutable_span());

      const bke::AttributeAccessor attributes = curves.attributes();
      const VArray<bool> cyclic = curves.cyclic();
      const VArray<int> materials = *attributes.lookup_or_default<int>(
          attr_material_index, bke::AttrDomain::Curve, 0);
      const VArray<bool> is_boundary_stroke = *attributes.lookup_or_default<bool>(
          attr_is_fill_guide, bke::AttrDomain::Curve, false);
      const VArray<int> fill_id = *attributes.lookup_or_default<int>(
          "fill_id", bke::AttrDomain::Curve, 0);
      const VArray<int> hide_stroke = *attributes.lookup_or_default<int>(
          "hide_stroke", bke::AttrDomain::Curve, 0);
      const VArray<float> fill_opacities = *attributes.lookup_or_default<float>(
          "fill_opacity", bke::AttrDomain::Curve, 1.0f);

      IndexMaskMemory curve_mask_memory;
      const IndexMask curve_mask = get_visible_boundary_strokes(
          object, info, only_boundary_strokes, curve_mask_memory);

      curve_mask.foreach_index([&](const int curve_i) {
        const IndexRange eval_points = eval_points_by_curve[curve_i];
        const bool is_fill = fill_id[curve_i];
        const bool is_stroke_hidden = hide_stroke[curve_i];
        const bool is_cyclic = cyclic[curve_i] || is_fill;
        /* Check if stroke can be drawn. */
        if (eval_points.size() < 2) {
          return;
        }

        /* Check if the color is visible. */
        const int material_index = materials[curve_i];
        Material *mat = BKE_object_material_get(const_cast<Object *>(&object), material_index + 1);
        if (mat == nullptr || (mat->gp_style->flag & GP_MATERIAL_HIDE)) {
          return;
        }
        const float material_stroke_alpha = mat->gp_style->stroke_rgba[3];
        const float material_fill_alpha = mat->gp_style->fill_rgba[3];

        /* In boundary layers only boundary strokes should be rendered. */
        if (only_boundary_strokes && !is_boundary_stroke[curve_i]) {
          return;
        }

        if (is_fill && is_stroke_hidden) {
          /* Skip transparent curves. */
          if (opacity_threshold &&
              (material_fill_alpha * fill_opacities[curve_i] < *opacity_threshold))
          {
            return;
          }
        }

        const int first_point_offset = drawing_input_verts[drawing_i].size();
        int point_offset = first_point_offset;
        Array<bool> is_point_visible(eval_points.size(), false);
        for (const int point_i : eval_points) {
          if (!is_fill) {
            /* Skip transparent points. */
            if (opacity_threshold &&
                (material_stroke_alpha * eval_opacities[point_i] < *opacity_threshold))
            {
              continue;
            }
          }

          const float3 pos_world = math::transform_point(layer_to_world,
                                                         evaluated_positions[point_i]);
          float2 pos_view;
          eV3DProjStatus result = ED_view3d_project_float_global(
              &region, pos_world, pos_view, V3D_PROJ_TEST_NOP);
          if (result == V3D_PROJ_RET_OK) {
            drawing_input_verts[drawing_i].append(double2(pos_view));
            is_point_visible[point_i - eval_points.first()] = true;
          }
        }

        for (const int local_i : eval_points.index_range().drop_back(is_cyclic ? 0 : 1)) {
          const int local_next = (local_i + 1) % eval_points.size();
          const int point_offset_next = local_next == local_i + 1 ? (point_offset + 1) :
                                                                    first_point_offset;
          if (is_point_visible[local_i]) {
            if (is_point_visible[local_next]) {
              drawing_input_edges[drawing_i].append(OrderedEdge(point_offset, point_offset_next));
            }
            point_offset++;
          }
        }
      });
    }
  });

  Array<int> drawing_vert_offset_data(src_drawings.size() + 1);
  Array<int> drawing_edge_offset_data(src_drawings.size() + 1);

  threading::parallel_for(src_drawings.index_range(), 512, [&](const IndexRange range) {
    for (const int i : range) {
      drawing_vert_offset_data[i] = drawing_input_verts[i].size();
      drawing_edge_offset_data[i] = drawing_input_edges[i].size();
    }
  });

  const OffsetIndices<int> drawing_vert_offsets = offset_indices::accumulate_counts_to_offsets(
      drawing_vert_offset_data);
  const OffsetIndices<int> drawing_edge_offsets = offset_indices::accumulate_counts_to_offsets(
      drawing_edge_offset_data);

  if (drawing_vert_offsets.total_size() == 0) {
    return std::nullopt;
  }

  /* Four points are added for the bounding box. */
  r_cdt_verts = Array<double2>(drawing_vert_offsets.total_size() + 4);
  r_cdt_edges = Array<int2>(drawing_edge_offsets.total_size());

  meshintersect::CDT_input<double> input;
  input.needed_ids = CDT_ORIG_EDGES | CDT_ORIG_VERTS;
  input.vert = r_cdt_verts;
  input.edge = r_cdt_edges;

  MutableSpan<double2> verts_span = r_cdt_verts.as_mutable_span();
  threading::parallel_for(drawing_input_verts.index_range(), 512, [&](const IndexRange range) {
    for (const int drawing_i : range) {
      const IndexRange drawing_range = drawing_vert_offsets[drawing_i];
      array_utils::copy(drawing_input_verts[drawing_i].as_span(), verts_span.slice(drawing_range));
    }
  });

  MutableSpan<int2> edges_span = r_cdt_edges.as_mutable_span();
  threading::parallel_for(drawing_input_edges.index_range(), 512, [&](const IndexRange range) {
    for (const int drawing_i : range) {
      const IndexRange drawing_range = drawing_edge_offsets[drawing_i];
      MutableSpan<int2> edges_slice = edges_span.slice(drawing_range);
      array_utils::copy(drawing_input_edges[drawing_i].as_span().cast<int2>(), edges_slice);
      const IndexRange vert_range = drawing_vert_offsets[drawing_i];
      if (vert_range.is_empty()) {
        continue;
      }
      const int vert_offset = vert_range.first();
      for (const int edge_i : drawing_range.index_range()) {
        edges_slice[edge_i] = int2(edges_slice[edge_i][0] + vert_offset,
                                   edges_slice[edge_i][1] + vert_offset);
      }
    }
  });

  Bounds<double2> bound = *bounds::min_max(r_cdt_verts.as_span().drop_back(4));

  /* Pad by enough that all edges connected to the boundary are longer than any edge inside the
   * shape. */
  bound.pad(math::max(bound.size().x, bound.size().y) * 1.1f);

  const std::array<double2, 4> corners = bounds::corners(bound);
  r_cdt_verts.as_mutable_span().take_back(4).copy_from(corners);

  return input;
}

std::optional<bke::CurvesGeometry> delaunay_fill_strokes(
    const ViewContext &view_context,
    const Scene &scene,
    const bke::greasepencil::Layer &layer,
    const VArray<bool> &boundary_layers,
    const Span<DrawingInfo> src_drawings,
    const bool invert,
    const std::optional<float> opacity_threshold,
    const bool internal_gaps,
    const float gap_factor,
    const GroupedSpan<float2> &fill_points)
{
  ARegion &region = *view_context.region;
  View3D &view3d = *view_context.v3d;
  Depsgraph &depsgraph = *view_context.depsgraph;
  Object &object = *view_context.obact;

  const Object &object_eval = *DEG_get_evaluated(&depsgraph, &object);

  ed::greasepencil::DrawingPlacement placement(scene, region, view3d, object_eval, &layer);
  if (placement.use_project_to_surface() || placement.use_project_to_stroke()) {
    placement.cache_viewport_depths(&depsgraph, &region, &view3d);
  }

  Array<double2> cdt_verts;
  Array<int2> cdt_edges;
  const std::optional<meshintersect::CDT_input<double>> input = get_input_from_drawings(
      src_drawings, object, boundary_layers, region, opacity_threshold, cdt_verts, cdt_edges);
  if (!input) {
    return std::nullopt;
  }
  meshintersect::CDT_result<double> result = delaunay_2d_calc(*input, CDT_FULL);

  const IndexRange src_boundary_points = input->vert.index_range().take_back(4);

  Array<bool> is_source_edge(result.edge.size(), false);

  threading::parallel_for(is_source_edge.index_range(), 512, [&](const IndexRange range) {
    for (const int64_t edge_index : range) {
      for (const uint32_t orig_id : result.edge_orig[edge_index]) {
        if (orig_id < result.face_edge_offset) {
          is_source_edge[edge_index] = true;
        }
      }
    }
  });

  const Array<int3> tri_edges = get_all_triangle_edges(result.edge.as_span(),
                                                       result.face.as_span());

  Array<int3> tris(result.face.size());
  for (const int tri_index : tris.index_range()) {
    const Vector<int> &face = result.face[tri_index];
    tris[tri_index] = int3(face[0], face[1], face[2]);
  }
  /* The vertices that touch the bounding box. */
  Array<bool> is_boundary_vert(result.vert.size());
  for (const int vert : is_boundary_vert.index_range()) {
    is_boundary_vert[vert] = std::any_of(
        result.vert_orig[vert].begin(), result.vert_orig[vert].end(), [&](const int orig) {
          return src_boundary_points.contains(orig);
        });
  }

  /* Note: Delaunay filling allows for multiple hints being used at the same time, but for bucket
   * filling only a single hint is used at a time. */
  const Span<float2> hint_points = fill_points[0];

  static_assert(sizeof(blender_gp_fill_Point) == sizeof(double2));
  static_assert(sizeof(blender_gp_fill_Edge) == sizeof(int2));
  static_assert(sizeof(blender_gp_fill_Tri) == sizeof(int3));
  blender_gp_fill_Settings settings = {};
  settings.invert = invert;
  settings.internal_gaps = internal_gaps;
  settings.gap_factor = gap_factor;
  std::optional<FillBoundary> boundary;
  bld_grease_pencil_fill_tris(reinterpret_cast<const blender_gp_fill_Point *>(result.vert.data()),
                              size_t(result.vert.size()),
                              reinterpret_cast<const blender_gp_fill_Edge *>(result.edge.data()),
                              size_t(result.edge.size()),
                              reinterpret_cast<const blender_gp_fill_Tri *>(tris.data()),
                              size_t(tris.size()),
                              reinterpret_cast<const blender_gp_fill_Tri *>(tri_edges.data()),
                              size_t(tri_edges.size()),
                              is_source_edge.data(),
                              size_t(is_source_edge.size()),
                              is_boundary_vert.data(),
                              size_t(is_boundary_vert.size()),
                              reinterpret_cast<const blender_geom_V2 *>(hint_points.data()),
                              size_t(hint_points.size()),
                              &settings,
                              uint64_t(set_boundary),
                              uint64_t(&boundary));

  if (!boundary || boundary->points.is_empty()) {
    return std::nullopt;
  }
  const OffsetIndices<int> output_verts_offset = OffsetIndices<int>(boundary->offset_indices);

  bke::CurvesGeometry curves(output_verts_offset.total_size(), output_verts_offset.size());
  curves.offsets_for_write().copy_from(output_verts_offset.data());

  MutableSpan<float3> positions = curves.positions_for_write();

  threading::parallel_for(output_verts_offset.index_range(), 512, [&](const IndexRange range) {
    for (const int64_t curve_i : range) {
      const IndexRange edges_range = output_verts_offset[curve_i];

      for (const int point_i : edges_range) {
        const float2 pos_2d = float2(result.vert[boundary->points[point_i]]);
        const float3 position = placement.project(pos_2d);
        positions[point_i] = position;
      }
    }
  });

  curves.cyclic_for_write().fill(true);
  curves.fill_curve_types(CURVE_TYPE_POLY);
  curves.tag_topology_changed();

  return curves;
}

}  // namespace blender::ed::greasepencil
