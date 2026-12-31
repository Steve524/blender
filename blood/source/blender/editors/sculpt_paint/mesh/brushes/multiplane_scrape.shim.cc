/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `multiplane_scrape.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_types.hh"
#include "GPU_immediate.hh"
#include "GPU_matrix.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

inline namespace multiplane_scrape_cc {

struct ScrapeSampleData {
  std::array<float3, 2> area_cos;
  std::array<float3, 2> area_nos;
  std::array<int, 2> area_count;

  bool has_samples() const
  {
    return area_count[0] != 0 && area_count[1] != 0;
  }
};

static ScrapeSampleData join_samples(const ScrapeSampleData &a, const ScrapeSampleData &b)
{
  ScrapeSampleData joined = a;

  joined.area_cos[0] = a.area_cos[0] + b.area_cos[0];
  joined.area_cos[1] = a.area_cos[1] + b.area_cos[1];

  joined.area_nos[0] = a.area_nos[0] + b.area_nos[0];
  joined.area_nos[1] = a.area_nos[1] + b.area_nos[1];

  joined.area_count[0] = a.area_count[0] + b.area_count[0];
  joined.area_count[1] = a.area_count[1] + b.area_count[1];
  return joined;
}

/** Everything that comes before the distances. */
template<typename NodeT>
static void calc_visibility_factors(const Depsgraph &depsgraph,
                                    const Object &object,
                                    const Brush &brush,
                                    const blood::NodeNormals &normals,
                                    NodeT &node,
                                    blood::LocalData &tls)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  filter_region_clip_factors(ss, tls.positions, tls.factors);
  if (brush.flag & BRUSH_FRONTFACE) {
    const blender_geom_V3 view_normal = blood::to_blood(ss.cache->view_normal_symm);
    bld_mesh_brush_common_front_face(&view_normal,
                                     blood::to_blood(normals.normals),
                                     normals.normals.size(),
                                     blood::to_blood(normals.verts),
                                     normals.verts.size(),
                                     tls.factors.data(),
                                     tls.factors.size());
  }
  blood::automask_node(depsgraph, object, node, tls.factors);
}

/**
 * Samples and partitions the underlying mesh data to aggregate position and normal data based on
 * positive and negative brush local x-axis positions.
 *
 * \returns an empty optional to indicate that no samples were taken.
 */
static std::optional<ScrapeSampleData> sample_surface(const Depsgraph &depsgraph,
                                                      const Object &object,
                                                      const Brush &brush,
                                                      const float4x4 &mat,
                                                      const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const StrokeCache &cache = *ss.cache;
  blender_sculpt_Falloff falloff = blood::falloff_get(cache, brush, mat);
  falloff.use_square_tip = false;
  falloff.use_front_face = false;
  falloff.radius = cache.radius * brush.normal_radius_factor;
  const blender_sculpt_M4 mat_blood = blood::to_blood(mat);
  const auto sample_node = [&](auto &node,
                               const blood::NodeNormals &normals,
                               blood::LocalData &tls,
                               ScrapeSampleData &sample) {
    calc_visibility_factors(depsgraph, object, brush, normals, node, tls);
    tls.distances.resize(tls.factors.size());
    bld_mesh_brush_common_factors(&falloff,
                                  blood::to_blood(tls.positions),
                                  tls.positions.size(),
                                  nullptr,
                                  0,
                                  nullptr,
                                  0,
                                  tls.factors.data(),
                                  tls.factors.size(),
                                  tls.distances.data(),
                                  tls.distances.size());
    blood::apply_custom_curve(brush, falloff.radius, tls.distances, tls.factors);
    static_assert(sizeof(ScrapeSampleData) == sizeof(blender_sculpt_multiplane_scrape_Sample));
    bld_multiplane_scrape_sample(
        &mat_blood,
        blood::to_blood(tls.positions),
        tls.positions.size(),
        blood::to_blood(normals.normals),
        normals.normals.size(),
        blood::to_blood(normals.verts),
        normals.verts.size(),
        tls.factors.data(),
        tls.factors.size(),
        reinterpret_cast<blender_sculpt_multiplane_scrape_Sample *>(&sample));
  };
  threading::EnumerableThreadSpecific<blood::LocalData> all_tls;
  ScrapeSampleData result = {};
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      Mesh &mesh = *id_cast<Mesh *>(object.data);
      const MeshAttributeData attribute_data(mesh);
      const Span<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      const Span<float3> positions_eval = bke::pbvh::vert_positions_eval(depsgraph, object);
      const Span<float3> vert_normals = bke::pbvh::vert_normals_eval(depsgraph, object);
      result = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          ScrapeSampleData{},
          [&](const IndexRange range, ScrapeSampleData sample) {
            blood::LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<int> verts = nodes[i].verts();
              blood::gather_mesh(attribute_data, positions_eval, verts, tls);
              sample_node(nodes[i], {vert_normals, verts}, tls, sample);
            });
            return sample;
          },
          join_samples);
      break;
    }
    case bke::pbvh::Type::Grids: {
      const Span<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      result = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          ScrapeSampleData{},
          [&](const IndexRange range, ScrapeSampleData sample) {
            blood::LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              blood::gather_node(object, nodes[i], tls);
              sample_node(nodes[i], {tls.normals, {}}, tls, sample);
            });
            return sample;
          },
          join_samples);
      break;
    }
    case bke::pbvh::Type::BMesh: {
      const Span<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      result = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          ScrapeSampleData{},
          [&](const IndexRange range, ScrapeSampleData sample) {
            blood::LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              bke::pbvh::BMeshNode &node = const_cast<bke::pbvh::BMeshNode &>(nodes[i]);
              blood::gather_node(object, node, tls);
              sample_node(node, {tls.normals, {}}, tls, sample);
            });
            return sample;
          },
          join_samples);
      break;
    }
  }

  return result.has_samples() ? std::make_optional(result) : std::nullopt;
}

}  // namespace multiplane_scrape_cc

void do_multiplane_scrape_brush(const Depsgraph &depsgraph,
                                const Sculpt &sd,
                                Object &object,
                                const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  const bool flip = (ss.cache->bstrength < 0.0f);
  const float radius = flip ? -ss.cache->radius : ss.cache->radius;
  const float offset = brush_plane_offset_get(brush, ss);
  const float displace = -radius * offset;

  float3 sculpt_plane_normal;
  float3 area_position;
  calc_brush_plane(depsgraph, brush, object, node_mask, sculpt_plane_normal, area_position);

  float3 area_normal = sculpt_plane_normal;
  /* Ignore brush settings and recalculate the area normal. */
  if (brush.sculpt_plane != SCULPT_DISP_DIR_AREA || (brush.flag & BRUSH_ORIGINAL_NORMAL)) {
    area_normal = sample_plane_normal(depsgraph, brush, object, node_mask).value_or(float3(0));
  }

  /* Delay the first daub because grab delta is not setup. */
  if (stroke_is_first_brush_step_of_symmetry_pass(*ss.cache)) {
    ss.cache->multiplane_scrape_angle = 0.0f;
    return;
  }

  if (is_zero_v3(ss.cache->grab_delta_symm)) {
    return;
  }

  area_position += area_normal * ss.cache->scale * displace;

  /* Init brush local space matrix. */
  float4x4 mat = float4x4::identity();
  mat.x_axis() = math::cross(area_normal, ss.cache->grab_delta_symm);
  mat.y_axis() = math::cross(area_normal, mat.x_axis());
  mat.z_axis() = area_normal;
  mat.location() = ss.cache->location_symm;
  /* NOTE: #math::normalize behaves differently for some reason. */
  normalize_m4(mat.ptr());
  mat = math::invert(mat);

  /* Update matrix for the cursor preview. */
  if (ss.cache->mirror_symmetry_pass == 0 && ss.cache->radial_symmetry_pass == 0) {
    ss.cache->stroke_local_mat = mat;
  }

  /* Dynamic mode. */

  if (brush.flag2 & BRUSH_MULTIPLANE_SCRAPE_DYNAMIC) {
    /* Sample the individual normal and area center of the areas at both sides of the cursor. */
    const std::optional<ScrapeSampleData> sample = sample_surface(
        depsgraph, object, brush, mat, node_mask);
    if (!sample) {
      return;
    }

    BLI_assert(sample->has_samples());

    /* Use the plane centers to check if we are sculpting along a concave or convex edge. */
    const std::array<float3, 2> sampled_plane_co{
        sample->area_cos[0] * 1.0f / float(sample->area_count[0]),
        sample->area_cos[1] * 1.0f / float(sample->area_count[1])};
    const float3 mid_co = math::midpoint(sampled_plane_co[0], sampled_plane_co[1]);

    /* Calculate the scrape planes angle based on the sampled normals. */
    const std::array<float3, 2> sampled_plane_normals{
        math::normalize(sample->area_nos[0] * 1.0f / float(sample->area_count[0])),
        math::normalize(sample->area_nos[1] * 1.0f / float(sample->area_count[1]))};

    float sampled_angle = angle_v3v3(sampled_plane_normals[0], sampled_plane_normals[1]);
    const std::array<float3, 2> sampled_cv{area_normal, ss.cache->location_symm - mid_co};

    sampled_angle += DEG2RADF(brush.multiplane_scrape_angle) * ss.cache->pressure;

    /* Invert the angle if we are sculpting along a concave edge. */
    if (math::dot(sampled_cv[0], sampled_cv[1]) < 0.0f) {
      sampled_angle = -sampled_angle;
    }

    /* In dynamic mode, set the angle to 0 when inverting the brush, so you can trim plane
     * surfaces without changing the brush. */
    if (flip) {
      sampled_angle = 0.0f;
    }
    else {
      area_position = ss.cache->location_symm;
    }

    /* Interpolate between the previous and new sampled angles to avoid artifacts when if angle
     * difference between two samples is too big. */
    ss.cache->multiplane_scrape_angle = math::interpolate(
        RAD2DEGF(sampled_angle), ss.cache->multiplane_scrape_angle, 0.2f);
  }
  else {
    /* Standard mode: Scrape with the brush property fixed angle. */
    area_position = ss.cache->location_symm;
    ss.cache->multiplane_scrape_angle = brush.multiplane_scrape_angle;
    if (flip) {
      ss.cache->multiplane_scrape_angle *= -1.0f;
    }
  }

  /* Calculate the final left and right scrape planes. */
  float3 plane_no;
  float3 plane_no_rot;
  const float3 y_axis(0.0f, 1.0f, 0.0f);
  const float4x4 mat_inv = math::invert(mat);

  std::array<float4, 2> multiplane_scrape_planes;

  mul_v3_mat3_m4v3(plane_no, mat.ptr(), area_normal);
  rotate_v3_v3v3fl(
      plane_no_rot, plane_no, y_axis, DEG2RADF(-ss.cache->multiplane_scrape_angle * 0.5f));
  mul_v3_mat3_m4v3(plane_no, mat_inv.ptr(), plane_no_rot);
  normalize_v3(plane_no);
  plane_from_point_normal_v3(multiplane_scrape_planes[1], area_position, plane_no);

  mul_v3_mat3_m4v3(plane_no, mat.ptr(), area_normal);
  rotate_v3_v3v3fl(
      plane_no_rot, plane_no, y_axis, DEG2RADF(ss.cache->multiplane_scrape_angle * 0.5f));
  mul_v3_mat3_m4v3(plane_no, mat_inv.ptr(), plane_no_rot);
  normalize_v3(plane_no);
  plane_from_point_normal_v3(multiplane_scrape_planes[0], area_position, plane_no);

  const float strength = std::abs(ss.cache->bstrength);

  const StrokeCache &cache = *ss.cache;
  blender_sculpt_multiplane_scrape_Settings settings = {};
  settings.mat = blood::to_blood(mat);
  settings.right = {blood::to_blood(multiplane_scrape_planes[0].xyz()),
                    multiplane_scrape_planes[0].w};
  settings.left = {blood::to_blood(multiplane_scrape_planes[1].xyz()),
                   multiplane_scrape_planes[1].w};
  settings.radius = cache.radius;
  settings.only_above = cache.multiplane_scrape_angle >= 0.0f;
  const blender_sculpt_Falloff falloff = blood::falloff_get(cache, brush, mat);
  const blender_sculpt_Limits limits = blood::limits_get(sd, cache);
  const float trim_sq = cache.radius_squared * cache.plane_trim_squared;
  blood::foreach_node_current(
      depsgraph,
      object,
      node_mask,
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        calc_visibility_factors(depsgraph, object, brush, normals, node, tls);
        tls.distances.resize(tls.factors.size());
        bld_multiplane_scrape_factors(&settings,
                                      &falloff,
                                      blood::to_blood(tls.positions),
                                      tls.positions.size(),
                                      tls.factors.data(),
                                      tls.factors.size(),
                                      tls.distances.data(),
                                      tls.distances.size());
        blood::apply_custom_curve(brush, cache.radius, tls.distances, tls.factors);
        bld_multiplane_scrape_translations(&settings,
                                           strength,
                                           (brush.flag & BRUSH_PLANE_TRIM) != 0,
                                           trim_sq,
                                           &limits,
                                           blood::to_blood(tls.positions),
                                           tls.positions.size(),
                                           tls.factors.data(),
                                           tls.factors.size(),
                                           blood::to_blood(tls.translations),
                                           tls.translations.size());
      });
}

void multiplane_scrape_preview_draw(const uint gpuattr,
                                    const Brush &brush,
                                    const SculptSession &ss,
                                    const float outline_col[3],
                                    const float outline_alpha)
{
  if (!(brush.flag2 & BRUSH_MULTIPLANE_SCRAPE_PLANES_PREVIEW)) {
    return;
  }

  float4x4 local_mat_inv = math::invert(ss.cache->stroke_local_mat);
  GPU_matrix_mul(local_mat_inv.ptr());
  float angle = ss.cache->multiplane_scrape_angle;
  if (ss.cache->toggle_settings.invert) {
    angle = -angle;
  }

  float offset = ss.cache->radius * 0.25f;

  const float3 p{0.0f, 0.0f, ss.cache->radius};
  const float3 y_axis{0.0f, 1.0f, 0.0f};
  float3 p_l;
  float3 p_r;
  const float3 area_center(0);
  rotate_v3_v3v3fl(p_r, p, y_axis, DEG2RADF((angle + 180) * 0.5f));
  rotate_v3_v3v3fl(p_l, p, y_axis, DEG2RADF(-(angle + 180) * 0.5f));

  immBegin(GPU_PRIM_LINES, 14);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] + offset, p_r[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] + offset, p_l[2]);

  immVertex3f(gpuattr, area_center[0], area_center[1] - offset, area_center[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] - offset, p_r[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] - offset, area_center[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] - offset, p_l[2]);

  immVertex3f(gpuattr, area_center[0], area_center[1] - offset, area_center[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);

  immVertex3f(gpuattr, p_r[0], p_r[1] - offset, p_r[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] + offset, p_r[2]);

  immVertex3f(gpuattr, p_l[0], p_l[1] - offset, p_l[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] + offset, p_l[2]);

  immEnd();

  immUniformColor3fvAlpha(outline_col, outline_alpha * 0.1f);
  immBegin(GPU_PRIM_TRIS, 12);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] + offset, p_r[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] - offset, p_r[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] - offset, area_center[2]);
  immVertex3f(gpuattr, p_r[0], p_r[1] - offset, p_r[2]);

  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] + offset, p_l[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] - offset, p_l[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] + offset, area_center[2]);
  immVertex3f(gpuattr, area_center[0], area_center[1] - offset, area_center[2]);
  immVertex3f(gpuattr, p_l[0], p_l[1] - offset, p_l[2]);

  immEnd();
}

}  // namespace blender::ed::sculpt_paint::brushes
