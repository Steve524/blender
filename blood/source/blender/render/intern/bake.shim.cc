/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bake.blood`: reading the meshes, threading, and casting rays. */

#include <cstddef>

#include "BLI_array.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_customdata.hh"
#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_runtime.hh"
#include "BKE_mesh_tangent.hh"
#include "BKE_node.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "RE_bake.h"
#include "RE_texture_margin.h"

#include "blender_blood.h"

namespace blender {

using Pixel = blender_render_bake_Pixel;
using Triangle = blender_render_bake_Triangle;

/* In Blood `is_margin` is a byte, since the callers pass pixels that are not initialized yet. */
static_assert(sizeof(Pixel) == sizeof(BakePixel));
static_assert(offsetof(Pixel, is_margin) == offsetof(BakePixel, is_margin));
static_assert(sizeof(BakePixel::is_margin) == 1);

static const Pixel *to_blood(const BakePixel *pixels)
{
  return reinterpret_cast<const Pixel *>(pixels);
}

static Pixel *to_blood(BakePixel *pixels)
{
  return reinterpret_cast<Pixel *>(pixels);
}

static blender_render_bake_Swizzle to_blood(const eBakeNormalSwizzle normal_swizzle[3])
{
  blender_render_bake_Swizzle swizzle = {};
  for (int i = 0; i < 3; i++) {
    swizzle.axes[i] = normal_swizzle[i];
  }
  return swizzle;
}

void RE_bake_mask_fill(const BakePixel pixel_array[], const size_t pixels_num, char *mask)
{
  if (!mask) {
    return;
  }
  bld_bake_fill_mask(
      to_blood(pixel_array), pixels_num, reinterpret_cast<uint8_t *>(mask), pixels_num);
}

void RE_bake_margin(ImBuf *ibuf,
                    char *mask,
                    const int margin,
                    const char margin_type,
                    const Mesh *mesh,
                    const StringRef uv_layer,
                    const float uv_offset[2])
{
  /* margin */
  switch (margin_type) {
    case R_BAKE_ADJACENT_FACES:
      RE_generate_texturemargin_adjacentfaces(ibuf, mask, margin, mesh, uv_layer, uv_offset, true);
      break;
    default:
    /* fall through */
    case R_BAKE_EXTEND:
      IMB_filter_extend(ibuf, mask, margin);
      break;
  }

  if (!ibuf->can_contain_alpha()) {
    /* clear alpha added by filtering */
    IMB_rectfill_alpha(ibuf, 1.0f);
  }
}

static int triangles_num(const Mesh &mesh)
{
  return poly_to_tri_count(mesh.faces_num, mesh.corners_num);
}

/**
 * The triangles of a mesh with everything that baking reads from them.
 * Tangents and corner normals are only there with `tangent`.
 *
 * \param triangles: Not initialized yet.
 */
static void mesh_calc_triangles(Mesh *mesh,
                                bool tangent,
                                Mesh *mesh_eval,
                                MutableSpan<Triangle> triangles)
{

  const Span<float3> positions = mesh->vert_positions();
  const OffsetIndices faces = mesh->faces();
  const Span<int> corner_verts = mesh->corner_verts();
  const bke::AttributeAccessor attributes = mesh->attributes();
  const VArraySpan<bool> sharp_faces =
      *attributes.lookup_or_default<bool>("sharp_face", bke::AttrDomain::Face, false);

  const bool calculate_normal = BKE_mesh_face_normals_are_dirty(mesh);
  Span<float3> precomputed_normals;
  if (!calculate_normal) {
    precomputed_normals = mesh->face_normals();
  }

  Array<int3> corner_tris(triangles.size());
  if (!precomputed_normals.is_empty()) {
    bke::mesh::corner_tris_calc_with_normals(
        positions, faces, corner_verts, precomputed_normals, corner_tris);
  }
  else {
    bke::mesh::corner_tris_calc(positions, faces, corner_verts, corner_tris);
  }

  Array<float4> tspace;
  Span<float3> corner_normals;
  if (tangent) {
    const StringRef active_uv_map = mesh_eval->active_uv_map_name();
    const VArraySpan uv_map = *attributes.lookup<float2>(active_uv_map, bke::AttrDomain::Corner);
    Array<Array<float4>> result = bke::mesh::calc_uv_tangents(positions,
                                                              faces,
                                                              corner_verts,
                                                              corner_tris,
                                                              mesh->corner_tri_faces(),
                                                              sharp_faces,
                                                              mesh->vert_normals(),
                                                              mesh->face_normals(),
                                                              mesh->corner_normals(),
                                                              {uv_map});
    tspace = std::move(result[0]);

    corner_normals = mesh_eval->corner_normals();
  }

  const Span<float3> vert_normals = mesh->vert_normals();
  const Span<int> tri_faces = mesh->corner_tri_faces();

  threading::parallel_for(triangles.index_range(), 4096, [&](const IndexRange range) {
    /* Calculate the normal of each face only once. */
    int prev_face = -1;
    float3 normal;

    for (const int i : range) {
      const int3 &tri = corner_tris[i];
      const int face_i = tri_faces[i];
      Triangle &triangle = triangles[i];
      triangle = {};

      for (int j = 0; j < 3; j++) {
        copy_v3_v3(triangle.positions[j], positions[corner_verts[tri[j]]]);
        copy_v3_v3(triangle.vert_normals[j], vert_normals[corner_verts[tri[j]]]);
        if (tangent) {
          copy_v4_v4(triangle.tangents[j], tspace[tri[j]]);
        }
        if (!corner_normals.is_empty()) {
          copy_v3_v3(triangle.corner_normals[j], corner_normals[tri[j]]);
        }
      }
      triangle.is_smooth = !sharp_faces[face_i];
      triangle.has_corner_normals = !corner_normals.is_empty();

      if (calculate_normal) {
        if (face_i != prev_face) {
          normal = bke::mesh::face_normal_calc(positions, corner_verts.slice(faces[face_i]));
          prev_face = face_i;
        }
        copy_v3_v3(triangle.normal, normal);
      }
      else {
        copy_v3_v3(triangle.normal, precomputed_normals[face_i]);
      }
    }
  });
}

static Array<Triangle> mesh_calc_triangles(Mesh *mesh, bool tangent, Mesh *mesh_eval)
{
  Array<Triangle> triangles(triangles_num(*mesh), NoInitialization());
  mesh_calc_triangles(mesh, tangent, mesh_eval, triangles);
  return triangles;
}

static int hook_cast_ray(uint64_t data,
                         uint64_t object,
                         const float *origin,
                         size_t /*origin_len*/,
                         const float *direction,
                         size_t /*direction_len*/,
                         float *distance,
                         size_t /*distance_len*/)
{
  const Span<const bke::bvh::Tree *> trees = *reinterpret_cast<const Span<const bke::bvh::Tree *> *>(
      data);
  if (trees[object] == nullptr) {
    return -1;
  }
  /* TODO: we should use FLT_MAX here, but sweep-sphere code isn't prepared for that. */
  const bke::bvh::Ray ray(float3(origin), float3(direction), BVH_RAYCAST_DIST_MAX);
  const std::optional<bke::bvh::RayHit> hit = trees[object]->ray_intersect(ray);
  if (!hit) {
    return -1;
  }
  *distance = hit->distance;
  return hit->index;
}

bool RE_bake_pixels_populate_from_objects(Mesh *me_low,
                                          BakePixel pixel_array_from[],
                                          BakePixel pixel_array_to[],
                                          BakeHighPolyData highpoly[],
                                          const int highpoly_num,
                                          const size_t pixels_num,
                                          const bool is_custom_cage,
                                          const float cage_extrusion,
                                          const float max_ray_distance,
                                          const float mat_low[4][4],
                                          const float mat_cage[4][4],
                                          Mesh *me_cage)
{
  const bool is_cage = me_cage != nullptr;

  /* NOTE: all coordinates are in local space. */
  Array<Triangle> tris_low;
  Array<Triangle> tris_cage;
  if (!is_cage || is_custom_cage) {
    tris_low = mesh_calc_triangles(me_low, false, nullptr);
  }
  if (!is_cage) {
    /* C++ also calculates tangents here, which caches the face normals. #mesh_calc_triangles gives
     * other last digits without that cache, and #RE_bake_normal_world_to_tangent calls it later. */
    me_low->face_normals();
  }
  if (is_cage) {
    tris_cage = mesh_calc_triangles(me_cage, false, nullptr);
  }

  blender_render_bake_Target target = {};
  copy_m4_m4(target.matrix, mat_low);
  invert_m4_m4(target.inverse, mat_low);
  if (is_custom_cage) {
    copy_m4_m4(target.cage_matrix, mat_cage);
  }
  target.has_cage = is_cage;
  target.is_custom_cage = is_custom_cage;
  target.cage_extrusion = cage_extrusion;
  target.max_ray_distance = max_ray_distance;

  Array<blender_render_bake_Source> sources(highpoly_num);
  Array<const bke::bvh::Tree *> trees(highpoly_num, nullptr);
  int64_t tris_high_num = 0;
  for (const int i : sources.index_range()) {
    tris_high_num += triangles_num(*highpoly[i].mesh);
  }
  Array<Triangle> tris_high(tris_high_num, NoInitialization());
  int64_t first_triangle = 0;
  for (const int i : sources.index_range()) {
    sources[i] = {};
    copy_m4_m4(sources[i].matrix, highpoly[i].obmat);
    copy_m4_m4(sources[i].inverse, highpoly[i].imat);
    sources[i].first_triangle = first_triangle;
    const int num = triangles_num(*highpoly[i].mesh);
    mesh_calc_triangles(highpoly[i].mesh,
                        false,
                        nullptr,
                        tris_high.as_mutable_span().slice(first_triangle, num));
    first_triangle += num;

    if (BKE_mesh_runtime_corner_tris_len(highpoly[i].mesh) != 0) {
      trees[i] = &highpoly[i].mesh->bvh_tris();
    }
  }
  const Span<const bke::bvh::Tree *> trees_span = trees;

  threading::parallel_for(IndexRange(pixels_num), 1024, [&](const IndexRange range) {
    bld_bake_populate_from_objects(range.start(),
                                   tris_low.data(),
                                   tris_low.size(),
                                   tris_cage.data(),
                                   tris_cage.size(),
                                   &target,
                                   sources.data(),
                                   sources.size(),
                                   tris_high.data(),
                                   tris_high.size(),
                                   uint64_t(hook_cast_ray),
                                   uint64_t(&trees_span),
                                   to_blood(pixel_array_from + range.start()),
                                   range.size(),
                                   to_blood(pixel_array_to + range.start()),
                                   range.size());
  });

  return true;
}

void RE_bake_pixels_populate(Mesh *mesh,
                             BakePixel pixel_array[],
                             const size_t pixels_num,
                             const BakeTargets *targets,
                             const StringRef uv_layer,
                             int margin)
{
  const bke::AttributeAccessor attributes = mesh->attributes();
  VArraySpan<float2> uv_map;
  if (uv_layer.is_empty()) {
    const StringRef active_layer_name = mesh->active_uv_map_name();
    uv_map = *attributes.lookup<float2>(active_layer_name, bke::AttrDomain::Corner);
  }
  else {
    uv_map = *attributes.lookup<float2>(uv_layer, bke::AttrDomain::Corner);
  }

  /* Initialize all pixel arrays so we know which ones are 'blank'. */
  bld_bake_clear(to_blood(pixel_array), pixels_num);

  if (uv_map.is_empty()) {
    return;
  }

  const int tottri = poly_to_tri_count(mesh->faces_num, mesh->corners_num);
  Array<int3> corner_tris(tottri);
  bke::mesh::corner_tris_calc(
      mesh->vert_positions(), mesh->faces(), mesh->corner_verts(), corner_tris);

  const Span<int> tri_faces = mesh->corner_tri_faces();
  const VArraySpan material_indices = *attributes.lookup<int>("material_index",
                                                              bke::AttrDomain::Face);
  const int materials_num = targets->materials_num;

  /* The images are grouped by the first one with the same #Image. */
  const Span<BakeImage> bake_images = targets->images;
  const auto group_for_image = [&](const Image *image) {
    for (const int i : bake_images.index_range()) {
      if (bake_images[i].image == image) {
        return i;
      }
    }
    return -1;
  };
  Array<blender_render_bake_Image> images(bake_images.size());
  for (const int i : images.index_range()) {
    images[i] = {};
    images[i].width = bake_images[i].width;
    images[i].height = bake_images[i].height;
    copy_v2_v2(images[i].uv_offset, bake_images[i].uv_offset);
    images[i].offset = bake_images[i].offset;
    images[i].group = group_for_image(bake_images[i].image);
  }

  Array<float2> uvs(int64_t(tottri) * 3);
  Array<int> tri_groups(tottri);
  for (const int i : corner_tris.index_range()) {
    for (int a = 0; a < 3; a++) {
      uvs[int64_t(i) * 3 + a] = uv_map[corner_tris[i][a]];
    }
    /* Find images matching this material. */
    const int material_index = (!material_indices.is_empty() && materials_num) ?
                                   clamp_i(material_indices[tri_faces[i]], 0, materials_num - 1) :
                                   0;
    tri_groups[i] = group_for_image(targets->material_to_image[material_index]);
  }

  bld_bake_populate(reinterpret_cast<const float (*)[2]>(uvs.data()),
                    uvs.size(),
                    tri_groups.data(),
                    tri_groups.size(),
                    images.data(),
                    images.size(),
                    margin,
                    to_blood(pixel_array),
                    pixels_num);
}

void RE_bake_normal_world_to_tangent(const BakePixel pixel_array[],
                                     const size_t pixels_num,
                                     const int depth,
                                     float result[],
                                     Mesh *mesh,
                                     const eBakeNormalSwizzle normal_swizzle[3],
                                     const float mat[4][4])
{
  Mesh *mesh_eval = BKE_mesh_copy_for_eval(*mesh);
  const Array<Triangle> triangles = mesh_calc_triangles(mesh, true, mesh_eval);

  blender_render_bake_Matrix matrix = {};
  copy_m4_m4(matrix.rows, mat);
  const blender_render_bake_Swizzle swizzle = to_blood(normal_swizzle);
  bld_bake_world_to_tangent(to_blood(pixel_array),
                            pixels_num,
                            depth,
                            triangles.data(),
                            triangles.size(),
                            &matrix,
                            &swizzle,
                            result,
                            pixels_num * depth);

  BKE_id_free(nullptr, mesh_eval);
}

void RE_bake_normal_world_to_object(const BakePixel pixel_array[],
                                    const size_t pixels_num,
                                    const int depth,
                                    float result[],
                                    Object *ob,
                                    const eBakeNormalSwizzle normal_swizzle[3])
{
  blender_render_bake_Matrix inverse = {};
  invert_m4_m4(inverse.rows, ob->object_to_world().ptr());
  const blender_render_bake_Swizzle swizzle = to_blood(normal_swizzle);
  bld_bake_world_to_object(to_blood(pixel_array),
                           pixels_num,
                           depth,
                           &inverse,
                           &swizzle,
                           result,
                           pixels_num * depth);
}

void RE_bake_normal_world_to_world(const BakePixel pixel_array[],
                                   const size_t pixels_num,
                                   const int depth,
                                   float result[],
                                   const eBakeNormalSwizzle normal_swizzle[3])
{
  const blender_render_bake_Swizzle swizzle = to_blood(normal_swizzle);
  bld_bake_world_to_world(
      to_blood(pixel_array), pixels_num, depth, &swizzle, result, pixels_num * depth);
}

void RE_bake_ibuf_clear(Image *image, const bool is_tangent)
{
  ImBuf *ibuf;
  void *lock;

  const float vec_alpha[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float vec_solid[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  const float nor_alpha[4] = {0.5f, 0.5f, 1.0f, 0.0f};
  const float nor_solid[4] = {0.5f, 0.5f, 1.0f, 1.0f};

  ibuf = BKE_image_acquire_ibuf(image, nullptr, &lock);
  BLI_assert(ibuf);

  if (is_tangent) {
    IMB_rectfill(ibuf, ibuf->can_contain_alpha() ? nor_alpha : nor_solid);
  }
  else {
    IMB_rectfill(ibuf, ibuf->can_contain_alpha() ? vec_alpha : vec_solid);
  }

  BKE_image_release_ibuf(image, ibuf, lock);
}

/* ************************************************************* */

int RE_pass_depth(const eScenePassType pass_type)
{
  /* IMB_buffer_byte_from_float assumes 4 channels
   * making it work for now - XXX */
  return 4;

  switch (pass_type) {
    case SCE_PASS_DEPTH:
    case SCE_PASS_AO:
    case SCE_PASS_MIST: {
      return 1;
    }
    case SCE_PASS_UV: {
      return 2;
    }
    case SCE_PASS_COMBINED:
    case SCE_PASS_SHADOW:
    case SCE_PASS_POSITION:
    case SCE_PASS_NORMAL:
    case SCE_PASS_VECTOR:
    case SCE_PASS_INDEXOB: /* XXX double check */
    case SCE_PASS_EMIT:
    case SCE_PASS_ENVIRONMENT:
    case SCE_PASS_INDEXMA:
    case SCE_PASS_DIFFUSE_DIRECT:
    case SCE_PASS_DIFFUSE_INDIRECT:
    case SCE_PASS_DIFFUSE_COLOR:
    case SCE_PASS_GLOSSY_DIRECT:
    case SCE_PASS_GLOSSY_INDIRECT:
    case SCE_PASS_GLOSSY_COLOR:
    case SCE_PASS_TRANSM_DIRECT:
    case SCE_PASS_TRANSM_INDIRECT:
    case SCE_PASS_TRANSM_COLOR:
    case SCE_PASS_SUBSURFACE_DIRECT:
    case SCE_PASS_SUBSURFACE_INDIRECT:
    case SCE_PASS_SUBSURFACE_COLOR:
    default: {
      return 3;
    }
  }
}

}  // namespace blender
