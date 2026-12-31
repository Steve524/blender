/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `dice.blood`. */

#include "scene/camera.h"
#include "scene/mesh.h"

#include "subd/dice.h"
#include "subd/interpolation.h"
#include "subd/patch.h"
#include "subd/split.h"

#include "util/tbb.h"

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(float2) == sizeof(cycles_subd_dice_Uv));
static_assert(sizeof(packed_float3) == sizeof(cycles_transform_P3));

EdgeDice::EdgeDice(const SubdParams &params_,
                   const int num_verts,
                   const int num_triangles,
                   SubdAttributeInterpolation &interpolation)
    : params(params_), interpolation(interpolation)
{
  Mesh *mesh = params.mesh;

  /* Keep the coarse vertex count when tessellating an already diced mesh. */
  mesh->num_subd_added_verts = num_verts - mesh->get_num_subd_base_verts();
  mesh->resize_mesh(num_verts, num_triangles);

  mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);

  interpolation.setup();

  /* Get pointers after interpolation.setup() since it may reallocate
   * attribute buffers when setting motion steps. */
  Attribute *attr_vN = mesh->attributes.find(ATTR_STD_VERTEX_NORMAL);
  mesh_triangles = mesh->triangles.data();
  mesh_shader = mesh->shader.data();
  mesh_smooth = mesh->smooth.data();
  mesh_P = mesh->get_position_for_write();
  mesh_N = attr_vN->data_for_write<packed_normal>();

  if (params.ptex) {
    Attribute *attr_ptex_face_id = params.mesh->attributes.add(ATTR_STD_PTEX_FACE_ID);
    Attribute *attr_ptex_uv = params.mesh->attributes.add(ATTR_STD_PTEX_UV);

    mesh_ptex_face_id = attr_ptex_face_id->data_for_write<float>();
    mesh_ptex_uv = attr_ptex_uv->data_for_write<float2>();
  }
}

static cycles_subd_dice_Sub to_blood(const SubPatch &subpatch)
{
  cycles_subd_dice_Sub sub = {};
  sub.is_triangle = subpatch.shape == SubPatch::TRIANGLE;
  for (int i = 0; i < 4; i++) {
    sub.uvs[i] = {subpatch.uvs[i].x, subpatch.uvs[i].y};
  }
  for (int i = 0; i < (sub.is_triangle ? 3 : 4); i++) {
    const SubPatch::Edge &edge = subpatch.edges[i];
    sub.edges[i] = {edge.edge->T,
                    edge.edge->start_vert_index,
                    edge.edge->end_vert_index,
                    edge.edge->second_vert_index,
                    edge.reversed,
                    edge.own_vertex,
                    edge.own_edge};
  }
  sub.inner_offset = subpatch.inner_grid_vert_offset;
  sub.triangles_offset = subpatch.triangles_offset;
  sub.num_triangles = subpatch.calc_num_triangles();
  return sub;
}

/* Memory for the subpatches of one task. */
struct DiceStorage {
  vector<cycles_subd_dice_Sub> subs;
  vector<int> verts;
  vector<float2> uvs;

  void set_subs(const DiagSplit &split, const blocked_range<size_t> &range)
  {
    subs.clear();
    for (size_t i = range.begin(); i != range.end(); i++) {
      subs.push_back(to_blood(split.get_subpatch(i)));
    }
  }

  template<typename T> static void grow(vector<T> &data, const size_t size)
  {
    if (data.size() < size) {
      data.resize(size);
    }
  }
};

void EdgeDice::dice(const DiagSplit &split)
{
  const size_t num_subpatches = split.get_num_subpatches();
  const size_t num_verts = params.mesh->num_verts();
  enumerable_thread_specific<DiceStorage> all_storage;

  /* Evaluates the vertices on the sides, or those of the inner grid. */
  const auto set_verts = [&](DiceStorage &storage, const size_t begin, const bool inner) {
    size_t max_verts = 0;
    for (size_t i = 0; i < storage.subs.size(); i++) {
      if (inner) {
        max_verts += split.get_subpatch(begin + i).calc_num_inner_verts();
      }
      else {
        for (const cycles_subd_dice_Edge &edge : storage.subs[i].edges) {
          max_verts += edge.segments;
        }
      }
    }
    if (max_verts == 0) {
      return;
    }
    DiceStorage::grow(storage.verts, max_verts);
    DiceStorage::grow(storage.uvs, max_verts);
    bld_subd_dice_verts(storage.subs.data(),
                        storage.subs.size(),
                        inner,
                        storage.verts.data(),
                        max_verts,
                        reinterpret_cast<cycles_subd_dice_Uv *>(storage.uvs.data()),
                        max_verts);

    const int *verts = storage.verts.data();
    const float2 *uvs = storage.uvs.data();
    for (size_t i = 0; i < storage.subs.size(); i++) {
      const SubPatch &sub = split.get_subpatch(begin + i);
      const int num = storage.subs[i].num_verts;
      if (num == 0) {
        continue;
      }
      for (int j = 0; j < num; j++) {
        float3 P;
        float3 N;
        sub.patch->eval(&P, nullptr, nullptr, &N, uvs[j].x, uvs[j].y);
        mesh_P[verts[j]] = P;
        mesh_N[verts[j]] = packed_normal(N);
      }
      for (const SubdAttribute &attr : interpolation.vertex_attributes) {
        attr.interp(sub.patch->patch_index, sub.face_index, sub.corner, verts, uvs, num);
      }
      verts += num;
      uvs += num;
    }
  };

  /* Vertex coordinates for sides. Needs to be done first because tessellation depends
   * on these coordinates and they are unique assigned to a subpatch for determinism. */
  parallel_for(blocked_range<size_t>(0, num_subpatches, 8), [&](const blocked_range<size_t> &r) {
    DiceStorage &storage = all_storage.local();
    storage.set_subs(split, r);
    set_verts(storage, r.begin(), false);
  });

  const bool use_uvs = mesh_ptex_uv || !interpolation.triangle_attributes.empty();

  /* Inner vertex coordinates and triangles. */
  parallel_for(blocked_range<size_t>(0, num_subpatches, 8), [&](const blocked_range<size_t> &r) {
    DiceStorage &storage = all_storage.local();
    storage.set_subs(split, r);
    set_verts(storage, r.begin(), true);

    /* The triangles of consecutive subpatches are consecutive. */
    const int first = storage.subs.front().triangles_offset;
    const int num = storage.subs.back().triangles_offset + storage.subs.back().num_triangles -
                    first;
    if (use_uvs) {
      DiceStorage::grow(storage.uvs, size_t(num) * 3);
    }
    bld_subd_dice_triangles(
        storage.subs.data(),
        storage.subs.size(),
        reinterpret_cast<const cycles_transform_P3 *>(mesh_P),
        num_verts,
        reinterpret_cast<cycles_subd_dice_Triangle *>(mesh_triangles + size_t(first) * 3),
        num,
        reinterpret_cast<cycles_subd_dice_TriangleUvs *>(storage.uvs.data()),
        use_uvs ? num : 0);

    const float2 *uvs = storage.uvs.data();
    for (size_t i = r.begin(); i != r.end(); i++) {
      const SubPatch &sub = split.get_subpatch(i);
      const Patch *patch = sub.patch;
      const int begin = sub.triangles_offset;
      const int end = begin + storage.subs[i - r.begin()].num_triangles;
      for (int j = begin; j < end; j++) {
        mesh_shader[j] = patch->shader;
        mesh_smooth[j] = patch->smooth;
      }
      if (mesh_ptex_face_id) {
        for (int j = begin; j < end; j++) {
          mesh_ptex_face_id[j] = patch->patch_index;
        }
      }
      if (mesh_ptex_uv) {
        /* Only the first one is set, the same as in C++. */
        for (int j = begin; j < end; j++) {
          mesh_ptex_uv[j * 3] = uvs[(j - begin) * 3 + 2];
        }
      }
      if (!interpolation.triangle_attributes.empty()) {
        DiceStorage::grow(storage.verts, end - begin);
        for (int j = begin; j < end; j++) {
          storage.verts[j - begin] = j;
        }
        for (const SubdAttribute &attr : interpolation.triangle_attributes) {
          attr.interp(patch->patch_index,
                      sub.face_index,
                      sub.corner,
                      storage.verts.data(),
                      uvs,
                      end - begin);
        }
      }
      uvs += use_uvs ? size_t(end - begin) * 3 : 0;
    }
  });
}

CCL_NAMESPACE_END
