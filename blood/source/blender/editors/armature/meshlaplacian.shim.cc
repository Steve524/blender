/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `meshlaplacian.blood`: vertex groups, modifier data, ray casts and the linear
 * solver. */

#include "MEM_guardedalloc.h"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"

#include "BLI_map.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_memarena.hh"
#include "BLI_ordered_edge.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BLT_translation.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_modifier.hh"

#include "ED_armature.hh"
#include "ED_mesh.hh"
#include "ED_object_vgroup.hh"

#include "eigen_capi.h"

#include "meshlaplacian.h"

#include "blender_blood.h"

#include <algorithm>

namespace blender {

/* These expand to a pointer and a size. */
#define BLOOD_VECTORS(data, num) reinterpret_cast<const blender_vec3_V3 *>(data), size_t(num)
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())

/* Same as `Entry` in Blood. */
struct BloodEntry {
  int32_t row;
  int32_t column;
  float value;
};

static void add_matrix(LinearSolver *solver, const BloodEntry *entries, const size_t num)
{
  for (size_t i = 0; i < num; i++) {
    EIG_linear_solver_matrix_add(solver, entries[i].row, entries[i].column, entries[i].value);
  }
}

/* -------------------------------------------------------------------- */
/** \name Bone Heat Weights
 * \{ */

struct HeatWeighting {
  /* The matrix, as Blood gives it. */
  Vector<BloodEntry> entries;
  Span<int3> tris;
  const float (*verts)[3];
  BVHTree *bvhtree;
};

struct BVHCallbackUserData {
  float start[3];
  float vec[3];
  const HeatWeighting *heat;
};

static void bvh_callback(void *userdata, int index, const BVHTreeRay *ray, BVHTreeRayHit *hit)
{
  BVHCallbackUserData *data = static_cast<BVHCallbackUserData *>(userdata);
  const int3 &tri = data->heat->tris[index];
  const float (*verts)[3] = data->heat->verts;
  const float *vtri_co[3];
  float dist_test;

  vtri_co[0] = verts[tri[0]];
  vtri_co[1] = verts[tri[1]];
  vtri_co[2] = verts[tri[2]];

#ifdef USE_KDOPBVH_WATERTIGHT
  if (isect_ray_tri_watertight_v3(
          data->start, ray->isect_precalc, UNPACK3(vtri_co), &dist_test, nullptr))
#else
  UNUSED_VARS(ray);
  if (isect_ray_tri_v3(data->start, data->vec, UNPACK3(vtri_co), &dist_test, nullptr))
#endif
  {
    if (dist_test < hit->dist) {
      float n[3];
      normal_tri_v3(n, UNPACK3(vtri_co));
      if (dot_v3v3(n, data->vec) < -1e-5f) {
        hit->index = index;
        hit->dist = dist_test;
      }
    }
  }
}

/* Ray-tracing for vertex to bone/vertex visibility. */
/* Called by Blood. */
static bool is_visible(const uint64_t userdata,
                       const blender_vec3_V3 *start,
                       const blender_vec3_V3 *direction,
                       const float distance)
{
  const HeatWeighting &heat = *reinterpret_cast<const HeatWeighting *>(userdata);
  BVHCallbackUserData data;
  data.heat = &heat;
  copy_v3_v3(data.start, &start->x);
  copy_v3_v3(data.vec, &direction->x);
  /* Pass normalized vec + distance to bvh. */
  BVHTreeRayHit hit;
  hit.index = -1;
  hit.dist = distance;
  return BLI_bvhtree_ray_cast(
             heat.bvhtree, data.start, data.vec, 0.0f, &hit, bvh_callback, &data) == -1;
}

/* Called by Blood. */
static void heat_matrix(const uint64_t userdata,
                        const BloodEntry *entries,
                        const size_t num,
                        const int /*size*/)
{
  HeatWeighting &heat = *reinterpret_cast<HeatWeighting *>(userdata);
  heat.entries.extend({entries, int64_t(num)});
}

/**
 * Finds how much heat of each bone gets to each vertex. This uses `heat_solver.blood`, which is
 * much faster than the solver of C++. If that can't solve it accurately, it's done like in C++.
 */
class HeatSolver {
  const HeatWeighting &heat_;
  Span<float> scales_;
  Span<float> heats_;
  Span<float> shares_;
  Span<uint8_t> is_closest_;
  Span<int> bones_;
  int verts_num_;

  bool use_blood_ = false;
  Array<int> row_starts_;
  Array<int> columns_;
  Array<double> values_;
  Array<int> order_;
  Array<int64_t> l_starts_;
  Array<int> l_rows_;
  Array<double> l_values_;
  Array<double> diagonal_;

  /* Several bones are solved at once. This has the solutions for `bones_[batch_start_]` on. */
  static constexpr int batch_size_ = 32;
  int64_t batch_start_ = -1;
  Array<float> batch_;
  Array<bool> batch_solved_;

  LinearSolver *solver_ = nullptr;

 public:
  /* `bones` are the ones to solve, in the order that they are needed in. */
  HeatSolver(const HeatWeighting &heat,
             const Span<float> scales,
             const Span<float> heats,
             const Span<float> shares,
             const Span<uint8_t> is_closest,
             const Span<int> bones)
      : heat_(heat),
        scales_(scales),
        heats_(heats),
        shares_(shares),
        is_closest_(is_closest),
        bones_(bones),
        verts_num_(int(heats.size()))
  {
    Array<int> parents(verts_num_, -1);
    row_starts_ = Array<int>(verts_num_ + 1, 0);
    columns_ = Array<int>(heat.entries.size(), 0);
    values_ = Array<double>(heat.entries.size(), 0.0);
    order_ = Array<int>(verts_num_, 0);
    l_starts_ = Array<int64_t>(verts_num_ + 1, int64_t(0));
    if (!bld_heat_solver_prepare(BLOOD_VECTORS(heat.verts, verts_num_),
                                 reinterpret_cast<const blender_meshlaplacian_Entry *>(
                                     heat.entries.data()),
                                 size_t(heat.entries.size()),
                                 BLOOD_SPAN(scales_),
                                 BLOOD_SPAN(row_starts_),
                                 BLOOD_SPAN(columns_),
                                 BLOOD_SPAN(values_),
                                 BLOOD_SPAN(order_),
                                 BLOOD_SPAN(parents),
                                 BLOOD_SPAN(l_starts_)))
    {
      return;
    }
    l_rows_ = Array<int>(l_starts_.last(), 0);
    l_values_ = Array<double>(l_starts_.last(), 0.0);
    diagonal_ = Array<double>(verts_num_, 0.0);
    use_blood_ = bld_heat_solver_factor(BLOOD_SPAN(row_starts_),
                                        BLOOD_SPAN(columns_),
                                        BLOOD_SPAN(values_),
                                        BLOOD_SPAN(scales_),
                                        BLOOD_SPAN(order_),
                                        BLOOD_SPAN(parents),
                                        BLOOD_SPAN(l_starts_),
                                        BLOOD_SPAN(l_rows_),
                                        BLOOD_SPAN(l_values_),
                                        BLOOD_SPAN(diagonal_));
  }

  ~HeatSolver()
  {
    if (solver_) {
      EIG_linear_solver_delete(solver_);
    }
  }

  /* Solves for `bones_[index]`. Returns false if there is no solution. */
  bool solve(const int64_t index, MutableSpan<float> r_solution)
  {
    if (use_blood_) {
      if (batch_start_ == -1 || index >= batch_start_ + batch_size_) {
        this->solve_batch(index);
      }
      const int64_t i = index - batch_start_;
      if (batch_solved_[i]) {
        r_solution.copy_from(batch_.as_span().slice(i * verts_num_, verts_num_));
        return true;
      }
    }
    return this->solve_cpp(bones_[index], r_solution);
  }

 private:
  /* Calls the function with each vertex that gets heat from a bone, and how much. */
  template<typename Fn> void foreach_heat(const int bone, const Fn &fn) const
  {
    for (const int vert : IndexRange(verts_num_)) {
      const int64_t bit = int64_t(bone) * verts_num_ + vert;
      if (is_closest_[bit / 8] & (1 << (bit % 8))) {
        fn(vert, heats_[vert] * shares_[vert]);
      }
    }
  }

  void solve_batch(const int64_t start)
  {
    const int64_t num = std::min<int64_t>(batch_size_, bones_.size() - start);
    batch_start_ = start;
    batch_.reinitialize(num * verts_num_);
    batch_solved_.reinitialize(num);
    threading::parallel_for(IndexRange(num), 1, [&](const IndexRange range) {
      Array<double> right(verts_num_);
      Array<double> solution(verts_num_);
      for (const int64_t i : range) {
        right.fill(0.0);
        solution.fill(0.0);
        this->foreach_heat(bones_[start + i],
                           [&](const int vert, const float value) { right[vert] = value; });
        batch_solved_[i] = bld_heat_solver_solve(BLOOD_SPAN(row_starts_),
                                                 BLOOD_SPAN(columns_),
                                                 BLOOD_SPAN(values_),
                                                 BLOOD_SPAN(scales_),
                                                 BLOOD_SPAN(order_),
                                                 BLOOD_SPAN(l_starts_),
                                                 BLOOD_SPAN(l_rows_),
                                                 BLOOD_SPAN(l_values_),
                                                 BLOOD_SPAN(diagonal_),
                                                 BLOOD_SPAN(right),
                                                 BLOOD_SPAN(solution));
        for (const int vert : IndexRange(verts_num_)) {
          batch_[i * verts_num_ + vert] = float(solution[vert]);
        }
      }
    });
  }

  bool solve_cpp(const int bone, MutableSpan<float> r_solution)
  {
    if (!solver_) {
      solver_ = EIG_linear_least_squares_solver_new(0, verts_num_, 1);
      add_matrix(solver_, heat_.entries.data(), size_t(heat_.entries.size()));
    }
    this->foreach_heat(bone, [&](const int vert, const float value) {
      EIG_linear_solver_right_hand_side_add(solver_, 0, vert, value);
    });
    if (!EIG_linear_solver_solve(solver_)) {
      return false;
    }
    for (const int vert : IndexRange(verts_num_)) {
      r_solution[vert] = EIG_linear_solver_variable_get(solver_, 0, vert);
    }
    return true;
  }
};

static BVHTree *heat_ray_tree_create(const Span<int3> tris, const float (*verts)[3])
{
  BVHTree *tree = BLI_bvhtree_new(int(tris.size()), 0.0f, 4, 6);
  for (const int i : tris.index_range()) {
    float bb[6];
    INIT_MINMAX(bb, bb + 3);
    minmax_v3v3_v3(bb, bb + 3, verts[tris[i][0]]);
    minmax_v3v3_v3(bb, bb + 3, verts[tris[i][1]]);
    minmax_v3v3_v3(bb, bb + 3, verts[tris[i][2]]);
    BLI_bvhtree_insert(tree, i, bb, 2);
  }
  BLI_bvhtree_balance(tree);
  return tree;
}

static float heat_limit_weight(float weight)
{
  bld_meshlaplacian_limit_weights(&weight, 1);
  return weight;
}

void heat_bone_weighting(Object *ob,
                         Mesh *mesh,
                         float (*verts)[3],
                         int numbones,
                         bDeformGroup **dgrouplist,
                         bDeformGroup **dgroupflip,
                         float (*root)[3],
                         float (*tip)[3],
                         const bool *selected,
                         const char **r_error_str)
{
  float solution, weight;
  int *vertsflipped = nullptr, *mask = nullptr;
  int a, tris_num, j, bbone, firstsegment, lastsegment;
  bool use_topology = (mesh->editflag & ME_EDIT_MIRROR_TOPO) != 0;

  const Span<float3> vert_positions = mesh->vert_positions();
  const OffsetIndices faces = mesh->faces();
  const Span<int> corner_verts = mesh->corner_verts();
  const bke::AttributeAccessor attributes = mesh->attributes();
  bool use_vert_sel = (mesh->editflag & ME_EDIT_PAINT_VERT_SEL) != 0;
  bool use_face_sel = (mesh->editflag & ME_EDIT_PAINT_FACE_SEL) != 0;

  *r_error_str = nullptr;

  /* bone heat needs triangulated faces */
  tris_num = poly_to_tri_count(mesh->faces_num, mesh->corners_num);

  /* count triangles and create mask */
  if (ob->mode & OB_MODE_WEIGHT_PAINT && (use_face_sel || use_vert_sel)) {
    mask = MEM_new_array_zeroed<int>(mesh->verts_num, "heat_bone_weighting mask");

    /*  (added selectedVerts content for vertex mask, they used to just equal 1) */
    if (use_vert_sel) {
      const VArray select_vert = *attributes.lookup_or_default<bool>(
          ".select_vert", bke::AttrDomain::Point, false);
      if (select_vert) {
        for (const int i : faces.index_range()) {
          for (const int vert : corner_verts.slice(faces[i])) {
            mask[vert] = select_vert[vert];
          }
        }
      }
    }
    else if (use_face_sel) {
      const VArray select_poly = *attributes.lookup_or_default<bool>(
          ".select_poly", bke::AttrDomain::Face, false);
      if (select_poly) {
        for (const int i : faces.index_range()) {
          if (select_poly[i]) {
            for (const int vert : corner_verts.slice(faces[i])) {
              mask[vert] = 1;
            }
          }
        }
      }
    }
  }

  const int verts_num = mesh->verts_num;
  Array<int3> tris(tris_num);
  bke::mesh::corner_tris_calc(vert_positions, faces, corner_verts, tris);
  for (int3 &tri : tris) {
    tri = int3(corner_verts[tri[0]], corner_verts[tri[1]], corner_verts[tri[2]]);
  }

  HeatWeighting heat = {};
  heat.tris = tris;
  heat.verts = verts;
  heat.bvhtree = heat_ray_tree_create(tris, verts);
  blender_meshlaplacian_Callbacks callbacks = {};
  callbacks.is_visible = uint64_t(is_visible);
  callbacks.matrix = uint64_t(heat_matrix);
  callbacks.userdata = uint64_t(&heat);
  Array<float> heats(verts_num, 0.0f);
  Array<float> shares(verts_num, 0.0f);
  Array<float> scales(verts_num, 0.0f);
  /* A bit for each vertex for each bone. */
  Array<uint8_t> is_closest((int64_t(verts_num) * numbones + 7) / 8, uint8_t(0));
  bld_meshlaplacian_bone_heat(BLOOD_VECTORS(verts, verts_num),
                              reinterpret_cast<const blender_meshlaplacian_Tri *>(tris.data()),
                              size_t(tris.size()),
                              BLOOD_VECTORS(root, numbones),
                              BLOOD_VECTORS(tip, numbones),
                              &callbacks,
                              BLOOD_SPAN(heats),
                              BLOOD_SPAN(shares),
                              BLOOD_SPAN(is_closest),
                              BLOOD_SPAN(scales));

  Vector<int> bones;
  for (const int bone : IndexRange(numbones)) {
    if (selected[bone]) {
      bones.append(bone);
    }
  }
  HeatSolver solver(heat, scales, heats, shares, is_closest, bones);
  Array<float> solutions(verts_num, 0.0f);
  int64_t bone_index = -1;

  if (dgroupflip) {
    vertsflipped = MEM_new_array_zeroed<int>(mesh->verts_num, "vertsflipped");
    for (a = 0; a < mesh->verts_num; a++) {
      vertsflipped[a] = mesh_get_x_mirror_vert(ob, nullptr, a, use_topology);
    }
  }

  /* compute weights per bone */
  for (j = 0; j < numbones; j++) {
    if (selected[j] == false) {
      continue;
    }

    firstsegment = (j == 0 || dgrouplist[j - 1] != dgrouplist[j]);
    lastsegment = (j == numbones - 1 || dgrouplist[j] != dgrouplist[j + 1]);
    bbone = !(firstsegment && lastsegment);

    /* clear weights */
    if (bbone && firstsegment) {
      for (a = 0; a < mesh->verts_num; a++) {
        if (mask && !mask[a]) {
          continue;
        }

        ed::object::vgroup_vert_remove(ob, dgrouplist[j], a);
        if (vertsflipped && dgroupflip[j] && vertsflipped[a] >= 0) {
          ed::object::vgroup_vert_remove(ob, dgroupflip[j], vertsflipped[a]);
        }
      }
    }

    /* solve */
    bone_index++;
    if (solver.solve(bone_index, solutions)) {
      /* load solution into vertex groups */
      for (a = 0; a < mesh->verts_num; a++) {
        if (mask && !mask[a]) {
          continue;
        }

        solution = solutions[a];

        if (bbone) {
          if (solution > 0.0f) {
            ed::object::vgroup_vert_add(ob, dgrouplist[j], a, solution, WEIGHT_ADD);
          }
        }
        else {
          weight = heat_limit_weight(solution);
          if (weight > 0.0f) {
            ed::object::vgroup_vert_add(ob, dgrouplist[j], a, weight, WEIGHT_REPLACE);
          }
          else {
            ed::object::vgroup_vert_remove(ob, dgrouplist[j], a);
          }
        }

        /* do same for mirror */
        if (vertsflipped && dgroupflip[j] && vertsflipped[a] >= 0) {
          if (bbone) {
            if (solution > 0.0f) {
              ed::object::vgroup_vert_add(
                  ob, dgroupflip[j], vertsflipped[a], solution, WEIGHT_ADD);
            }
          }
          else {
            weight = heat_limit_weight(solution);
            if (weight > 0.0f) {
              ed::object::vgroup_vert_add(
                  ob, dgroupflip[j], vertsflipped[a], weight, WEIGHT_REPLACE);
            }
            else {
              ed::object::vgroup_vert_remove(ob, dgroupflip[j], vertsflipped[a]);
            }
          }
        }
      }
    }
    else if (*r_error_str == nullptr) {
      *r_error_str = N_("Bone Heat Weighting: failed to find solution for one or more bones");
      break;
    }

    /* remove too small vertex weights */
    if (bbone && lastsegment) {
      for (a = 0; a < mesh->verts_num; a++) {
        if (mask && !mask[a]) {
          continue;
        }

        weight = ed::object::vgroup_vert_weight(ob, dgrouplist[j], a);
        weight = heat_limit_weight(weight);
        if (weight <= 0.0f) {
          ed::object::vgroup_vert_remove(ob, dgrouplist[j], a);
        }

        if (vertsflipped && dgroupflip[j] && vertsflipped[a] >= 0) {
          weight = ed::object::vgroup_vert_weight(ob, dgroupflip[j], vertsflipped[a]);
          weight = heat_limit_weight(weight);
          if (weight <= 0.0f) {
            ed::object::vgroup_vert_remove(ob, dgroupflip[j], vertsflipped[a]);
          }
        }
      }
    }
  }

  /* free */
  if (vertsflipped) {
    MEM_delete(vertsflipped);
  }
  if (mask) {
    MEM_delete(mask);
  }

  BLI_bvhtree_free(heat.bvhtree);
}

/************************** Harmonic Coordinates ****************************/
/* From "Harmonic Coordinates for Character Articulation",
 * Pushkar Joshi, Mark Meyer, Tony DeRose, Brian Green and Tom Sanocki,
 * SIGGRAPH 2007. */

struct MeshDeformBind {
  float (*cagecos)[3];
  const BVHTree *bvhtree;
  Span<int> corner_verts;
  Span<int3> corner_tris;
  Span<int> tri_faces;
  Span<float3> face_normals;

  LinearSolver *solver;
  Array<int> offsets;
  Array<MDefInfluence> influences;
};

struct MeshDeformIsect {
  float start[3];
  float vec[3];
  float vec_length;
  float lambda;

  bool isect;
  float u, v;
};

/* ray intersection */

struct MeshRayCallbackData {
  MeshDeformBind *mdb;
  MeshDeformIsect *isec;
};

static void harmonic_ray_callback(void *userdata,
                                  int index,
                                  const BVHTreeRay *ray,
                                  BVHTreeRayHit *hit)
{
  MeshRayCallbackData *data = static_cast<MeshRayCallbackData *>(userdata);
  MeshDeformBind *mdb = data->mdb;
  const Span<int> corner_verts = mdb->corner_verts;
  const Span<int> tri_faces = mdb->tri_faces;
  const Span<float3> face_normals = mdb->face_normals;
  MeshDeformIsect *isec = data->isec;
  float no[3], co[3], dist;
  float *face[3];

  const int3 &tri = mdb->corner_tris[index];

  face[0] = mdb->cagecos[corner_verts[tri[0]]];
  face[1] = mdb->cagecos[corner_verts[tri[1]]];
  face[2] = mdb->cagecos[corner_verts[tri[2]]];

  bool isect_ray_tri = isect_ray_tri_watertight_v3(
      ray->origin, ray->isect_precalc, UNPACK3(face), &dist, nullptr);

  if (!isect_ray_tri || dist > isec->vec_length) {
    return;
  }

  if (!face_normals.is_empty()) {
    copy_v3_v3(no, face_normals[tri_faces[index]]);
  }
  else {
    normal_tri_v3(no, UNPACK3(face));
  }

  madd_v3_v3v3fl(co, ray->origin, ray->direction, dist);
  dist /= isec->vec_length;
  if (dist < hit->dist) {
    hit->index = index;
    hit->dist = dist;
    copy_v3_v3(hit->co, co);

    isec->isect = (dot_v3v3(no, ray->direction) <= 0.0f);
    isec->lambda = dist;
  }
}

/* Same as `Hit` in Blood. */
struct BloodHit {
  int32_t face;
  float factor;
  uint8_t is_facing;
};

/* Called by Blood. */
static void mesh_deform_ray(const uint64_t userdata,
                            const blender_vec3_V3 *start,
                            const blender_vec3_V3 *end,
                            BloodHit *r_hit)
{
  MeshDeformBind *mdb = reinterpret_cast<MeshDeformBind *>(userdata);
  /* Happens binding when a cage has no faces. */
  if (mdb->bvhtree == nullptr) [[unlikely]] {
    return;
  }
  MeshDeformIsect isect_mdef;
  MeshRayCallbackData data = {mdb, &isect_mdef};
  memset(&isect_mdef, 0, sizeof(isect_mdef));
  isect_mdef.lambda = 1e10f;
  copy_v3_v3(isect_mdef.start, &start->x);
  sub_v3_v3v3(isect_mdef.vec, &end->x, isect_mdef.start);
  float vec_normal[3];
  isect_mdef.vec_length = normalize_v3_v3(vec_normal, isect_mdef.vec);

  BVHTreeRayHit hit;
  hit.index = -1;
  hit.dist = BVH_RAYCAST_DIST_MAX;
  if (BLI_bvhtree_ray_cast_ex(mdb->bvhtree,
                              isect_mdef.start,
                              vec_normal,
                              0.0,
                              &hit,
                              harmonic_ray_callback,
                              &data,
                              BVH_RAYCAST_WATERTIGHT) != -1)
  {
    r_hit->face = mdb->tri_faces[hit.index];
    r_hit->factor = isect_mdef.lambda;
    r_hit->is_facing = isect_mdef.isect;
  }
}

/* Called by Blood. */
static void mesh_deform_matrix(const uint64_t userdata,
                               const BloodEntry *entries,
                               const size_t num,
                               const int size)
{
  MeshDeformBind *mdb = reinterpret_cast<MeshDeformBind *>(userdata);
  mdb->solver = EIG_linear_solver_new(size, size, 1);
  add_matrix(mdb->solver, entries, num);
}

/* Called by Blood. Replaces the right side with the solution. */
static bool mesh_deform_solve(const uint64_t userdata, double *rows, const size_t num)
{
  LinearSolver *solver = reinterpret_cast<MeshDeformBind *>(userdata)->solver;
  for (size_t i = 0; i < num; i++) {
    EIG_linear_solver_right_hand_side_add(solver, 0, int(i), rows[i]);
  }
  if (!EIG_linear_solver_solve(solver)) {
    return false;
  }
  for (size_t i = 0; i < num; i++) {
    rows[i] = EIG_linear_solver_variable_get(solver, 0, int(i));
  }
  return true;
}

/* Called by Blood. */
static void mesh_deform_influences(const uint64_t userdata,
                                   const int32_t *offsets,
                                   const size_t offsets_num,
                                   const MDefInfluence *influences,
                                   const size_t num)
{
  MeshDeformBind *mdb = reinterpret_cast<MeshDeformBind *>(userdata);
  mdb->offsets = Span(offsets, int64_t(offsets_num));
  mdb->influences = Span(influences, int64_t(num));
}

static void harmonic_coordinates_bind(MeshDeformModifierData *mmd,
                                      MeshDeformBind *mdb,
                                      const Mesh &cagemesh,
                                      const float (*vertexcos)[3],
                                      const int verts_num)
{
  const int cage_verts_num = cagemesh.verts_num;
  /* Allocate arrays. */
  const int size = (2 << (mmd->gridsize - 1)) + 2;
  const bool is_dynamic = mmd->flag & MOD_MDEF_DYNAMIC_BIND;
  int *inside = MEM_new_array_zeroed<int>(verts_num, "MDefInside");
  const size_t weights_num = is_dynamic ? 0 : size_t(verts_num) * cage_verts_num;
  float *weights = is_dynamic ? nullptr : MEM_new_array_zeroed<float>(weights_num, "MDefWeights");

  bke::BVHTreeFromMesh bvhdata = cagemesh.bvh_corner_tris();
  mdb->bvhtree = bvhdata.tree;
  mdb->corner_verts = cagemesh.corner_verts();
  mdb->corner_tris = cagemesh.corner_tris();
  mdb->tri_faces = cagemesh.corner_tri_faces();
  /* can be nullptr */
  mdb->face_normals = cagemesh.face_normals();

  blender_meshlaplacian_Grid grid = {};
  bld_meshlaplacian_make_grid(BLOOD_VECTORS(mdb->cagecos, cage_verts_num), size, &grid);

  blender_meshlaplacian_Callbacks callbacks = {};
  callbacks.matrix = uint64_t(mesh_deform_matrix);
  callbacks.ray = uint64_t(mesh_deform_ray);
  callbacks.solve = uint64_t(mesh_deform_solve);
  callbacks.influences = uint64_t(mesh_deform_influences);
  callbacks.userdata = uint64_t(mdb);
  /* Without faces, the offsets have no pointer but a size of 1, which Blood doesn't allow. */
  const Span<int> cage_faces = cagemesh.faces_num == 0 ? Span<int>() : cagemesh.face_offsets();
  const bool is_solved = bld_meshlaplacian_bind_cage(&grid,
                                                     BLOOD_VECTORS(mdb->cagecos, cage_verts_num),
                                                     BLOOD_SPAN(cage_faces),
                                                     BLOOD_SPAN(mdb->corner_verts),
                                                     BLOOD_VECTORS(vertexcos, verts_num),
                                                     is_dynamic,
                                                     &callbacks,
                                                     inside,
                                                     size_t(verts_num),
                                                     weights,
                                                     weights_num);
  if (!is_solved) {
    BKE_modifier_set_error(
        mmd->object, &mmd->modifier, "Failed to find bind solution (increase precision?)");
    printf("error: Mesh Deform: failed to find bind solution.\n");
  }
  if (mdb->solver) {
    EIG_linear_solver_delete(mdb->solver);
  }

  /* assign results */
  if (is_dynamic) {
    const int cells_num = size * size * size;
    mmd->influences_num = int(mdb->influences.size());
    mmd->dyngrid = MEM_new_array<MDefCell>(cells_num, "MDefDynGrid");
    mmd->dyngrid_sharing_info = implicit_sharing::info_for_mem_free(mmd->dyngrid);
    mmd->dyninfluences = MEM_new_array<MDefInfluence>(mmd->influences_num, "MDefInfluence");
    mmd->dyninfluences_sharing_info = implicit_sharing::info_for_mem_free(mmd->dyninfluences);
    for (const int i : IndexRange(cells_num)) {
      mmd->dyngrid[i].offset = mdb->offsets[i];
      mmd->dyngrid[i].influences_num = mdb->offsets[i + 1] - mdb->offsets[i];
    }
    std::copy_n(mdb->influences.data(), mdb->influences.size(), mmd->dyninfluences);
    mmd->dynverts = inside;
    mmd->dynverts_sharing_info = implicit_sharing::info_for_mem_free(mmd->dynverts);
    mmd->dyngridsize = size;
    copy_v3_v3(mmd->dyncellmin, &grid.min.x);
    mmd->dyncellwidth = grid.width.x;
  }
  else {
    mmd->bindweights = weights;
    MEM_delete(inside);
  }
}

void ED_mesh_deform_bind_callback(Object *object,
                                  MeshDeformModifierData *mmd,
                                  Mesh *cagemesh,
                                  float *vertexcos,
                                  int verts_num,
                                  float cagemat[4][4])
{
  MeshDeformModifierData *mmd_orig = reinterpret_cast<MeshDeformModifierData *>(
      BKE_modifier_get_original(object, &mmd->modifier));
  MeshDeformBind mdb{};
  int a;

  /* No need to support other kinds of mesh data as binding is a one-off action. */
  BKE_mesh_wrapper_ensure_mdata(cagemesh);

  /* get mesh and cage mesh */
  float (*vertexcos_cage)[3] = MEM_new_array_zeroed<float[3]>(verts_num, "MeshDeformCos");
  const int cage_verts_num = cagemesh->verts_num;
  mdb.cagecos = MEM_new_array_zeroed<float[3]>(cage_verts_num, "MeshDeformBindCos");

  const Span<float3> positions = cagemesh->vert_positions();
  for (a = 0; a < cage_verts_num; a++) {
    copy_v3_v3(mdb.cagecos[a], positions[a]);
  }
  for (a = 0; a < verts_num; a++) {
    mul_v3_m4v3(vertexcos_cage[a], cagemat, vertexcos + a * 3);
  }

  /* solve */
  harmonic_coordinates_bind(mmd_orig, &mdb, *cagemesh, vertexcos_cage, verts_num);

  /* assign bind variables */
  mmd_orig->bindcagecos = reinterpret_cast<float *>(mdb.cagecos);
  mmd_orig->bindcagecos_sharing_info = implicit_sharing::info_for_mem_free(mmd_orig->bindcagecos);
  mmd_orig->verts_num = verts_num;
  mmd_orig->cage_verts_num = cage_verts_num;
  copy_m4_m4(mmd_orig->bindmat, mmd_orig->object->object_to_world().ptr());

  /* transform bindcagecos to world space */
  for (a = 0; a < cage_verts_num; a++) {
    mul_m4_v3(mmd_orig->object->object_to_world().ptr(), mmd_orig->bindcagecos + a * 3);
  }

  /* free */
  MEM_delete(vertexcos_cage);

  /* compact weights */
  BKE_modifier_mdef_compact_influences(reinterpret_cast<ModifierData *>(mmd_orig));
}

}  // namespace blender
