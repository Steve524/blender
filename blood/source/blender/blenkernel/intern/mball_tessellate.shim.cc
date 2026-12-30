/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mball_tessellate.blood`. */

#include <atomic>
#include <cstring>

#include "DNA_layer_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meta_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string_utils.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "BKE_global.hh"
#include "BKE_mball_tessellate.hh" /* own include */
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "blender_blood.h"

namespace blender {

using BloodElement = blender_mball_Element;
using BloodV3 = blender_mball_V3;
static_assert(sizeof(BloodV3) == sizeof(float3));
static_assert(sizeof(BloodElement::mat) == sizeof(float[4][4]));

/* In C++ the cube table is built once and never again after it was freed, so from then on metaballs
 * have no mesh. Blender only frees it on exit, but the tests free it after each test, and the
 * expected results of the OBJ exporter tests rely on this. */
static std::atomic<bool> cube_table_used = false;
static std::atomic<bool> cube_table_lost = false;

void BKE_mball_cubeTable_free()
{
  cube_table_lost = cube_table_used.load();
}

static bool object_has_zero_axis_matrix(const Object *bob)
{
  if (has_zero_axis_m4(bob->object_to_world().ptr())) {
    return true;
  }
  for (Object *pob = bob->parent; pob; pob = pob->parent) {
    if (has_zero_axis_m4(pob->object_to_world().ptr())) {
      return true;
    }
  }
  return false;
}

/**
 * Iterates over ALL objects in the scene and all of its sets, including
 * making all duplis (not only meta-elements). Returns their meta-elements.
 */
static Vector<BloodElement> collect_elements(Depsgraph *depsgraph, Scene *scene, Object *ob)
{
  Vector<BloodElement> elements;
  Scene *sce_iter = scene;
  Base *base;
  Object *bob;
  int obnr;
  char obname[MAX_ID_NAME];
  SceneBaseIter iter;
  const eEvaluationMode deg_eval_mode = DEG_get_mode(depsgraph);
  const short parenting_dupli_transflag = (OB_DUPLIFACES | OB_DUPLIVERTS);

  /* Copy object matrices to cope with duplicators from #BKE_scene_base_iter_next. */
  float obinv[4][4], obmat[4][4];
  copy_m4_m4(obmat, ob->object_to_world().ptr());
  invert_m4_m4(obinv, ob->object_to_world().ptr());

  BLI_string_split_name_number(ob->id.name + 2, '.', obname, &obnr);

  /* make main array */
  BKE_scene_base_iter_next(depsgraph, &iter, &sce_iter, 0, nullptr, nullptr);
  while (BKE_scene_base_iter_next(depsgraph, &iter, &sce_iter, 1, &base, &bob)) {
    if (bob->type != OB_MBALL) {
      continue;
    }

    /* If this metaball is the original that's used for duplication, only have it visible when
     * the instancer is visible too. */
    if ((base->flag_legacy & OB_FROMDUPLI) == 0 && ob->parent != nullptr &&
        (ob->parent->transflag & parenting_dupli_transflag) != 0 &&
        (BKE_object_visibility(ob->parent, deg_eval_mode) & OB_VISIBLE_SELF) == 0)
    {
      continue;
    }

    if (bob == ob && (base->flag_legacy & OB_FROMDUPLI) == 0) {
      /* Pass. */
    }
    else {
      char name[MAX_ID_NAME];
      int nr;
      BLI_string_split_name_number(bob->id.name + 2, '.', name, &nr);
      if (!STREQ(obname, name)) {
        /* Not part of the mother-ball, continue. */
        continue;
      }
    }

    /* When metaball object has zero scale, then MetaElem to this MetaBall
     * will not be put to `mainb` array. */
    if (object_has_zero_axis_matrix(bob)) {
      continue;
    }

    const MetaBall *mb = id_cast<MetaBall *>(bob->data);
    for (const MetaElem &ml : mb->editelems ? *mb->editelems : mb->elems) {
      if (ml.flag & MB_HIDE) {
        continue;
      }
      float pos[4][4], rot[4][4];

      BloodElement element = {};
      float (*mat)[4] = reinterpret_cast<float (*)[4]>(&element.mat);
      float (*imat)[4] = reinterpret_cast<float (*)[4]>(&element.imat);

      /* Translation of MetaElem */
      unit_m4(pos);
      pos[3][0] = ml.x;
      pos[3][1] = ml.y;
      pos[3][2] = ml.z;

      /* Rotation of MetaElem is stored in quat */
      quat_to_mat4(rot, ml.quat);

      /* Matrix multiply is as follows:
       *   basis object space ->
       *   world ->
       *   ml object space ->
       *   position ->
       *   rotation ->
       *   ml local space
       */
      mul_m4_series(mat, obinv, bob->object_to_world().ptr(), pos, rot);
      /* ml local space -> basis object space */
      invert_m4_m4(imat, mat);

      element.kind = ml.type;
      element.negative = (ml.flag & MB_NEGATIVE) != 0;
      element.stiffness = ml.s;
      element.radius = ml.rad;
      element.exp_x = ml.expx;
      element.exp_y = ml.expy;
      element.exp_z = ml.expz;
      element.len = ml.len;
      elements.append(element);
    }
  }
  return elements;
}

/* Called by Blood with the finished mesh. `userdata` is a `Mesh **`. */
static void create_mesh(uint64_t userdata,
                        const BloodV3 *positions,
                        size_t positions_num,
                        const BloodV3 *normals,
                        size_t /*normals_num*/,
                        const int32_t *offsets,
                        size_t faces_num,
                        const int32_t *corners,
                        size_t corners_num)
{
  Mesh *mesh = BKE_mesh_new_nomain(int(positions_num), 0, int(faces_num), int(corners_num));
  mesh->vert_positions_for_write().copy_from(
      Span(reinterpret_cast<const float3 *>(positions), int64_t(positions_num)));
  mesh->face_offsets_for_write().drop_back(1).copy_from(Span(offsets, int64_t(faces_num)));
  mesh->corner_verts_for_write().copy_from(Span(corners, int64_t(corners_num)));

  bke::mesh_vert_normals_assign(
      *mesh,
      Vector<float3>(Span(reinterpret_cast<const float3 *>(normals), int64_t(positions_num))));

  *reinterpret_cast<Mesh **>(userdata) = mesh;
}

Mesh *BKE_mball_polygonize(Depsgraph *depsgraph, Scene *scene, Object *ob)
{
  const bool is_render = DEG_get_mode(depsgraph) == DAG_EVAL_RENDER;

  MetaBall *mb = id_cast<MetaBall *>(ob->data);

  if (!is_render && (mb->flag == MB_UPDATE_NEVER)) {
    return nullptr;
  }
  if ((G.moving & (G_TRANSFORM_OBJ | G_TRANSFORM_EDIT)) && mb->flag == MB_UPDATE_FAST) {
    return nullptr;
  }

  float size;
  if (is_render) {
    size = mb->rendersize;
  }
  else {
    size = mb->wiresize;
    if ((G.moving & (G_TRANSFORM_OBJ | G_TRANSFORM_EDIT)) && mb->flag == MB_UPDATE_HALFRES) {
      size *= 2.0f;
    }
  }

  const Vector<BloodElement> elements = collect_elements(depsgraph, scene, ob);
  if (elements.is_empty() || cube_table_lost) {
    return nullptr;
  }
  cube_table_used = true;

  const float4x4 &object_to_world = ob->object_to_world();
  BloodV3 axis_length_squared = {};
  axis_length_squared.x = math::length_squared(object_to_world[0].xyz());
  axis_length_squared.y = math::length_squared(object_to_world[1].xyz());
  axis_length_squared.z = math::length_squared(object_to_world[2].xyz());

  Mesh *mesh = nullptr;
  bld_mball_tessellate_polygonize(elements.data(),
                                  size_t(elements.size()),
                                  mb->thresh,
                                  size,
                                  axis_length_squared,
                                  uint64_t(create_mesh),
                                  uint64_t(&mesh));
  if (mesh == nullptr) {
    return nullptr;
  }

  bke::mesh_calc_edges(*mesh, false, false);

  return mesh;
}

}  // namespace blender
