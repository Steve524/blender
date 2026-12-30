/* SPDX-FileCopyrightText: Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `softbody.blood`. Owns the arrays, finds the colliders and force fields, and splits
 * the work over threads. */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "CLG_log.h"

#include "MEM_guardedalloc.h"

/* types */
#include "DNA_collection_types.h"
#include "DNA_curve_types.h"
#include "DNA_lattice_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_force_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"
#include "BLI_time.hh"
#include "BLI_utildefines.hh"

#include "BKE_collision.h"
#include "BKE_curve.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_effect.h"
#include "BKE_global.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_modifier.hh"
#include "BKE_pointcache.h"
#include "BKE_scene.hh"
#include "BKE_softbody.h"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "blender_blood.h"

namespace blender {

static CLG_LogRef LOG = {"physics.softbody"};

/* Callback for interrupts. */
static int (*SB_localInterruptCallBack)() = nullptr;

using BloodVec = blender_vec3_V3;
using BloodMat = blender_vec3_M4;
/* Declared by DNA. */
struct BodySpring : blender_softbody_BodySpring {};
using BodyFace = blender_softbody_BodyFace;
using ReferenceVert = blender_softbody_Reference;
using Collider = blender_softbody_Collider;
using ColliderBounds = blender_softbody_Bounds;

/* The structs shared with Blood must have the same layout. */
using BloodPoint = blender_softbody_BodyPoint;
static_assert(sizeof(void *) != 8 || sizeof(BodyPoint) == sizeof(BloodPoint));
static_assert(offsetof(BodyPoint, force) == offsetof(BloodPoint, force));
static_assert(offsetof(BodyPoint, prevdv) == offsetof(BloodPoint, prevdv));
static_assert(sizeof(void *) != 8 ||
              offsetof(BodyPoint, springs) == offsetof(BloodPoint, springs));
static_assert(sizeof(void *) != 8 ||
              offsetof(BodyPoint, springweight) == offsetof(BloodPoint, springweight));
using BloodBPoint = blender_softbody_LatticePoint;
static_assert(sizeof(BPoint) == sizeof(BloodBPoint));
static_assert(offsetof(BPoint, weight) == offsetof(BloodBPoint, weight));
using BloodBezTriple = blender_softbody_BezTriple;
static_assert(sizeof(BezTriple) == sizeof(BloodBezTriple));
static_assert(offsetof(BezTriple, weight) == offsetof(BloodBezTriple, weight));
static_assert(OB_SB_GOAL == 1 << 1 && OB_SB_EDGES == 1 << 2 && OB_SB_SELF == 1 << 9 &&
              OB_SB_EDGECOLL == 1 << 11 && OB_SB_AERO_ANGLE == 1 << 14);
static_assert(SBC_MODE_MANUAL == 0 && SBC_MODE_AVG == 1 && SBC_MODE_MIN == 2 &&
              SBC_MODE_MAX == 3 && SBC_MODE_AVGMINMAX == 4);

/* A mesh to collide with, `collider` has pointers to these arrays. */
struct ccd_Mesh {
  Collider collider;
  const float (*vert_positions)[3];
  const float (*vert_positions_prev)[3];
  const int3 *vert_tris;
  ColliderBounds *tri_bounds;
};

using ColliderMeshMap = Map<Object *, struct ccd_Mesh *>;

/* Private scratch pad for caching and other data only needed when alive. */
struct SBScratch {
  ColliderMeshMap *colliderhash;
  bool needstobuildcollider;
  /* A point was inside of a collider in this step. */
  bool fuzzy;
  BodyFace *bodyface;
  int bodyface_num;
  ColliderBounds bounds;
  ReferenceVert *reference;
  float reference_com[3];
};

static BloodPoint *points_ptr(SoftBody *sb)
{
  return reinterpret_cast<BloodPoint *>(sb->bpoint);
}

static const BloodVec *vec3_ptr(const float (*v)[3])
{
  return reinterpret_cast<const BloodVec *>(v);
}

static const BloodMat *object_matrix(const Object *ob)
{
  return reinterpret_cast<const BloodMat *>(ob->object_to_world().ptr());
}

static blender_softbody_Settings get_settings(const Object *ob, const Scene *scene = nullptr)
{
  const SoftBody *sb = ob->soft;
  blender_softbody_Settings p = {};
  p.softflag = ob->softflag;
  p.ball_mode = sb->sbc_mode;
  p.nodemass = sb->nodemass;
  p.mediafrict = sb->mediafrict;
  p.goalspring = sb->goalspring;
  p.goalfrict = sb->goalfrict;
  p.mingoal = sb->mingoal;
  p.maxgoal = sb->maxgoal;
  p.inspring = sb->inspring;
  p.inpush = sb->inpush;
  p.infrict = sb->infrict;
  p.secondspring = sb->secondspring;
  p.shearstiff = sb->shearstiff;
  p.colball = sb->colball;
  p.balldamp = sb->balldamp;
  p.ballstiff = sb->ballstiff;
  p.aeroedge = sb->aeroedge;
  p.choke = sb->choke;
  if (scene && (scene->physics_settings.flag & PHYS_GLOBAL_GRAVITY)) {
    copy_v3_v3(&p.gravity.x, scene->physics_settings.gravity);
    p.gravity_weight = sb->effector_weights->global_gravity;
    p.use_gravity = true;
  }
  return p;
}

/* -------------------------------------------------------------------- */
/* Colliders. */

/* Takes the positions of the current frame. */
static void ccd_mesh_positions(Object *ob, const CollisionModifierData *cmd, ccd_Mesh *ccdm)
{
  Collider &collider = ccdm->collider;
  /* Blow it up with force-field ranges. */
  const float hull = max_ff(ob->pd->pdef_sbift, ob->pd->pdef_sboft);
  ccdm->vert_positions = MEM_dupalloc(cmd->xnew);
  collider.positions = uint64_t(ccdm->vert_positions);
  collider.positions_prev = uint64_t(ccdm->vert_positions_prev);
  bld_softbody_collider_bounds(vec3_ptr(ccdm->vert_positions),
                               collider.vert_num,
                               vec3_ptr(ccdm->vert_positions_prev),
                               ccdm->vert_positions_prev ? collider.vert_num : 0,
                               reinterpret_cast<const blender_softbody_Tri *>(ccdm->vert_tris),
                               collider.tri_num,
                               hull,
                               ccdm->tri_bounds,
                               collider.tri_num,
                               &collider.bounds);
}

static ccd_Mesh *ccd_mesh_make(Object *ob)
{
  const CollisionModifierData *cmd = reinterpret_cast<CollisionModifierData *>(
      BKE_modifiers_findby_type(ob, eModifierType_Collision));
  if (!cmd || !cmd->mvert_num || !cmd->tri_num) {
    return nullptr;
  }
  ccd_Mesh *ccdm = MEM_new_zeroed<ccd_Mesh>("ccd_Mesh");
  ccdm->vert_tris = reinterpret_cast<const int3 *>(MEM_dupalloc(cmd->vert_tris));
  ccdm->tri_bounds = MEM_new_array_uninitialized<ColliderBounds>(size_t(cmd->tri_num),
                                                                 "ccd_Mesh_Faces_mima");
  ccdm->collider.vert_num = cmd->mvert_num;
  ccdm->collider.tri_num = cmd->tri_num;
  ccdm->collider.tris = uint64_t(ccdm->vert_tris);
  ccdm->collider.tri_bounds = uint64_t(ccdm->tri_bounds);
  ccd_mesh_positions(ob, cmd, ccdm);
  return ccdm;
}

static void ccd_mesh_update(Object *ob, ccd_Mesh *ccdm)
{
  const CollisionModifierData *cmd = reinterpret_cast<CollisionModifierData *>(
      BKE_modifiers_findby_type(ob, eModifierType_Collision));
  if (!cmd || !cmd->mvert_num || !cmd->tri_num || ccdm->collider.vert_num != cmd->mvert_num ||
      ccdm->collider.tri_num != cmd->tri_num)
  {
    return;
  }
  /* Rotate current to previous. */
  if (ccdm->vert_positions_prev) {
    MEM_delete(ccdm->vert_positions_prev);
  }
  ccdm->vert_positions_prev = ccdm->vert_positions;
  ccd_mesh_positions(ob, cmd, ccdm);
}

static void ccd_mesh_free(ccd_Mesh *ccdm)
{
  if (ccdm) {
    MEM_delete(ccdm->vert_positions);
    MEM_delete(ccdm->vert_tris);
    if (ccdm->vert_positions_prev) {
      MEM_delete(ccdm->vert_positions_prev);
    }
    MEM_delete(ccdm->tri_bounds);
    MEM_delete(ccdm);
  }
}

static void ccd_build_deflector_hash_single(ColliderMeshMap *hash, Object *ob)
{
  /* only with deflecting set */
  if (ob->pd && ob->pd->deflect) {
    hash->lookup_or_add_cb(ob, [&]() { return ccd_mesh_make(ob); });
  }
}

/**
 * \note collection overrides scene when not NULL.
 */
static void ccd_build_deflector_hash(Depsgraph *depsgraph,
                                     Collection *collection,
                                     Object *vertexowner,
                                     ColliderMeshMap *hash)
{
  if (!hash) {
    return;
  }

  uint numobjects;
  Object **objects = BKE_collision_objects_create(
      depsgraph, vertexowner, collection, &numobjects, eModifierType_Collision);

  for (int i = 0; i < numobjects; i++) {
    Object *ob = objects[i];

    if (ob->type == OB_MESH) {
      ccd_build_deflector_hash_single(hash, ob);
    }
  }

  BKE_collision_objects_free(objects);
}

static void ccd_update_deflector_hash_single(ColliderMeshMap *hash, Object *ob)
{
  if (ob->pd && ob->pd->deflect) {
    ccd_Mesh *ccdmesh = hash->lookup_default(ob, nullptr);
    if (ccdmesh) {
      ccd_mesh_update(ob, ccdmesh);
    }
  }
}

/**
 * \note collection overrides scene when not NULL.
 */
static void ccd_update_deflector_hash(Depsgraph *depsgraph,
                                      Collection *collection,
                                      Object *vertexowner,
                                      ColliderMeshMap *hash)
{
  if ((!hash) || (!vertexowner)) {
    return;
  }

  uint numobjects;
  Object **objects = BKE_collision_objects_create(
      depsgraph, vertexowner, collection, &numobjects, eModifierType_Collision);

  for (int i = 0; i < numobjects; i++) {
    Object *ob = objects[i];

    if (ob->type == OB_MESH) {
      ccd_update_deflector_hash_single(hash, ob);
    }
  }

  BKE_collision_objects_free(objects);
}

/* The colliders that deflect, with their current settings. */
static Vector<Collider> get_colliders(const SoftBody *sb)
{
  Vector<Collider> colliders;
  for (const auto &item : sb->scratch->colliderhash->items()) {
    const Object *ob = item.key;
    if (!ob->pd || !ob->pd->deflect) {
      continue;
    }
    if (!item.value) {
      CLOG_ERROR(&LOG, "missing cache error");
      continue;
    }
    Collider collider = item.value->collider;
    collider.damp = ob->pd->pdef_sbdamp;
    collider.inner_thickness = -ob->pd->pdef_sbift;
    collider.outer_thickness = ob->pd->pdef_sboft;
    colliders.append(collider);
  }
  return colliders;
}

static bool query_external_colliders(Depsgraph *depsgraph, Collection *collection)
{
  uint numobjects;
  Object **objects = BKE_collision_objects_create(
      depsgraph, nullptr, collection, &numobjects, eModifierType_Collision);
  BKE_collision_objects_free(objects);

  return (numobjects != 0);
}

/* -------------------------------------------------------------------- */
/* Springs. */

static void resize_springs(SoftBody *sb, const int num)
{
  BodySpring *springs = MEM_new_array_zeroed<BodySpring>(num, "bodyspring");
  std::copy_n(sb->bspring, sb->totspring, springs);
  MEM_delete(sb->bspring);
  sb->bspring = springs;
}

/* Adds the diagonals of quads. */
static void add_mesh_quad_diag_springs(Object *ob)
{
  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  SoftBody *sb = ob->soft;
  const Span<int> offsets = mesh->face_offsets();
  const Span<int> corner_verts = mesh->corner_verts();
  const int quads_num = bld_softbody_quad_springs(
      offsets.data(), offsets.size(), corner_verts.data(), corner_verts.size(), nullptr, 0);
  if (quads_num == 0) {
    return;
  }
  resize_springs(sb, sb->totspring + quads_num * 2);
  bld_softbody_quad_springs(offsets.data(),
                            offsets.size(),
                            corner_verts.data(),
                            corner_verts.size(),
                            sb->bspring + sb->totspring,
                            quads_num * 2);
  sb->totspring += quads_num * 2;
}

static void add_2nd_order_springs(SoftBody *sb)
{
  if (!sb->bspring) {
    return;
  }
  const int num = bld_softbody_second_order_springs(
      points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring, nullptr, 0);
  if (num == 0) {
    return;
  }
  resize_springs(sb, sb->totspring + num);
  bld_softbody_second_order_springs(
      points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring, sb->bspring + sb->totspring, num);
  sb->totspring += num;
}

/* Makes the list of attached springs of each point. */
static void build_bps_springlist(SoftBody *sb)
{
  bld_softbody_count_springs(points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring);
  for (BodyPoint &bp : MutableSpan(sb->bpoint, sb->totpoint)) {
    if (bp.springs) {
      MEM_delete(bp.springs);
      bp.springs = nullptr;
    }
    if (bp.nofsprings) {
      bp.springs = MEM_new_array_zeroed<int>(bp.nofsprings, "bpsprings");
    }
  }
  bld_softbody_list_springs(points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring);
}

static void calculate_collision_balls(Object *ob)
{
  SoftBody *sb = ob->soft;
  const blender_softbody_Settings p = get_settings(ob);
  bld_softbody_collision_balls(&p, points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring);
}

/* -------------------------------------------------------------------- */
/* Allocation. */

static void free_softbody_intern(SoftBody *sb);
/* creates new softbody if didn't exist yet, makes new points and springs arrays */
static void renew_softbody(Object *ob, int totpoint, int totspring)
{
  SoftBody *sb;
  int i;
  short softflag;
  if (ob->soft == nullptr) {
    ob->soft = sbNew();
  }
  else {
    free_softbody_intern(ob->soft);
  }
  sb = ob->soft;
  softflag = ob->softflag;

  if (totpoint) {
    sb->totpoint = totpoint;
    sb->totspring = totspring;

    sb->bpoint = MEM_new_array_uninitialized<BodyPoint>(size_t(totpoint), "bodypoint");
    if (totspring) {
      sb->bspring = MEM_new_array_uninitialized<BodySpring>(size_t(totspring), "bodyspring");
    }

    /* initialize BodyPoint array */
    for (i = 0; i < totpoint; i++) {
      BodyPoint *bp = &sb->bpoint[i];

      /* hum as far as i see this is overridden by _final_goal() now jow_go_for2_5 */
      /* sadly breaks compatibility with older versions */
      /* but makes goals behave the same for meshes, lattices and curves */
      if (softflag & OB_SB_GOAL) {
        bp->goal = sb->defgoal;
      }
      else {
        bp->goal = 0.0f;
        /* So this will definitely be below #SOFTGOALSNAP. */
      }

      bp->nofsprings = 0;
      bp->springs = nullptr;
      bp->choke = 0.0f;
      bp->choke2 = 0.0f;
      bp->frozen = 1.0f;
      bp->colball = 0.0f;
      bp->loc_flag = 0;
      bp->springweight = 1.0f;
      bp->mass = 1.0f;
    }
  }
}

static void free_softbody_baked(SoftBody *sb)
{
  SBVertex *key;
  int k;

  for (k = 0; k < sb->totkey; k++) {
    key = *(sb->keys + k);
    if (key) {
      MEM_delete(key);
    }
  }
  MEM_SAFE_DELETE(sb->keys);
  sb->totkey = 0;
}

static void free_scratch(SoftBody *sb)
{
  if (sb->scratch) {
    for (ccd_Mesh *ccdm : sb->scratch->colliderhash->values()) {
      ccd_mesh_free(ccdm);
    }
    MEM_delete(sb->scratch->colliderhash);
    if (sb->scratch->bodyface) {
      MEM_delete(sb->scratch->bodyface);
    }
    if (sb->scratch->reference) {
      MEM_delete(sb->scratch->reference);
    }
    MEM_delete(sb->scratch);
    sb->scratch = nullptr;
  }
}

static void sb_new_scratch(SoftBody *sb)
{
  sb->scratch = MEM_new_zeroed<SBScratch>("SBScratch");
  sb->scratch->colliderhash = MEM_new<ColliderMeshMap>(__func__);
  copy_v3_fl(&sb->scratch->bounds.max.x, 1.0e30f);
  copy_v3_fl(&sb->scratch->bounds.min.x, -1.0e30f);
}

/* only frees internal data */
static void free_softbody_intern(SoftBody *sb)
{
  if (sb) {
    int a;
    BodyPoint *bp;

    if (sb->bpoint) {
      for (a = sb->totpoint, bp = sb->bpoint; a > 0; a--, bp++) {
        /* free spring list */
        if (bp->springs != nullptr) {
          MEM_delete(bp->springs);
        }
      }
      MEM_delete(sb->bpoint);
    }

    if (sb->bspring) {
      MEM_delete(sb->bspring);
    }

    sb->totpoint = sb->totspring = 0;
    sb->bpoint = nullptr;
    sb->bspring = nullptr;

    free_scratch(sb);
    free_softbody_baked(sb);
  }
}

/* -------------------------------------------------------------------- */
/* Simulation. */

struct FieldData {
  Scene *scene;
  SoftBody *sb;
  ListBaseT<EffectorCache> *effectors;
};

/* Evaluates the force fields at a point, called from Blood. */
static void field_fn(uint64_t userdata,
                     int32_t index,
                     const BloodVec *pos,
                     const BloodVec *vel,
                     BloodVec *r_force,
                     BloodVec *r_speed)
{
  const FieldData &data = *reinterpret_cast<const FieldData *>(userdata);
  float loc[3], vec[3];
  copy_v3_v3(loc, &pos->x);
  copy_v3_v3(vec, &vel->x);
  EffectedPoint epoint;
  pd_point_from_soft(data.scene, loc, vec, index == -1 ? -1 : -index, &epoint);
  BKE_effectors_apply(data.effectors,
                      nullptr,
                      data.sb->effector_weights,
                      &epoint,
                      &r_force->x,
                      nullptr,
                      &r_speed->x);
}

static void softbody_calc_forces(
    Depsgraph *depsgraph, Scene *scene, Object *ob, float forcetime, float timenow)
{
  SoftBody *sb = ob->soft;
  const blender_softbody_Settings p = get_settings(ob, scene);
  const Vector<Collider> colliders = get_colliders(sb);
  bool do_deflector = query_external_colliders(depsgraph, sb->collision_group);
  const auto use_spring_forces = [&]() {
    return (ob->softflag & OB_SB_EDGES) &&
           ((do_deflector && (ob->softflag & OB_SB_EDGECOLL)) || sb->aeroedge);
  };
  FieldData field_data = {scene, sb, nullptr};

  if (use_spring_forces()) {
    field_data.effectors = BKE_effectors_create(
        depsgraph, ob, nullptr, sb->effector_weights, false);
    threading::parallel_for(IndexRange(sb->totspring), 64, [&](const IndexRange range) {
      bld_softbody_spring_forces(&p,
                                 points_ptr(sb),
                                 sb->totpoint,
                                 sb->bspring + range.start(),
                                 range.size(),
                                 colliders.data(),
                                 colliders.size(),
                                 timenow,
                                 field_data.effectors ? uint64_t(field_fn) : 0,
                                 uint64_t(&field_data));
    });
    BKE_effectors_free(field_data.effectors);
  }

  /* After spring scan because it uses effectors too. */
  field_data.effectors = BKE_effectors_create(depsgraph, ob, nullptr, sb->effector_weights, false);

  do_deflector = do_deflector && bld_softbody_near_colliders(
                                     &sb->scratch->bounds, colliders.data(), colliders.size());

  std::atomic<bool> fuzzy = false;
  threading::parallel_for(IndexRange(sb->totpoint), 64, [&](const IndexRange range) {
    if (bld_softbody_point_forces(&p,
                                  points_ptr(sb),
                                  sb->totpoint,
                                  sb->bspring,
                                  sb->totspring,
                                  colliders.data(),
                                  do_deflector ? colliders.size() : 0,
                                  range.start(),
                                  range.one_after_last(),
                                  forcetime,
                                  timenow,
                                  use_spring_forces(),
                                  field_data.effectors ? uint64_t(field_fn) : 0,
                                  uint64_t(&field_data)))
    {
      fuzzy.store(true, std::memory_order_relaxed);
    }
  });
  sb->scratch->fuzzy |= fuzzy;

  /* Finally add forces caused by face collision. */
  if (ob->softflag & OB_SB_FACECOLL) {
    bld_softbody_face_forces(points_ptr(sb),
                             sb->totpoint,
                             sb->scratch->bodyface,
                             sb->scratch->bodyface_num,
                             colliders.data(),
                             colliders.size(),
                             timenow);
  }

  BKE_effectors_free(field_data.effectors);
}

/* Moves the points, see `apply_forces` in Blood. Returns the error of the step. */
static float softbody_apply_forces(Object *ob, float forcetime, int pass, bool keep_mid)
{
  SoftBody *sb = ob->soft;
  const blender_softbody_Settings p = get_settings(ob);
  const blender_softbody_StepResult result = bld_softbody_apply_forces(
      &p, points_ptr(sb), sb->totpoint, forcetime * sb->physics_speed, pass, keep_mid);
  sb->scratch->bounds = result.bounds;

  /* Step size will be controlled by biggest difference in slope. */
  float error = result.error_pos;
  if (sb->solverflags & SBSO_OLDERR) {
    error = max_ff(error, result.error_vel);
  }
  if (result.fuzzy) {
    error /= sb->fuzzyness;
  }
  return error;
}

static void softbody_apply_goalsnap(Object *ob)
{
  const blender_softbody_Settings p = get_settings(ob);
  bld_softbody_snap_goals(&p, points_ptr(ob->soft), ob->soft->totpoint);
}

static void interpolate_exciter(Object *ob, int timescale, int time)
{
  const blender_softbody_Settings p = get_settings(ob);
  bld_softbody_move_goals(
      &p, points_ptr(ob->soft), ob->soft->totpoint, float(time) / float(timescale));
}

/* -------------------------------------------------------------------- */
/* Converters: create the points and springs from the data of an object. */

/* Scales the settings of each point with vertex groups. */
static void apply_vertex_groups(Object *ob, const ID *id, const MDeformVert *dvert, const int num)
{
  SoftBody *sb = ob->soft;
  if (!dvert) {
    return;
  }
  const int goal = (ob->softflag & OB_SB_GOAL) ? sb->vertgroup - 1 : -1;
  const int mass = BKE_id_defgroup_name_index(id, sb->namedVG_Mass);
  const int spring = BKE_id_defgroup_name_index(id, sb->namedVG_Spring_K);
  for (const int i : IndexRange(num)) {
    BodyPoint &bp = sb->bpoint[i];
    if (goal != -1) {
      bp.goal *= BKE_defvert_find_weight(&dvert[i], goal);
    }
    if (mass != -1) {
      bp.mass *= BKE_defvert_find_weight(&dvert[i], mass);
    }
    if (spring != -1) {
      bp.springweight *= BKE_defvert_find_weight(&dvert[i], spring);
    }
  }
}

static void mesh_to_softbody(Object *ob)
{
  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  const Span<int2> edges = mesh->edges();
  renew_softbody(ob, mesh->verts_num, (ob->softflag & OB_SB_EDGES) ? mesh->edges_num : 0);
  SoftBody *sb = ob->soft;
  apply_vertex_groups(ob, &mesh->id, mesh->deform_verts().data(), mesh->verts_num);

  if (!(ob->softflag & OB_SB_EDGES) || edges.is_empty()) {
    return;
  }
  bld_softbody_edge_springs(
      reinterpret_cast<const int *>(edges.data()), edges.size() * 2, sb->bspring, sb->totspring);
  /* Insert *diagonal* springs in quads if desired. */
  if (ob->softflag & OB_SB_QUADS) {
    add_mesh_quad_diag_springs(ob);
  }
  build_bps_springlist(sb);
  /* Insert *other second order* springs if desired. */
  if (sb->secondspring > 0.0000001f) {
    add_2nd_order_springs(sb);
    build_bps_springlist(sb);
  }
  /* Spring length are calculated from 'raw' mesh vertices that are NOT altered by the modifier
   * stack. */
  const Span<float3> positions = mesh->vert_positions();
  bld_softbody_spring_lengths(reinterpret_cast<const BloodVec *>(positions.data()),
                              positions.size(),
                              object_matrix(ob),
                              sb->springpreload,
                              points_ptr(sb),
                              sb->totpoint,
                              sb->bspring,
                              sb->totspring);
  if (ob->softflag & OB_SB_SELF) {
    calculate_collision_balls(ob);
  }
}

static void mesh_faces_to_scratch(Object *ob)
{
  SBScratch *scratch = ob->soft->scratch;
  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  const Span<int> corner_verts = mesh->corner_verts();

  scratch->bodyface_num = poly_to_tri_count(mesh->faces_num, mesh->corners_num);
  Array<int3> corner_tris(scratch->bodyface_num);
  bke::mesh::corner_tris_calc(mesh->vert_positions(), mesh->faces(), corner_verts, corner_tris);
  scratch->bodyface = MEM_new_array_zeroed<BodyFace>(size_t(scratch->bodyface_num),
                                                     "SB_body_Faces");
  for (const int i : corner_tris.index_range()) {
    scratch->bodyface[i].v1 = corner_verts[corner_tris[i][0]];
    scratch->bodyface[i].v2 = corner_verts[corner_tris[i][1]];
    scratch->bodyface[i].v3 = corner_verts[corner_tris[i][2]];
  }
}

static void lattice_to_softbody(Object *ob)
{
  Lattice *lt = id_cast<Lattice *>(ob->data);
  const int totvert = lt->pntsu * lt->pntsv * lt->pntsw;
  int totspring = 0;
  if (ob->softflag & OB_SB_EDGES) {
    totspring = ((lt->pntsu - 1) * lt->pntsv + (lt->pntsv - 1) * lt->pntsu) * lt->pntsw +
                lt->pntsu * lt->pntsv * (lt->pntsw - 1);
    if (ob->softflag & OB_SB_QUADS) {
      totspring += 4 * (lt->pntsu - 1) * (lt->pntsv - 1) * (lt->pntsw - 1);
    }
  }

  renew_softbody(ob, totvert, totspring);
  SoftBody *sb = ob->soft;

  /* Without a vertex group the goals use the weights of the lattice. */
  if (!(ob->softflag & OB_SB_GOAL) || !lt->dvert || sb->vertgroup == 0) {
    for (const int i : IndexRange(totvert)) {
      sb->bpoint[i].goal *= lt->def[i].weight;
    }
  }
  apply_vertex_groups(ob, &lt->id, lt->dvert, totvert);

  /* Create some helper edges to enable SB lattice to be useful at all. */
  if (ob->softflag & OB_SB_EDGES) {
    bld_softbody_lattice_springs(reinterpret_cast<const BloodBPoint *>(lt->def),
                                 totvert,
                                 lt->pntsu,
                                 lt->pntsv,
                                 lt->pntsw,
                                 ob->softflag & OB_SB_QUADS,
                                 object_matrix(ob),
                                 sb->bspring,
                                 sb->totspring);
    build_bps_springlist(sb);
    if (ob->softflag & OB_SB_SELF) {
      calculate_collision_balls(ob);
    }
  }
}

static void curve_surf_to_softbody(Object *ob)
{
  Curve *cu = id_cast<Curve *>(ob->data);
  const int totvert = BKE_nurbList_verts_count(&cu->nurb);
  int totspring = 0;
  if ((ob->softflag & OB_SB_EDGES) && ob->type == OB_CURVES_LEGACY) {
    totspring = totvert - cu->nurb.count();
  }

  renew_softbody(ob, totvert, totspring);
  SoftBody *sb = ob->soft;

  const bool set_goal = ob->softflag & OB_SB_GOAL;
  int first = 0;
  BodySpring *spring = totspring ? sb->bspring : nullptr;
  for (const Nurb &nu : cu->nurb) {
    const int curve_num = nu.bezt ? nu.pntsu : nu.pntsu * nu.pntsv;
    const int points_num = nu.bezt ? curve_num * 3 : curve_num;
    const int springs_num = spring ? points_num - 1 : 0;
    if (nu.bezt) {
      bld_softbody_bezier(reinterpret_cast<const BloodBezTriple *>(nu.bezt),
                          curve_num,
                          first,
                          set_goal,
                          object_matrix(ob),
                          points_ptr(sb) + first,
                          points_num,
                          spring,
                          springs_num);
    }
    else {
      bld_softbody_poly_curve(reinterpret_cast<const BloodBPoint *>(nu.bp),
                              curve_num,
                              first,
                              set_goal,
                              object_matrix(ob),
                              points_ptr(sb) + first,
                              points_num,
                              spring,
                              springs_num);
    }
    first += points_num;
    if (spring) {
      spring += springs_num;
    }
  }

  if (totspring) {
    build_bps_springlist(sb);
    if (ob->softflag & OB_SB_SELF) {
      calculate_collision_balls(ob);
    }
  }
}

/* Copies the result back in the object. */
static void softbody_to_object(Object *ob, float (*vertexCos)[3], int numVerts, int local)
{
  SoftBody *sb = ob->soft;
  if (sb->solverflags & SBSO_ESTIMATEIPO) {
    SB_estimate_transform(ob, sb->lcom, sb->lrot, sb->lscale);
  }
  /* Inverse matrix is not up to date. */
  invert_m4_m4(ob->runtime->world_to_object.ptr(), ob->object_to_world().ptr());
  bld_softbody_result(points_ptr(sb),
                      sb->totpoint,
                      reinterpret_cast<const BloodMat *>(ob->world_to_object().ptr()),
                      local == 0,
                      reinterpret_cast<BloodVec *>(vertexCos),
                      numVerts);
}

/* -------------------------------------------------------------------- */
/* Object level, exported functions. */

SoftBody *sbNew()
{
  SoftBody *sb;

  sb = MEM_new<SoftBody>("softbody");

  sb->mediafrict = 0.5f;
  sb->nodemass = 1.0f;
  sb->grav = 9.8f;
  sb->physics_speed = 1.0f;
  sb->rklimit = 0.1f;

  sb->goalspring = 0.5f;
  sb->goalfrict = 0.0f;
  sb->mingoal = 0.0f;
  sb->maxgoal = 1.0f;
  sb->defgoal = 0.7f;

  sb->inspring = 0.5f;
  sb->infrict = 0.5f;
  /* TODO: backward file compatibility should copy `inspring` to `inpush` while reading old files.
   */
  sb->inpush = 0.5f;

  sb->colball = 0.49f;
  sb->balldamp = 0.50f;
  sb->ballstiff = 1.0f;
  sb->sbc_mode = SBC_MODE_AVG;

  sb->minloops = 10;
  sb->maxloops = 300;

  sb->choke = 3;
  sb->fuzzyness = 1;
  sb_new_scratch(sb);
  /* TODO: backward file compatibility should set `sb->shearstiff = 1.0f` while reading old files.
   */
  sb->shearstiff = 1.0f;
  sb->solverflags |= SBSO_OLDERR;

  sb->shared = MEM_new<SoftBody_Shared>("SoftBody_Shared");
  sb->shared->pointcache = BKE_ptcache_add(&sb->shared->ptcaches);

  if (!sb->effector_weights) {
    sb->effector_weights = BKE_effector_add_weights(nullptr);
  }

  sb->last_frame = MINFRAME - 1;

  return sb;
}

void sbFree(Object *ob)
{
  SoftBody *sb = ob->soft;
  if (sb == nullptr) {
    return;
  }

  const bool is_orig = (ob->id.tag & ID_TAG_COPIED_ON_EVAL) == 0;

  free_softbody_intern(sb);

  if (is_orig) {
    /* Only free shared data on non-evaluated copies */
    BKE_ptcache_free_list(&sb->shared->ptcaches);
    sb->shared->pointcache = nullptr;
    MEM_delete(sb->shared);
  }
  if (sb->effector_weights) {
    MEM_delete(sb->effector_weights);
  }
  MEM_delete(sb);

  ob->soft = nullptr;
}

SoftBody *sbCopy(SoftBody *sb, int flag)
{
  SoftBody *sbn = MEM_dupalloc(sb);
  const bool is_orig = (flag & LIB_ID_COPY_SET_COPIED_ON_WRITE) == 0;

  if ((flag & LIB_ID_COPY_CACHES) == 0) {
    sbn->totspring = sbn->totpoint = 0;
    sbn->bpoint = nullptr;
    sbn->bspring = nullptr;
  }
  else {
    sbn->totspring = sb->totspring;
    sbn->totpoint = sb->totpoint;

    if (sbn->bpoint) {
      int i;

      sbn->bpoint = MEM_dupalloc(sbn->bpoint);

      for (i = 0; i < sbn->totpoint; i++) {
        if (sbn->bpoint[i].springs) {
          sbn->bpoint[i].springs = MEM_dupalloc(sbn->bpoint[i].springs);
        }
      }
    }

    if (sb->bspring) {
      sbn->bspring = MEM_dupalloc(sb->bspring);
    }
  }

  sbn->keys = nullptr;
  sbn->totkey = sbn->totpointkey = 0;

  sbn->scratch = nullptr;

  if (is_orig) {
    sbn->shared = MEM_dupalloc(sb->shared);
    sbn->shared->pointcache = BKE_ptcache_copy_list(
        &sbn->shared->ptcaches, &sb->shared->ptcaches, flag);
  }

  if (sb->effector_weights) {
    sbn->effector_weights = MEM_dupalloc(sb->effector_weights);
  }

  return sbn;
}

void sbFreeSimulation(SoftBody *sb)
{
  free_softbody_intern(sb);
}

void sbObjectToSoftbody(Object *ob)
{
  // ob->softflag |= OB_SB_REDO;

  free_softbody_intern(ob->soft);
}

static bool object_has_edges(const Object *ob)
{
  if (ob->type == OB_MESH) {
    return (id_cast<Mesh *>(ob->data))->edges_num;
  }
  if (ob->type == OB_LATTICE) {
    return true;
  }

  return false;
}

void sbSetInterruptCallBack(int (*f)())
{
  SB_localInterruptCallBack = f;
}

static void softbody_update_positions(Object *ob,
                                      SoftBody *sb,
                                      float (*vertexCos)[3],
                                      int numVerts)
{
  if (!sb || !sb->bpoint) {
    return;
  }
  bld_softbody_update_goals(
      vec3_ptr(vertexCos), numVerts, object_matrix(ob), points_ptr(sb), sb->totpoint);
}

void SB_estimate_transform(Object *ob, float lloc[3], float lrot[3][3], float lscale[3][3])
{
  BodyPoint *bp;
  SoftBody *sb = nullptr;
  float (*opos)[3];
  float (*rpos)[3];
  float com[3], rcom[3];
  int a;

  if (!ob || !ob->soft) {
    return; /* why did we get here ? */
  }
  sb = ob->soft;
  if (!sb || !sb->bpoint) {
    return;
  }
  opos = MEM_new_array_zeroed<float[3]>(sb->totpoint, "SB_OPOS");
  rpos = MEM_new_array_zeroed<float[3]>(sb->totpoint, "SB_RPOS");
  /* might filter vertex selection with a vertex group */
  for (a = 0, bp = sb->bpoint; a < sb->totpoint; a++, bp++) {
    copy_v3_v3(rpos[a], &sb->scratch->reference[a].pos.x);
    copy_v3_v3(opos[a], bp->pos);
  }

  vcloud_estimate_transform_v3(
      sb->totpoint, opos, nullptr, rpos, nullptr, com, rcom, lrot, lscale);
  // sub_v3_v3(com, rcom);
  if (lloc) {
    copy_v3_v3(lloc, com);
  }
  copy_v3_v3(sb->lcom, com);
  if (lscale) {
    copy_m3_m3(sb->lscale, lscale);
  }
  if (lrot) {
    copy_m3_m3(sb->lrot, lrot);
  }

  MEM_delete(opos);
  MEM_delete(rpos);
}

static void softbody_reset(Object *ob, SoftBody *sb, float (*vertexCos)[3], int numVerts)
{
  bld_softbody_reset(
      vec3_ptr(vertexCos), numVerts, object_matrix(ob), points_ptr(sb), sb->totpoint);

  /* Make a nice clean scratch struct. */
  free_scratch(sb);
  sb_new_scratch(sb);
  sb->scratch->needstobuildcollider = true;
  zero_v3(sb->lcom);
  unit_m3(sb->lrot);
  unit_m3(sb->lscale);

  sb->scratch->reference = MEM_new_array_zeroed<ReferenceVert>(size_t(sb->totpoint),
                                                               "SB_Reference");
  const blender_softbody_Settings p = get_settings(ob);
  const BloodVec com = bld_softbody_reference(
      &p, points_ptr(sb), sb->totpoint, sb->scratch->reference, sb->totpoint);
  copy_v3_v3(sb->scratch->reference_com, &com.x);
  SB_estimate_transform(ob, nullptr, nullptr, nullptr);

  if (ob->type == OB_MESH && (ob->softflag & OB_SB_FACECOLL)) {
    mesh_faces_to_scratch(ob);
  }
}

static void softbody_step(
    Depsgraph *depsgraph, Scene *scene, Object *ob, SoftBody *sb, float dtime)
{
  const double start_time = BLI_time_now_seconds();
  /* Integration back in time is possible in theory, but pretty useless here.
   * So we refuse to do so. Since we do not know anything about 'outside' changes
   * especially colliders we refuse to go more than 10 frames. */
  if (dtime < 0 || dtime > 10.5f) {
    return;
  }

  ccd_update_deflector_hash(depsgraph, sb->collision_group, ob, sb->scratch->colliderhash);

  if (sb->scratch->needstobuildcollider) {
    ccd_build_deflector_hash(depsgraph, sb->collision_group, ob, sb->scratch->colliderhash);
    sb->scratch->needstobuildcollider = false;
  }

  if (sb->solver_ID < 2) {
    /* Special case of 2nd order Runge-Kutta type AKA Heun. */
    const bool keep_mid = sb->solver_ID > 0;
    blender_softbody_Stepper stepper = bld_softbody_stepper(
        dtime, sb->minloops, sb->maxloops, sb->rklimit);
    /* Counter for emergency brake, we don't want to lock up the system if physics fail. */
    int loops = 0;
    while (fabsf(stepper.done) < fabsf(dtime) && loops < 2000) {
      /* The solver changes these. */
      const float step = stepper.step;
      const float time = stepper.done / dtime;
      /* Set goals in time. */
      interpolate_exciter(ob, 200, int(200.0f * time));

      sb->scratch->fuzzy = false;
      /* Do predictive euler step. */
      softbody_calc_forces(depsgraph, scene, ob, step, time);
      softbody_apply_forces(ob, step, 1, keep_mid);
      /* Crop new slope values to do averaged slope step. */
      softbody_calc_forces(depsgraph, scene, ob, step, time);
      const float error = softbody_apply_forces(ob, step, 2, keep_mid);
      softbody_apply_goalsnap(ob);

      if (!bld_softbody_stepper_advance(&stepper, error, sb->scratch->fuzzy)) {
        bld_softbody_restore_step(points_ptr(sb), sb->totpoint);
      }
      loops++;
      if ((sb->solverflags & SBSO_MONITOR) && BLI_time_now_seconds() - start_time > 0.5) {
        printf("%3.0f%% \r", 100.0f * stepper.done / dtime);
      }
      /* Ask for user break. */
      if (SB_localInterruptCallBack && SB_localInterruptCallBack()) {
        break;
      }
    }
    /* Move snapped to final position. */
    interpolate_exciter(ob, 2, 2);
    softbody_apply_goalsnap(ob);

    /* Monitor high loop counts. */
    if ((sb->solverflags & SBSO_MONITOR) && loops > 1) {
      printf("\r needed %d steps/frame", loops);
    }
  }
  else if (sb->solver_ID > 4) {
    CLOG_ERROR(&LOG, "softbody no valid solver ID!");
  }
  if (sb->plastic && sb->totspring) {
    bld_softbody_spring_memory(
        points_ptr(sb), sb->totpoint, sb->bspring, sb->totspring, sb->plastic);
  }

  if (sb->solverflags & SBSO_MONITOR) {
    const double time = BLI_time_now_seconds() - start_time;
    if (time > 0.5 || (G.debug & G_DEBUG)) {
      printf(" solver time %f sec %s\n", time, ob->id.name);
    }
  }
}

static void sbStoreLastFrame(Depsgraph *depsgraph, Object *object, float framenr)
{
  if (!DEG_is_active(depsgraph)) {
    return;
  }
  Object *object_orig = DEG_get_original(object);
  object->soft->last_frame = framenr;
  object_orig->soft->last_frame = framenr;
}

void sbObjectStep(Depsgraph *depsgraph,
                  Scene *scene,
                  Object *ob,
                  float cfra,
                  float (*vertexCos)[3],
                  int numVerts)
{
  SoftBody *sb = ob->soft;
  PointCache *cache;
  PTCacheID pid;
  float dtime, timescale;
  int framedelta, framenr, startframe, endframe;
  int cache_result;
  cache = sb->shared->pointcache;

  framenr = int(cfra);
  framedelta = framenr - cache->simframe;

  BKE_ptcache_id_from_softbody(&pid, ob, sb);
  BKE_ptcache_id_time(&pid, scene, framenr, &startframe, &endframe, &timescale);

  /* check for changes in mesh, should only happen in case the mesh
   * structure changes during an animation */
  if (sb->bpoint && numVerts != sb->totpoint) {
    BKE_ptcache_invalidate(cache);
    return;
  }

  /* clamp frame ranges */
  if (framenr < startframe) {
    BKE_ptcache_invalidate(cache);
    return;
  }
  framenr = std::min(framenr, endframe);

  /* verify if we need to create the softbody data */
  if (sb->bpoint == nullptr ||
      ((ob->softflag & OB_SB_EDGES) && !ob->soft->bspring && object_has_edges(ob)))
  {

    switch (ob->type) {
      case OB_MESH:
        mesh_to_softbody(ob);
        break;
      case OB_LATTICE:
        lattice_to_softbody(ob);
        break;
      case OB_CURVES_LEGACY:
      case OB_SURF:
        curve_surf_to_softbody(ob);
        break;
      default:
        renew_softbody(ob, numVerts, 0);
        break;
    }

    softbody_update_positions(ob, sb, vertexCos, numVerts);
    softbody_reset(ob, sb, vertexCos, numVerts);
  }

  /* still no points? go away */
  if (sb->totpoint == 0) {
    return;
  }
  if (framenr == startframe) {
    BKE_ptcache_id_reset(scene, &pid, PTCACHE_RESET_OUTDATED);

    /* first frame, no simulation to do, just set the vert_positions */
    softbody_update_positions(ob, sb, vertexCos, numVerts);

    BKE_ptcache_validate(cache, framenr);
    cache->flag &= ~PTCACHE_REDO_NEEDED;

    sbStoreLastFrame(depsgraph, ob, framenr);

    return;
  }

  /* try to read from cache */
  bool can_write_cache = DEG_is_active(depsgraph);
  bool can_simulate = (framenr == sb->last_frame + 1) && !(cache->flag & PTCACHE_BAKED) &&
                      can_write_cache;

  cache_result = BKE_ptcache_read(&pid, float(framenr) + scene->r.subframe, can_simulate);

  if (cache_result == PTCACHE_READ_EXACT || cache_result == PTCACHE_READ_INTERPOLATED ||
      (!can_simulate && cache_result == PTCACHE_READ_OLD))
  {
    /* Keep goal positions in track. */
    softbody_update_positions(ob, sb, vertexCos, numVerts);
    softbody_to_object(ob, vertexCos, numVerts, sb->local);

    BKE_ptcache_validate(cache, framenr);

    if (cache_result == PTCACHE_READ_INTERPOLATED && cache->flag & PTCACHE_REDO_NEEDED &&
        can_write_cache)
    {
      BKE_ptcache_write(&pid, framenr);
    }

    sbStoreLastFrame(depsgraph, ob, framenr);

    return;
  }
  if (cache_result == PTCACHE_READ_OLD) {
    /* pass */
  }
  else if (/* ob->id.lib || */
           /* "library linking & point-caches" has to be solved properly at some point. */
           (cache->flag & PTCACHE_BAKED))
  {
    /* If baked and nothing in cache, do nothing. */
    if (can_write_cache) {
      BKE_ptcache_invalidate(cache);
    }
    return;
  }

  if (!can_simulate) {
    return;
  }

  /* if on second frame, write cache for first frame */
  if (cache->simframe == startframe && (cache->flag & PTCACHE_OUTDATED || cache->last_exact == 0))
  {
    BKE_ptcache_write(&pid, startframe);
  }

  softbody_update_positions(ob, sb, vertexCos, numVerts);

  /* checking time: */
  dtime = framedelta * timescale;

  /* do simulation */
  softbody_step(depsgraph, scene, ob, sb, dtime);

  softbody_to_object(ob, vertexCos, numVerts, 0);

  BKE_ptcache_validate(cache, framenr);
  BKE_ptcache_write(&pid, framenr);

  sbStoreLastFrame(depsgraph, ob, framenr);
}

}  // namespace blender
