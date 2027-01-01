/* SPDX-FileCopyrightText: Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `collision.blood`. Finds the colliders and the pairs that may touch, and splits the
 * work over threads. */

#include <atomic>
#include <cstddef>
#include <optional>

#include "MEM_guardedalloc.h"

#include "DNA_cloth_types.h"
#include "DNA_collection_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_force_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_array.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"

#include "BKE_cloth.hh"
#include "BKE_collection.hh"
#include "BKE_collision.h"
#include "BKE_modifier.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_physics.hh"
#include "DEG_depsgraph_query.hh"

#include "../../blenlib/BLI_kdopbvh_blood.hh"

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodVert = blender_mass_spring_Vert;
using BloodPair = blender_collision_Pair;
using BloodTouch = blender_collision_Touch;
using BloodTri = blender_collision_Tri;
using BloodOverlap = blender_collision_Overlap;

static_assert(sizeof(ClothVertex) == sizeof(BloodVert));
static_assert(offsetof(ClothVertex, impulse_count) == offsetof(BloodVert, impulse_count));
static_assert(sizeof(CollPair) == sizeof(BloodPair));
static_assert(offsetof(CollPair, pb) == offsetof(BloodPair, pb));
static_assert(offsetof(CollPair, bp1) == offsetof(BloodPair, b));
static_assert(sizeof(BVHTreeOverlap) == sizeof(BloodOverlap));
static_assert(CLOTH_VERT_FLAG_PINNED == 1);

static BloodVec *vec3_ptr(float (*v)[3])
{
  return reinterpret_cast<BloodVec *>(v);
}

static BloodVert *verts_ptr(Cloth *cloth)
{
  return reinterpret_cast<BloodVert *>(cloth->verts);
}

/* -------------------------------------------------------------------- */
/* Trees of moving meshes. */

void collision_move_object(CollisionModifierData *collmd,
                           const float step,
                           const float prevstep,
                           const bool moving_bvh)
{
  const int num = collmd->mvert_num;
  /* The collider doesn't move this frame. */
  if (collmd->is_static) {
    std::fill_n(&collmd->current_v[0][0], size_t(num) * 3, 0.0f);
    return;
  }

  bld_collision_move_object(vec3_ptr(collmd->x),
                            num,
                            vec3_ptr(collmd->xnew),
                            num,
                            prevstep,
                            step,
                            vec3_ptr(collmd->current_x),
                            num,
                            vec3_ptr(collmd->current_xnew),
                            num,
                            vec3_ptr(collmd->current_v),
                            num);

  bvhtree_update_from_mvert(collmd->bvhtree,
                            collmd->current_xnew,
                            collmd->current_x,
                            reinterpret_cast<const int3 *>(collmd->vert_tris),
                            collmd->tri_num,
                            moving_bvh);
}

static void get_tri(const float (*positions)[3], const int3 &tri, float r_co[3][3])
{
  copy_v3_v3(r_co[0], positions[tri[0]]);
  copy_v3_v3(r_co[1], positions[tri[1]]);
  copy_v3_v3(r_co[2], positions[tri[2]]);
}

BVHTree *bvhtree_build_from_mvert(const float (*positions)[3],
                                  const int3 *vert_tris,
                                  int tri_num,
                                  float epsilon)
{
  BVHTree *tree = BLI_bvhtree_new(tri_num, epsilon, 4, 26);
  for (int i = 0; i < tri_num; i++) {
    float co[3][3];
    get_tri(positions, vert_tris[i], co);
    BLI_bvhtree_insert(tree, i, co[0], 3);
  }
  BLI_bvhtree_balance(tree);
  return tree;
}

void bvhtree_update_from_mvert(BVHTree *bvhtree,
                               const float (*positions)[3],
                               const float (*positions_moving)[3],
                               const int3 *vert_tris,
                               int tri_num,
                               bool moving)
{
  if ((bvhtree == nullptr) || (positions == nullptr)) {
    return;
  }
  /* Other cloths may use the tree of a collider at the same time. */
  const bool use_moving = moving && positions_moving;
  BLI_bvhtree_update_leafs(
      bvhtree, tri_num, use_moving ? 6 : 3, [&](const IndexRange tris, float3 *r_points) {
        for (const int64_t i : tris) {
          for (int corner = 0; corner < 3; corner++) {
            *r_points++ = float3(positions[vert_tris[i][corner]]);
          }
          for (int corner = 0; use_moving && corner < 3; corner++) {
            *r_points++ = float3(positions_moving[vert_tris[i][corner]]);
          }
        }
      });
}

/** `bvhtree_update_from_cloth` in `cloth.cc`, on all threads. */
static void update_cloth_tree(const ClothModifierData *clmd, BVHTree *tree)
{
  const Cloth *cloth = clmd->clothObject;
  const ClothVertex *verts = cloth->verts;
  if (clmd->hairdata) {
    const int2 *edges = cloth->edges;
    BLI_bvhtree_update_leafs(
        tree, cloth->primitive_num, 2, [&](const IndexRange range, float3 *r_points) {
          for (const int64_t i : range) {
            *r_points++ = float3(verts[edges[i][0]].tx);
            *r_points++ = float3(verts[edges[i][1]].tx);
          }
        });
  }
  else {
    BLI_bvhtree_update_leafs(
        tree, cloth->primitive_num, 3, [&](const IndexRange range, float3 *r_points) {
          for (const int64_t i : range) {
            for (int corner = 0; corner < 3; corner++) {
              *r_points++ = float3(verts[cloth->vert_tris[i][corner]].tx);
            }
          }
        });
  }
}

/* -------------------------------------------------------------------- */
/* Objects to collide with. */

static void add_collision_object(ListBaseT<CollisionRelation> *relations,
                                 Object *ob,
                                 int level,
                                 const ModifierType modifier_type)
{
  /* only get objects with collision modifier */
  ModifierData *cmd = BKE_modifiers_findby_type(ob, modifier_type);

  if (cmd) {
    CollisionRelation *relation = MEM_new_zeroed<CollisionRelation>(__func__);
    relation->ob = ob;
    BLI_addtail(relations, relation);
  }

  /* objects in dupli groups, one level only for now */
  /* TODO: this doesn't really work, we are not taking into account the
   * dupli transforms and can get objects in the list multiple times. */
  if (ob->instance_collection && level == 0) {
    Collection *collection = ob->instance_collection;

    /* add objects */
    FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (collection, object) {
      add_collision_object(relations, object, level + 1, modifier_type);
    }
    FOREACH_COLLECTION_OBJECT_RECURSIVE_END;
  }
}

ListBaseT<CollisionRelation> *BKE_collision_relations_create(Depsgraph *depsgraph,
                                                             Collection *collection,
                                                             uint modifier_type)
{
  const Scene *scene = DEG_get_input_scene(depsgraph);
  ViewLayer *view_layer = DEG_get_input_view_layer(depsgraph);
  Base *base = BKE_collection_or_layer_objects(
      *DEG_get_bmain(depsgraph), scene, view_layer, collection);
  const bool for_render = (DEG_get_mode(depsgraph) == DAG_EVAL_RENDER);
  const int base_flag = (for_render) ? BASE_ENABLED_RENDER : BASE_ENABLED_VIEWPORT;

  ListBaseT<CollisionRelation> *relations = MEM_new_zeroed<ListBaseT<CollisionRelation>>(__func__);

  for (; base; base = base->next) {
    if (base->flag & base_flag) {
      add_collision_object(relations, base->object, 0, ModifierType(modifier_type));
    }
  }

  return relations;
}

void BKE_collision_relations_free(ListBaseT<CollisionRelation> *relations)
{
  if (relations) {
    relations->free_no_destruct();
    MEM_delete(relations);
  }
}

Object **BKE_collision_objects_create(Depsgraph *depsgraph,
                                      Object *self,
                                      Collection *collection,
                                      uint *numcollobj,
                                      uint modifier_type)
{
  ListBaseT<CollisionRelation> *relations = DEG_get_collision_relations(
      depsgraph, collection, modifier_type);

  if (!relations) {
    *numcollobj = 0;
    return nullptr;
  }

  int maxnum = relations->count();
  int num = 0;
  Object **objects = MEM_new_array_zeroed<Object *>(maxnum, __func__);

  for (CollisionRelation &relation : *relations) {
    /* Get evaluated object. */
    Object *ob = DEG_get_evaluated(depsgraph, relation.ob);

    if (modifier_type == eModifierType_Collision && !(ob->pd && ob->pd->deflect)) {
      continue;
    }

    if (ob != self) {
      objects[num] = ob;
      num++;
    }
  }

  if (num == 0) {
    MEM_delete(objects);
    objects = nullptr;
  }

  *numcollobj = num;
  return objects;
}

void BKE_collision_objects_free(Object **objects)
{
  if (objects) {
    MEM_delete(objects);
  }
}

ListBaseT<ColliderCache> *BKE_collider_cache_create(Depsgraph *depsgraph,
                                                    Object *self,
                                                    Collection *collection)
{
  ListBaseT<CollisionRelation> *relations = DEG_get_collision_relations(
      depsgraph, collection, eModifierType_Collision);
  ListBaseT<ColliderCache> *cache = nullptr;

  if (!relations) {
    return nullptr;
  }

  for (CollisionRelation &relation : *relations) {
    /* Get evaluated object. */
    Object *ob = DEG_get_evaluated(depsgraph, relation.ob);

    if (ob == self) {
      continue;
    }

    CollisionModifierData *cmd = reinterpret_cast<CollisionModifierData *>(
        BKE_modifiers_findby_type(ob, eModifierType_Collision));
    if (cmd && cmd->bvhtree) {
      if (cache == nullptr) {
        cache = MEM_new_zeroed<ListBaseT<ColliderCache>>(__func__);
      }

      ColliderCache *col = MEM_new_zeroed<ColliderCache>(__func__);
      col->ob = ob;
      col->collmd = cmd;
      /* make sure collider is properly set up */
      collision_move_object(cmd, 1.0, 0.0, true);
      BLI_addtail(cache, col);
    }
  }

  return cache;
}

void BKE_collider_cache_free(ListBaseT<ColliderCache> **colliders)
{
  if (*colliders) {
    BLI_freelistN(*colliders);
    MEM_delete(*colliders);
    *colliders = nullptr;
  }
}

/* -------------------------------------------------------------------- */
/* Pairs that can collide. */

static int shared_flags(const Cloth *cloth, const int3 &tri)
{
  return cloth->verts[tri[0]].flags & cloth->verts[tri[1]].flags & cloth->verts[tri[2]].flags;
}

static bool cloth_bvh_obj_overlap_cb(void *userdata, int index_a, int /*index_b*/, int /*thread*/)
{
  const Cloth *cloth = static_cast<ClothModifierData *>(userdata)->clothObject;
  /* Fully pinned triangles don't need collision processing. */
  return !(shared_flags(cloth, cloth->vert_tris[index_a]) &
           (CLOTH_VERT_FLAG_PINNED | CLOTH_VERT_FLAG_NOOBJCOLL));
}

static bool cloth_bvh_self_overlap_cb(void *userdata, int index_a, int index_b, int /*thread*/)
{
  /* This shouldn't happen, but just in case. Note that equal combinations
   * (eg. (0,1) & (1,0)) would be filtered out by BLI_bvhtree_overlap_self. */
  if (index_a == index_b) {
    return false;
  }
  const ClothModifierData *clmd = static_cast<ClothModifierData *>(userdata);
  const Cloth *cloth = clmd->clothObject;
  const int3 &tri_a = cloth->vert_tris[index_a];
  const int3 &tri_b = cloth->vert_tris[index_b];

  /* Skip when either triangle is excluded, or when both triangles are pinned. */
  const int flags_a = shared_flags(cloth, tri_a);
  const int flags_b = shared_flags(cloth, tri_b);
  if (((flags_a | flags_b) & CLOTH_VERT_FLAG_NOSELFCOLL) ||
      (flags_a & flags_b & CLOTH_VERT_FLAG_PINNED))
  {
    return false;
  }

  /* Ignore overlap of neighboring triangles and triangles connected by a sewing edge. */
  const bool sewing_active = clmd->sim_parms->flags & CLOTH_SIMSETTINGS_FLAG_SEW;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (tri_a[i] == tri_b[j] ||
          (sewing_active && cloth->sew_edge_graph.contains({tri_a[i], tri_b[j]})))
      {
        return false;
      }
    }
  }
  return true;
}

/* -------------------------------------------------------------------- */
/* Simulation. */

/* Pairs per task, `MAX_PAIRS` in Blood. */
constexpr int64_t PAIRS_PER_CHUNK = 256;

/* The pairs that touch, for each chunk of pairs that may. Many small lists are faster than one, as
 * the system would have to provide the memory for a large one again in every step. */
using Touches = Array<Vector<BloodTouch, 0>>;

/* An object that cloth collides with. */
struct ClothCollider {
  Object *ob;
  CollisionModifierData *collmd;
  BVHTreeOverlap *overlap = nullptr;
  uint overlap_num = 0;
  Touches touches;
};

/* Calls `fn(overlap, num, r_touches, r_touches_num)` for chunks of the pairs in parallel. It returns
 * how many touch. */
template<typename Fn>
static Touches find_touches(const BVHTreeOverlap *overlap, const int64_t overlap_num, const Fn &fn)
{
  Touches touches((overlap_num + PAIRS_PER_CHUNK - 1) / PAIRS_PER_CHUNK);
  threading::parallel_for(touches.index_range(), 1, [&](const IndexRange range) {
    BloodTouch buffer[PAIRS_PER_CHUNK];
    for (const int64_t i : range) {
      const int64_t start = i * PAIRS_PER_CHUNK;
      const size_t num = size_t(std::min(PAIRS_PER_CHUNK, overlap_num - start));
      const uint64_t touches_num = fn(
          reinterpret_cast<const BloodOverlap *>(overlap) + start, num, buffer, num);
      touches[i].extend(buffer, int64_t(touches_num));
    }
  });
  return touches;
}

static bool is_any(const Touches &touches)
{
  return std::any_of(
      touches.begin(), touches.end(), [](const auto &chunk) { return !chunk.is_empty(); });
}

static Touches find_object_touches(ClothModifierData *clmd, const ClothCollider &collider)
{
  Cloth *cloth = clmd->clothObject;
  const CollisionModifierData *collmd = collider.collmd;
  const bool culling = collider.ob->pd->flag & PFIELD_CLOTH_USE_CULLING;
  const bool use_normal = collider.ob->pd->flag & PFIELD_CLOTH_USE_NORMAL;
  const float limit = clmd->coll_parms->epsilon + BLI_bvhtree_get_epsilon(collmd->bvhtree) +
                      ALMOST_ZERO;
  const BloodTri *other_tris = reinterpret_cast<const BloodTri *>(collmd->vert_tris);
  const BloodVec *xnew = vec3_ptr(collmd->current_xnew);
  const int num = collmd->mvert_num;

  return find_touches(
      collider.overlap,
      collider.overlap_num,
      [&](const BloodOverlap *overlap,
          const size_t pairs_num,
          BloodTouch *r_touches,
          const size_t touches_num) {
        if (clmd->hairdata) {
          return bld_collision_hair_pairs(
              verts_ptr(cloth),
              cloth->mvert_num,
              reinterpret_cast<const blender_collision_Edge *>(cloth->edges),
              cloth->primitive_num,
              vec3_ptr(collmd->current_x),
              num,
              xnew,
              num,
              other_tris,
              collmd->tri_num,
              overlap,
              pairs_num,
              limit,
              culling,
              use_normal,
              r_touches,
              touches_num);
        }
        return bld_collision_cloth_pairs(verts_ptr(cloth),
                                         cloth->mvert_num,
                                         reinterpret_cast<const BloodTri *>(cloth->vert_tris),
                                         cloth->primitive_num,
                                         xnew,
                                         num,
                                         other_tris,
                                         collmd->tri_num,
                                         overlap,
                                         pairs_num,
                                         limit,
                                         culling,
                                         use_normal,
                                         r_touches,
                                         touches_num);
      });
}

/* Vertices per task, for simple loops. */
constexpr int64_t VERTS_PER_TASK = 1024;

/** Moves the vertices by their impulses. Returns how many moved. */
static int apply_impulses(Cloth *cloth)
{
  std::atomic<int> num = 0;
  threading::parallel_for(IndexRange(cloth->mvert_num), VERTS_PER_TASK, [&](const IndexRange range) {
    num += bld_collision_apply_impulses(verts_ptr(cloth) + range.start(), size_t(range.size()));
  });
  return num;
}

/** Calculates the impulses of all \a touches with \a fn, and adds them to the vertices. The result doesn't
 * depend on the number of threads. Returns true if there are any. */
template<typename Fn>
static bool add_responses(Cloth *cloth, const Touches &touches, const Fn &fn)
{
  /* `MAX_PARTS` in Blood. */
  constexpr int max_parts = 32;
  constexpr int64_t pushes_per_chunk = PAIRS_PER_CHUNK * 6;
  /* Do this many chunks at a time, so that their impulses stay in the cache. */
  constexpr int64_t chunks_per_block = 128;

  const int64_t chunks_num = touches.size();
  const int64_t buffer_size = std::min(chunks_num, chunks_per_block);
  Array<blender_collision_Push, 0> pushes(buffer_size * pushes_per_chunk, NoInitialization());
  Array<blender_collision_Pushes, 0> chunks(buffer_size, blender_collision_Pushes{});

  /* Each range of vertices is for one thread. */
  uint32_t part_shift = 0;
  while ((int64_t(cloth->mvert_num - 1) >> part_shift) >= max_parts) {
    part_shift++;
  }
  const IndexRange parts(((cloth->mvert_num - 1) >> part_shift) + 1);

  bool found = false;
  for (int64_t block = 0; block < chunks_num; block += chunks_per_block) {
    const IndexRange block_chunks(std::min(chunks_per_block, chunks_num - block));
    threading::parallel_for(block_chunks, 1, [&](const IndexRange range) {
      for (const int64_t i : range) {
        fn(touches[block + i].as_span(),
           part_shift,
           pushes.data() + i * pushes_per_chunk,
           size_t(pushes_per_chunk),
           &chunks[i]);
      }
    });

    /* Skip empty impulses before the first real one. */
    int64_t first_chunk = 0;
    bool skip_in_first = false;
    if (!found) {
      while (first_chunk < block_chunks.size() && !chunks[first_chunk].found) {
        first_chunk++;
      }
      if (first_chunk == block_chunks.size()) {
        continue;
      }
      found = true;
      skip_in_first = true;
    }

    threading::parallel_for(parts, block_chunks.size() < 8 ? parts.size() : 1, [&](const IndexRange range) {
      for (const int64_t part : range) {
        const int64_t first_vert = part << part_shift;
        const int64_t verts_num = std::min(int64_t(1) << part_shift, cloth->mvert_num - first_vert);
        for (const int64_t i : block_chunks.drop_front(first_chunk)) {
          const blender_collision_Pushes &chunk = chunks[i];
          uint32_t start = chunk.starts[part];
          if (skip_in_first && i == first_chunk) {
            start += chunk.skips[part];
          }
          if (start != chunk.starts[part + 1]) {
            bld_collision_add_pushes(verts_ptr(cloth) + first_vert,
                                     size_t(verts_num),
                                     int(first_vert),
                                     pushes.data() + i * pushes_per_chunk + start,
                                     chunk.starts[part + 1] - start);
          }
        }
      }
    });
  }
  return found;
}

/* Moves the cloth away from the objects. Returns how many vertices moved. */
static int resolve_object_pairs(ClothModifierData *clmd,
                                const Span<ClothCollider> colliders,
                                const float dt)
{
  Cloth *cloth = clmd->clothObject;
  int ret = 0;
  for (int round = 0; round < 2; round++) {
    bool found = false;
    for (const ClothCollider &collider : colliders) {
      const CollisionModifierData *collmd = collider.collmd;
      if (!collmd->bvhtree) {
        continue;
      }
      blender_collision_Settings p = {};
      p.clamp = clmd->coll_parms->clamp * dt;
      p.time_multiplier = 1.0f / (clmd->sim_parms->dt * clmd->sim_parms->timescale);
      p.min_distance = (clmd->coll_parms->epsilon + BLI_bvhtree_get_epsilon(collmd->bvhtree)) *
                       (8.0f / 9.0f);
      p.friction = collider.ob->pd->pdef_cfrict;
      found |= add_responses(
          cloth,
          collider.touches,
          [&](const Span<BloodTouch> touches,
              const uint32_t part_shift,
              blender_collision_Push *r_pushes,
              const size_t pushes_num,
              blender_collision_Pushes *result) {
            bld_collision_response(
                &p,
                verts_ptr(cloth),
                cloth->mvert_num,
                vec3_ptr(collmd->current_v),
                collmd->mvert_num,
                touches.data(),
                size_t(touches.size()),
                clmd->hairdata != nullptr,
                part_shift,
                r_pushes,
                pushes_num,
                result);
          });
    }
    if (!found) {
      break;
    }
    ret += apply_impulses(cloth);
  }
  return ret;
}

/* Moves the cloth away from itself. Returns how many vertices moved, or nothing without contacts.
 */
static std::optional<int> self_collisions(ClothModifierData *clmd,
                                          const BVHTreeOverlap *overlap,
                                          const uint overlap_num,
                                          const float dt)
{
  Cloth *cloth = clmd->clothObject;
  const float epsilon = clmd->coll_parms->selfepsilon;
  const Touches touches = find_touches(
      overlap,
      overlap_num,
      [&](const BloodOverlap *overlap,
          const size_t pairs_num,
          BloodTouch *r_touches,
          const size_t touches_num) {
        return bld_collision_self_pairs(verts_ptr(cloth),
                                        cloth->mvert_num,
                                        reinterpret_cast<const BloodTri *>(cloth->vert_tris),
                                        cloth->primitive_num,
                                        overlap,
                                        pairs_num,
                                        epsilon * 2.0f + ALMOST_ZERO,
                                        r_touches,
                                        touches_num);
      });
  if (!is_any(touches)) {
    return std::nullopt;
  }

  blender_collision_Settings p = {};
  p.clamp = clmd->coll_parms->self_clamp * dt;
  p.time_multiplier = 1.0f / (clmd->sim_parms->dt * clmd->sim_parms->timescale);
  p.min_distance = (2.0f * epsilon) * (8.0f / 9.0f);
  p.friction = clmd->coll_parms->self_friction;
  int ret = 0;
  for (int round = 0; round < 2; round++) {
    const bool found = add_responses(
        cloth,
        touches,
        [&](const Span<BloodTouch> chunk,
            const uint32_t part_shift,
            blender_collision_Push *r_pushes,
            const size_t pushes_num,
            blender_collision_Pushes *result) {
          bld_collision_self_response(
              &p,
              verts_ptr(cloth),
              cloth->mvert_num,
              chunk.data(),
              size_t(chunk.size()),
              part_shift,
              r_pushes,
              pushes_num,
              result);
        });
    if (!found) {
      break;
    }
    ret += apply_impulses(cloth);
  }
  return ret;
}

int cloth_bvh_collision(
    Depsgraph *depsgraph, Object *ob, ClothModifierData *clmd, float step, float dt)
{
  Cloth *cloth = clmd->clothObject;
  if ((clmd->sim_parms->flags & CLOTH_SIMSETTINGS_FLAG_COLLOBJ) || cloth->bvhtree == nullptr) {
    return 0;
  }
  const bool use_objects = clmd->coll_parms->flags & CLOTH_COLLSETTINGS_FLAG_ENABLED;
  const bool use_self = clmd->coll_parms->flags & CLOTH_COLLSETTINGS_FLAG_SELF;

  /* The callbacks only read the cloth. */
  constexpr int overlap_flags = BVH_OVERLAP_USE_THREADING | BVH_OVERLAP_RETURN_PAIRS |
                                BVH_OVERLAP_ANY_THREAD;
  Vector<ClothCollider> colliders;
  if (use_objects) {
    update_cloth_tree(clmd, cloth->bvhtree);

    /* Enable self collision if this is a hair sim. */
    const bool is_hair = clmd->hairdata != nullptr;
    uint objects_num = 0;
    Object **objects = BKE_collision_objects_create(depsgraph,
                                                    is_hair ? nullptr : ob,
                                                    clmd->coll_parms->group,
                                                    &objects_num,
                                                    eModifierType_Collision);
    for (uint i = 0; objects && i < objects_num; i++) {
      ClothCollider collider;
      collider.ob = objects[i];
      collider.collmd = reinterpret_cast<CollisionModifierData *>(
          BKE_modifiers_findby_type(objects[i], eModifierType_Collision));
      if (collider.collmd->bvhtree) {
        /* Move object to position (step) in time. */
        collision_move_object(collider.collmd, step + dt, step, false);
        collider.overlap = BLI_bvhtree_overlap_ex(cloth->bvhtree,
                                                  collider.collmd->bvhtree,
                                                  &collider.overlap_num,
                                                  is_hair ? nullptr : cloth_bvh_obj_overlap_cb,
                                                  clmd,
                                                  0,
                                                  overlap_flags);
      }
      colliders.append(std::move(collider));
    }
    BKE_collision_objects_free(objects);
  }

  BVHTreeOverlap *overlap_self = nullptr;
  uint overlap_self_num = 0;
  if (use_self) {
    if (cloth->bvhselftree != cloth->bvhtree || !use_objects) {
      update_cloth_tree(clmd, cloth->bvhselftree);
    }
    overlap_self = BLI_bvhtree_overlap_ex(cloth->bvhselftree,
                                          cloth->bvhselftree,
                                          &overlap_self_num,
                                          cloth_bvh_self_overlap_cb,
                                          clmd,
                                          0,
                                          overlap_flags | BVH_OVERLAP_SELF);
  }

  int ret = 0;
  int rounds = 0;
  bool moved;
  do {
    moved = false;

    bool collided = false;
    for (ClothCollider &collider : colliders) {
      if (collider.overlap_num && collider.overlap) {
        collider.touches = find_object_touches(clmd, collider);
        collided |= is_any(collider.touches);
      }
    }
    if (collided) {
      ret += resolve_object_pairs(clmd, colliders, dt);
      moved |= ret != 0;
    }

    if (overlap_self_num && overlap_self) {
      if (const std::optional<int> num = self_collisions(clmd, overlap_self, overlap_self_num, dt))
      {
        ret += *num;
        /* This includes the earlier rounds. */
        moved |= ret != 0;
      }
    }

    /* Apply all collision resolution. */
    if (moved) {
      const bool keep_pinned = clmd->sim_parms->vgroup_mass > 0;
      threading::parallel_for(
          IndexRange(cloth->mvert_num), VERTS_PER_TASK, [&](const IndexRange range) {
            bld_collision_move_verts(
                verts_ptr(cloth) + range.start(), size_t(range.size()), keep_pinned);
          });
    }

    rounds++;
  } while (moved && (clmd->coll_parms->loop_count > rounds));

  for (ClothCollider &collider : colliders) {
    MEM_SAFE_DELETE(collider.overlap);
  }
  MEM_SAFE_DELETE(overlap_self);

  return std::min(ret, 1);
}

void collision_get_collider_velocity(float vel_old[3],
                                     float vel_new[3],
                                     CollisionModifierData *collmd,
                                     CollPair *collpair)
{
  const BloodVec velocity = bld_collision_collider_velocity(
      reinterpret_cast<const BloodPair *>(collpair),
      vec3_ptr(collmd->current_x),
      collmd->mvert_num,
      vec3_ptr(collmd->current_v),
      collmd->mvert_num);
  copy_v3_v3(vel_new, &velocity.x);
  /* XXX assume constant velocity of the collider for now. */
  copy_v3_v3(vel_old, vel_new);
}

}  // namespace blender
