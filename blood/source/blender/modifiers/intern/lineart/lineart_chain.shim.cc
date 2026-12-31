/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `lineart_chain.blood`. */

#include "BLI_listbase.hh"
#include "BLI_map.hh"

#include "MOD_lineart.hh"

#include "lineart_intern.hh"

#include "../mod_math.hh"

namespace blender {

/* Blood reads these by address, so they are not in the generated header. If one of these fails,
 * update the struct in `lineart_chain.blood` too. */

#define CHECK_OFFSET(type, member, offset) static_assert(offsetof(type, member) == offset)

static_assert(sizeof(LineartVert) == 64);
CHECK_OFFSET(LineartVert, gloc, 0);
CHECK_OFFSET(LineartVert, fbcoord, 24);
CHECK_OFFSET(LineartVert, index, 56);

static_assert(sizeof(LineartEdge) == 80);
CHECK_OFFSET(LineartEdge, v1, 0);
CHECK_OFFSET(LineartEdge, v2, 8);
CHECK_OFFSET(LineartEdge, t1, 16);
CHECK_OFFSET(LineartEdge, t2, 24);
CHECK_OFFSET(LineartEdge, segments, 32);
CHECK_OFFSET(LineartEdge, min_occ, 48);
CHECK_OFFSET(LineartEdge, flags, 50);
CHECK_OFFSET(LineartEdge, intersection_mask, 52);
CHECK_OFFSET(LineartEdge, edge_identifier, 56);
CHECK_OFFSET(LineartEdge, target_reference, 64);
CHECK_OFFSET(LineartEdge, object_ref, 72);

static_assert(sizeof(LineartEdgeSegment) == 32);
CHECK_OFFSET(LineartEdgeSegment, ratio, 16);
CHECK_OFFSET(LineartEdgeSegment, occlusion, 24);
CHECK_OFFSET(LineartEdgeSegment, material_mask_bits, 25);
CHECK_OFFSET(LineartEdgeSegment, shadow_mask_bits, 28);

static_assert(sizeof(LineartEdgeChain) == 80);
CHECK_OFFSET(LineartEdgeChain, chain, 16);
CHECK_OFFSET(LineartEdgeChain, length, 32);
CHECK_OFFSET(LineartEdgeChain, picked, 36);
CHECK_OFFSET(LineartEdgeChain, level, 37);
CHECK_OFFSET(LineartEdgeChain, type, 40);
CHECK_OFFSET(LineartEdgeChain, loop_id, 44);
CHECK_OFFSET(LineartEdgeChain, material_mask_bits, 48);
CHECK_OFFSET(LineartEdgeChain, intersection_mask, 49);
CHECK_OFFSET(LineartEdgeChain, shadow_mask_bits, 52);
CHECK_OFFSET(LineartEdgeChain, index_offset, 56);
CHECK_OFFSET(LineartEdgeChain, object_ref, 64);
CHECK_OFFSET(LineartEdgeChain, silhouette_backdrop, 72);

static_assert(sizeof(LineartEdgeChainItem) == 80);
CHECK_OFFSET(LineartEdgeChainItem, pos, 16);
CHECK_OFFSET(LineartEdgeChainItem, gpos, 32);
CHECK_OFFSET(LineartEdgeChainItem, normal, 44);
CHECK_OFFSET(LineartEdgeChainItem, line_type, 56);
CHECK_OFFSET(LineartEdgeChainItem, occlusion, 58);
CHECK_OFFSET(LineartEdgeChainItem, material_mask_bits, 59);
CHECK_OFFSET(LineartEdgeChainItem, intersection_mask, 60);
CHECK_OFFSET(LineartEdgeChainItem, shadow_mask_bits, 64);
CHECK_OFFSET(LineartEdgeChainItem, index, 72);

static_assert(sizeof(LineartChainRegisterEntry) == 40);
CHECK_OFFSET(LineartChainRegisterEntry, ec, 16);
CHECK_OFFSET(LineartChainRegisterEntry, eci, 24);
CHECK_OFFSET(LineartChainRegisterEntry, picked, 32);
CHECK_OFFSET(LineartChainRegisterEntry, is_left, 33);

static_assert(sizeof(LineartBoundingArea) == 168);
CHECK_OFFSET(LineartBoundingArea, l, 0);
CHECK_OFFSET(LineartBoundingArea, r, 8);
CHECK_OFFSET(LineartBoundingArea, u, 16);
CHECK_OFFSET(LineartBoundingArea, b, 24);
CHECK_OFFSET(LineartBoundingArea, cx, 32);
CHECK_OFFSET(LineartBoundingArea, cy, 40);
CHECK_OFFSET(LineartBoundingArea, child, 48);
CHECK_OFFSET(LineartBoundingArea, lp, 56);
CHECK_OFFSET(LineartBoundingArea, rp, 72);
CHECK_OFFSET(LineartBoundingArea, up, 88);
CHECK_OFFSET(LineartBoundingArea, bp, 104);
CHECK_OFFSET(LineartBoundingArea, line_count, 124);
CHECK_OFFSET(LineartBoundingArea, linked_lines, 144);
CHECK_OFFSET(LineartBoundingArea, linked_chains, 152);

CHECK_OFFSET(LineartTriangle, gn, 24);
CHECK_OFFSET(LineartStaticMemPool, pools, 0);
CHECK_OFFSET(LineartStaticMemPoolNode, size, 16);
CHECK_OFFSET(LineartStaticMemPoolNode, used_byte, 24);
CHECK_OFFSET(LinkData, data, 16);
static_assert(sizeof(ListBase) == 16);

#undef CHECK_OFFSET

static uint64_t acquire_chain_memory(const uint64_t ld, const uint64_t size)
{
  return uint64_t(
      lineart_mem_acquire(reinterpret_cast<LineartData *>(ld)->chain_data_pool, size));
}

static blender_lineart_chain_Data blood_data(LineartData *ld)
{
  blender_lineart_chain_Data data = {};
  data.ld = uint64_t(ld);
  data.chains = uint64_t(&ld->chains);
  data.edges = uint64_t(ld->pending_edges.array);
  data.edges_num = ld->pending_edges.next;
  data.max_occlusion_level = ld->conf.max_occlusion_level;
  data.chaining_threshold = ld->conf.chaining_image_threshold;
  data.preserve_details = ld->conf.chain_preserve_details;
  data.fuzzy_everything = ld->conf.fuzzy_everything;
  data.fuzzy_intersections = ld->conf.fuzzy_intersections;
  data.use_loose_edge_chain = ld->conf.use_loose_edge_chain;
  data.use_geometry_space_chain = ld->conf.use_geometry_space_chain;
  data.pool = uint64_t(ld->chain_data_pool);
  data.acquire = uint64_t(acquire_chain_memory);
  data.areas = uint64_t(ld->qtree.initials);
  data.area_width = ld->qtree.tile_width;
  data.area_height = ld->qtree.tile_height;
  data.areas_x = ld->qtree.count_x;
  data.areas_y = ld->qtree.count_y;
  return data;
}

void MOD_lineart_chain_feature_lines(LineartData *ld)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_feature_lines(&data);
}

void MOD_lineart_chain_split_for_fixed_occlusion(LineartData *ld)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_split_occlusion(&data);
}

void MOD_lineart_chain_connect(LineartData *ld)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_connect(&data);
}

float MOD_lineart_chain_compute_length(LineartEdgeChain *ec)
{
  const blender_lineart_chain_List items = {uint64_t(ec->chain.first()),
                                            uint64_t(ec->chain.last())};
  return bld_lineart_chain_length(&items);
}

void MOD_lineart_chain_discard_unused(LineartData *ld,
                                      const float threshold,
                                      uint8_t max_occlusion)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_discard_unused(&data, threshold, max_occlusion);
}

void MOD_lineart_smooth_chains(LineartData *ld, float tolerance)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_smooth(&data, tolerance);
}

void MOD_lineart_chain_clip_at_border(LineartData *ld)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_clip_at_border(&data);
}

void MOD_lineart_chain_split_angle(LineartData *ld, float angle_threshold_rad)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  bld_lineart_chain_split_angle(&data, angle_threshold_rad);
}

void MOD_lineart_chain_offset_towards_camera(LineartData *ld, float dist, bool use_custom_camera)
{
  const blender_lineart_chain_Data data = blood_data(ld);
  const float3 camera(use_custom_camera ? ld->conf.camera_pos : ld->conf.active_camera_pos);
  const float3 view(ld->conf.view_vector);
  bld_lineart_chain_offset_towards_camera(&data,
                                          dist,
                                          blood_v3(&camera),
                                          blood_v3(&view),
                                          ld->conf.near_clip,
                                          ld->conf.cam_is_persp);
}

int MOD_lineart_chain_count(const LineartEdgeChain *ec)
{
  return ec->chain.count();
}

void MOD_lineart_chain_clear_picked_flag(LineartCache *lc)
{
  if (lc == nullptr) {
    return;
  }
  for (LineartEdgeChain &ec : lc->chains) {
    ec.picked = 0;
  }
}

void MOD_lineart_finalize_chains(LineartData *ld)
{
  Map<const void *, LineartElementLinkNode *> vertex_eln_by_object;
  for (LineartElementLinkNode &eln : ld->geom.vertex_buffer_pointers) {
    /* Keep the first one in case of duplicates. */
    vertex_eln_by_object.add(eln.object_ref, &eln);
  }

  for (LineartEdgeChain &ec : ld->chains) {
    if (ELEM(ec.type,
             MOD_LINEART_EDGE_FLAG_INTERSECTION,
             MOD_LINEART_EDGE_FLAG_PROJECTED_SHADOW,
             MOD_LINEART_EDGE_FLAG_LIGHT_CONTOUR))
    {
      continue;
    }
    LineartElementLinkNode *eln = vertex_eln_by_object.lookup_default(ec.object_ref, nullptr);
    BLI_assert(eln != nullptr);
    if (eln) [[likely]] {
      for (LineartEdgeChainItem &eci : ec.chain) {
        if (eci.index > eln->global_index_offset) {
          eci.index -= eln->global_index_offset;
        }
      }
    }
  }
}

void MOD_lineart_chain_find_silhouette_backdrop_objects(LineartData *ld)
{
  const Map<uint32_t, LineartElementLinkNode *> eln_by_obindex = lineart_eln_map_by_obindex(
      &ld->geom.line_buffer_pointers);
  for (LineartEdgeChain &ec : ld->chains) {
    if (ec.type == MOD_LINEART_EDGE_FLAG_CONTOUR &&
        ec.shadow_mask_bits & LRT_SHADOW_SILHOUETTE_ERASED_GROUP)
    {
      uint32_t target = ec.shadow_mask_bits & LRT_OBINDEX_HIGHER;
      LineartElementLinkNode *eln = eln_by_obindex.lookup_default(target, nullptr);
      if (!eln) {
        continue;
      }
      ec.silhouette_backdrop = static_cast<Object *>(eln->object_ref);
    }
  }
}

}  // namespace blender
