/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_mapping.blood`. Allocates the maps. */

#include <cstdio>
#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"

#include "BKE_customdata.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BLI_memarena.hh"

#include "blender_blood.h"

namespace blender {
using BloodGroup = blender_mesh_mapping_Group;
static_assert(sizeof(MeshElemMap) == sizeof(BloodGroup));

/* The offsets can be null when there are no items, but there is always one of them. */
static const int *offsets_ptr(const OffsetIndices<int> offsets)
{
  static const int zero = 0;
  return offsets.data().data() ? offsets.data().data() : &zero;
}

static const uint8_t *ptr(const Span<bool> v)
{
  return reinterpret_cast<const uint8_t *>(v.data());
}

/* -------------------------------------------------------------------- */
/* Mesh connectivity mapping. */

void BKE_mesh_vert_corner_tri_map_create(MeshElemMap **r_map,
                                         int **r_mem,
                                         const int totvert,
                                         const int3 *corner_tris,
                                         const int tris_num,
                                         const int *corner_verts,
                                         const int corners_num)
{
  *r_map = MEM_new_array_zeroed<MeshElemMap>(size_t(totvert), __func__);
  *r_mem = MEM_new_array_uninitialized<int>(size_t(tris_num) * 3, __func__);
  bld_mesh_mapping_vert_tris(reinterpret_cast<const int *>(corner_tris),
                             size_t(tris_num) * 3,
                             corner_verts,
                             corners_num,
                             reinterpret_cast<BloodGroup *>(*r_map),
                             totvert,
                             uint64_t(*r_mem));
}

void BKE_mesh_origindex_map_create(MeshElemMap **r_map,
                                   int **r_mem,
                                   const int totsource,
                                   const int *final_origindex,
                                   const int totfinal)
{
  static_assert(ORIGINDEX_NONE == -1);
  *r_map = MEM_new_array_zeroed<MeshElemMap>(size_t(totsource), __func__);
  *r_mem = MEM_new_array_uninitialized<int>(size_t(totfinal), __func__);
  bld_mesh_mapping_origindex(final_origindex,
                             totfinal,
                             reinterpret_cast<BloodGroup *>(*r_map),
                             totsource,
                             uint64_t(*r_mem));
}

void BKE_mesh_origindex_map_create_corner_tri(MeshElemMap **r_map,
                                              int **r_mem,
                                              const OffsetIndices<int> faces,
                                              const int *corner_tri_faces,
                                              const int corner_tris_num)
{
  *r_map = MEM_new_array_zeroed<MeshElemMap>(size_t(faces.size()), __func__);
  *r_mem = MEM_new_array_uninitialized<int>(size_t(corner_tris_num), __func__);
  bld_mesh_mapping_face_tris(offsets_ptr(faces),
                             faces.data().size(),
                             corner_tri_faces,
                             corner_tris_num,
                             reinterpret_cast<BloodGroup *>(*r_map),
                             faces.size(),
                             uint64_t(*r_mem));
}

namespace bke::mesh {

int calc_uv_verts(const OffsetIndices<int> faces,
                  const Span<int> corner_verts,
                  const GroupedSpan<int> vert_to_corner,
                  const Span<float2> uv_map,
                  const bool use_winding,
                  MutableSpan<int> r_corner_uv_verts)
{
  BLI_assert(uv_map.size() == corner_verts.size());
  BLI_assert(r_corner_uv_verts.size() == corner_verts.size());
  BLI_assert(vert_to_corner.offsets.total_size() == corner_verts.size());
  const blender_mesh_mapping_Vec2 *uvs = reinterpret_cast<const blender_mesh_mapping_Vec2 *>(
      uv_map.data());
  Array<uint8_t> corner_winding;
  if (use_winding) {
    corner_winding.reinitialize(faces.total_size());
    threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
      bld_mesh_mapping_uv_winding(offsets_ptr(faces),
                                  faces.data().size(),
                                  uvs,
                                  uv_map.size(),
                                  range.start(),
                                  range.one_after_last(),
                                  corner_winding.data());
    });
  }

  /* Group the corners of each vertex separately. */
  Array<int> uv_vert_offsets(vert_to_corner.size() + 1);
  threading::parallel_for(
      vert_to_corner.index_range(),
      1024,
      [&](const IndexRange range) {
        bld_mesh_mapping_uv_verts(offsets_ptr(vert_to_corner.offsets),
                                  vert_to_corner.offsets.data().size(),
                                  vert_to_corner.data.data(),
                                  vert_to_corner.data.size(),
                                  uvs,
                                  uv_map.size(),
                                  corner_winding.data(),
                                  corner_winding.size(),
                                  range.start(),
                                  r_corner_uv_verts.data(),
                                  uv_vert_offsets.data() + range.start(),
                                  range.size());
      },
      threading::accumulated_task_sizes(
          [&](const IndexRange range) { return vert_to_corner.offsets[range].size(); }));
  const OffsetIndices<int> uv_verts_by_vert = offset_indices::accumulate_counts_to_offsets(
      uv_vert_offsets);

  /* Turn the indices local to each vertex into indices for the whole mesh. */
  threading::parallel_for(corner_verts.index_range(), 4096, [&](const IndexRange range) {
    for (const int64_t corner : range) {
      r_corner_uv_verts[corner] += int(uv_verts_by_vert[corner_verts[corner]].start());
    }
  });
  return uv_verts_by_vert.total_size();
}

static Array<int> create_reverse_offsets(const Span<int> indices, const int items_num)
{
  Array<int> offsets(items_num + 1, 0);
  offset_indices::build_reverse_offsets(indices, offsets);
  return offsets;
}

RankedBitSpan build_corner_to_face_map(const OffsetIndices<int> faces,
                                       LinearAllocator<> &allocator)
{
  return RankedBitSpan::from_group_ends(faces, allocator);
}

GroupedSpan<int> build_vert_to_edge_map(const Span<int2> edges,
                                        const int verts_num,
                                        Array<int> &r_offsets,
                                        Array<int> &r_indices)
{
  const Span<int> edge_verts = edges.cast<int>();
  r_offsets = create_reverse_offsets(edge_verts, verts_num);
  const OffsetIndices<int> offsets(r_offsets);
  r_indices.reinitialize(offsets.total_size());

  /* Group edges by vertex. Each edge stores two vertices consecutively, so the edge index for a
   * position in #edge_verts is that position divided by two. */
  offset_indices::reverse_indices_in_groups(edge_verts, offsets, r_indices, 2);
  return {offsets, r_indices};
}

void build_vert_to_face_indices(const OffsetIndices<int> faces,
                                const Span<int> corner_verts,
                                const OffsetIndices<int> offsets,
                                MutableSpan<int> face_indices)
{
  offset_indices::reverse_indices_in_groups(corner_verts, offsets, face_indices, faces);
}

GroupedSpan<int> build_vert_to_face_map(const OffsetIndices<int> faces,
                                        const Span<int> corner_verts,
                                        const int verts_num,
                                        Array<int> &r_offsets,
                                        Array<int> &r_indices)
{
  r_offsets = create_reverse_offsets(corner_verts, verts_num);
  r_indices.reinitialize(r_offsets.last());
  build_vert_to_face_indices(faces, corner_verts, OffsetIndices<int>(r_offsets), r_indices);
  return {OffsetIndices<int>(r_offsets), r_indices};
}

Array<int> build_vert_to_corner_indices(const Span<int> corner_verts,
                                        const OffsetIndices<int> offsets)
{
  Array<int> results(offsets.total_size());
  offset_indices::reverse_indices_in_groups(corner_verts, offsets, results);
  return results;
}

GroupedSpan<int> build_vert_to_corner_map(const Span<int> corner_verts,
                                          const int verts_num,
                                          Array<int> &r_offsets,
                                          Array<int> &r_indices)
{
  return offset_indices::build_groups_from_indices(corner_verts, verts_num, r_offsets, r_indices);
}

GroupedSpan<int> build_edge_to_corner_map(const Span<int> corner_edges,
                                          const int edges_num,
                                          Array<int> &r_offsets,
                                          Array<int> &r_indices)
{
  return offset_indices::build_groups_from_indices(corner_edges, edges_num, r_offsets, r_indices);
}

GroupedSpan<int> build_edge_to_face_map(const OffsetIndices<int> faces,
                                        const Span<int> corner_edges,
                                        const int edges_num,
                                        Array<int> &r_offsets,
                                        Array<int> &r_indices)
{
  r_offsets = create_reverse_offsets(corner_edges, edges_num);
  r_indices.reinitialize(r_offsets.last());
  offset_indices::reverse_indices_in_groups(
      corner_edges, OffsetIndices<int>(r_offsets), r_indices, faces);
  return {OffsetIndices<int>(r_offsets), r_indices};
}

}  // namespace bke::mesh

/* -------------------------------------------------------------------- */
/* Islands of faces. */

static int *mesh_calc_smoothgroups(const int edges_num,
                                   const int verts_num,
                                   const OffsetIndices<int> faces,
                                   const Span<int> corner_edges,
                                   const Span<int> corner_verts,
                                   const Span<bool> sharp_edges,
                                   const Span<bool> sharp_faces,
                                   int *r_totgroup,
                                   const bool use_bitflags,
                                   const bool use_boundary_vertices_for_bitflags)
{
  *r_totgroup = 0;
  if (faces.is_empty()) {
    return nullptr;
  }

  Array<int> edge_offsets, edge_indices, vert_offsets, vert_indices;
  bke::mesh::build_edge_to_face_map(faces, corner_edges, edges_num, edge_offsets, edge_indices);
  blender_mesh_mapping_IslandOptions options = {};
  options.use_bits = use_bitflags;
  options.use_verts = use_bitflags && use_boundary_vertices_for_bitflags;
  if (options.use_verts) {
    bke::mesh::build_vert_to_face_map(faces, corner_verts, verts_num, vert_offsets, vert_indices);
  }

  int *face_groups = MEM_new_array_zeroed<int>(size_t(faces.size()), __func__);
  const blender_mesh_mapping_IslandResult result = bld_mesh_mapping_islands(
      &options,
      offsets_ptr(faces),
      faces.data().size(),
      corner_verts.data(),
      corner_verts.size(),
      corner_edges.data(),
      corner_edges.size(),
      edge_offsets.data(),
      edge_offsets.size(),
      edge_indices.data(),
      edge_indices.size(),
      vert_offsets.data(),
      vert_offsets.size(),
      vert_indices.data(),
      vert_indices.size(),
      ptr(sharp_edges),
      sharp_edges.size(),
      ptr(sharp_faces),
      sharp_faces.size(),
      reinterpret_cast<uint32_t *>(face_groups),
      faces.size(),
      nullptr,
      0);
  for (int i = 0; i < result.overflow_num; i++) {
    printf(
        "Warning, could not find an available id for current smooth group, faces will me "
        "marked "
        "as out of any smooth group...\n");
  }
  *r_totgroup = result.groups_num;
  return face_groups;
}

int *BKE_mesh_calc_smoothgroups(int edges_num,
                                const OffsetIndices<int> faces,
                                const Span<int> corner_edges,
                                const Span<bool> sharp_edges,
                                const Span<bool> sharp_faces,
                                int *r_totgroup)
{
  return mesh_calc_smoothgroups(
      edges_num, 0, faces, corner_edges, {}, sharp_edges, sharp_faces, r_totgroup, false, false);
}

int *BKE_mesh_calc_smoothgroups_bitflags(int edges_num,
                                         int verts_num,
                                         const OffsetIndices<int> faces,
                                         const Span<int> corner_edges,
                                         const Span<int> corner_verts,
                                         const Span<bool> sharp_edges,
                                         const Span<bool> sharp_faces,
                                         const bool use_boundary_vertices_for_bitflags,
                                         int *r_totgroup)
{
  return mesh_calc_smoothgroups(edges_num,
                                verts_num,
                                faces,
                                corner_edges,
                                corner_verts,
                                sharp_edges,
                                sharp_faces,
                                r_totgroup,
                                true,
                                use_boundary_vertices_for_bitflags);
}

#define MISLAND_DEFAULT_BUFSIZE 64

void BKE_mesh_loop_islands_init(MeshIslandStore *island_store,
                                const short item_type,
                                const int items_num,
                                const short island_type,
                                const short innercut_type)
{
  MemArena *mem = island_store->mem;

  if (mem == nullptr) {
    mem = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
    island_store->mem = mem;
  }
  /* else memarena should be cleared */

  BLI_assert(
      ELEM(item_type, MISLAND_TYPE_VERT, MISLAND_TYPE_EDGE, MISLAND_TYPE_POLY, MISLAND_TYPE_LOOP));
  BLI_assert(ELEM(
      island_type, MISLAND_TYPE_VERT, MISLAND_TYPE_EDGE, MISLAND_TYPE_POLY, MISLAND_TYPE_LOOP));

  island_store->item_type = item_type;
  island_store->items_to_islands_num = items_num;
  island_store->items_to_islands = static_cast<int *>(
      BLI_memarena_alloc(mem, sizeof(*island_store->items_to_islands) * size_t(items_num)));

  island_store->island_type = island_type;
  island_store->islands_num_alloc = MISLAND_DEFAULT_BUFSIZE;
  island_store->islands = static_cast<MeshElemMap **>(
      BLI_memarena_alloc(mem, sizeof(*island_store->islands) * island_store->islands_num_alloc));

  island_store->innercut_type = innercut_type;
  island_store->innercuts = static_cast<MeshElemMap **>(
      BLI_memarena_alloc(mem, sizeof(*island_store->innercuts) * island_store->islands_num_alloc));
}

void BKE_mesh_loop_islands_clear(MeshIslandStore *island_store)
{
  island_store->item_type = MISLAND_TYPE_NONE;
  island_store->items_to_islands_num = 0;
  island_store->items_to_islands = nullptr;

  island_store->island_type = MISLAND_TYPE_NONE;
  island_store->islands_num = 0;
  island_store->islands = nullptr;

  island_store->innercut_type = MISLAND_TYPE_NONE;
  island_store->innercuts = nullptr;

  if (island_store->mem) {
    BLI_memarena_clear(island_store->mem);
  }

  island_store->islands_num_alloc = 0;
}

void BKE_mesh_loop_islands_free(MeshIslandStore *island_store)
{
  if (island_store->mem) {
    BLI_memarena_free(island_store->mem);
    island_store->mem = nullptr;
  }
}

void BKE_mesh_loop_islands_add(MeshIslandStore *island_store,
                               const int item_num,
                               const int *items_indices,
                               const int num_island_items,
                               int *island_item_indices,
                               const int num_innercut_items,
                               int *innercut_item_indices)
{
  MemArena *mem = island_store->mem;

  MeshElemMap *isld, *innrcut;
  const int curr_island_idx = island_store->islands_num++;
  const size_t curr_num_islands = size_t(island_store->islands_num);
  int i = item_num;

  while (i--) {
    island_store->items_to_islands[items_indices[i]] = curr_island_idx;
  }

  if (curr_num_islands > island_store->islands_num_alloc) [[unlikely]] {
    MeshElemMap **islds, **innrcuts;

    island_store->islands_num_alloc *= 2;
    islds = static_cast<MeshElemMap **>(
        BLI_memarena_alloc(mem, sizeof(*islds) * island_store->islands_num_alloc));
    memcpy(islds, island_store->islands, sizeof(*islds) * (curr_num_islands - 1));
    island_store->islands = islds;

    innrcuts = static_cast<MeshElemMap **>(
        BLI_memarena_alloc(mem, sizeof(*innrcuts) * island_store->islands_num_alloc));
    memcpy(innrcuts, island_store->innercuts, sizeof(*innrcuts) * (curr_num_islands - 1));
    island_store->innercuts = innrcuts;
  }

  island_store->islands[curr_island_idx] = isld = static_cast<MeshElemMap *>(
      BLI_memarena_alloc(mem, sizeof(*isld)));
  isld->count = num_island_items;
  isld->indices = static_cast<int *>(
      BLI_memarena_alloc(mem, sizeof(*isld->indices) * size_t(num_island_items)));
  memcpy(isld->indices, island_item_indices, sizeof(*isld->indices) * size_t(num_island_items));

  island_store->innercuts[curr_island_idx] = innrcut = static_cast<MeshElemMap *>(
      BLI_memarena_alloc(mem, sizeof(*innrcut)));
  innrcut->count = num_innercut_items;
  innrcut->indices = static_cast<int *>(
      BLI_memarena_alloc(mem, sizeof(*innrcut->indices) * size_t(num_innercut_items)));
  if (num_innercut_items) {
    memcpy(innrcut->indices,
           innercut_item_indices,
           sizeof(*innrcut->indices) * size_t(num_innercut_items));
  }
}
static bool mesh_calc_islands_loop_face_uv(const int totedge,
                                           const Span<bool> uv_seams,
                                           const OffsetIndices<int> faces,
                                           const Span<int> corner_edges,
                                           MeshIslandStore *r_island_store)
{
  BKE_mesh_loop_islands_clear(r_island_store);
  BKE_mesh_loop_islands_init(r_island_store,
                             MISLAND_TYPE_LOOP,
                             int(corner_edges.size()),
                             MISLAND_TYPE_POLY,
                             MISLAND_TYPE_EDGE);
  if (faces.is_empty()) {
    return false;
  }

  Array<int> edge_offsets, edge_indices;
  bke::mesh::build_edge_to_face_map(faces, corner_edges, totedge, edge_offsets, edge_indices);

  /* TODO: I'm not sure edge seam flag is enough to define UV islands?
   *       Maybe we should also consider UV-maps values
   *       themselves (i.e. different UV-edges for a same mesh-edge => boundary edge too?).
   *       Would make things much more complex though,
   *       and each UVMap would then need its own mesh mapping, not sure we want that at all!
   */
  blender_mesh_mapping_IslandOptions options = {};
  options.use_seams = true;
  Array<uint32_t> groups(faces.size(), 0);
  Array<uint8_t> boundaries(totedge, 0);
  const int islands_num = bld_mesh_mapping_islands(&options,
                                                   offsets_ptr(faces),
                                                   faces.data().size(),
                                                   nullptr,
                                                   0,
                                                   corner_edges.data(),
                                                   corner_edges.size(),
                                                   edge_offsets.data(),
                                                   edge_offsets.size(),
                                                   edge_indices.data(),
                                                   edge_indices.size(),
                                                   nullptr,
                                                   0,
                                                   nullptr,
                                                   0,
                                                   ptr(uv_seams),
                                                   uv_seams.size(),
                                                   nullptr,
                                                   0,
                                                   groups.data(),
                                                   groups.size(),
                                                   boundaries.data(),
                                                   boundaries.size())
                              .groups_num;

  Array<int> island_faces(faces.size());
  Array<int> island_corners(corner_edges.size());
  Array<int> island_cuts(corner_edges.size());
  Array<blender_mesh_mapping_IslandEnd> ends(islands_num);
  bld_mesh_mapping_list_islands(offsets_ptr(faces),
                                faces.data().size(),
                                corner_edges.data(),
                                corner_edges.size(),
                                groups.data(),
                                groups.size(),
                                boundaries.data(),
                                boundaries.size(),
                                island_faces.data(),
                                island_faces.size(),
                                island_corners.data(),
                                island_corners.size(),
                                island_cuts.data(),
                                island_cuts.size(),
                                ends.data(),
                                ends.size());
  blender_mesh_mapping_IslandEnd start = {};
  for (const blender_mesh_mapping_IslandEnd &end : ends) {
    BKE_mesh_loop_islands_add(r_island_store,
                              end.corners - start.corners,
                              island_corners.data() + start.corners,
                              end.faces - start.faces,
                              island_faces.data() + start.faces,
                              end.cuts - start.cuts,
                              island_cuts.data() + start.cuts);
    start = end;
  }
  return true;
}

bool BKE_mesh_calc_islands_loop_face_edgeseam(const Span<float3> vert_positions,
                                              const Span<int2> edges,
                                              const Span<bool> uv_seams,
                                              const OffsetIndices<int> faces,
                                              const Span<int> /*corner_verts*/,
                                              const Span<int> corner_edges,
                                              MeshIslandStore *r_island_store)
{
  UNUSED_VARS(vert_positions);
  return mesh_calc_islands_loop_face_uv(
      int(edges.size()), uv_seams, faces, corner_edges, r_island_store);
}

}  // namespace blender
