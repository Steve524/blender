/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `pbvh_uv_islands.blood`: the containers that `pbvh_pixels.cc` uses, and the threads.
 * An island only gets what is needed to read its triangles. Its borders, `uv_vert_lookup` and the
 * lists in vertices and edges stay empty, because Blood has its own while it builds the island. */

#include <atomic>
#include <iostream>
#include <sstream>

#include "BLI_array.hh"
#include "BLI_atomic_disjoint_set.hh"
#include "BLI_math_base_c.hh"
#include "BLI_task.hh"

#include "PRF_profile.hh"

#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "pbvh_uv_islands.hh"

#include "blender_blood.h"

namespace blender::bke::pbvh::uv_islands {

using BloodV2 = blender_geom_V2;
using BloodTile = blender_pbvh_uv_islands_Tile;

static_assert(sizeof(BloodV2) == sizeof(float2));

/* The same as in Blood. */
constexpr uint8_t EDGE_SEAM = 1;
constexpr uint8_t EDGE_JOINED = 2;

/* These are only used in a callback, so they are not in the header. */
struct BloodVert {
  int vert;
  float2 uv;
  int first, last, next, flags;
};
struct BloodEdge {
  int verts[2];
  int first, last, is_border;
};
struct BloodPrimitive {
  int tri;
  int edges[3];
};

template<typename T> static size_t len(const Span<T> span)
{
  return size_t(span.size());
}

static const int32_t (*as_tris(const Span<int3> tris))[3]
{
  return reinterpret_cast<const int32_t (*)[3]>(tris.data());
}

static const BloodV2 *as_blood(const Span<float2> span)
{
  return reinterpret_cast<const BloodV2 *>(span.data());
}

/* Blood reads and writes `bool` as bytes, it would check all of them on each call otherwise. */
static const uint8_t *as_bytes(const Span<bool> span)
{
  return reinterpret_cast<const uint8_t *>(span.data());
}

static uint8_t *as_bytes(const MutableSpan<bool> span)
{
  return reinterpret_cast<uint8_t *>(span.data());
}

/* -------------------------------------------------------------------- */
/** \name MeshData
 * \{ */

static void mesh_data_init_topology(MeshData &mesh_data)
{
  mesh_data.edge_to_face_map = mesh::build_edge_to_face_map(mesh_data.faces,
                                                            mesh_data.corner_edges,
                                                            mesh_data.mesh_edges.size(),
                                                            mesh_data.edge_to_face_offsets,
                                                            mesh_data.edge_to_face_indices);
}

static int mesh_data_init_primitive_uv_island_ids(MeshData &mesh_data)
{
  const int64_t primitives_num = mesh_data.corner_tris.size();
  mesh_data.uv_island_ids.reinitialize(primitives_num);
  mesh_data.uv_edge_is_border = Array<bool>(mesh_data.mesh_edges.size(), false);

  AtomicDisjointSet disjoint_set(primitives_num);

  /* Triangles of the same face are always connected. */
  threading::parallel_for(mesh_data.faces.index_range(), 1024, [&](const IndexRange range) {
    for (const int face : range) {
      const IndexRange tris = mesh::face_triangles_range(mesh_data.faces, int(face));
      for (const int tri : tris.drop_front(1)) {
        disjoint_set.join(tris.first(), tri);
      }
    }
  });

  const Span<int> face_offsets = mesh_data.faces.data();
  const Span<int> edge_face_offsets = mesh_data.edge_to_face_offsets;
  const Span<int> edge_faces = mesh_data.edge_to_face_indices;
  threading::parallel_for(mesh_data.mesh_edges.index_range(), 1024, [&](const IndexRange range) {
    Array<uint8_t, 1024> kinds(range.size());
    bld_pbvh_uv_islands_edge_kinds(size_t(range.start()),
                                   face_offsets.data(),
                                   len(face_offsets),
                                   mesh_data.corner_verts.data(),
                                   len(mesh_data.corner_verts),
                                   mesh_data.corner_edges.data(),
                                   len(mesh_data.corner_edges),
                                   as_blood(mesh_data.uv_map),
                                   len(mesh_data.uv_map),
                                   edge_face_offsets.data(),
                                   len(edge_face_offsets),
                                   edge_faces.data(),
                                   len(edge_faces),
                                   kinds.data(),
                                   size_t(kinds.size()));
    for (const int64_t i : range.index_range()) {
      const int64_t edge = range[i];
      if (kinds[i] == EDGE_JOINED) {
        const Span<int> faces = mesh_data.edge_to_face_map[edge];
        disjoint_set.join(mesh::face_triangles_range(mesh_data.faces, faces[0]).first(),
                          mesh::face_triangles_range(mesh_data.faces, faces[1]).first());
      }
      else {
        mesh_data.uv_edge_is_border[edge] = kinds[i] == EDGE_SEAM;
      }
    }
  });

  return disjoint_set.calc_reduced_ids(mesh_data.uv_island_ids);
}

static void mesh_data_init(MeshData &mesh_data)
{
  PRF_scope(ProfileCategory::Editor);
  mesh_data_init_topology(mesh_data);
  mesh_data.uv_island_len = mesh_data_init_primitive_uv_island_ids(mesh_data);
}

MeshData::MeshData(const OffsetIndices<int> faces,
                   const Span<int3> corner_tris,
                   const Span<int> corner_verts,
                   const Span<int> corner_edges,
                   const Span<int2> mesh_edges,
                   const GroupedSpan<int> vert_to_face_map,
                   const Span<float2> uv_map,
                   const Span<float3> vert_positions)
    : faces(faces),
      corner_tris(corner_tris),
      corner_verts(corner_verts),
      corner_edges(corner_edges),
      mesh_edges(mesh_edges),
      uv_map(uv_map),
      vert_positions(vert_positions),
      vert_to_face_map(vert_to_face_map)
{
  mesh_data_init(*this);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name UVIsland
 * \{ */

UVVert::UVVert()
{
  flags.is_border = false;
  flags.is_extended = false;
}

UVPrimitive::UVPrimitive(const int primitive_i) : primitive_i(primitive_i) {}

int UVPrimitive::get_uv_vert(const UVIsland &island,
                             const MeshData &mesh_data,
                             const uint8_t mesh_vert_index) const
{
  const int3 &tri = mesh_data.corner_tris[this->primitive_i];
  const int mesh_vert = mesh_data.corner_verts[tri[mesh_vert_index]];
  for (const int uv_edge_i : edges) {
    for (const int uv_vert_i : island.uv_edges[uv_edge_i].verts) {
      const UVVert &uv_vert = island.uv_verts[uv_vert_i];
      if (uv_vert.vert == mesh_vert) {
        return uv_vert_i;
      }
    }
  }
  BLI_assert_unreachable();
  return -1;
}

bool UVPrimitive::contains_uv_vert(const UVIsland &island, const int uv_vert_i) const
{
  for (int uv_edge_i : edges) {
    const UVEdge &edge = island.uv_edges[uv_edge_i];
    if (std::find(edge.verts.begin(), edge.verts.end(), uv_vert_i) != edge.verts.end()) {
      return true;
    }
  }
  return false;
}

int UVPrimitive::get_other_uv_vert(const UVIsland &island, const int v1, const int v2) const
{
  BLI_assert(contains_uv_vert(island, v1));
  BLI_assert(contains_uv_vert(island, v2));

  for (int uv_edge_i : edges) {
    const UVEdge &edge = island.uv_edges[uv_edge_i];
    for (const int uv_vert_i : edge.verts) {
      if (!ELEM(uv_vert_i, v1, v2)) {
        return uv_vert_i;
      }
    }
  }
  BLI_assert_unreachable();
  return -1;
}

void UVIsland::print_debug(const MeshData &mesh_data) const
{
  std::stringstream ss;
  ss << "#### Start UVIsland ####\n";
  ss << "import bpy\n";
  ss << "import bpy_extras.object_utils\n";
  ss << "import mathutils\n";

  ss << "uvisland_vertices = [\n";
  for (const float3 &vert_position : mesh_data.vert_positions) {
    ss << "  mathutils.Vector((" << vert_position.x << ", " << vert_position.y << ", "
       << vert_position.z << ")),\n";
  }
  ss << "]\n";

  ss << "uvisland_edges = []\n";

  ss << "uvisland_faces = [\n";
  for (const UVPrimitive &uvprimitive : uv_primitives) {
    ss << "  [" << this->uv_verts[this->uv_edges[uvprimitive.edges[0]].verts[0]].vert << ", "
       << this->uv_verts[this->uv_edges[uvprimitive.edges[0]].verts[1]].vert << ", "
       << this->uv_verts[uvprimitive.get_other_uv_vert(
                             *this,
                             this->uv_edges[uvprimitive.edges[0]].verts[0],
                             this->uv_edges[uvprimitive.edges[0]].verts[1])]
              .vert
       << "],\n";
  }
  ss << "]\n";

  ss << "uvisland_uvs = [\n";
  for (const UVPrimitive &uvprimitive : uv_primitives) {
    float2 uv = this->uv_verts[this->uv_edges[uvprimitive.edges[0]].verts[0]].uv;
    ss << "  " << uv.x << ", " << uv.y << ",\n";
    uv = this->uv_verts[this->uv_edges[uvprimitive.edges[0]].verts[1]].uv;
    ss << "  " << uv.x << ", " << uv.y << ",\n";
    uv = this->uv_verts[uvprimitive.get_other_uv_vert(
                            *this,
                            this->uv_edges[uvprimitive.edges[0]].verts[0],
                            this->uv_edges[uvprimitive.edges[0]].verts[1])]
             .uv;
    ss << "  " << uv.x << ", " << uv.y << ",\n";
  }
  ss << "]\n";

  ss << "uvisland_mesh = bpy.data.meshes.new(name='UVIsland')\n";
  ss << "uvisland_mesh.from_pydata(uvisland_vertices, uvisland_edges, uvisland_faces)\n";
  ss << "uv_map = uvisland_mesh.attributes.new('UVMap', 'FLOAT2', 'CORNER')\n";
  ss << "uv_map.data.foreach_set('vector', uvisland_uvs)\n";
  ss << "bpy_extras.object_utils.object_data_add(bpy.context, uvisland_mesh)\n";
  ss << "#### End UVIsland ####\n\n\n";

  std::cout << ss.str();
}

/* Called by Blood with a finished island. `userdata` is the array of islands. */
static void set_island(const uint64_t userdata,
                       const uint64_t index,
                       const BloodVert *verts,
                       const size_t verts_num,
                       const BloodEdge *edges,
                       const size_t edges_num,
                       const BloodPrimitive *primitives,
                       const size_t primitives_num,
                       const uint64_t original_num)
{
  UVIsland &island = (*reinterpret_cast<Array<UVIsland> *>(userdata))[int64_t(index)];
  island.uv_verts.reserve(int64_t(verts_num));
  for (const BloodVert &vert : Span(verts, int64_t(verts_num))) {
    UVVert uv_vert;
    uv_vert.vert = vert.vert;
    uv_vert.uv = vert.uv;
    island.uv_verts.append_unchecked(std::move(uv_vert));
  }
  island.uv_edges.reserve(int64_t(edges_num));
  for (const BloodEdge &edge : Span(edges, int64_t(edges_num))) {
    UVEdge uv_edge;
    uv_edge.verts = {edge.verts[0], edge.verts[1]};
    uv_edge.is_border = edge.is_border != 0;
    island.uv_edges.append_unchecked(std::move(uv_edge));
  }
  island.uv_primitives.reserve(int64_t(primitives_num));
  for (const BloodPrimitive &primitive : Span(primitives, int64_t(primitives_num))) {
    UVPrimitive uv_primitive(primitive.tri);
    uv_primitive.edges = {primitive.edges[0], primitive.edges[1], primitive.edges[2]};
    island.uv_primitives.append_unchecked(uv_primitive);
  }
  island.num_original_primitives = int64_t(original_num);
}

static void find_triangles_near_border(const MeshData &mesh_data,
                                       MutableSpan<bool> r_tri_corner_near_border,
                                       MutableSpan<bool> r_tri_near_border)
{
  const Span<int3> tris = mesh_data.corner_tris;
  const Span<int> corner_verts = mesh_data.corner_verts;
  const Span<bool> edge_is_border = mesh_data.uv_edge_is_border;
  Array<bool> vert_is_border(mesh_data.vert_positions.size(), false);
  uint8_t *vert_bytes = as_bytes(vert_is_border.as_mutable_span());

  threading::parallel_for(tris.index_range(), 2048, [&](const IndexRange range) {
    bld_pbvh_uv_islands_mark_border(
        size_t(range.start()),
        as_tris(tris),
        len(tris),
        corner_verts.data(),
        len(corner_verts),
        mesh_data.corner_edges.data(),
        len(mesh_data.corner_edges),
        reinterpret_cast<const int32_t (*)[2]>(mesh_data.mesh_edges.data()),
        len(mesh_data.mesh_edges),
        as_bytes(edge_is_border),
        len(edge_is_border),
        vert_bytes,
        as_bytes(r_tri_corner_near_border) + range.start() * 3,
        size_t(range.size() * 3));
  });

  threading::parallel_for(tris.index_range(), 4096, [&](const IndexRange range) {
    bld_pbvh_uv_islands_near_border(size_t(range.start()),
                                    as_tris(tris),
                                    len(tris),
                                    corner_verts.data(),
                                    len(corner_verts),
                                    vert_bytes,
                                    size_t(vert_is_border.size()),
                                    as_bytes(r_tri_near_border) + range.start(),
                                    size_t(range.size()));
  });
}

Array<UVIsland> build_uv_islands(const MeshData &mesh_data,
                                 const GroupedSpan<int> tris_by_island,
                                 const UVIslandsMask &uv_masks)
{
  PRF_scope(ProfileCategory::Editor);

  const int64_t tris_num = mesh_data.corner_tris.size();
  Array<bool> tri_corner_near_border(tris_num * 3, false);
  Array<bool> tri_near_border(tris_num);
  find_triangles_near_border(mesh_data, tri_corner_near_border, tri_near_border);

  Array<BloodTile> tiles(uv_masks.tiles.size());
  for (const int64_t i : tiles.index_range()) {
    const UVIslandsMask::Tile &tile = uv_masks.tiles[i];
    tiles[i].offset = {tile.udim_offset.x, tile.udim_offset.y};
    tiles[i].pixel_size = tile.get_pixel_size_in_uv_space();
    tiles[i].width = tile.mask_resolution.x;
    tiles[i].height = tile.mask_resolution.y;
    tiles[i].mask = tile.mask.data();
  }

  const Span<int> face_offsets = mesh_data.faces.data();
  const Span<int> vert_offsets = mesh_data.vert_to_face_map.offsets.data();
  const Span<int> vert_faces = mesh_data.vert_to_face_map.data;
  const Span<int> island_offsets = tris_by_island.offsets.data();

  Array<UVIsland> islands(tris_by_island.size());
  threading::parallel_for(islands.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      islands[i].id = int(i);
    }
    bld_pbvh_uv_islands_build(size_t(range.start()),
                              size_t(range.one_after_last()),
                              face_offsets.data(),
                              len(face_offsets),
                              as_tris(mesh_data.corner_tris),
                              len(mesh_data.corner_tris),
                              mesh_data.corner_verts.data(),
                              len(mesh_data.corner_verts),
                              as_blood(mesh_data.uv_map),
                              len(mesh_data.uv_map),
                              vert_offsets.data(),
                              len(vert_offsets),
                              vert_faces.data(),
                              len(vert_faces),
                              island_offsets.data(),
                              len(island_offsets),
                              tris_by_island.data.data(),
                              len(tris_by_island.data),
                              as_bytes(tri_corner_near_border.as_span()),
                              size_t(tri_corner_near_border.size()),
                              as_bytes(tri_near_border.as_span()),
                              size_t(tri_near_border.size()),
                              tiles.data(),
                              size_t(tiles.size()),
                              uint64_t(set_island),
                              uint64_t(&islands));
  });
  return islands;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name UVIslandsMask
 * \{ */

static ushort2 mask_resolution_from_tile_resolution(ushort2 tile_resolution)
{
  return ushort2(max_ii(tile_resolution.x >> 2, 256), max_ii(tile_resolution.y >> 2, 256));
}

UVIslandsMask::Tile::Tile(float2 udim_offset, ushort2 tile_resolution)
    : udim_offset(udim_offset),
      tile_resolution(tile_resolution),
      mask_resolution(mask_resolution_from_tile_resolution(tile_resolution)),
      mask(mask_resolution.x * mask_resolution.y)
{
  mask.fill(0xffff);
}

bool UVIslandsMask::Tile::contains(const float2 uv) const
{
  const float2 tile_uv = uv - udim_offset;
  return IN_RANGE_INCL(tile_uv.x, 0.0f, 1.0f) && IN_RANGE_INCL(tile_uv.y, 0.0f, 1.0f);
}

float UVIslandsMask::Tile::get_pixel_size_in_uv_space() const
{
  return min_ff(1.0f / tile_resolution.x, 1.0f / tile_resolution.y);
}

void UVIslandsMask::add(const MeshData &mesh_data, const GroupedSpan<int> tris_by_island)
{
  PRF_scope(ProfileCategory::Editor);
  const Span<int> island_offsets = tris_by_island.offsets.data();
  threading::parallel_for(tiles.index_range(), 1, [&](const IndexRange range) {
    for (Tile &tile : tiles.as_mutable_span().slice(range)) {
      bld_pbvh_uv_islands_draw(tile.udim_offset.x,
                               tile.udim_offset.y,
                               tile.mask_resolution.x,
                               tile.mask_resolution.y,
                               as_tris(mesh_data.corner_tris),
                               len(mesh_data.corner_tris),
                               as_blood(mesh_data.uv_map),
                               len(mesh_data.uv_map),
                               island_offsets.data(),
                               len(island_offsets),
                               tris_by_island.data.data(),
                               len(tris_by_island.data),
                               tile.mask.data(),
                               size_t(tile.mask.size()));
    }
  });
}

void UVIslandsMask::add_tile(const float2 udim_offset, ushort2 resolution)
{
  tiles.append_as(Tile(udim_offset, resolution));
}

static bool dilate_x(const Span<uint16_t> prev_mask,
                     MutableSpan<uint16_t> mask,
                     const ushort2 resolution)
{
  std::atomic<bool> changed = false;
  threading::parallel_for(IndexRange(resolution.y), 32, [&](const IndexRange y_range) {
    const IndexRange pixels(y_range.start() * resolution.x, y_range.size() * resolution.x);
    if (bld_pbvh_uv_islands_dilate_x(resolution.x,
                                     prev_mask.slice(pixels).data(),
                                     size_t(pixels.size()),
                                     mask.slice(pixels).data(),
                                     size_t(pixels.size())))
    {
      changed = true;
    }
  });
  return changed;
}

static bool dilate_y(const Span<uint16_t> prev_mask,
                     MutableSpan<uint16_t> mask,
                     const ushort2 resolution)
{
  std::atomic<bool> changed = false;
  threading::parallel_for(IndexRange(resolution.y), 32, [&](const IndexRange y_range) {
    const IndexRange pixels(y_range.start() * resolution.x, y_range.size() * resolution.x);
    if (bld_pbvh_uv_islands_dilate_y(size_t(y_range.start()),
                                     resolution.x,
                                     prev_mask.data(),
                                     len(prev_mask),
                                     mask.slice(pixels).data(),
                                     size_t(pixels.size())))
    {
      changed = true;
    }
  });
  return changed;
}

static void dilate_tile(UVIslandsMask::Tile &tile, int max_iterations)
{
  PRF_scope(ProfileCategory::Editor);

  /* Ping-pong between the mask and a scratch buffer for multithreading. */
  Array<uint16_t> scratch_buffer(tile.mask.size());
  MutableSpan<uint16_t> mask = tile.mask;
  MutableSpan<uint16_t> scratch_mask = scratch_buffer;
  for (int index = 0; index < max_iterations; index++) {
    bool changed = dilate_x(mask, scratch_mask, tile.mask_resolution);
    changed |= dilate_y(scratch_mask, mask, tile.mask_resolution);
    if (!changed) {
      break;
    }
  }
}

void UVIslandsMask::dilate(int max_iterations)
{
  PRF_scope(ProfileCategory::Editor);
  threading::parallel_for(tiles.index_range(), 1, [&](const IndexRange range) {
    for (const int i : range) {
      dilate_tile(tiles[i], max_iterations);
    }
  });
}

const UVIslandsMask::Tile *UVIslandsMask::find_tile(const float2 uv) const
{
  for (const Tile &tile : tiles) {
    if (tile.contains(uv)) {
      return &tile;
    }
  }
  return nullptr;
}

/** \} */

}  // namespace blender::bke::pbvh::uv_islands
