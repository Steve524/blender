/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `pbvh_pixels_copy.blood`. */

#include <algorithm>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "BKE_image_wrappers.hh"
#include "BKE_mesh.hh"
#include "BKE_paint_bvh.hh"
#include "BKE_paint_bvh_pixels.hh"

#include "PRF_profile.hh"

#include "pbvh_pixels_copy.hh"
#include "pbvh_uv_islands.hh"

#include "blender_blood.h"

namespace blender::bke::pbvh::pixels {

const int THREADING_GRAIN_SIZE = 128;

/** Coordinate space of a coordinate. */
enum class CoordSpace {
  /**
   * Coordinate is in UV coordinate space. As in unmodified from mesh data.
   */
  UV,

  /**
   * Coordinate is in Tile coordinate space.
   *
   * With tile coordinate space each unit is a single pixel of the tile.
   * Range is [0..buffer width].
   */
  Tile,
};

template<CoordSpace Space> struct Vertex {
  float2 coordinate;
};

template<CoordSpace Space> struct Edge {
  Vertex<Space> vertex_1;
  Vertex<Space> vertex_2;
};

static Vertex<CoordSpace::Tile> convert_coord_space(const Vertex<CoordSpace::UV> &uv_vertex,
                                                    const image::ImageTileWrapper image_tile,
                                                    const int2 tile_resolution)
{
  return Vertex<CoordSpace::Tile>{(uv_vertex.coordinate - float2(image_tile.get_tile_offset())) *
                                  float2(tile_resolution)};
}

static Edge<CoordSpace::Tile> convert_coord_space(const Edge<CoordSpace::UV> &uv_edge,
                                                  const image::ImageTileWrapper image_tile,
                                                  const int2 tile_resolution)
{
  return Edge<CoordSpace::Tile>{
      convert_coord_space(uv_edge.vertex_1, image_tile, tile_resolution),
      convert_coord_space(uv_edge.vertex_2, image_tile, tile_resolution),
  };
}

class NonManifoldTileEdges : public Vector<Edge<CoordSpace::Tile>> {};

class NonManifoldUVEdges : public Vector<Edge<CoordSpace::UV>> {
 public:
  NonManifoldUVEdges(const uv_islands::MeshData &mesh_data)
  {
    int num_non_manifold_edges = count_non_manifold_edges(mesh_data);
    reserve(num_non_manifold_edges);
    for (const int primitive_id : mesh_data.corner_tris.index_range()) {
      const int3 tri = mesh_data.corner_tris[primitive_id];
      const int3 real_edges = mesh::corner_tri_get_real_edges(
          mesh_data.mesh_edges, mesh_data.corner_verts, mesh_data.corner_edges, tri);
      for (int j = 0; j < 3; j++) {
        const int edge_id = real_edges[j];
        /* -1 means internal edge in face, which is always manifold. */
        if (edge_id == -1 || mesh_data.is_edge_manifold(edge_id)) {
          continue;
        }
        Edge<CoordSpace::UV> edge;
        edge.vertex_1.coordinate = mesh_data.uv_map[tri[j]];
        edge.vertex_2.coordinate = mesh_data.uv_map[tri[(j + 1) % 3]];
        append(edge);
      }
    }
    BLI_assert_msg(size() == num_non_manifold_edges,
                   "Incorrect number of non manifold edges added. ");
  }

  NonManifoldTileEdges extract_tile_edges(const image::ImageTileWrapper image_tile,
                                          const int2 tile_resolution) const
  {
    NonManifoldTileEdges result;
    for (const Edge<CoordSpace::UV> &uv_edge : *this) {
      const Edge<CoordSpace::Tile> tile_edge = convert_coord_space(
          uv_edge, image_tile, tile_resolution);
      result.append(tile_edge);
    }
    return result;
  }

 private:
  static int64_t count_non_manifold_edges(const uv_islands::MeshData &mesh_data)
  {
    int64_t result = 0;
    for (const int primitive_id : mesh_data.corner_tris.index_range()) {
      const int3 real_edges = mesh::corner_tri_get_real_edges(mesh_data.mesh_edges,
                                                              mesh_data.corner_verts,
                                                              mesh_data.corner_edges,
                                                              mesh_data.corner_tris[primitive_id]);
      for (int j = 0; j < 3; j++) {
        const int edge_id = real_edges[j];
        /* -1 means internal edge in face, which is always manifold. */
        if (!(edge_id == -1 || mesh_data.is_edge_manifold(edge_id))) {
          result += 1;
        }
      }
    }
    return result;
  }
};

class PixelNodesTileData : public Vector<std::reference_wrapper<UDIMTilePixels>> {
 public:
  PixelNodesTileData(bke::pbvh::Tree &pbvh, const image::ImageTileWrapper &image_tile)
  {
    IndexMaskMemory memory;
    const IndexMask nodes = affected_nodes(pbvh, image_tile, memory);
    reserve(nodes.size());

    PixelData &pixel_data = *pbvh.pixels_;
    MutableSpan<PixelNode> pixel_nodes = pixel_data.nodes;

    nodes.foreach_index([&](const int i) { append(*pixel_nodes[i].find_tile_data(image_tile)); });
  }

 private:
  static bool should_add_node(PixelNode &node, const image::ImageTileWrapper &image_tile)
  {
    if (node.find_tile_data(image_tile) == nullptr) {
      return false;
    }
    return true;
  }

  static IndexMask affected_nodes(bke::pbvh::Tree &pbvh,
                                  const image::ImageTileWrapper &image_tile,
                                  IndexMaskMemory &memory)
  {
    IndexMask leaf_nodes = all_leaf_nodes(pbvh, memory);
    PixelData &pixel_data = *pbvh.pixels_;
    MutableSpan<PixelNode> pixel_nodes = pixel_data.nodes;

    return IndexMask::from_predicate(leaf_nodes, memory, [&](const int i) {
      return should_add_node(pixel_nodes[i], image_tile);
    });
  }
};

using CopyCommand = blender_pbvh_pixels_copy_Command;

static_assert(sizeof(Edge<CoordSpace::Tile>) == sizeof(blender_pbvh_pixels_copy_Edge));
static_assert(sizeof(ushort2) == sizeof(blender_pbvh_pixels_copy_Start));
static_assert(sizeof(PackedPixelRow) == sizeof(blender_pbvh_pixels_copy_Row));
static_assert(sizeof(CopyPixelGroup) == sizeof(blender_pbvh_pixels_copy_Group));
static_assert(sizeof(CopyPixelCommandDelta) == sizeof(blender_pbvh_pixels_copy_Delta));

static const blender_pbvh_pixels_copy_Group *to_blood(const Span<CopyPixelGroup> groups)
{
  return reinterpret_cast<const blender_pbvh_pixels_copy_Group *>(groups.data());
}

static const blender_pbvh_pixels_copy_Delta *to_blood(const Span<CopyPixelCommandDelta> deltas)
{
  return reinterpret_cast<const blender_pbvh_pixels_copy_Delta *>(deltas.data());
}

/** Finds the pixels to copy for an image tile, and adds them to `copy_tile`. */
static void find_pixels_to_copy(const PixelNodesTileData &nodes_tile_pixels,
                                const NonManifoldTileEdges &tile_edges,
                                const int2 resolution,
                                const int margin,
                                CopyPixelTile &copy_tile)
{
  const int64_t pixels_num = int64_t(resolution.x) * resolution.y;
  if (pixels_num == 0 || tile_edges.is_empty()) {
    return;
  }
  const blender_pbvh_pixels_copy_Size size = {resolution.x, resolution.y};
  Array<uint8_t> kinds(pixels_num, 0);
  for (const UDIMTilePixels &tile_pixels : nodes_tile_pixels) {
    const int num_runs = tile_pixels.pixel_row_run_starts.size() - 1;
    threading::parallel_for(IndexRange(math::max(num_runs, 0)), 64, [&](const IndexRange range) {
      bld_pixels_copy_mark(
          reinterpret_cast<const blender_pbvh_pixels_copy_Start *>(
              tile_pixels.pixel_row_run_start_coords.data()),
          tile_pixels.pixel_row_run_start_coords.size(),
          tile_pixels.pixel_row_run_starts.data(),
          tile_pixels.pixel_row_run_starts.size(),
          reinterpret_cast<const blender_pbvh_pixels_copy_Row *>(tile_pixels.pixel_rows.data()),
          tile_pixels.pixel_rows.size(),
          &size,
          range.start(),
          range.one_after_last(),
          kinds.data(),
          pixels_num);
    });
  }

  const auto *edges = reinterpret_cast<const blender_pbvh_pixels_copy_Edge *>(tile_edges.data());
  Array<float> distances(pixels_num, std::numeric_limits<float>::max());
  Array<int> edge_indices(pixels_num, -1);
  Vector<int64_t> selected;
  int64_t selected_num = 0;
  int edge = 0;
  int64_t space = 10000;
  while (edge < tile_edges.size()) {
    /* Never more than all pixels are added for an edge. */
    selected.resize(math::min(selected_num + space, selected_num + pixels_num));
    edge = bld_pixels_copy_filter(edges,
                                  tile_edges.size(),
                                  edge,
                                  &size,
                                  margin,
                                  kinds.data(),
                                  pixels_num,
                                  distances.data(),
                                  pixels_num,
                                  edge_indices.data(),
                                  pixels_num,
                                  selected.data(),
                                  selected.size(),
                                  &selected_num);
    space *= 2;
  }
  if (selected_num == 0) {
    return;
  }

  Array<CopyCommand> commands(selected_num);
  threading::parallel_for(
      IndexRange(selected_num), THREADING_GRAIN_SIZE, [&](const IndexRange range) {
        bld_pixels_copy_find_sources(selected.data() + range.start(),
                                     range.size(),
                                     edges,
                                     tile_edges.size(),
                                     &size,
                                     margin,
                                     kinds.data(),
                                     pixels_num,
                                     edge_indices.data(),
                                     pixels_num,
                                     commands.data() + range.start(),
                                     range.size());
      });

  Array<CopyPixelGroup> groups(selected_num);
  Array<blender_pbvh_pixels_copy_Delta> deltas(selected_num);
  blender_pbvh_pixels_copy_Coord counts = {};
  bld_pixels_copy_pack(commands.data(),
                       selected_num,
                       &size,
                       reinterpret_cast<blender_pbvh_pixels_copy_Group *>(groups.data()),
                       selected_num,
                       deltas.data(),
                       selected_num,
                       &counts);
  copy_tile.groups.extend(groups.as_span().take_front(counts.x));
  copy_tile.command_deltas.extend(
      Span(reinterpret_cast<const CopyPixelCommandDelta *>(deltas.data()), counts.y));
}

void CopyPixelTile::build_seam_tile_map(const int2 resolution)
{
  /* Sort the groups by the seam tile their source pixels fall in and
   * store the index range into the group array for each seam tile. */
  const int tiles_x = (resolution.x + SEAM_TILE_SIZE - 1) >> SEAM_TILE_BITS;
  std::ranges::stable_sort(groups, std::less<>{}, [tiles_x](const CopyPixelGroup &group) {
    return seam_tile_index(group.start_source_1, tiles_x);
  });

  seam_tile_to_groups.clear();
  int64_t start = 0;
  while (start < groups.size()) {
    const int tile = seam_tile_index(groups[start].start_source_1, tiles_x);
    int64_t end = start + 1;
    while (end < groups.size() && seam_tile_index(groups[end].start_source_1, tiles_x) == tile) {
      end++;
    }
    seam_tile_to_groups.add(tile, IndexRange(start, end - start));
    start = end;
  }
}

void CopyPixelTile::copy_pixels(ImBuf &tile_buffer, const IndexRange group_range) const
{
  BLI_assert(tile_buffer.channels == 4);
  if (group_range.is_empty()) {
    return;
  }
  const Span<CopyPixelGroup> range_groups = groups.as_span().slice(group_range);
  const int64_t size = int64_t(tile_buffer.x) * tile_buffer.y * 4;
  if (tile_buffer.float_data()) {
    bld_pixels_copy_float(tile_buffer.float_data_for_write(),
                          size,
                          tile_buffer.x,
                          to_blood(range_groups),
                          range_groups.size(),
                          to_blood(command_deltas),
                          command_deltas.size());
  }
  else {
    bld_pixels_copy_byte(tile_buffer.byte_data_for_write(),
                         size,
                         tile_buffer.x,
                         to_blood(range_groups),
                         range_groups.size(),
                         to_blood(command_deltas),
                         command_deltas.size());
  }
}

void CopyPixelTile::print_compression_rate() const
{
  const int decoded_size = command_deltas.size() * int(sizeof(CopyCommand));
  const int encoded_size = groups.size() * int(sizeof(CopyPixelGroup)) +
                           command_deltas.size() * int(sizeof(CopyPixelCommandDelta));
  printf("Tile %d compression rate: %d->%d = %d%%\n",
         tile_number,
         decoded_size,
         encoded_size,
         int(100.0 * float(encoded_size) / float(decoded_size)));
}

void copy_update(bke::pbvh::Tree &pbvh,
                 Image &image,
                 const ImageUser &image_user,
                 const uv_islands::MeshData &mesh_data)
{
  PRF_scope(ProfileCategory::Editor);
  PixelData &pbvh_data = data_get(pbvh);
  pbvh_data.tiles_copy_pixels.clear();
  const NonManifoldUVEdges non_manifold_edges(mesh_data);
  if (non_manifold_edges.is_empty()) {
    /* Early exit: No non manifold edges detected. */
    return;
  }

  ImageUser tile_user = image_user;
  for (ImageTile &tile : image.tiles) {
    const image::ImageTileWrapper image_tile = image::ImageTileWrapper(&tile);
    tile_user.tile = image_tile.get_tile_number();

    ImBuf *tile_buffer = BKE_image_acquire_ibuf(&image, &tile_user, nullptr);
    if (tile_buffer == nullptr) {
      continue;
    }
    const PixelNodesTileData nodes_tile_pixels(pbvh, image_tile);

    int2 tile_resolution(tile_buffer->x, tile_buffer->y);
    BKE_image_release_ibuf(&image, tile_buffer, nullptr);

    NonManifoldTileEdges tile_edges = non_manifold_edges.extract_tile_edges(image_tile,
                                                                            tile_resolution);
    CopyPixelTile copy_tile(image_tile.get_tile_number());

    find_pixels_to_copy(
        nodes_tile_pixels, tile_edges, tile_resolution, image.seam_margin, copy_tile);
    copy_tile.build_seam_tile_map(tile_resolution);

    // copy_tile.print_compression_rate();
    pbvh_data.tiles_copy_pixels.tiles.append(copy_tile);
  }
}

/* TODO: Allow passing `ImageData` here, but this requires pulling this entire class out of the
 * bke namespace. */
void copy_pixels(bke::pbvh::Tree &pbvh,
                 Map<image::TileNumber, ImBuf *> &buffers,
                 image::TileNumber tile_number,
                 const Span<bool> seam_tiles_modified,
                 const FunctionRef<void(int x_start, int x_end, int y)> push_undo_tiles)
{
  PixelData &pbvh_data = data_get(pbvh);
  std::optional<std::reference_wrapper<CopyPixelTile>> pixel_tile =
      pbvh_data.tiles_copy_pixels.find_tile(tile_number);
  if (!pixel_tile.has_value()) {
    /* No pixels need to be copied. */
    return;
  }

  ImBuf *tile_buffer = buffers.lookup_default(tile_number, nullptr);
  if (tile_buffer == nullptr) {
    /* No tile buffer found to copy. */
    return;
  }

  CopyPixelTile &tile = pixel_tile->get();

  /* Apply the pixel copies for groups whose seam tile was modified. */
  for (const auto item : tile.seam_tile_to_groups.items()) {
    BLI_assert(item.key < seam_tiles_modified.size());
    if (!seam_tiles_modified[item.key]) {
      continue;
    }
    const IndexRange group_range = item.value;

    /* Push undo tiles affected by these groups before editing, just like painting. */
    for (const CopyPixelGroup &group : tile.groups.as_span().slice(group_range)) {
      push_undo_tiles(group.start_destination.x + 1,
                      group.start_destination.x + group.num_deltas,
                      group.start_destination.y);
    }

    tile.copy_pixels(*tile_buffer, group_range);
  }
}

}  // namespace blender::bke::pbvh::pixels
