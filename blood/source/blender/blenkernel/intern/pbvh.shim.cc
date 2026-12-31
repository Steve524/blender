/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `pbvh.blood`. */

#include <algorithm>
#include <cfloat>
#include <utility>

#include "BLI_array_utils.hh"
#include "BLI_bit_span_ops.hh"
#include "BLI_bounds.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_stack.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"
#include "BLI_vector_set.hh"

#include "DNA_object_types.h"

#include "BKE_attribute.hh"
#include "BKE_ccg.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_paint.hh"
#include "BKE_paint_bvh.hh"
#include "BKE_paint_bvh_pixels.hh"
#include "BKE_subdiv_ccg.hh"

#include "DEG_depsgraph_query.hh"

#include "PRF_profile.hh"

#include "bmesh.hh"

#include "pbvh_intern.hh"

#include "blender_blood.h"

namespace blender {

namespace bke::pbvh {

using BloodV3 = blender_geom_V3;
using BloodBounds = blender_pbvh_PbvhBounds;
using BloodHit = blender_pbvh_PbvhHit;
static_assert(sizeof(BloodV3) == sizeof(float3));
static_assert(sizeof(BloodBounds) == sizeof(Bounds<float3>));
static_assert(sizeof(blender_pbvh_PbvhRayAxes) == sizeof(IsectRayPrecalc));

/** `PbvhNode` */
struct BloodNode {
  int32_t parent;
  int32_t children;
  int32_t start;
  int32_t size;
};

static const BloodV3 *to_blood(const Span<float3> span)
{
  return reinterpret_cast<const BloodV3 *>(span.data());
}

static BloodV3 *to_blood(MutableSpan<float3> span)
{
  return reinterpret_cast<BloodV3 *>(span.data());
}

static const BloodV3 *to_blood(const float3 &v)
{
  return reinterpret_cast<const BloodV3 *>(&v);
}

static BloodBounds *to_blood(Bounds<float3> &bounds)
{
  return reinterpret_cast<BloodBounds *>(&bounds);
}

static const uint8_t *to_blood(const Span<bool> span)
{
  return reinterpret_cast<const uint8_t *>(span.data());
}

/** Create invalid bounds for use with #math::min_max. */
static Bounds<float3> negative_bounds()
{
  return {float3(std::numeric_limits<float>::max()), float3(std::numeric_limits<float>::lowest())};
}

static Bounds<float3> merge_bounds(const Bounds<float3> &a, const Bounds<float3> &b)
{
  return bounds::merge(a, b);
}

int partition_along_axis(const Span<float3> face_centers,
                         MutableSpan<int> faces,
                         const int axis,
                         const float middle)
{
  return bld_pbvh_partition_along_axis(to_blood(face_centers),
                                       size_t(face_centers.size()),
                                       faces.data(),
                                       size_t(faces.size()),
                                       axis,
                                       middle);
}

int partition_material_indices(const Span<int> material_indices, MutableSpan<int> faces)
{
  return bld_pbvh_partition_materials(material_indices.data(),
                                      size_t(material_indices.size()),
                                      faces.data(),
                                      size_t(faces.size()));
}

BLI_NOINLINE static void build_mesh_leaf_nodes(const int verts_num,
                                               const OffsetIndices<int> faces,
                                               const Span<int> corner_verts,
                                               MutableSpan<MeshNode> nodes)
{
  PRF_scope(ProfileCategory::Core);
  Array<Array<int>> verts_per_node(nodes.size(), NoInitialization());
  threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
    Vector<int> verts;
    for (const int i : range) {
      MeshNode &node = nodes[i];

      node.corners_num_ = offset_indices::sum_group_sizes(faces, node.face_indices_);
      verts.reinitialize(node.corners_num_);
      const int verts_num = bld_pbvh_leaf_verts(faces.data().data(),
                                                size_t(faces.data().size()),
                                                corner_verts.data(),
                                                size_t(corner_verts.size()),
                                                node.face_indices_.data(),
                                                size_t(node.face_indices_.size()),
                                                verts.data(),
                                                size_t(verts.size()));
      new (&verts_per_node[i]) Array<int>(verts.as_span().take_front(verts_num));
    }
  });

  Vector<int> verts;
  Array<uint64_t> vert_used(int64_t(verts_num) / 64 + 1, 0);
  for (const int i : nodes.index_range()) {
    MeshNode &node = nodes[i];
    const Span<int> node_verts = verts_per_node[i];

    verts.reinitialize(node_verts.size());
    node.unique_verts_num_ = bld_pbvh_split_owned_verts(node_verts.data(),
                                                        size_t(node_verts.size()),
                                                        vert_used.data(),
                                                        size_t(vert_used.size()),
                                                        verts.data(),
                                                        size_t(verts.size()));
    node.vert_indices_.reserve(verts.size());
    node.vert_indices_.add_multiple(verts);
  }
}

bool leaf_needs_material_split(const Span<int> faces, const Span<int> material_indices)
{
  return bld_pbvh_has_mixed_materials(material_indices.data(),
                                      size_t(material_indices.size()),
                                      faces.data(),
                                      size_t(faces.size()));
}

/** What #build_nodes gives to its callbacks. */
struct BuildData {
  Span<float3> face_centers;
  FunctionRef<void(Span<BloodNode>)> store_nodes;
};

/* Called by Blood for nodes with many faces. */
static void build_add_bounds(uint64_t userdata,
                             const int32_t *faces,
                             size_t faces_num,
                             BloodBounds *r_bounds)
{
  const Span<float3> centers = reinterpret_cast<const BuildData *>(userdata)->face_centers;
  const Bounds<float3> bounds = threading::parallel_reduce(
      IndexRange(int64_t(faces_num)),
      1024,
      negative_bounds(),
      [&](const IndexRange range, Bounds<float3> value) {
        bld_pbvh_add_bounds(to_blood(centers),
                            size_t(centers.size()),
                            faces + range.start(),
                            size_t(range.size()),
                            to_blood(value));
        return value;
      },
      merge_bounds);
  *reinterpret_cast<Bounds<float3> *>(r_bounds) = bounds;
}

/* Called by Blood with the finished nodes. */
static void build_store_nodes(uint64_t userdata, const BloodNode *nodes, size_t nodes_num)
{
  reinterpret_cast<const BuildData *>(userdata)->store_nodes(Span(nodes, int64_t(nodes_num)));
}

/** Sorts \a faces by node, and calls \a set_faces with the faces of each leaf. */
template<typename NodeT>
static void build_nodes(const Span<int> material_indices,
                        const int leaf_limit,
                        Bounds<float3> bounds,
                        const Span<float3> face_centers,
                        MutableSpan<int> faces,
                        Vector<NodeT> &nodes,
                        const FunctionRef<void(NodeT &node, Span<int> faces)> set_faces)
{
  PRF_scope(ProfileCategory::Core);
  auto store_nodes = [&](const Span<BloodNode> src) {
    nodes.resize(src.size());
    for (const int i : src.index_range()) {
      NodeT &node = nodes[i];
      node.parent_ = src[i].parent;
      node.children_offset_ = src[i].children;
      if (src[i].children == 0) {
        node.flag_ |= Node::Leaf;
        set_faces(node, faces.as_span().slice(src[i].start, src[i].size));
      }
    }
  };
  const BuildData data{face_centers, store_nodes};
  bld_pbvh_build_nodes(material_indices.data(),
                       size_t(material_indices.size()),
                       to_blood(face_centers),
                       size_t(face_centers.size()),
                       to_blood(bounds),
                       leaf_limit,
                       faces.data(),
                       size_t(faces.size()),
                       uint64_t(build_add_bounds),
                       uint64_t(build_store_nodes),
                       uint64_t(&data));
}

Tree Tree::from_spatially_organized_mesh(const Mesh &mesh)
{
  PRF_scope(ProfileCategory::Core);

  Tree pbvh(Type::Mesh);
  const Span<float3> vert_positions = mesh.vert_positions();

  const Span<MeshGroup> &spatial_groups = *mesh.runtime->spatial_groups;

  if (spatial_groups.is_empty()) {
    return pbvh;
  }

  Vector<MeshNode> &nodes = std::get<Vector<MeshNode>>(pbvh.nodes_);
  nodes.resize(spatial_groups.size());

  pbvh.prim_indices_.reinitialize(mesh.faces_num);
  array_utils::fill_index_range<int>(pbvh.prim_indices_);

  threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
    for (const int node_idx : range) {
      MeshNode &pbvh_node = nodes[node_idx];
      pbvh_node.parent_ = spatial_groups[node_idx].parent;

      if (spatial_groups[node_idx].children_offset != 0) {
        pbvh_node.children_offset_ = spatial_groups[node_idx].children_offset;
      }
      else {
        pbvh_node.children_offset_ = 0;
        pbvh_node.flag_ = Node::Leaf;

        const IndexRange face_range = spatial_groups[node_idx].faces;
        const int face_count = face_range.size();

        if (face_count > 0) {
          pbvh_node.face_indices_ = Span<int>(&pbvh.prim_indices_[face_range.start()], face_count);

          pbvh_node.corners_num_ = spatial_groups[node_idx].corners_count;

          pbvh_node.unique_verts_num_ = spatial_groups[node_idx].unique_verts.size();

          pbvh_node.vert_indices_.reserve(spatial_groups[node_idx].unique_verts.size() +
                                          spatial_groups[node_idx].shared_verts.size());

          for (const int i : spatial_groups[node_idx].unique_verts.index_range()) {
            const int vert_idx = spatial_groups[node_idx].unique_verts.start() + i;
            pbvh_node.vert_indices_.add(vert_idx);
          }

          for (const int vert_idx : spatial_groups[node_idx].shared_verts) {
            pbvh_node.vert_indices_.add(vert_idx);
          }
        }
        else {
          pbvh_node.unique_verts_num_ = 0;
          pbvh_node.corners_num_ = 0;
        }
      }
    }
  });

  pbvh.tag_positions_changed(nodes.index_range());
  pbvh.update_bounds_mesh(vert_positions);
  store_bounds_orig(pbvh);

  const AttributeAccessor attributes = mesh.attributes();
  const VArraySpan hide_vert = *attributes.lookup<bool>(".hide_vert", AttrDomain::Point);

  if (!hide_vert.is_empty()) {
    threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
      for (const int i : range) {
        node_update_visibility_mesh(hide_vert, nodes[i]);
      }
    });
  }

  update_mask_mesh(mesh, nodes.index_range(), pbvh);

  return pbvh;
}

Tree Tree::from_mesh(const Mesh &mesh)
{
  PRF_scope(ProfileCategory::Core);
  if (mesh.runtime->spatial_groups) {
    return from_spatially_organized_mesh(mesh);
  }
  Tree pbvh(Type::Mesh);
  const Span<float3> vert_positions = mesh.vert_positions();
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  if (faces.is_empty()) {
    return pbvh;
  }

  constexpr int leaf_limit = MESH_LEAF_LIMIT;
  static_assert(leaf_limit < std::numeric_limits<MeshNode::LocalVertMapIndexT>::max());

  Array<float3> face_centers(faces.size());
  const Bounds<float3> bounds = threading::parallel_reduce(
      faces.index_range(),
      1024,
      negative_bounds(),
      [&](const IndexRange range, const Bounds<float3> &init) {
        Bounds<float3> current = init;
        bld_pbvh_face_centers(to_blood(vert_positions),
                              size_t(vert_positions.size()),
                              faces.data().data(),
                              size_t(faces.data().size()),
                              corner_verts.data(),
                              size_t(corner_verts.size()),
                              int(range.start()),
                              to_blood(face_centers.as_mutable_span().slice(range)),
                              size_t(range.size()),
                              to_blood(current));
        return current;
      },
      merge_bounds);

  const AttributeAccessor attributes = mesh.attributes();
  const VArraySpan hide_vert = *attributes.lookup<bool>(".hide_vert", AttrDomain::Point);
  const VArraySpan material_index = *attributes.lookup<int>("material_index", AttrDomain::Face);

  pbvh.prim_indices_.reinitialize(faces.size());
  array_utils::fill_index_range<int>(pbvh.prim_indices_);

  Vector<MeshNode> &nodes = std::get<Vector<MeshNode>>(pbvh.nodes_);
  build_nodes<MeshNode>(
      material_index,
      leaf_limit,
      bounds,
      face_centers,
      pbvh.prim_indices_,
      nodes,
      [](MeshNode &node, const Span<int> node_faces) { node.face_indices_ = node_faces; });

  build_mesh_leaf_nodes(mesh.verts_num, faces, corner_verts, nodes);

  pbvh.tag_positions_changed(nodes.index_range());

  pbvh.update_bounds_mesh(vert_positions);
  store_bounds_orig(pbvh);

  if (!hide_vert.is_empty()) {
    threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
      for (const int i : range) {
        node_update_visibility_mesh(hide_vert, nodes[i]);
      }
    });
  }

  update_mask_mesh(mesh, nodes.index_range(), pbvh);

  return pbvh;
}

Tree Tree::from_grids(const Mesh &base_mesh, const SubdivCCG &subdiv_ccg)
{
  PRF_scope(ProfileCategory::Core);
  Tree pbvh(Type::Grids);
  const OffsetIndices faces = base_mesh.faces();
  if (faces.is_empty()) {
    return pbvh;
  }

  const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
  const Span<float3> positions = subdiv_ccg.positions;
  if (positions.is_empty()) {
    return pbvh;
  }

  /* We use a lower value here compared to regular mesh sculpting because the number of elements is
   * on average 4x as many due to the prim_indices_ being associated with face corners, not faces.
   */
  constexpr int base_limit = 800;
  const int leaf_limit = std::max(base_limit / key.grid_area, 1);

  Array<float3> face_centers(faces.size());
  const Bounds<float3> bounds = threading::parallel_reduce(
      faces.index_range(),
      leaf_limit,
      negative_bounds(),
      [&](const IndexRange range, const Bounds<float3> &init) {
        Bounds<float3> current = init;
        bld_pbvh_face_grid_centers(to_blood(positions),
                                   size_t(positions.size()),
                                   faces.data().data(),
                                   size_t(faces.data().size()),
                                   key.grid_area,
                                   int(range.start()),
                                   to_blood(face_centers.as_mutable_span().slice(range)),
                                   size_t(range.size()),
                                   to_blood(current));
        return current;
      },
      merge_bounds);

  const AttributeAccessor attributes = base_mesh.attributes();
  const VArraySpan material_index = *attributes.lookup<int>("material_index", AttrDomain::Face);

  Array<int> face_indices(faces.size());
  array_utils::fill_index_range<int>(face_indices);

  Vector<GridsNode> &nodes = std::get<Vector<GridsNode>>(pbvh.nodes_);
  build_nodes<GridsNode>(
      material_index,
      leaf_limit,
      bounds,
      face_centers,
      face_indices,
      nodes,
      [](GridsNode &node, const Span<int> node_faces) { node.prim_indices_ = node_faces; });

  /* Convert face indices into grid indices. */
  pbvh.prim_indices_.reinitialize(faces.total_size());
  {
    int offset = 0;
    for (const int i : nodes.index_range()) {
      for (const int face : nodes[i].prim_indices_) {
        for (const int corner : faces[face]) {
          pbvh.prim_indices_[offset] = corner;
          offset++;
        }
      }
    }
  }

  /* Change the nodes to reference the BVH prim_indices array instead of the local face indices. */
  Array<int> node_grids_num(nodes.size() + 1);
  threading::parallel_for(nodes.index_range(), 16, [&](const IndexRange range) {
    for (const int i : range) {
      node_grids_num[i] = offset_indices::sum_group_sizes(faces, nodes[i].prim_indices_);
    }
  });
  const OffsetIndices<int> node_grid_offsets = offset_indices::accumulate_counts_to_offsets(
      node_grids_num);

  threading::parallel_for(nodes.index_range(), 512, [&](const IndexRange range) {
    for (const int i : range) {
      nodes[i].prim_indices_ = pbvh.prim_indices_.as_span().slice(node_grid_offsets[i]);
    }
  });

  pbvh.tag_positions_changed(nodes.index_range());

  pbvh.update_bounds_grids(positions, key.grid_area);
  store_bounds_orig(pbvh);

  const BitGroupVector<> &grid_hidden = subdiv_ccg.grid_hidden;
  if (!grid_hidden.is_empty()) {
    threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
      for (const int i : range) {
        node_update_visibility_grids(grid_hidden, nodes[i]);
      }
    });
  }

  update_mask_grids(subdiv_ccg, nodes.index_range(), pbvh);

  return pbvh;
}

Tree::Tree(const Type type) : type_(type)
{
  switch (type) {
    case bke::pbvh::Type::Mesh:
      nodes_ = Vector<MeshNode>();
      break;
    case bke::pbvh::Type::Grids:
      nodes_ = Vector<GridsNode>();
      break;
    case bke::pbvh::Type::BMesh:
      nodes_ = Vector<BMeshNode>();
      break;
  }
}

int Tree::nodes_num() const
{
  return std::visit([](const auto &nodes) { return nodes.size(); }, this->nodes_);
}

template<> Span<MeshNode> Tree::nodes() const
{
  return std::get<Vector<MeshNode>>(this->nodes_);
}
template<> Span<GridsNode> Tree::nodes() const
{
  return std::get<Vector<GridsNode>>(this->nodes_);
}
template<> Span<BMeshNode> Tree::nodes() const
{
  return std::get<Vector<BMeshNode>>(this->nodes_);
}
template<> MutableSpan<MeshNode> Tree::nodes()
{
  return std::get<Vector<MeshNode>>(this->nodes_);
}
template<> MutableSpan<GridsNode> Tree::nodes()
{
  return std::get<Vector<GridsNode>>(this->nodes_);
}
template<> MutableSpan<BMeshNode> Tree::nodes()
{
  return std::get<Vector<BMeshNode>>(this->nodes_);
}

Tree::~Tree()
{
  pixels_free(this);
}

void Tree::tag_positions_changed(const IndexMask &node_mask)
{
  bounds_dirty_.resize(std::max(bounds_dirty_.size(), node_mask.min_array_size()), false);
  normals_dirty_.resize(std::max(normals_dirty_.size(), node_mask.min_array_size()), false);
  node_mask.set_bits(bounds_dirty_);
  node_mask.set_bits(normals_dirty_);
  if (this->draw_data) {
    this->draw_data->tag_positions_changed(node_mask);
  }
}

void Tree::tag_visibility_changed(const IndexMask &node_mask)
{
  visibility_dirty_.resize(std::max(visibility_dirty_.size(), node_mask.min_array_size()), false);
  node_mask.set_bits(visibility_dirty_);
  if (this->draw_data) {
    this->draw_data->tag_visibility_changed(node_mask);
  }
}

void Tree::tag_topology_changed(const IndexMask &node_mask)
{
  if (this->draw_data) {
    this->draw_data->tag_topology_changed(node_mask);
  }
}

void Tree::tag_face_sets_changed(const IndexMask &node_mask)
{
  if (this->draw_data) {
    this->draw_data->tag_face_sets_changed(node_mask);
  }
}

void Tree::tag_masks_changed(const IndexMask &node_mask)
{
  if (this->draw_data) {
    this->draw_data->tag_masks_changed(node_mask);
  }
}

void Tree::tag_attribute_changed(const IndexMask &node_mask, const StringRef attribute_name)
{
  if (this->draw_data) {
    this->draw_data->tag_attribute_changed(node_mask, attribute_name);
  }
}

static bool tree_is_empty(const Tree &pbvh)
{
  return std::visit([](const auto &nodes) { return nodes.is_empty(); }, pbvh.nodes_);
}

static Node &first_node(Tree &pbvh)
{
  BLI_assert(!tree_is_empty(pbvh));
  return std::visit([](auto &nodes) -> Node & { return nodes.first(); }, pbvh.nodes_);
}

struct StackItem {
  Node *node;
  bool revisiting;
};

struct PBVHIter {
  Tree *pbvh;
  FunctionRef<bool(Node &)> scb;

  Stack<StackItem, 100> stack;
};

static void pbvh_iter_begin(PBVHIter *iter, Tree &pbvh, FunctionRef<bool(Node &)> scb)
{
  iter->pbvh = &pbvh;
  iter->scb = scb;
  iter->stack.push({&first_node(pbvh), false});
}

static Node *pbvh_iter_next(PBVHIter *iter, Node::Flags leaf_flag)
{
  /* purpose here is to traverse tree, visiting child nodes before their
   * parents, this order is necessary for example computing bounding boxes */

  while (!iter->stack.is_empty()) {
    StackItem item = iter->stack.pop();
    Node *node = item.node;
    bool revisiting = item.revisiting;

    /* on a mesh with no faces this can happen
     * can remove this check if we know meshes have at least 1 face */
    if (node == nullptr) {
      return nullptr;
    }

    /* revisiting node already checked */
    if (revisiting) {
      return node;
    }

    if (iter->scb && !iter->scb(*node)) {
      continue; /* don't traverse, outside of search zone */
    }

    if (node->flag_ & leaf_flag) {
      /* immediately hit leaf node */
      return node;
    }

    /* come back later when children are done */
    iter->stack.push({node, true});

    /* push two child nodes on the stack */
    std::visit(
        [&](auto &nodes) {
          iter->stack.push({&nodes[node->children_offset_ + 1], false});
          iter->stack.push({&nodes[node->children_offset_], false});
        },
        iter->pbvh->nodes_);
  }

  return nullptr;
}

/** \todo Return distance by value from hit_fn. */
static void search_callback_occluded(Tree &pbvh,
                                     const FunctionRef<std::optional<float>(const Node &)> scb,
                                     const FunctionRef<void(Node &node, float *distance)> hit_fn)
{
  if (tree_is_empty(pbvh)) {
    return;
  }

  /* Gather leaf nodes intersecting the ray along with the distance from the ray to the bounds. */
  Vector<std::pair<float, Node *>, 100> hits;
  Stack<Node *, 100> stack;
  stack.push(&first_node(pbvh));
  while (!stack.is_empty()) {
    Node *node = stack.pop();

    const std::optional node_distance = scb(*node);
    if (!node_distance) {
      continue; /* don't traverse, outside of search zone */
    }

    if (node->flag_ & Node::Leaf) {
      hits.append({*node_distance, node});
      continue;
    }

    std::visit(
        [&](auto &nodes) {
          stack.push(&nodes[node->children_offset_ + 1]);
          stack.push(&nodes[node->children_offset_]);
        },
        pbvh.nodes_);
  }

  std::ranges::stable_sort(hits,
                           [](const std::pair<float, Node *> &a,
                              const std::pair<float, Node *> &b) { return a.first < b.first; });

  /* Visit the nodes nearest to farthest. #hit_fn narrows #distance whenever it finds a closer hit,
   * so once a node's bounds start further away than the closest hit so far, neither it nor any
   * later node will contribute. */
  float distance = FLT_MAX;
  for (const auto &[node_distance, node] : hits) {
    if (node_distance >= distance) {
      break;
    }
    hit_fn(*node, &distance);
  }
}

/**
 * Logic used to test whether to use the evaluated mesh for positions.
 * \todo A deeper test of equality of topology array pointers would be better. This is kept for now
 * to avoid changing logic during a refactor.
 */
static bool mesh_topology_count_matches(const Mesh &a, const Mesh &b)
{
  return a.faces_num == b.faces_num && a.corners_num == b.corners_num &&
         a.verts_num == b.verts_num;
}

enum class PositionSource : int8_t {
  Eval,
  EvalDeform,
  Orig,
  RuntimeDeform,
};

struct PositionSourceResult {
  PositionSource cache_source;
  const Mesh *mesh_eval;
};

static PositionSourceResult cache_source_get(const Object &object_orig, const Object &object_eval)
{
  const SculptSession &ss = *object_orig.runtime->sculpt_session;
  const Mesh &mesh_orig = *id_cast<const Mesh *>(object_orig.data);
  BLI_assert(bke::object::pbvh_get(object_orig)->type() == Type::Mesh);
  if (object_orig.mode & (OB_MODE_VERTEX_PAINT | OB_MODE_WEIGHT_PAINT)) {
    if (const Mesh *mesh_eval = BKE_object_get_evaluated_mesh_no_subsurf(&object_eval)) {
      if (mesh_topology_count_matches(*mesh_eval, mesh_orig)) {
        return {PositionSource::Eval, mesh_eval};
      }
    }
    if (!ss.deform_positions.is_empty()) {
      BLI_assert(ss.deform_positions.size() == mesh_orig.verts_num);
      return {PositionSource::RuntimeDeform, nullptr};
    }
    if (const Mesh *mesh_eval = BKE_object_get_mesh_deform_eval(&object_eval)) {
      return {PositionSource::EvalDeform, mesh_eval};
    }
  }

  if (!ss.deform_positions.is_empty()) {
    BLI_assert(ss.deform_positions.size() == mesh_orig.verts_num);
    return {PositionSource::RuntimeDeform, nullptr};
  }

  return {PositionSource::Orig, nullptr};
}

static const SharedCache<Vector<float3>> &vert_normals_cache_eval(const Object &object_orig,
                                                                  const Object &object_eval)
{
  const SculptSession &ss = *object_orig.runtime->sculpt_session;
  const Mesh &mesh_orig = *id_cast<const Mesh *>(object_orig.data);
  BLI_assert(bke::object::pbvh_get(object_orig)->type() == Type::Mesh);

  const PositionSourceResult result = cache_source_get(object_orig, object_eval);
  switch (result.cache_source) {
    case PositionSource::EvalDeform:
      return result.mesh_eval->runtime->vert_normals_true_cache;
    case PositionSource::Eval:
      return result.mesh_eval->runtime->vert_normals_true_cache;
    case PositionSource::RuntimeDeform:
      return ss.vert_normals_deform;
    case PositionSource::Orig:
      return mesh_orig.runtime->vert_normals_true_cache;
  }
  BLI_assert_unreachable();
  return mesh_orig.runtime->vert_normals_true_cache;
}
static SharedCache<Vector<float3>> &vert_normals_cache_eval_for_write(Object &object_orig,
                                                                      Object &object_eval)
{
  return const_cast<SharedCache<Vector<float3>> &>(
      vert_normals_cache_eval(object_orig, object_eval));
}

static const SharedCache<Vector<float3>> &face_normals_cache_eval(const Object &object_orig,
                                                                  const Object &object_eval)
{
  const SculptSession &ss = *object_orig.runtime->sculpt_session;
  const Mesh &mesh_orig = *id_cast<const Mesh *>(object_orig.data);
  BLI_assert(bke::object::pbvh_get(object_orig)->type() == Type::Mesh);
  const PositionSourceResult result = cache_source_get(object_orig, object_eval);
  switch (result.cache_source) {
    case PositionSource::EvalDeform:
      return result.mesh_eval->runtime->face_normals_true_cache;
    case PositionSource::Eval:
      return result.mesh_eval->runtime->face_normals_true_cache;
    case PositionSource::RuntimeDeform:
      return ss.face_normals_deform;
    case PositionSource::Orig:
      return mesh_orig.runtime->face_normals_true_cache;
  }
  BLI_assert_unreachable();
  return mesh_orig.runtime->face_normals_true_cache;
}
static SharedCache<Vector<float3>> &face_normals_cache_eval_for_write(Object &object_orig,
                                                                      Object &object_eval)
{
  return const_cast<SharedCache<Vector<float3>> &>(
      face_normals_cache_eval(object_orig, object_eval));
}

static Span<float3> vert_positions_eval(const Object &object_orig, const Object &object_eval)
{
  const SculptSession &ss = *object_orig.runtime->sculpt_session;
  const Mesh &mesh_orig = *id_cast<const Mesh *>(object_orig.data);
  BLI_assert(bke::object::pbvh_get(object_orig)->type() == Type::Mesh);
  const PositionSourceResult result = cache_source_get(object_orig, object_eval);
  switch (result.cache_source) {
    case PositionSource::EvalDeform:
      return result.mesh_eval->vert_positions();
    case PositionSource::Eval:
      return result.mesh_eval->vert_positions();
    case PositionSource::RuntimeDeform:
      return ss.deform_positions;
    case PositionSource::Orig:
      return mesh_orig.vert_positions();
  }
  BLI_assert_unreachable();
  return mesh_orig.vert_positions();
}

static MutableSpan<float3> vert_positions_eval_for_write(Object &object_orig, Object &object_eval)
{
  SculptSession &ss = *object_orig.runtime->sculpt_session;
  Mesh &mesh_orig = *id_cast<Mesh *>(object_orig.data);
  BLI_assert(bke::object::pbvh_get(object_orig)->type() == Type::Mesh);
  const PositionSourceResult result = cache_source_get(object_orig, object_eval);
  switch (result.cache_source) {
    case PositionSource::EvalDeform:
      return const_cast<Mesh *>(result.mesh_eval)->vert_positions_for_write();
    case PositionSource::Eval:
      return const_cast<Mesh *>(result.mesh_eval)->vert_positions_for_write();
    case PositionSource::RuntimeDeform:
      return BKE_sculptsession_deform_positions_for_write(ss);
    case PositionSource::Orig:
      return mesh_orig.vert_positions_for_write();
  }
  BLI_assert_unreachable();
  return mesh_orig.vert_positions_for_write();
}

Span<float3> vert_positions_eval(const Depsgraph &depsgraph, const Object &object_orig)
{
  const Object &object_eval = *DEG_get_evaluated(&depsgraph, &const_cast<Object &>(object_orig));
  return vert_positions_eval(object_orig, object_eval);
}

Span<float3> vert_positions_eval_from_eval(const Object &object_eval)
{
  BLI_assert(!DEG_is_original(&object_eval));
  const Object &object_orig = *DEG_get_original(&object_eval);
  return vert_positions_eval(object_orig, object_eval);
}

MutableSpan<float3> vert_positions_eval_for_write(const Depsgraph &depsgraph, Object &object_orig)
{
  Object &object_eval = *DEG_get_evaluated(&depsgraph, &object_orig);
  return vert_positions_eval_for_write(object_orig, object_eval);
}

Span<float3> vert_normals_eval(const Depsgraph &depsgraph, const Object &object_orig)
{
  const Object &object_eval = *DEG_get_evaluated(&depsgraph, &object_orig);
  return vert_normals_cache_eval(object_orig, object_eval).data();
}

Span<float3> vert_normals_eval_from_eval(const Object &object_eval)
{
  BLI_assert(!DEG_is_original(&object_eval));
  const Object &object_orig = *DEG_get_original(&object_eval);
  return vert_normals_cache_eval(object_orig, object_eval).data();
}

Span<float3> face_normals_eval_from_eval(const Object &object_eval)
{
  BLI_assert(!DEG_is_original(&object_eval));
  const Object &object_orig = *DEG_get_original(&object_eval);
  return face_normals_cache_eval(object_orig, object_eval).data();
}

static void normals_calc_faces(const Span<float3> positions,
                               const OffsetIndices<int> faces,
                               const Span<int> corner_verts,
                               const Span<int> face_indices,
                               MutableSpan<float3> face_normals)
{
  PRF_scope(ProfileCategory::Core);
  bld_pbvh_face_normals(to_blood(positions),
                        size_t(positions.size()),
                        faces.data().data(),
                        size_t(faces.data().size()),
                        corner_verts.data(),
                        size_t(corner_verts.size()),
                        face_indices.data(),
                        size_t(face_indices.size()),
                        to_blood(face_normals),
                        size_t(face_normals.size()));
}

static void calc_node_face_normals(const Span<float3> positions,
                                   const OffsetIndices<int> faces,
                                   const Span<int> corner_verts,
                                   const Span<MeshNode> nodes,
                                   const IndexMask &nodes_to_update,
                                   MutableSpan<float3> face_normals)
{
  nodes_to_update.foreach_index(
      [&](const int i) {
        normals_calc_faces(positions, faces, corner_verts, nodes[i].faces(), face_normals);
      },
      exec_mode::grain_size(1));
}

static void normals_calc_verts_simple(const GroupedSpan<int> vert_to_face_map,
                                      const Span<float3> face_normals,
                                      const Span<int> verts,
                                      MutableSpan<float3> vert_normals)
{
  PRF_scope(ProfileCategory::Core);
  const Span<int> map_offsets = vert_to_face_map.offsets.data();
  bld_pbvh_vert_normals(map_offsets.data(),
                        size_t(map_offsets.size()),
                        vert_to_face_map.data.data(),
                        size_t(vert_to_face_map.data.size()),
                        to_blood(face_normals),
                        size_t(face_normals.size()),
                        verts.data(),
                        size_t(verts.size()),
                        to_blood(vert_normals),
                        size_t(vert_normals.size()));
}

static void calc_shared_vert_normals(const GroupedSpan<int> vert_to_face_map,
                                     const Span<float3> face_normals,
                                     const Span<int> verts,
                                     MutableSpan<float3> vert_normals)
{
  threading::parallel_for(verts.index_range(), 1024, [&](const IndexRange range) {
    normals_calc_verts_simple(vert_to_face_map, face_normals, verts.slice(range), vert_normals);
  });
}

static void calc_node_vert_normals(const GroupedSpan<int> vert_to_face_map,
                                   const Span<float3> face_normals,
                                   const Span<MeshNode> nodes,
                                   const IndexMask &nodes_to_update,
                                   MutableSpan<float3> vert_normals)
{
  nodes_to_update.foreach_index(
      [&](const int i) {
        normals_calc_verts_simple(vert_to_face_map, face_normals, nodes[i].verts(), vert_normals);
      },
      exec_mode::grain_size(1));
}

/**
 * Gather the vertices of the tagged nodes that are owned by another node. They're deduplicated
 * because a vertex can be shared by more than two nodes, and to make the parallel writes in
 * #calc_shared_vert_normals thread-safe.
 */
static Vector<int> gather_shared_verts(const Span<MeshNode> nodes,
                                       const IndexMask &nodes_to_update,
                                       const int verts_num)
{
  PRF_scope_with_name("shared_verts", ProfileCategory::Core);
  int shared_verts_num = 0;
  nodes_to_update.foreach_index(
      [&](const int i) { shared_verts_num += nodes[i].shared_verts().size(); });

  /* Avoid the overhead of a mesh-sized BitVector when the final number of indices is very small.
   * Though that overhead is quite low, so our threshold to use a BitVector instead is low. */
  if (int64_t(shared_verts_num) * 1024 < verts_num) {
    VectorSet<int> verts;
    verts.reserve(shared_verts_num);
    nodes_to_update.foreach_index(
        [&](const int i) { verts.add_multiple(nodes[i].shared_verts()); });
    return verts.extract_vector();
  }

  Vector<int> verts(shared_verts_num);
  int count = 0;
  Array<uint64_t> visited(int64_t(verts_num) / 64 + 1, 0);
  nodes_to_update.foreach_index([&](const int i) {
    const Span<int> shared_verts = nodes[i].shared_verts();
    count += bld_pbvh_gather_unvisited(shared_verts.data(),
                                       size_t(shared_verts.size()),
                                       visited.data(),
                                       size_t(visited.size()),
                                       verts.data() + count,
                                       size_t(verts.size() - count));
  });
  verts.resize(count);
  return verts;
}

static void update_normals_mesh(Object &object_orig,
                                Object &object_eval,
                                const Span<MeshNode> nodes,
                                const IndexMask &nodes_to_update)
{
  PRF_scope(ProfileCategory::Core);
  /* Position changes are tracked on a per-node level, so all the vertex and face normals for every
   * affected node are recalculated.
   *
   * Node bounds are built from #MeshNode::all_verts(), and nodes are tagged whenever their bounds
   * intersect the changed region. Therefore every face touching a moved vertex is inside a tagged
   * node. Callers that tag nodes without a bounds intersection test must uphold the same
   * guarantee.
   *
   * A face normal only depends on the positions of its own vertices, so the faces of the tagged
   * nodes are exactly the faces with changed normals.
   *
   * A vertex normal depends on the normals of the surrounding faces though, so every vertex of
   * those faces changes, including vertices that didn't move themselves. Such a vertex is still
   * part of the tagged node containing the changed face, but only #MeshNode::verts() is
   * recalculated for each node, which skips the vertices owned by a different node. That owner may
   * not be tagged, since it doesn't necessarily contain a face touching a moved vertex. So the
   * shared vertices of the tagged nodes are gathered and updated separately. */
  Mesh &mesh = *id_cast<Mesh *>(object_orig.data);
  const Span<float3> positions = bke::pbvh::vert_positions_eval_from_eval(object_eval);
  const OffsetIndices faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const GroupedSpan<int> vert_to_face_map = mesh.vert_to_face_map();

  SharedCache<Vector<float3>> &vert_normals_cache = vert_normals_cache_eval_for_write(object_orig,
                                                                                      object_eval);
  SharedCache<Vector<float3>> &face_normals_cache = face_normals_cache_eval_for_write(object_orig,
                                                                                      object_eval);

  Vector<int> shared_verts;

  threading::parallel_invoke(
      [&]() {
        if (face_normals_cache.is_dirty()) {
          face_normals_cache.ensure([&](Vector<float3> &r_data) {
            r_data.resize(faces.size());
            bke::mesh::normals_calc_faces(positions, faces, corner_verts, r_data);
          });
        }
        else {
          face_normals_cache.update([&](Vector<float3> &r_data) {
            calc_node_face_normals(positions, faces, corner_verts, nodes, nodes_to_update, r_data);
          });
        }
      },
      [&]() { shared_verts = gather_shared_verts(nodes, nodes_to_update, positions.size()); });
  const Span<float3> face_normals = face_normals_cache.data();

  if (vert_normals_cache.is_dirty()) {
    vert_normals_cache.ensure([&](Vector<float3> &r_data) {
      r_data.resize(positions.size());
      mesh::normals_calc_verts(
          positions, faces, corner_verts, vert_to_face_map, face_normals, r_data);
    });
  }
  else {
    vert_normals_cache.update([&](Vector<float3> &r_data) {
      calc_node_vert_normals(vert_to_face_map, face_normals, nodes, nodes_to_update, r_data);
      /* Calculated after the node vertices on purpose: a shared vertex may also be owned by
       * another tagged node, in which case its normal is calculated twice rather than from two
       * threads at the same time. */
      calc_shared_vert_normals(vert_to_face_map, face_normals, shared_verts, r_data);
    });
  }
}

void Tree::update_normals(Object &object_orig, Object &object_eval)
{
  PRF_scope(ProfileCategory::Core);
  IndexMaskMemory memory;
  const IndexMask nodes_to_update = IndexMask::from_bits(normals_dirty_, memory);

  switch (this->type()) {
    case Type::Mesh: {
      update_normals_mesh(object_orig, object_eval, this->nodes<MeshNode>(), nodes_to_update);
      break;
    }
    case Type::Grids: {
      SculptSession &ss = *object_orig.runtime->sculpt_session;
      SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      MutableSpan<GridsNode> nodes = this->nodes<GridsNode>();
      IndexMaskMemory memory;
      const IndexMask faces_to_update = nodes_to_face_selection_grids(
          subdiv_ccg, nodes, nodes_to_update, memory);
      BKE_subdiv_ccg_update_normals(subdiv_ccg, faces_to_update);
      break;
    }
    case Type::BMesh: {
      bmesh_normals_update(*this, nodes_to_update);
      break;
    }
  }
  normals_dirty_.clear_and_shrink();
}

void update_normals(const Depsgraph &depsgraph, Object &object_orig, Tree &pbvh)
{
  BLI_assert(DEG_is_original(&object_orig));
  Object &object_eval = *DEG_get_evaluated(&depsgraph, &object_orig);
  pbvh.update_normals(object_orig, object_eval);
}

void update_normals_from_eval(Object &object_eval, Tree &pbvh)
{
  /* Updating the original object's mesh normals caches is necessary because we skip dependency
   * graph updates for sculpt deformations in some cases (so the evaluated object doesn't contain
   * their result), and also because (currently) sculpt deformations skip tagging the mesh normals
   * caches dirty. */
  Object &object_orig = *DEG_get_original(&object_eval);
  pbvh.update_normals(object_orig, object_eval);
}

void update_node_bounds_mesh(const Span<float3> positions, MeshNode &node)
{
  Bounds<float3> bounds = negative_bounds();
  const Span<int> verts = node.all_verts();
  bld_pbvh_add_bounds(to_blood(positions),
                      size_t(positions.size()),
                      verts.data(),
                      size_t(verts.size()),
                      to_blood(bounds));
  node.bounds_ = bounds;
}

void update_node_bounds_grids(const int grid_area, const Span<float3> positions, GridsNode &node)
{
  Bounds<float3> bounds = negative_bounds();
  const Span<int> grids = node.grids();
  bld_pbvh_add_grid_bounds(to_blood(positions),
                           size_t(positions.size()),
                           grid_area,
                           grids.data(),
                           size_t(grids.size()),
                           to_blood(bounds));
  node.bounds_ = bounds;
}

void update_node_bounds_bmesh(BMeshNode &node)
{
  Bounds<float3> bounds = negative_bounds();
  for (const BMVert *vert : node.bm_unique_verts_) {
    math::min_max(float3(vert->co), bounds.min, bounds.max);
  }
  for (const BMVert *vert : node.bm_other_verts_) {
    math::min_max(float3(vert->co), bounds.min, bounds.max);
  }
  node.bounds_ = bounds;
}

void Tree::flush_bounds_to_parents()
{
  IndexMaskMemory memory;
  const IndexMask node_mask = IndexMask::from_bits(bounds_dirty_, memory);

  std::visit(
      [&](auto &nodes) {
        Set<int> nodes_to_update;
        nodes_to_update.reserve(node_mask.size());

        node_mask.foreach_index([&](int i) {
          if (std::optional<int> parent = nodes[i].parent()) {
            nodes_to_update.add(*parent);
          }
        });

        while (!nodes_to_update.is_empty()) {
          const int node_index = *nodes_to_update.begin();
          nodes_to_update.remove(node_index);

          auto &node = nodes[node_index];
          const Bounds<float3> old_bounds = node.bounds_;

          const Bounds<float3> bounds1 = nodes[node.children_offset_].bounds_;
          const Bounds<float3> bounds2 = nodes[node.children_offset_ + 1].bounds_;
          node.bounds_ = bounds::merge(bounds1, bounds2);

          const std::optional<int> parent = node.parent();
          const bool bounds_changed = node.bounds_.min != old_bounds.min ||
                                      node.bounds_.max != old_bounds.max;

          if (bounds_changed && parent) {
            nodes_to_update.add(*parent);
          }
        }
      },
      this->nodes_);
  bounds_dirty_.clear_and_shrink();
}

void Tree::update_bounds_mesh(const Span<float3> vert_positions)
{
  IndexMaskMemory memory;
  const IndexMask nodes_to_update = IndexMask::from_bits(bounds_dirty_, memory);
  if (nodes_to_update.is_empty()) {
    return;
  }
  MutableSpan<MeshNode> nodes = this->nodes<MeshNode>();
  nodes_to_update.foreach_index(
      [&](const int i) { update_node_bounds_mesh(vert_positions, nodes[i]); },
      exec_mode::grain_size(1));
  this->flush_bounds_to_parents();
}

void Tree::update_bounds_grids(const Span<float3> positions, const int grid_area)
{
  IndexMaskMemory memory;
  const IndexMask nodes_to_update = IndexMask::from_bits(bounds_dirty_, memory);
  if (nodes_to_update.is_empty()) {
    return;
  }
  MutableSpan<GridsNode> nodes = this->nodes<GridsNode>();
  nodes_to_update.foreach_index(
      [&](const int i) { update_node_bounds_grids(grid_area, positions, nodes[i]); },
      exec_mode::grain_size(1));
  this->flush_bounds_to_parents();
}

void Tree::update_bounds_bmesh(const BMesh & /*bm*/)
{
  IndexMaskMemory memory;
  const IndexMask nodes_to_update = IndexMask::from_bits(bounds_dirty_, memory);
  if (nodes_to_update.is_empty()) {
    return;
  }
  MutableSpan<BMeshNode> nodes = this->nodes<BMeshNode>();
  nodes_to_update.foreach_index([&](const int i) { update_node_bounds_bmesh(nodes[i]); },
                                exec_mode::grain_size(1));
  this->flush_bounds_to_parents();
}

void Tree::update_bounds(const Depsgraph &depsgraph, const Object &object)
{
  PRF_scope(ProfileCategory::Core);
  switch (this->type()) {
    case Type::Mesh: {
      const Span<float3> positions = bke::pbvh::vert_positions_eval(depsgraph, object);
      this->update_bounds_mesh(positions);
      break;
    }
    case Type::Grids: {
      const SculptSession &ss = *object.runtime->sculpt_session;
      const SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      this->update_bounds_grids(subdiv_ccg.positions, subdiv_ccg.grid_area);
      break;
    }
    case Type::BMesh: {
      const SculptSession &ss = *object.runtime->sculpt_session;
      this->update_bounds_bmesh(*ss.bm);
      break;
    }
  }
}

void store_bounds_orig(Tree &pbvh)
{
  std::visit(
      [](auto &nodes) {
        threading::parallel_for(nodes.index_range(), 256, [&](const IndexRange range) {
          for (const int i : range) {
            nodes[i].bounds_orig_ = nodes[i].bounds_;
          }
        });
      },
      pbvh.nodes_);
}

/** \a state is from Blood: 1 for fully masked, 2 for fully unmasked. */
static void node_set_mask_state(Node &node, const int state)
{
  SET_FLAG_FROM_TEST(node.flag_, state & 1, Node::FullyMasked);
  SET_FLAG_FROM_TEST(node.flag_, state & 2, Node::FullyUnmasked);
}

void node_update_mask_mesh(const Span<float> mask, MeshNode &node)
{
  const Span<int> verts = node.all_verts();
  node_set_mask_state(
      node,
      bld_pbvh_mask_state(mask.data(), size_t(mask.size()), verts.data(), size_t(verts.size())));
}

void update_mask_mesh(const Mesh &mesh, const IndexMask &node_mask, Tree &pbvh)
{
  const MutableSpan<MeshNode> nodes = pbvh.nodes<MeshNode>();
  const AttributeAccessor attributes = mesh.attributes();
  const VArraySpan<float> mask = *attributes.lookup<float>(".sculpt_mask", AttrDomain::Point);
  if (mask.is_empty()) {
    node_mask.foreach_index([&](const int i) {
      nodes[i].flag_ &= ~Node::FullyMasked;
      nodes[i].flag_ |= Node::FullyUnmasked;
    });
    return;
  }

  node_mask.foreach_index([&](const int i) { node_update_mask_mesh(mask, nodes[i]); },
                          exec_mode::grain_size(1));
}

void node_update_mask_grids(const CCGKey &key, const Span<float> masks, GridsNode &node)
{
  const Span<int> grids = node.grids();
  node_set_mask_state(node,
                      bld_pbvh_grid_mask_state(masks.data(),
                                               size_t(masks.size()),
                                               key.grid_area,
                                               grids.data(),
                                               size_t(grids.size())));
}

void update_mask_grids(const SubdivCCG &subdiv_ccg, const IndexMask &node_mask, Tree &pbvh)
{
  const MutableSpan<GridsNode> nodes = pbvh.nodes<GridsNode>();
  const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
  if (subdiv_ccg.masks.is_empty()) {
    node_mask.foreach_index([&](const int i) {
      nodes[i].flag_ &= ~Node::FullyMasked;
      nodes[i].flag_ |= Node::FullyUnmasked;
    });
    return;
  }

  node_mask.foreach_index(
      [&](const int i) { node_update_mask_grids(key, subdiv_ccg.masks, nodes[i]); },
      exec_mode::grain_size(1));
}

void node_update_mask_bmesh(const int mask_offset, BMeshNode &node)
{
  BLI_assert(mask_offset != -1);
  bool fully_masked = true;
  bool fully_unmasked = true;
  for (const BMVert *vert : node.bm_unique_verts_) {
    fully_masked &= BM_ELEM_CD_GET_FLOAT(vert, mask_offset) == 1.0f;
    fully_unmasked &= BM_ELEM_CD_GET_FLOAT(vert, mask_offset) <= 0.0f;
  }
  for (const BMVert *vert : node.bm_other_verts_) {
    fully_masked &= BM_ELEM_CD_GET_FLOAT(vert, mask_offset) == 1.0f;
    fully_unmasked &= BM_ELEM_CD_GET_FLOAT(vert, mask_offset) <= 0.0f;
  }
  SET_FLAG_FROM_TEST(node.flag_, fully_masked, Node::FullyMasked);
  SET_FLAG_FROM_TEST(node.flag_, fully_unmasked, Node::FullyUnmasked);
}

void update_mask_bmesh(const BMesh &bm, const IndexMask &node_mask, Tree &pbvh)
{
  const MutableSpan<BMeshNode> nodes = pbvh.nodes<BMeshNode>();
  const int offset = CustomData_get_offset_named(&bm.vdata, CD_PROP_FLOAT, ".sculpt_mask");
  if (offset == -1) {
    node_mask.foreach_index([&](const int i) {
      nodes[i].flag_ &= ~Node::FullyMasked;
      nodes[i].flag_ |= Node::FullyUnmasked;
    });
    return;
  }

  node_mask.foreach_index([&](const int i) { node_update_mask_bmesh(offset, nodes[i]); },
                          exec_mode::grain_size(1));
}

void node_update_visibility_mesh(const Span<bool> hide_vert, MeshNode &node)
{
  BLI_assert(!hide_vert.is_empty());
  const Span<int> verts = node.all_verts();
  const bool fully_hidden = bld_pbvh_all_hidden(
      to_blood(hide_vert), size_t(hide_vert.size()), verts.data(), size_t(verts.size()));
  SET_FLAG_FROM_TEST(node.flag_, fully_hidden, Node::FullyHidden);
}

static void update_visibility_faces(const Mesh &mesh,
                                    const MutableSpan<MeshNode> nodes,
                                    const IndexMask &node_mask)
{
  const AttributeAccessor attributes = mesh.attributes();
  const VArraySpan<bool> hide_vert = *attributes.lookup<bool>(".hide_vert", AttrDomain::Point);
  if (hide_vert.is_empty()) {
    node_mask.foreach_index([&](const int i) { nodes[i].flag_ &= ~Node::FullyHidden; });
    return;
  }

  node_mask.foreach_index([&](const int i) { node_update_visibility_mesh(hide_vert, nodes[i]); },
                          exec_mode::grain_size(1));
}

/** The bits of all grids, for Blood. Empty when nothing is hidden. */
struct HiddenBits {
  const uint64_t *data = nullptr;
  size_t size = 0;
  /** Number of bits from one grid to the next. */
  int stride = 0;

  HiddenBits(const BitGroupVector<> &grid_hidden)
  {
    if (grid_hidden.is_empty()) {
      return;
    }
    static_assert(sizeof(bits::BitInt) == sizeof(uint64_t));
    const BitSpan bits = grid_hidden.all_bits();
    this->data = reinterpret_cast<const uint64_t *>(bits.data());
    this->size = size_t((bits.size() + 63) / 64);
    this->stride = int(bits.size() / grid_hidden.size());
  }
};

void node_update_visibility_grids(const BitGroupVector<> &grid_hidden, GridsNode &node)
{
  BLI_assert(!grid_hidden.is_empty());
  const HiddenBits hidden(grid_hidden);
  const bool fully_hidden = bld_pbvh_all_grids_hidden(hidden.data,
                                                      hidden.size,
                                                      hidden.stride,
                                                      int(grid_hidden.group_size()),
                                                      node.prim_indices_.data(),
                                                      size_t(node.prim_indices_.size()));
  SET_FLAG_FROM_TEST(node.flag_, fully_hidden, Node::FullyHidden);
}

static void update_visibility_grids(const SubdivCCG &subdiv_ccg,
                                    const MutableSpan<GridsNode> nodes,
                                    const IndexMask &node_mask)
{
  const BitGroupVector<> &grid_hidden = subdiv_ccg.grid_hidden;
  if (grid_hidden.is_empty()) {
    node_mask.foreach_index([&](const int i) { nodes[i].flag_ &= ~Node::FullyHidden; });
    return;
  }

  node_mask.foreach_index(
      [&](const int i) { node_update_visibility_grids(grid_hidden, nodes[i]); },
      exec_mode::grain_size(1));
}

void node_update_visibility_bmesh(BMeshNode &node)
{
  const bool unique_hidden = std::all_of(
      node.bm_unique_verts_.begin(), node.bm_unique_verts_.end(), [&](const BMVert *vert) {
        return BM_elem_flag_test(vert, BM_ELEM_HIDDEN);
      });
  const bool other_hidden = std::all_of(
      node.bm_other_verts_.begin(), node.bm_other_verts_.end(), [&](const BMVert *vert) {
        return BM_elem_flag_test(vert, BM_ELEM_HIDDEN);
      });
  SET_FLAG_FROM_TEST(node.flag_, unique_hidden && other_hidden, Node::FullyHidden);
}

static void update_visibility_bmesh(const MutableSpan<BMeshNode> nodes, const IndexMask &node_mask)
{
  node_mask.foreach_index([&](const int i) { node_update_visibility_bmesh(nodes[i]); },
                          exec_mode::grain_size(1));
}

void Tree::update_visibility(const Object &object)
{
  PRF_scope(ProfileCategory::Core);
  IndexMaskMemory memory;
  const IndexMask node_mask = IndexMask::from_bits(visibility_dirty_, memory);
  if (node_mask.is_empty()) {
    return;
  }
  visibility_dirty_.clear_and_shrink();
  switch (this->type()) {
    case Type::Mesh: {
      const Mesh &mesh = *id_cast<const Mesh *>(object.data);
      update_visibility_faces(mesh, this->nodes<MeshNode>(), node_mask);
      break;
    }
    case Type::Grids: {
      const SculptSession &ss = *object.runtime->sculpt_session;
      update_visibility_grids(*ss.subdiv_ccg, this->nodes<GridsNode>(), node_mask);
      break;
    }
    case Type::BMesh: {
      update_visibility_bmesh(this->nodes<BMeshNode>(), node_mask);
      break;
    }
  }
}

int count_grid_quads(const BitGroupVector<> &grid_hidden,
                     const Span<int> grid_indices,
                     int gridsize,
                     int display_gridsize)
{
  const int gridarea = (gridsize - 1) * (gridsize - 1);
  if (grid_hidden.is_empty()) {
    return gridarea * grid_indices.size();
  }

  const HiddenBits hidden(grid_hidden);
  return bld_pbvh_count_grid_quads(hidden.data,
                                   hidden.size,
                                   hidden.stride,
                                   grid_indices.data(),
                                   size_t(grid_indices.size()),
                                   gridsize,
                                   display_gridsize);
}

}  // namespace bke::pbvh

namespace bke::pbvh {

IndexMask nodes_to_face_selection_grids(const SubdivCCG &subdiv_ccg,
                                        const Span<GridsNode> nodes,
                                        const IndexMask &nodes_mask,
                                        IndexMaskMemory &memory)
{
  const RankedBitSpan grid_to_face_map = subdiv_ccg.grid_to_face_map;
  /* Using a #VectorSet for index deduplication would also work, but the performance gets much
   * worse with large selections since the loop would be single-threaded. A boolean array has an
   * overhead regardless of selection size, but that is small. */
  Array<bool> faces_to_update(subdiv_ccg.faces.size(), false);
  nodes_mask.foreach_index(
      [&](const int i) {
        for (const int grid : nodes[i].grids()) {
          faces_to_update[grid_to_face_map.rank(grid)] = true;
        }
      },
      exec_mode::grain_size(1));
  return IndexMask::from_bools(faces_to_update, memory);
}

Bounds<float3> bounds_get(const Tree &pbvh)
{
  return std::visit(
      [](auto &nodes) -> Bounds<float3> {
        if (nodes.is_empty()) {
          return Bounds<float3>(float3(0));
        }
        return nodes.first().bounds_;
      },
      pbvh.nodes_);
}

}  // namespace bke::pbvh

/***************************** Node Access ***********************************/

void BKE_pbvh_mark_rebuild_pixels(bke::pbvh::Tree &pbvh)
{
  if (pbvh.pixels_) {
    pbvh.pixels_->flags.dirty = true;
  }
}

void BKE_pbvh_node_fully_hidden_set(bke::pbvh::Node &node, int fully_hidden)
{
  BLI_assert(node.flag_ & bke::pbvh::Node::Leaf);

  if (fully_hidden) {
    node.flag_ |= bke::pbvh::Node::FullyHidden;
  }
  else {
    node.flag_ &= ~bke::pbvh::Node::FullyHidden;
  }
}

bool BKE_pbvh_node_fully_hidden_get(const bke::pbvh::Node &node)
{
  return (node.flag_ & bke::pbvh::Node::Leaf) && (node.flag_ & bke::pbvh::Node::FullyHidden);
}

void BKE_pbvh_node_fully_masked_set(bke::pbvh::Node &node, int fully_masked)
{
  BLI_assert(node.flag_ & bke::pbvh::Node::Leaf);

  if (fully_masked) {
    node.flag_ |= bke::pbvh::Node::FullyMasked;
  }
  else {
    node.flag_ &= ~bke::pbvh::Node::FullyMasked;
  }
}

bool BKE_pbvh_node_fully_masked_get(const bke::pbvh::Node &node)
{
  return (node.flag_ & bke::pbvh::Node::Leaf) && (node.flag_ & bke::pbvh::Node::FullyMasked);
}

void BKE_pbvh_node_fully_unmasked_set(bke::pbvh::Node &node, int fully_masked)
{
  BLI_assert(node.flag_ & bke::pbvh::Node::Leaf);

  if (fully_masked) {
    node.flag_ |= bke::pbvh::Node::FullyUnmasked;
  }
  else {
    node.flag_ &= ~bke::pbvh::Node::FullyUnmasked;
  }
}

bool BKE_pbvh_node_fully_unmasked_get(const bke::pbvh::Node &node)
{
  return (node.flag_ & bke::pbvh::Node::Leaf) && (node.flag_ & bke::pbvh::Node::FullyUnmasked);
}

namespace bke::pbvh {

Span<int> node_face_indices_calc_grids(const SubdivCCG &subdiv_ccg,
                                       const GridsNode &node,
                                       Vector<int> &faces)
{
  faces.clear();
  const RankedBitSpan grid_to_face_map = subdiv_ccg.grid_to_face_map;
  int prev_face = -1;
  for (const int grid : node.grids()) {
    const int face = grid_to_face_map.rank(grid);
    if (face != prev_face) {
      faces.append(face);
      prev_face = face;
    }
  }
  return faces.as_span();
}

}  // namespace bke::pbvh

void BKE_pbvh_node_get_bm_orco_data(const bke::pbvh::BMeshNode &node,
                                    Span<float3> &r_orig_positions,
                                    Span<int3> &r_orig_tris)
{
  r_orig_positions = node.orig_positions_;
  r_orig_tris = node.orig_tris_;
}

/********************************* Ray-cast ***********************************/

namespace bke::pbvh {

struct RaycastData {
  IsectRayAABB_Precalc ray;
  bool original;
};

static std::optional<float> ray_aabb_intersect(const Node &node, const RaycastData &rcd)
{
  const Bounds<float3> &bounds = rcd.original ? node.bounds_orig_ : node.bounds_;
  float distance;
  if (!isect_ray_aabb_v3(&rcd.ray, bounds.min, bounds.max, &distance)) {
    return std::nullopt;
  }
  return distance;
}

void raycast(Tree &pbvh,
             const FunctionRef<void(Node &node, float *distance)> hit_fn,
             const float3 &ray_start,
             const float3 &ray_normal,
             bool original)
{
  PRF_scope(ProfileCategory::Core);
  RaycastData rcd;

  isect_ray_aabb_v3_precalc(&rcd.ray, ray_start, ray_normal);
  rcd.original = original;

  search_callback_occluded(
      pbvh, [&](const Node &node) { return ray_aabb_intersect(node, rcd); }, hit_fn);
}

bool ray_face_intersection_quad(const float3 &ray_start,
                                const IsectRayPrecalc *isect_precalc,
                                const float3 &t0,
                                const float3 &t1,
                                const float3 &t2,
                                const float3 &t3,
                                float *depth)
{
  return ray_face_intersection_tri(ray_start, isect_precalc, t0, t1, t2, depth) ||
         ray_face_intersection_tri(ray_start, isect_precalc, t0, t2, t3, depth);
}

bool ray_face_intersection_tri(const float3 &ray_start,
                               const IsectRayPrecalc *isect_precalc,
                               const float3 &t0,
                               const float3 &t1,
                               const float3 &t2,
                               float *depth)
{
  float depth_test;
  if (isect_ray_tri_watertight_v3(ray_start, isect_precalc, t0, t1, t2, &depth_test, nullptr) &&
      (depth_test < *depth))
  {
    *depth = depth_test;
    return true;
  }

  return false;
}

/* Take advantage of the fact we know this won't be an intersection.
 * Just handle ray-tri edges. */
static float dist_squared_ray_to_tri_v3_fast(const float3 &ray_origin,
                                             const float3 &ray_direction,
                                             const float3 &v0,
                                             const float3 &v1,
                                             const float3 &v2,
                                             float3 &r_point,
                                             float *r_depth)
{
  const float *tri[3] = {v0, v1, v2};
  float dist_sq_best = FLT_MAX;
  for (int i = 0, j = 2; i < 3; j = i++) {
    float3 point_test;
    float depth_test = FLT_MAX;
    const float dist_sq_test = dist_squared_ray_to_seg_v3(
        ray_origin, ray_direction, tri[i], tri[j], point_test, &depth_test);
    if (dist_sq_test < dist_sq_best || i == 0) {
      copy_v3_v3(r_point, point_test);
      *r_depth = depth_test;
      dist_sq_best = dist_sq_test;
    }
  }
  return dist_sq_best;
}

bool ray_face_nearest_quad(const float3 &ray_start,
                           const float3 &ray_normal,
                           const float3 &t0,
                           const float3 &t1,
                           const float3 &t2,
                           const float3 &t3,
                           float *r_depth,
                           float *dist_sq)
{
  if (!ray_face_nearest_tri(ray_start, ray_normal, t0, t1, t2, r_depth, dist_sq)) {
    return false;
  }
  ray_face_nearest_tri(ray_start, ray_normal, t0, t2, t3, r_depth, dist_sq);
  return true;
}

bool ray_face_nearest_tri(const float3 &ray_start,
                          const float3 &ray_normal,
                          const float3 &t0,
                          const float3 &t1,
                          const float3 &t2,
                          float *r_depth,
                          float *dist_sq)
{
  float dist_sq_test;
  float3 co;
  float depth_test;

  if ((dist_sq_test = dist_squared_ray_to_tri_v3_fast(
           ray_start, ray_normal, t0, t1, t2, co, &depth_test)) < *dist_sq)
  {
    *dist_sq = dist_sq_test;
    *r_depth = depth_test;
    return true;
  }

  return false;
}

/**
 * For meshes that are deformed, \a node_positions only has the vertices of the node.
 * This finds the index in there for each corner of its faces.
 */
static Vector<int> calc_local_corner_verts(const MeshNode &node,
                                           const Span<float3> node_positions,
                                           const OffsetIndices<int> faces,
                                           const Span<int> corner_verts)
{
  Vector<int> local_verts;
  if (node_positions.is_empty()) {
    return local_verts;
  }
  local_verts.reserve(node.corners_num());
  for (const int face : node.faces()) {
    for (const int vert : corner_verts.slice(faces[face])) {
      local_verts.append(node.vert_indices_.index_of(vert));
    }
  }
  return local_verts;
}

bool node_raycast_mesh(const MeshNode &node,
                       const Span<float3> node_positions,
                       const Span<float3> vert_positions,
                       const OffsetIndices<int> faces,
                       const Span<int> corner_verts,
                       const Span<int3> corner_tris,
                       const Span<bool> hide_poly,
                       const float3 &ray_start,
                       const float3 &ray_normal,
                       IsectRayPrecalc *isect_precalc,
                       float *depth,
                       int &r_active_vertex,
                       int &r_active_face_index,
                       float3 &r_face_normal)
{
  const Span<int> face_indices = node.faces();

  const Span<float3> positions = node_positions.is_empty() ? vert_positions : node_positions;
  const Vector<int> local_verts = calc_local_corner_verts(
      node, node_positions, faces, corner_verts);
  BloodHit hit = {};
  hit.depth = *depth;
  bld_pbvh_raycast_faces(
      face_indices.data(),
      size_t(face_indices.size()),
      to_blood(positions),
      size_t(positions.size()),
      local_verts.data(),
      size_t(local_verts.size()),
      faces.data().data(),
      size_t(faces.data().size()),
      corner_verts.data(),
      size_t(corner_verts.size()),
      reinterpret_cast<const int32_t (*)[3]>(corner_tris.data()),
      size_t(corner_tris.size()),
      to_blood(hide_poly),
      size_t(hide_poly.size()),
      to_blood(ray_start),
      to_blood(ray_normal),
      reinterpret_cast<const blender_pbvh_PbvhRayAxes *>(isect_precalc),
      &hit);
  if (!hit.is_hit) {
    return false;
  }
  *depth = hit.depth;
  r_active_vertex = hit.vert;
  r_active_face_index = hit.item;
  r_face_normal = float3(hit.normal.x, hit.normal.y, hit.normal.z);
  return true;
}

bool node_raycast_grids(const SubdivCCG &subdiv_ccg,
                        GridsNode &node,
                        const Span<float3> node_positions,
                        const float3 &ray_start,
                        const float3 &ray_normal,
                        const IsectRayPrecalc *isect_precalc,
                        float *depth,
                        SubdivCCGCoord &r_active_vertex,
                        int &r_active_grid_index,
                        float3 &r_face_normal)
{
  const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
  const Span<int> grids = node.grids();
  const HiddenBits hidden(subdiv_ccg.grid_hidden);
  const Span<float3> positions = node_positions.is_empty() ? subdiv_ccg.positions.as_span() :
                                                             node_positions;
  BloodHit hit = {};
  hit.depth = *depth;
  bld_pbvh_raycast_grids(
      grids.data(),
      size_t(grids.size()),
      to_blood(positions),
      size_t(positions.size()),
      !node_positions.is_empty(),
      key.grid_size,
      hidden.data,
      hidden.size,
      hidden.stride,
      to_blood(ray_start),
      to_blood(ray_normal),
      reinterpret_cast<const blender_pbvh_PbvhRayAxes *>(isect_precalc),
      &hit);
  if (!hit.is_hit) {
    return false;
  }
  *depth = hit.depth;
  r_active_vertex = SubdivCCGCoord{hit.item, short(hit.x), short(hit.y)};
  r_active_grid_index = hit.item;
  r_face_normal = float3(hit.normal.x, hit.normal.y, hit.normal.z);
  return true;
}

void clip_ray_ortho(
    Tree &pbvh, bool original, float ray_start[3], float ray_end[3], float ray_normal[3])
{
  if (tree_is_empty(pbvh)) {
    return;
  }
  Bounds<float3> bounds = original ? first_node(pbvh).bounds_orig() : first_node(pbvh).bounds();
  bld_pbvh_clip_ray(to_blood(bounds),
                    to_blood(float3(ray_normal)),
                    reinterpret_cast<BloodV3 *>(ray_start),
                    reinterpret_cast<BloodV3 *>(ray_end));
}

/* -------------------------------------------------------------------- */

static std::optional<float> nearest_to_ray_aabb_dist_sq(
    const Node &node, const DistRayAABB_Precalc &dist_ray_to_aabb_precalc, const bool original)
{
  const Bounds<float3> &bounds = original ? node.bounds_orig_ : node.bounds_;

  float co_dummy[3], depth;
  const float distance = dist_squared_ray_to_aabb_v3(
      &dist_ray_to_aabb_precalc, bounds.min, bounds.max, co_dummy, &depth);
  /* Ideally we would skip distances outside the range. */
  if (depth <= 0.0f) {
    return std::nullopt;
  }
  return distance;
}

void find_nearest_to_ray(Tree &pbvh,
                         const FunctionRef<void(Node &node, float *distance)> fn,
                         const float3 &ray_start,
                         const float3 &ray_normal,
                         const bool original)
{
  const DistRayAABB_Precalc ray_dist_precalc = dist_squared_ray_to_aabb_v3_precalc(ray_start,
                                                                                   ray_normal);

  search_callback_occluded(
      pbvh,
      [&](const Node &node) {
        return nearest_to_ray_aabb_dist_sq(node, ray_dist_precalc, original);
      },
      fn);
}

static bool pbvh_faces_node_nearest_to_ray(const MeshNode &node,
                                           const Span<float3> node_positions,
                                           const Span<float3> vert_positions,
                                           const OffsetIndices<int> faces,
                                           const Span<int> corner_verts,
                                           const Span<int3> corner_tris,
                                           const Span<bool> hide_poly,
                                           const float3 &ray_start,
                                           const float3 &ray_normal,
                                           float *r_depth,
                                           float *dist_sq)
{
  const Span<int> face_indices = node.faces();

  const Span<float3> positions = node_positions.is_empty() ? vert_positions : node_positions;
  const Vector<int> local_verts = calc_local_corner_verts(
      node, node_positions, faces, corner_verts);
  BloodHit hit = {};
  hit.depth = *r_depth;
  hit.dist_sq = *dist_sq;
  bld_pbvh_nearest_face(
      face_indices.data(),
      size_t(face_indices.size()),
      to_blood(positions),
      size_t(positions.size()),
      local_verts.data(),
      size_t(local_verts.size()),
      faces.data().data(),
      size_t(faces.data().size()),
      corner_verts.data(),
      size_t(corner_verts.size()),
      reinterpret_cast<const int32_t (*)[3]>(corner_tris.data()),
      size_t(corner_tris.size()),
      to_blood(hide_poly),
      size_t(hide_poly.size()),
      to_blood(ray_start),
      to_blood(ray_normal),
      &hit);
  if (!hit.is_hit) {
    return false;
  }
  *r_depth = hit.depth;
  *dist_sq = hit.dist_sq;
  return true;
}

static bool pbvh_grids_node_nearest_to_ray(const SubdivCCG &subdiv_ccg,
                                           GridsNode &node,
                                           const Span<float3> node_positions,
                                           const float ray_start[3],
                                           const float ray_normal[3],
                                           float *r_depth,
                                           float *dist_sq)
{
  const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
  const Span<int> grids = node.grids();
  const HiddenBits hidden(subdiv_ccg.grid_hidden);
  const Span<float3> positions = node_positions.is_empty() ? subdiv_ccg.positions.as_span() :
                                                             node_positions;
  BloodHit hit = {};
  hit.depth = *r_depth;
  hit.dist_sq = *dist_sq;
  bld_pbvh_nearest_grid(
      grids.data(),
      size_t(grids.size()),
      to_blood(positions),
      size_t(positions.size()),
      !node_positions.is_empty(),
      key.grid_size,
      hidden.data,
      hidden.size,
      hidden.stride,
      to_blood(float3(ray_start)),
      to_blood(float3(ray_normal)),
      &hit);
  if (!hit.is_hit) {
    return false;
  }
  *r_depth = hit.depth;
  *dist_sq = hit.dist_sq;
  return true;
}

bool find_nearest_to_ray_node(Tree &pbvh,
                              Node &node,
                              const Span<float3> node_positions,
                              bool use_origco,
                              const Span<float3> vert_positions,
                              const OffsetIndices<int> faces,
                              const Span<int> corner_verts,
                              const Span<int3> corner_tris,
                              const Span<bool> hide_poly,
                              const SubdivCCG *subdiv_ccg,
                              const float ray_start[3],
                              const float ray_normal[3],
                              float *depth,
                              float *dist_sq)
{
  if (node.flag_ & Node::FullyHidden) {
    return false;
  }
  switch (pbvh.type()) {
    case Type::Mesh:
      return pbvh_faces_node_nearest_to_ray(static_cast<MeshNode &>(node),
                                            node_positions,
                                            vert_positions,
                                            faces,
                                            corner_verts,
                                            corner_tris,
                                            hide_poly,
                                            ray_start,
                                            ray_normal,
                                            depth,
                                            dist_sq);
    case Type::Grids:
      return pbvh_grids_node_nearest_to_ray(*subdiv_ccg,
                                            static_cast<GridsNode &>(node),
                                            node_positions,
                                            ray_start,
                                            ray_normal,
                                            depth,
                                            dist_sq);
    case Type::BMesh:
      return bmesh_node_nearest_to_ray(
          static_cast<BMeshNode &>(node), ray_start, ray_normal, depth, dist_sq, use_origco);
  }
  BLI_assert_unreachable();
  return false;
}

enum class PlaneAABBIsect : int8_t {
  Inside,
  Outside,
  Intersect,
};

/* Adapted from:
 * http://www.gamedev.net/community/forums/topic.asp?topic_id=512123
 * Returns true if the AABB is at least partially within the frustum
 * (ok, not a real frustum), false otherwise.
 */
static PlaneAABBIsect test_frustum_aabb(const Bounds<float3> &bounds,
                                        const Span<float4> frustum_planes)
{
  PlaneAABBIsect ret = PlaneAABBIsect::Inside;

  for (const int i : frustum_planes.index_range()) {
    float vmin[3], vmax[3];

    for (int axis = 0; axis < 3; axis++) {
      if (frustum_planes[i][axis] < 0) {
        vmin[axis] = bounds.min[axis];
        vmax[axis] = bounds.max[axis];
      }
      else {
        vmin[axis] = bounds.max[axis];
        vmax[axis] = bounds.min[axis];
      }
    }

    if (dot_v3v3(frustum_planes[i], vmin) + frustum_planes[i][3] < 0) {
      return PlaneAABBIsect::Outside;
    }
    if (dot_v3v3(frustum_planes[i], vmax) + frustum_planes[i][3] <= 0) {
      ret = PlaneAABBIsect::Intersect;
    }
  }

  return ret;
}

bool node_frustum_contain_aabb(const Node &node, const Span<float4> frustum_planes)
{
  return test_frustum_aabb(node.bounds_, frustum_planes) != PlaneAABBIsect::Outside;
}

bool node_frustum_exclude_aabb(const Node &node, const Span<float4> frustum_planes)
{
  return test_frustum_aabb(node.bounds_, frustum_planes) != PlaneAABBIsect::Inside;
}

}  // namespace bke::pbvh

void BKE_pbvh_vert_coords_apply(bke::pbvh::Tree &pbvh, const Span<float3> vert_positions)
{
  using namespace blender::bke::pbvh;
  pbvh.tag_positions_changed(IndexRange(pbvh.nodes_num()));
  pbvh.update_bounds_mesh(vert_positions);
  store_bounds_orig(pbvh);
}

int BKE_pbvh_debug_draw_gen_get(bke::pbvh::Node &node)
{
  return node.debug_draw_gen_;
}

void BKE_pbvh_sync_visibility_from_verts(Object &object)
{
  using namespace blender::bke;
  const SculptSession &ss = *object.runtime->sculpt_session;
  switch (object::pbvh_get(object)->type()) {
    case bke::pbvh::Type::Mesh: {
      Mesh &mesh = *id_cast<Mesh *>(object.data);
      mesh_hide_vert_flush(mesh);
      break;
    }
    case bke::pbvh::Type::BMesh: {
      BMesh &bm = *ss.bm;
      BMIter iter;
      BMVert *v;
      BMEdge *e;
      BMFace *f;

      BM_ITER_MESH (f, &iter, &bm, BM_FACES_OF_MESH) {
        BM_elem_flag_disable(f, BM_ELEM_HIDDEN);
      }

      BM_ITER_MESH (e, &iter, &bm, BM_EDGES_OF_MESH) {
        BM_elem_flag_disable(e, BM_ELEM_HIDDEN);
      }

      BM_ITER_MESH (v, &iter, &bm, BM_VERTS_OF_MESH) {
        if (!BM_elem_flag_test(v, BM_ELEM_HIDDEN)) {
          continue;
        }
        BMIter iter_l;
        BMLoop *l;

        BM_ITER_ELEM (l, &iter_l, v, BM_LOOPS_OF_VERT) {
          BM_elem_flag_enable(l->e, BM_ELEM_HIDDEN);
          BM_elem_flag_enable(l->f, BM_ELEM_HIDDEN);
        }
      }
      break;
    }
    case bke::pbvh::Type::Grids: {
      Mesh &mesh = *id_cast<Mesh *>(object.data);
      const SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      const BitGroupVector<> &grid_hidden = subdiv_ccg.grid_hidden;
      const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
      const OffsetIndices faces = mesh.faces();

      IndexMaskMemory memory;
      const IndexMask hidden_faces =
          !grid_hidden.is_empty() ?
              IndexMask::from_predicate(
                  faces.index_range(),
                  memory,
                  [&](const int i) {
                    const IndexRange face = faces[i];
                    return std::any_of(face.begin(), face.end(), [&](const int corner) {
                      return grid_hidden[corner][key.grid_area - 1];
                    });
                  },
                  exec_mode::grain_size(1024)) :
              IndexMask();

      MutableAttributeAccessor attributes = mesh.attributes_for_write();
      if (hidden_faces.is_empty()) {
        attributes.remove(".hide_poly");
      }
      else {
        SpanAttributeWriter<bool> hide_poly = attributes.ensure_for_write_span<bool>(
            ".hide_poly", AttrDomain::Face, AttributeInitConstruct());
        hide_poly.span.fill(false);
        index_mask::masked_fill(hide_poly.span, true, hidden_faces);
        hide_poly.finish();
      }

      mesh_hide_face_flush(mesh);
      break;
    }
  }
}

namespace bke::pbvh {

IndexMask all_leaf_nodes(const Tree &pbvh, IndexMaskMemory &memory)
{
  return std::visit(
      [&](const auto &nodes) {
        return IndexMask::from_predicate(nodes.index_range(), memory, [&](const int i) {
          return (nodes[i].flag_ & Node::Leaf) != 0;
        });
      },
      pbvh.nodes_);
}

static Vector<Node *> search_gather(Tree &pbvh,
                                    const FunctionRef<bool(Node &)> scb,
                                    Node::Flags leaf_flag)
{
  if (tree_is_empty(pbvh)) {
    return {};
  }

  PBVHIter iter;
  Vector<Node *> nodes;

  pbvh_iter_begin(&iter, pbvh, scb);

  Node *node;
  while ((node = pbvh_iter_next(&iter, leaf_flag))) {
    if (node->flag_ & leaf_flag) {
      nodes.append(node);
    }
  }

  return nodes;
}

IndexMask search_nodes(const Tree &pbvh,
                       IndexMaskMemory &memory,
                       FunctionRef<bool(const Node &)> filter_fn)
{
  Vector<Node *> nodes = search_gather(
      const_cast<Tree &>(pbvh), [&](Node &node) { return filter_fn(node); }, Node::Leaf);
  Array<int> indices(nodes.size());
  std::visit(
      [&](const auto &pbvh_nodes) {
        using VectorT = std::decay_t<decltype(pbvh_nodes)>;
        for (const int i : nodes.index_range()) {
          indices[i] = static_cast<typename VectorT::value_type *>(nodes[i]) - pbvh_nodes.data();
        }
      },
      pbvh.nodes_);
  std::ranges::sort(indices);
  return IndexMask::from_indices(indices.as_span(), memory);
}

}  // namespace bke::pbvh
}  // namespace blender
