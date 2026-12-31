/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_boolean_manifold.blood`. */

#ifdef WITH_MANIFOLD
#  include <iostream>

#  include "BLI_array.hh"
#  include "BLI_array_utils.hh"
#  include "BLI_math_geom_c.hh"
#  include "BLI_math_matrix.hh"
#  include "BLI_math_matrix_c.hh"
#  include "BLI_math_matrix_types.hh"
#  include "BLI_math_vector.hh"
#  include "BLI_math_vector_types.hh"
#  include "BLI_offset_indices.hh"
#  include "BLI_span.hh"
#  include "BLI_task.hh"
#  include "BLI_vector.hh"

#  include "BKE_attribute.hh"
#  include "BKE_attribute_math.hh"
#  include "BKE_deform.hh"
#  include "BKE_geometry_set.hh"
#  include "BKE_instances.hh"
#  include "BKE_lib_id.hh"
#  include "BKE_mesh.hh"
#  include "BKE_mesh_edges.hh"

#  include "GEO_realize_instances.hh"

#  include "mesh_boolean_intern.hh"
#  include "mesh_boolean_manifold.hh"

#  include "manifold/manifold.h"

#  include "blender_blood.h"

using manifold::Manifold;
using manifold::MeshGL;

namespace blender::geometry::boolean {

using BloodFloat3 = blender_mesh_boolean_manifold_Float3;
using BloodEdge = blender_mesh_boolean_manifold_Edge;
using BloodTri = blender_mesh_boolean_manifold_Tri;

static_assert(sizeof(float3) == sizeof(BloodFloat3));
static_assert(sizeof(int2) == sizeof(BloodEdge));
static_assert(sizeof(int3) == sizeof(BloodTri));

/* Every slice is a pointer and a size. */
#  define SLICE(span) (span).data(), size_t((span).size())
#  define SLICE_AS(T, span) reinterpret_cast<T *>((span).data()), size_t((span).size())

/**
 * Create and return the Manifold library's internal #Manifold class instance
 * to represent the subset \a joined_mesh which came from the input
 * mesh with index \a mesh_index.  We can tell which elements are in the
 * subset using \a mesh_offsets.
 * This is done using Manifold's #MeshGL struct, which has linearized
 * vector of x, y, z coordinates in its #vertProperties,
 * where the index divided by 3 is the input "vertex index".
 * It also has a linearized list of the triples of vertex indices that
 * give the triangulation of the mesh faces, where the index divided
 * by 3 is the "triangle index".
 * The #faceID vector is indexed by triangle index, and gives the
 * original mesh face index in the joined mesh..
 * It also sets up #runIndex and #runOriginalID so that when we
 * access OriginalId's in the output, they will be \a mesh_index.
 */
static void get_manifold(Manifold &manifold,
                         const Span<const Mesh *> meshes,
                         int mesh_index,
                         const MeshOffsets &mesh_offsets)
{
  /* Use the original mesh for simplicity for some things, and use the joined mesh for data that
   * could have been affected by a transform input. A potential optimization would be retrieving
   * the data from an original mesh instead if the corresponding transform was the identity. */
  const Mesh &mesh = *meshes[mesh_index];
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();

  MeshGL meshgl;

  constexpr int props_num = 3;
  meshgl.numProp = props_num;
  meshgl.vertProperties.resize(size_t(mesh.verts_num) * props_num);
  array_utils::copy(mesh.vert_positions(), MutableSpan(meshgl.vertProperties).cast<float3>());

  const int face_start = mesh_offsets.face_start[mesh_index];

  meshgl.faceID.resize(corner_tris.size());
  /* Inlined copy of #corner_tris_calc_face_indices with an offset added to the face index. */
  MutableSpan face_ids = MutableSpan(meshgl.faceID);
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      const IndexRange face = faces[i];
      const int start = poly_to_tri_count(int(i), int(face.start()));
      const int num = bke::mesh::face_triangles_num(int(face.size()));
      face_ids.slice(start, num).fill(uint32_t(i + face_start));
    }
  });

  meshgl.triVerts.resize(corner_tris.size() * 3);
  MutableSpan vert_tris = MutableSpan(meshgl.triVerts).cast<int3>();
  bke::mesh::vert_tris_from_corner_tris(corner_verts, corner_tris, vert_tris);

  meshgl.runIndex.resize(2);
  meshgl.runOriginalID.resize(1);
  meshgl.runIndex[0] = 0;
  meshgl.runIndex[1] = corner_tris.size() * 3;
  meshgl.runOriginalID[0] = mesh_index;
  manifold = Manifold(meshgl);
}

/**
 * Get all the Manifold data structures for each Mesh subset of \a joined_mesh that is indicated
 * by a range of offsets in \a mesh_offsets. ß
 */
static void get_manifolds(MutableSpan<Manifold> manifolds,
                          const Span<const Mesh *> meshes,
                          const Span<float4x4> transforms,
                          const MeshOffsets &mesh_offsets)
{
  const int meshes_num = manifolds.size();

  /* Transforming the original input meshes is a simple way to reuse the #Mesh::corner_tris() cache
   * for un-transformed meshes. This should reduce memory usage and help to avoid unnecessary cache
   * re-computations. */
  Array<const Mesh *> transformed_meshes(meshes_num);
  for (const int i : meshes.index_range()) {
    if (math::is_identity(transforms[i])) {
      transformed_meshes[i] = meshes[i];
    }
    else {
      Mesh *transformed_mesh = BKE_mesh_copy_for_eval(*meshes[i]);
      bke::mesh_transform(*transformed_mesh, transforms[i], false);
      transformed_meshes[i] = transformed_mesh;
    }
  }

  threading::parallel_for_each(IndexRange(meshes_num), [&](int mesh_index) {
    get_manifold(manifolds[mesh_index], transformed_meshes, mesh_index, mesh_offsets);
  });

  for (const int i : transformed_meshes.index_range()) {
    if (transformed_meshes[i] != meshes[i]) {
      BKE_id_free(nullptr, const_cast<Mesh *>(transformed_meshes[i]));
    }
  }
}

/** Remove triangles that Manifold should not have returned. */
static void clean_meshgl(MeshGL &mgl)
{
  const size_t tris_num = bld_mesh_boolean_manifold_clean(
      uint32_t(mgl.NumVert()),
      reinterpret_cast<BloodTri *>(mgl.triVerts.data()),
      mgl.triVerts.size() / 3,
      SLICE(mgl.faceID));
  /* Note: if need runOriginalIDs those should be adjusted too,
   * but we aren't currently using those. */
  mgl.triVerts.resize(tris_num * 3);
  mgl.faceID.resize(tris_num);
}

/** The faces of the output mesh. */
struct MeshAssembly {
  /** The input face for each face. */
  Array<int> face_ids;
  Array<int> face_offsets;
  Array<int> corner_verts;
  int faces_num;
};

/** Merge the triangles from each input face, and remove vertices that aren't needed any more. */
static MeshAssembly assemble_mesh_from_meshgl(MeshGL &mgl, const MeshOffsets &mesh_offsets)
{
  const int tris_num = mgl.NumTri();
  const int input_faces_num = mesh_offsets.face_start.last();

  Array<int> group_offsets(input_faces_num + 1);
  Array<int> group_tris(tris_num);
  bld_mesh_boolean_manifold_group(SLICE(mgl.faceID), SLICE(group_offsets), SLICE(group_tris));

  MeshAssembly ma;
  ma.corner_verts.reinitialize(tris_num * 3);
  Array<int> group_faces_num(input_faces_num);
  Array<int> face_sizes(tris_num);
  threading::parallel_for(group_faces_num.index_range(), 4096, [&](const IndexRange range) {
    const IndexRange tris = IndexRange::from_begin_end(group_offsets[range.first()],
                                                       group_offsets[range.one_after_last()]);
    const IndexRange corners(tris.start() * 3, tris.size() * 3);
    bld_mesh_boolean_manifold_merge(range.start(),
                                    SLICE(group_offsets),
                                    SLICE(group_tris),
                                    reinterpret_cast<const BloodTri *>(mgl.triVerts.data()),
                                    mgl.triVerts.size() / 3,
                                    SLICE(group_faces_num.as_mutable_span().slice(range)),
                                    SLICE(face_sizes.as_mutable_span().slice(tris)),
                                    SLICE(ma.corner_verts.as_mutable_span().slice(corners)));
  });

  ma.faces_num = 0;
  for (const int num : group_faces_num) {
    ma.faces_num += num;
  }
  ma.face_ids.reinitialize(ma.faces_num);
  ma.face_offsets.reinitialize(ma.faces_num + 1);
  bld_mesh_boolean_manifold_gather(SLICE(group_offsets),
                                   SLICE(group_faces_num),
                                   SLICE(face_sizes),
                                   SLICE(ma.corner_verts),
                                   SLICE(ma.face_ids),
                                   SLICE(ma.face_offsets));

  BLI_assert(mgl.numProp == 3);
  const int verts_num = bld_mesh_boolean_manifold_dissolve(
      reinterpret_cast<BloodFloat3 *>(mgl.vertProperties.data()),
      mgl.vertProperties.size() / 3,
      SLICE(ma.face_offsets),
      SLICE(ma.corner_verts));
  mgl.vertProperties.resize(size_t(verts_num) * 3);
  return ma;
}

/**
 * Arrays to find, for each index of a given type in the output mesh,
 * what is the corresponding index of a representative element in the joined mesh.
 * if there is no representative, a -1 is used.
 * These are created lazily - if their current length is zero, then need to be created.
 */
class OutToInMaps {
  Array<int> vertex_map_;
  Array<int> edge_map_;
  Array<int> corner_map_;

  Span<int> face_map_;
  const Mesh &in_;
  const Mesh &out_;
  const MeshOffsets &mesh_offsets_;

 public:
  OutToInMaps(const Span<int> face_map,
              const Mesh &joined_mesh,
              const Mesh &output_mesh,
              const MeshOffsets &mesh_offsets)
      : face_map_(face_map), in_(joined_mesh), out_(output_mesh), mesh_offsets_(mesh_offsets)
  {
  }

  Span<int> face_map() const
  {
    return face_map_;
  }

  Span<int> ensure_vertex_map()
  {
    if (vertex_map_.is_empty()) {
      vertex_map_.reinitialize(out_.verts_num);
      bld_mesh_boolean_manifold_map_verts(SLICE(face_map_),
                                          SLICE(in_.face_offsets()),
                                          SLICE(in_.corner_verts()),
                                          SLICE_AS(const BloodFloat3, in_.vert_positions()),
                                          SLICE(out_.face_offsets()),
                                          SLICE(out_.corner_verts()),
                                          SLICE_AS(const BloodFloat3, out_.vert_positions()),
                                          SLICE(vertex_map_));
    }
    return vertex_map_;
  }

  Span<int> ensure_corner_map()
  {
    if (corner_map_.is_empty()) {
      const Span<int> vert_map = this->ensure_vertex_map();
      corner_map_.reinitialize(out_.corners_num);
      const OffsetIndices<int> out_faces = out_.faces();
      threading::parallel_for(face_map_.index_range(), 10000, [&](const IndexRange range) {
        bld_mesh_boolean_manifold_map_corners(range.start(),
                                              range.one_after_last(),
                                              SLICE(face_map_),
                                              SLICE(in_.face_offsets()),
                                              SLICE(in_.corner_verts()),
                                              SLICE(vert_map),
                                              SLICE(out_faces.data()),
                                              SLICE(out_.corner_verts()),
                                              SLICE(corner_map_));
      });
    }
    return corner_map_;
  }

  Span<int> ensure_edge_map()
  {
    if (edge_map_.is_empty()) {
      const Span<int> vert_map = this->ensure_vertex_map();
      const Span<int> corner_map = this->ensure_corner_map();
      edge_map_.reinitialize(out_.edges_num);
      bld_mesh_boolean_manifold_map_edges(SLICE(face_map_),
                                          SLICE(vert_map),
                                          SLICE(corner_map),
                                          SLICE(mesh_offsets_.vert_start),
                                          SLICE(mesh_offsets_.face_start),
                                          SLICE(in_.face_offsets()),
                                          SLICE(in_.corner_verts()),
                                          SLICE(in_.corner_edges()),
                                          SLICE_AS(const BloodEdge, in_.edges()),
                                          SLICE_AS(const BloodFloat3, in_.vert_positions()),
                                          SLICE(out_.face_offsets()),
                                          SLICE(out_.corner_verts()),
                                          SLICE(out_.corner_edges()),
                                          SLICE_AS(const BloodEdge, out_.edges()),
                                          SLICE_AS(const BloodFloat3, out_.vert_positions()),
                                          SLICE(edge_map_));
    }
    return edge_map_;
  }
};

/** Find the edges that are the result of intersecting one mesh with another. */
static void get_intersecting_edges(Vector<int> *r_intersecting_edges,
                                   const Mesh &mesh,
                                   const Span<int> face_map,
                                   const MeshOffsets &mesh_offsets)
{
  Array<int> found(mesh.corners_num);
  const uint64_t num = bld_mesh_boolean_manifold_intersections(SLICE(face_map),
                                                               SLICE(mesh_offsets.face_start),
                                                               SLICE(mesh.face_offsets()),
                                                               SLICE(mesh.corner_edges()),
                                                               uint64_t(mesh.edges_num),
                                                               SLICE(found));
  r_intersecting_edges->extend(found.as_span().take_front(int64_t(num)));
}

/**
 * Return true if \a mesh is a plane. If it is, fill in *r_normal to be
 * the plane's normal, and *r_origin_offset to be the vector that goes
 * from the origin to the plane in the normal direction.
 */
static bool is_plane(const Mesh *mesh,
                     const float4x4 &transform,
                     float3 *r_normal,
                     float *r_origin_offset)
{
  if (mesh->faces_num != 1 || mesh->verts_num != 4) {
    return false;
  }
  float3 vpos[4];
  const Span<float3> positions = mesh->vert_positions();
  const Span<int> f_corners = mesh->corner_verts().slice(mesh->faces()[0]);
  for (int i = 0; i < 4; i++) {
    mul_v3_m4v3(vpos[i], transform.ptr(), positions[f_corners[i]]);
  }
  float3 norm1 = math::normal_tri(vpos[0], vpos[1], vpos[2]);
  float3 norm2 = math::normal_tri(vpos[0], vpos[2], vpos[3]);
  if (math::almost_equal_relative(norm1, norm2, 1e-5f)) {
    *r_normal = norm1;
    *r_origin_offset = math::dot(norm1, vpos[0]);
    return true;
  }
  return false;
}

/**
 * Handle special case of one manifold mesh, which has been converted to
 * \a manifold 0, and one plane, which has normalized normal \a normal
 * and distance from origin \a origin_offset.
 * If there is an error, set *r_error appropriately.
 */
static MeshGL mesh_trim_manifold(Manifold &manifold0,
                                 float3 normal,
                                 float origin_offset,
                                 const MeshOffsets &mesh_offsets,
                                 BooleanError *r_error)
{
  Manifold man_result = manifold0.TrimByPlane(manifold::vec3(normal[0], normal[1], normal[2]),
                                              double(origin_offset));
  MeshGL meshgl = man_result.GetMeshGL();
  if (man_result.Status() != Manifold::Error::NoError) {
    if (man_result.Status() == Manifold::Error::ResultTooLarge) {
      r_error->type = BooleanErrorType::ResultTooBig;
    }
    else if (man_result.Status() == Manifold::Error::NotManifold) {
      r_error->type = BooleanErrorType::NonManifold;
    }
    else {
      r_error->type = BooleanErrorType::UnknownError;
    }
    return meshgl;
  }
  /* This meshgl_result has a non-standard (but non-zero) original ID for the
   * plane faces, and faceIDs that make no sense for them. Fix this.
   * But only do this if the result is not empty. */
  if (!meshgl.vertProperties.empty()) {
    BLI_assert(meshgl.runOriginalID.size() == 2 && meshgl.runOriginalID[1] > 0);
    meshgl.runOriginalID[1] = 1;
    BLI_assert(meshgl.runIndex.size() == 3);
    int plane_face_start = meshgl.runIndex[1] / 3;
    int plane_face_end = meshgl.runIndex[2] / 3;
    for (int i = plane_face_start; i < plane_face_end; i++) {
      meshgl.faceID[i] = mesh_offsets.face_offsets[1][0];
    }
  }
  return meshgl;
}

/**
 * Convert the meshgl that is the result of the boolean back into a
 * Blender Mesh.
 * If \a r_intersecting_edges is not null, fill it with the edge indices
 * of edges that separate two different meshes of the input.
 */
static Mesh *meshgl_to_mesh(MeshGL &mgl,
                            const Mesh *joined_mesh,
                            Span<const Mesh *> meshes,
                            const Span<Array<short>> material_remaps,
                            const MeshOffsets &mesh_offsets,
                            Vector<int> *r_intersecting_edges)
{
  BLI_assert(mgl.mergeFromVert.empty());

  if (mgl.vertProperties.empty() || mgl.triVerts.empty()) {
    Mesh *mesh = BKE_mesh_new_nomain(0, 0, 0, 0);
    BKE_mesh_copy_parameters_for_eval(mesh, joined_mesh);
    return mesh;
  }

  MeshAssembly ma = assemble_mesh_from_meshgl(mgl, mesh_offsets);
  const int verts_num = int(mgl.vertProperties.size() / 3);
  const int faces_num = ma.faces_num;

  /* Edges are calculated later. */
  Mesh *mesh = bke::mesh_new_no_attributes(verts_num, 0, faces_num, 0);
  BKE_mesh_copy_parameters_for_eval(mesh, joined_mesh);
  mesh->face_offsets_for_write().copy_from(ma.face_offsets);
  mesh->corners_num = ma.face_offsets.last();

  bke::MutableAttributeAccessor output_attrs = mesh->attributes_for_write();
  output_attrs.add<int>(".corner_vert", bke::AttrDomain::Corner, bke::AttributeInitConstruct());
  mesh->corner_verts_for_write().copy_from(
      ma.corner_verts.as_span().take_front(mesh->corners_num));

  /* Set the vertex positions, using implicit sharing to avoid copying any data. */
  {
    BLI_assert(!output_attrs.contains("position"));
    BLI_assert(mgl.numProp == 3);
    auto *sharing_info = new ImplicitSharedValue<std::vector<float>>(
        std::move(mgl.vertProperties));
    const bke::AttributeInitShared init(sharing_info->data.data(), *sharing_info);
    output_attrs.add<float3>("position", bke::AttrDomain::Point, init);
    sharing_info->remove_user_and_delete_if_last();
  }

  {
    bke::mesh_calc_edges(*mesh, false, false);
  }

  BLI_assert(bke::mesh_is_valid(*mesh));

  OutToInMaps out_to_in(ma.face_ids, *joined_mesh, *mesh, mesh_offsets);

  {

    /* Copy attributes from joined_mesh to elements they are mapped to
     * in the new mesh. For most attributes, if there is no input element
     * mapping to it, the attribute value is left at default.
     * But for corner attributes (most importantly, UV maps), missing
     * values are interpolated in their containing face.
     * We'll do corner interpolation in a separate pass so as to do
     * such attributes at once for a given face.
     */
    bke::AttributeAccessor join_attrs = joined_mesh->attributes();

    join_attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain == bke::AttrDomain::Corner) {
        /* Handled separately below. */
        return;
      }
      if (ELEM(iter.name,
               "position",
               ".edge_verts",
               ".corner_vert",
               ".corner_edge",
               "material_index"))
      {
        return;
      }
      const GVArray src = *iter.get();
      const CommonVArrayInfo info = src.common_info();
      if (info.type == CommonVArrayInfo::Type::Single) {
        const bke::AttributeInitValue init(GPointer(src.type(), info.data));
        output_attrs.add(iter.name, iter.domain, iter.data_type, init);
        return;
      }
      const GVArraySpan src_span = src;
      if (bke::GSpanAttributeWriter dst = output_attrs.lookup_or_add_for_write_only_span(
              iter.name, iter.domain, iter.data_type))
      {
        switch (iter.domain) {
          case bke::AttrDomain::Point: {
            copy_attribute_using_map(src_span, out_to_in.ensure_vertex_map(), dst.span);
            break;
          }
          case bke::AttrDomain::Face: {
            copy_attribute_using_map(src_span, out_to_in.face_map(), dst.span);
            break;
          }
          case bke::AttrDomain::Edge: {
            copy_attribute_using_map(src_span, out_to_in.ensure_edge_map(), dst.span);
            break;
          }
          default: {
            BLI_assert_unreachable();
            break;
          }
        }
        dst.finish();
      }
    });

    if (join_attrs.contains("material_index")) {
      /* If #material_remaps is non-empty, we need to use that map to set the
       * face "material_index" property instead of taking it from the joined mesh.
       * This should only happen if the user wants something other than the default
       * "transfer the materials" mode, which has already happened in the joined mesh. */
      bke::SpanAttributeWriter dst = output_attrs.ensure_for_write_only_span<int>(
          "material_index", bke::AttrDomain::Face);
      if (material_remaps.is_empty()) {
        const VArraySpan src = *join_attrs.lookup<int>("material_index");
        copy_attribute_using_map(src, out_to_in.face_map(), dst.span);
      }
      else {
        set_material_from_map(
            out_to_in.face_map(), material_remaps, meshes, mesh_offsets, dst.span);
      }
      dst.finish();
    }

    interpolate_corner_attributes(output_attrs,
                                  join_attrs,
                                  mesh,
                                  joined_mesh,
                                  out_to_in.ensure_corner_map(),
                                  out_to_in.face_map());

    if (r_intersecting_edges != nullptr) {
      get_intersecting_edges(r_intersecting_edges, *mesh, ma.face_ids, mesh_offsets);
    }
  }

  mesh->tag_loose_verts_none();
  mesh->tag_overlapping_none();

  BLI_assert(bke::mesh_is_valid(*mesh));

  return mesh;
}

Mesh *mesh_boolean_manifold(Span<const Mesh *> meshes,
                            const Span<float4x4> transforms,
                            const Span<Array<short>> material_remaps,
                            const BooleanOpParameters op_params,
                            Vector<int> *r_intersecting_edges,
                            BooleanError *r_error)
{
  r_error->type = BooleanErrorType::NoError;
  try {

    const int meshes_num = meshes.size();

    bke::GeometrySet joined_meshes_set = join_meshes_with_transforms(meshes, transforms);
    const Mesh *joined_mesh = joined_meshes_set.get_mesh();
    if (joined_mesh == nullptr) {
      return nullptr;
    }

    const MeshOffsets mesh_offsets(meshes);
    std::vector<Manifold> manifolds(meshes_num);
    get_manifolds(manifolds, meshes, transforms, mesh_offsets);

    MeshGL meshgl_result;
    Operation op = op_params.boolean_mode;
    if (std::any_of(manifolds.begin(),
                    manifolds.end(),
                    [](const Manifold &m) { return m.Status() != Manifold::Error::NoError; }))
    {
      /* Check special case of subtracting a plane, which Manifold can handle. */
      float3 normal;
      float origin_offset;
      if (meshes_num == 2 && op == Operation::Difference &&
          manifolds[0].Status() == Manifold::Error::NoError &&
          is_plane(meshes[1], transforms[1], &normal, &origin_offset))
      {
        meshgl_result = mesh_trim_manifold(
            manifolds[0], normal, origin_offset, mesh_offsets, r_error);
        if (r_error->type != BooleanErrorType::NoError) {
          return nullptr;
        }
      }
      else {
        for (int i = 0; i < manifolds.size(); i++) {
          if (manifolds[i].Status() == Manifold::Error::NotManifold) {
            r_error->type = BooleanErrorType::NonManifold;
            r_error->non_manifold_mesh_indices.append(i);
          }
        }

        if (r_error->non_manifold_mesh_indices.is_empty()) {
          r_error->type = BooleanErrorType::UnknownError;
        }
        return nullptr;
      }
    }
    else {
      manifold::OpType mop = op == Operation::Intersect ?
                                 manifold::OpType::Intersect :
                                 (op == Operation::Union ? manifold::OpType::Add :
                                                           manifold::OpType::Subtract);
      Manifold man_result = Manifold::BatchBoolean(manifolds, mop);
      meshgl_result = man_result.GetMeshGL();
      /* Have to wait until after converting to MeshGL to check status. */
      if (man_result.Status() != Manifold::Error::NoError) {
        if (man_result.Status() == Manifold::Error::ResultTooLarge) {
          r_error->type = BooleanErrorType::ResultTooBig;
        }
        else {
          r_error->type = BooleanErrorType::UnknownError;
        }
        return nullptr;
      }
    }
    clean_meshgl(meshgl_result);
    Mesh *mesh_result;
    {
      mesh_result = meshgl_to_mesh(
          meshgl_result, joined_mesh, meshes, material_remaps, mesh_offsets, r_intersecting_edges);
    }
    return mesh_result;
  }
  catch (const std::exception &e) {
    std::cout << "mesh_boolean_manifold: exception: " << e.what() << "\n";
  }
  catch (...) {
    std::cout << "mesh_boolean_manifold: unknown exception\n";
  }
  r_error->type = BooleanErrorType::UnknownError;
  return nullptr;
}

}  // namespace blender::geometry::boolean

#endif  // WITH_MANIFOLD
