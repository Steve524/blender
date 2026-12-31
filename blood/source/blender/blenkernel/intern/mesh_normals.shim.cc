/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 *
 * Mesh normal calculation functions.
 *
 * \see `bmesh_mesh_normals.cc` for the equivalent #BMesh functionality.
 */

#include <cstddef>

#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_c.hh"

#include "BLI_array_utils.hh"
#include "BLI_bit_vector.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_linklist.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_memarena.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"

#include "BKE_attribute.hh"
#include "BKE_global.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "blender_blood.h"

namespace blender {

// #define DEBUG_TIME

#ifdef DEBUG_TIME
#  include "BLI_timeit.hh"
#endif

using BloodVec = blender_vec3_V3;
using BloodSpace = blender_mesh_normals_Space;
using BloodEncoded = blender_mesh_normals_Encoded;

static_assert(sizeof(bke::mesh::CornerNormalSpace) == sizeof(BloodSpace));
static_assert(offsetof(bke::mesh::CornerNormalSpace, ref_beta) == offsetof(BloodSpace, ref_beta));
static_assert(sizeof(short2) == sizeof(BloodEncoded));

/* The offsets can be null when there are no items, but there is always one of them. */
static const int *offsets_ptr(const OffsetIndices<int> offsets)
{
  static const int zero = 0;
  return offsets.data().data() ? offsets.data().data() : &zero;
}

static const BloodVec *ptr(const float3 *v)
{
  return reinterpret_cast<const BloodVec *>(v);
}

static BloodVec *ptr(float3 *v)
{
  return reinterpret_cast<BloodVec *>(v);
}

/* Blood gets booleans that it only reads as bytes. */
static const uint8_t *ptr(const bool *v)
{
  return reinterpret_cast<const uint8_t *>(v);
}

/* -------------------------------------------------------------------- */
/** \name Public Utility Functions
 *
 * Related to managing normals but not directly related to calculating normals.
 * \{ */

namespace bke {

void mesh_vert_normals_assign(Mesh &mesh, Span<float3> vert_normals)
{
  mesh.runtime->vert_normals_true_cache.ensure(
      [&](Vector<float3> &r_data) { r_data = vert_normals; });
}

void mesh_vert_normals_assign(Mesh &mesh, Vector<float3> vert_normals)
{
  mesh.runtime->vert_normals_true_cache.ensure(
      [&](Vector<float3> &r_data) { r_data = std::move(vert_normals); });
}

MutableSpan<float3> NormalsCache::ensure_vector_size(const int size)
{
  if (auto *vector = std::get_if<Vector<float3>>(&this->data)) {
    vector->resize(size);
  }
  else {
    this->data = Vector<float3>(size);
  }
  return std::get<Vector<float3>>(this->data).as_mutable_span();
}

Span<float3> NormalsCache::get_span() const
{
  if (const auto *vector = std::get_if<Vector<float3>>(&this->data)) {
    return vector->as_span();
  }
  return std::get<Span<float3>>(this->data);
}

void NormalsCache::store_varray(const VArray<float3> &data)
{
  if (data.is_span()) {
    this->data = data.get_internal_span();
  }
  else {
    data.materialize(this->ensure_vector_size(data.size()));
  }
}

void NormalsCache::store_vector(Vector<float3> &&data)
{
  this->data = std::move(data);
}

}  // namespace bke

bool BKE_mesh_vert_normals_are_dirty(const Mesh *mesh)
{
  return mesh->runtime->vert_normals_cache.is_dirty();
}

bool BKE_mesh_face_normals_are_dirty(const Mesh *mesh)
{
  return mesh->runtime->face_normals_cache.is_dirty();
}

/** \} */

namespace bke::mesh {

/* Not in Blood, since the call would cost as much as the math. Used for single faces while
 * sculpting. */
float3 face_normal_calc(const Span<float3> vert_positions, const Span<int> face_verts)
{
  float3 normal;
  if (face_verts.size() == 4) {
    normal_quad_v3(normal,
                   vert_positions[face_verts[0]],
                   vert_positions[face_verts[1]],
                   vert_positions[face_verts[2]],
                   vert_positions[face_verts[3]]);
  }
  else if (face_verts.size() == 3) {
    normal = math::normal_tri(vert_positions[face_verts[0]],
                              vert_positions[face_verts[1]],
                              vert_positions[face_verts[2]]);
  }
  else {
    BLI_assert(face_verts.size() > 4);
    const int2 offsets(0, int(face_verts.size()));
    bld_mesh_normals_faces(ptr(vert_positions.data()),
                           vert_positions.size(),
                           &offsets[0],
                           2,
                           face_verts.data(),
                           face_verts.size(),
                           0,
                           ptr(&normal),
                           1);
  }

  if (math::is_zero(normal)) [[unlikely]] {
    normal.z = 1.0f;
  }

  BLI_ASSERT_UNIT_V3(normal);
  return normal;
}
void normals_calc_faces(const Span<float3> positions,
                        const OffsetIndices<int> faces,
                        const Span<int> corner_verts,
                        MutableSpan<float3> face_normals)
{
  PRF_scope(ProfileCategory::Default);
  BLI_assert(faces.size() == face_normals.size());
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    bld_mesh_normals_faces(ptr(positions.data()),
                           positions.size(),
                           offsets_ptr(faces),
                           faces.data().size(),
                           corner_verts.data(),
                           corner_verts.size(),
                           range.start(),
                           ptr(face_normals.data()) + range.start(),
                           range.size());
  });
}

/* `normals` are of the faces, or of their corners. */
static void calc_verts(const Span<float3> positions,
                       const OffsetIndices<int> faces,
                       const Span<int> corner_verts,
                       const GroupedSpan<int> vert_to_face_map,
                       const Span<float3> normals,
                       const bool use_corners,
                       MutableSpan<float3> vert_normals)
{
  PRF_scope(ProfileCategory::Default);
  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    bld_mesh_normals_verts(ptr(positions.data()),
                           positions.size(),
                           offsets_ptr(faces),
                           faces.data().size(),
                           corner_verts.data(),
                           corner_verts.size(),
                           offsets_ptr(vert_to_face_map.offsets),
                           vert_to_face_map.offsets.data().size(),
                           vert_to_face_map.data.data(),
                           vert_to_face_map.data.size(),
                           ptr(normals.data()),
                           normals.size(),
                           use_corners,
                           range.start(),
                           ptr(vert_normals.data()) + range.start(),
                           range.size());
  });
}

void normals_calc_verts(const Span<float3> vert_positions,
                        const OffsetIndices<int> faces,
                        const Span<int> corner_verts,
                        const GroupedSpan<int> vert_to_face_map,
                        const Span<float3> face_normals,
                        MutableSpan<float3> vert_normals)
{
  calc_verts(
      vert_positions, faces, corner_verts, vert_to_face_map, face_normals, false, vert_normals);
}

static void mix_normals_corner_to_vert(const Span<float3> vert_positions,
                                       const OffsetIndices<int> faces,
                                       const Span<int> corner_verts,
                                       const GroupedSpan<int> vert_to_face_map,
                                       const Span<float3> corner_normals,
                                       MutableSpan<float3> vert_normals)
{
  calc_verts(
      vert_positions, faces, corner_verts, vert_to_face_map, corner_normals, true, vert_normals);
}

static void mix_normals_vert_to_face(const OffsetIndices<int> faces,
                                     const Span<int> corner_verts,
                                     const Span<float3> vert_normals,
                                     MutableSpan<float3> face_normals)
{
  PRF_scope(ProfileCategory::Default);
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    bld_mesh_normals_verts_to_faces(offsets_ptr(faces),
                                    faces.data().size(),
                                    corner_verts.data(),
                                    corner_verts.size(),
                                    ptr(vert_normals.data()),
                                    vert_normals.size(),
                                    range.start(),
                                    ptr(face_normals.data()) + range.start(),
                                    range.size());
  });
}

static void mix_normals_corner_to_face(const OffsetIndices<int> faces,
                                       const Span<float3> corner_normals,
                                       MutableSpan<float3> face_normals)
{
  PRF_scope(ProfileCategory::Default);
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    bld_mesh_normals_corners_to_faces(offsets_ptr(faces),
                                      faces.data().size(),
                                      ptr(corner_normals.data()),
                                      corner_normals.size(),
                                      range.start(),
                                      ptr(face_normals.data()) + range.start(),
                                      range.size());
  });
}

}  // namespace bke::mesh

/* -------------------------------------------------------------------- */
/** \name Mesh Normal Calculation
 * \{ */

bke::MeshNormalDomain Mesh::normals_domain() const
{
  using namespace blender::bke;
  if (this->faces_num == 0) {
    return MeshNormalDomain::Point;
  }

  const bke::AttributeAccessor attributes = this->attributes();
  if (const std::optional<AttributeMetaData> custom = attributes.lookup_meta_data("custom_normal"))
  {
    switch (custom->domain) {
      case AttrDomain::Point:
        return MeshNormalDomain::Point;
      case AttrDomain::Edge:
        break;
      case AttrDomain::Face:
        return MeshNormalDomain::Face;
      case AttrDomain::Corner:
        return MeshNormalDomain::Corner;
      default:
        BLI_assert_unreachable();
    }
  }

  const VArray<bool> sharp_faces = *attributes.lookup_or_default<bool>(
      "sharp_face", AttrDomain::Face, false);

  const array_utils::BooleanMix face_mix = array_utils::booleans_mix_calc(sharp_faces);
  if (face_mix == array_utils::BooleanMix::AllTrue) {
    return MeshNormalDomain::Face;
  }

  const VArray<bool> sharp_edges = *attributes.lookup_or_default<bool>(
      "sharp_edge", AttrDomain::Edge, false);
  const array_utils::BooleanMix edge_mix = array_utils::booleans_mix_calc(sharp_edges);
  if (edge_mix == array_utils::BooleanMix::AllTrue) {
    return MeshNormalDomain::Face;
  }

  if (edge_mix == array_utils::BooleanMix::AllFalse &&
      face_mix == array_utils::BooleanMix::AllFalse)
  {
    return MeshNormalDomain::Point;
  }

  return MeshNormalDomain::Corner;
}

Span<float3> Mesh::vert_normals() const
{
  using namespace blender::bke;
  this->runtime->vert_normals_cache.ensure([&](NormalsCache &r_data) {
    if (const GAttributeReader custom = this->attributes().lookup("custom_normal")) {
      if (custom.varray.type().is<float3>()) {
        if (custom.domain == AttrDomain::Point) {
          r_data.store_varray(custom.varray.typed<float3>());
          return;
        }
        if (custom.domain == AttrDomain::Face) {
          mesh::normals_calc_verts(this->vert_positions(),
                                   this->faces(),
                                   this->corner_verts(),
                                   this->vert_to_face_map(),
                                   VArraySpan<float3>(custom.varray.typed<float3>()),
                                   r_data.ensure_vector_size(this->verts_num));

          return;
        }
        if (custom.domain == AttrDomain::Corner) {
          mesh::mix_normals_corner_to_vert(this->vert_positions(),
                                           this->faces(),
                                           this->corner_verts(),
                                           this->vert_to_face_map(),
                                           VArraySpan<float3>(custom.varray.typed<float3>()),
                                           r_data.ensure_vector_size(this->verts_num));
          return;
        }
      }
      else if (custom.varray.type().is<short2>() && custom.domain == AttrDomain::Corner) {
        mesh::mix_normals_corner_to_vert(this->vert_positions(),
                                         this->faces(),
                                         this->corner_verts(),
                                         this->vert_to_face_map(),
                                         this->corner_normals(),
                                         r_data.ensure_vector_size(this->verts_num));
        return;
      }
    }
    r_data.data = NormalsCache::UseTrueCache();
  });
  if (std::holds_alternative<NormalsCache::UseTrueCache>(
          this->runtime->vert_normals_cache.data().data))
  {
    return this->vert_normals_true();
  }

  return this->runtime->vert_normals_cache.data().get_span();
}

Span<float3> Mesh::vert_normals_true() const
{
  using namespace blender::bke;
  this->runtime->vert_normals_true_cache.ensure([&](Vector<float3> &r_data) {
    r_data.reinitialize(this->verts_num);
    mesh::normals_calc_verts(this->vert_positions(),
                             this->faces(),
                             this->corner_verts(),
                             this->vert_to_face_map(),
                             this->face_normals_true(),
                             r_data);
  });
  return this->runtime->vert_normals_true_cache.data();
}

Span<float3> Mesh::face_normals() const
{
  using namespace blender::bke;
  if (this->faces_num == 0) {
    return {};
  }
  this->runtime->face_normals_cache.ensure([&](NormalsCache &r_data) {
    if (const GAttributeReader custom = this->attributes().lookup("custom_normal")) {
      if (custom.varray.type().is<float3>()) {
        if (custom.domain == AttrDomain::Face) {
          r_data.store_varray(custom.varray.typed<float3>());
          return;
        }
        if (custom.domain == AttrDomain::Point) {
          mesh::mix_normals_vert_to_face(this->faces(),
                                         this->corner_verts(),
                                         VArraySpan<float3>(custom.varray.typed<float3>()),
                                         r_data.ensure_vector_size(this->faces_num));
          return;
        }
        if (custom.domain == AttrDomain::Corner) {
          mesh::mix_normals_corner_to_face(this->faces(),
                                           VArraySpan<float3>(custom.varray.typed<float3>()),
                                           r_data.ensure_vector_size(this->faces_num));
          return;
        }
      }
      else if (custom.varray.type().is<short2>() && custom.domain == AttrDomain::Corner) {
        mesh::mix_normals_corner_to_face(
            this->faces(), this->corner_normals(), r_data.ensure_vector_size(this->faces_num));
        return;
      }
    }
    r_data.data = NormalsCache::UseTrueCache();
  });
  if (std::holds_alternative<NormalsCache::UseTrueCache>(
          this->runtime->face_normals_cache.data().data))
  {
    return this->face_normals_true();
  }
  return this->runtime->face_normals_cache.data().get_span();
}

Span<float3> Mesh::face_normals_true() const
{
  using namespace blender::bke;
  this->runtime->face_normals_true_cache.ensure([&](Vector<float3> &r_data) {
    r_data.reinitialize(this->faces_num);
    mesh::normals_calc_faces(this->vert_positions(), this->faces(), this->corner_verts(), r_data);
  });
  return this->runtime->face_normals_true_cache.data();
}

Span<float3> Mesh::corner_normals() const
{
  using namespace blender::bke;
  if (this->faces_num == 0) {
    return {};
  }
  this->runtime->corner_normals_cache.ensure([&](NormalsCache &r_data) {
    const OffsetIndices<int> faces = this->faces();
    switch (this->normals_domain()) {
      case MeshNormalDomain::Point: {
        MutableSpan<float3> data = r_data.ensure_vector_size(this->corners_num);
        array_utils::gather(this->vert_normals(), this->corner_verts(), data);
        break;
      }
      case MeshNormalDomain::Face: {
        MutableSpan<float3> data = r_data.ensure_vector_size(this->corners_num);
        const Span<float3> face_normals = this->face_normals();
        array_utils::gather_to_groups(faces, faces.index_range(), face_normals, data);
        break;
      }
      case MeshNormalDomain::Corner: {
        const AttributeAccessor attributes = this->attributes();
        const GAttributeReader custom = attributes.lookup("custom_normal");
        if (custom && custom.varray.type().is<float3>()) {
          if (custom.domain == bke::AttrDomain::Corner) {
            r_data.store_varray(custom.varray.typed<float3>());
          }
          return;
        }
        MutableSpan<float3> data = r_data.ensure_vector_size(this->corners_num);
        const VArraySpan sharp_edges = *attributes.lookup<bool>("sharp_edge", AttrDomain::Edge);
        const VArraySpan sharp_faces = *attributes.lookup<bool>("sharp_face", AttrDomain::Face);
        mesh::normals_calc_corners(this->vert_positions(),
                                   this->faces(),
                                   this->corner_verts(),
                                   this->corner_edges(),
                                   this->vert_to_face_map(),
                                   this->face_normals_true(),
                                   sharp_edges,
                                   sharp_faces,
                                   VArraySpan<short2>(custom.varray.typed<short2>()),
                                   nullptr,
                                   data);
      }
    }
  });
  return this->runtime->corner_normals_cache.data().get_span();
}

void BKE_lnor_spacearr_init(MLoopNorSpaceArray *lnors_spacearr,
                            const int numLoops,
                            const char data_type)
{
  if (!(lnors_spacearr->lspacearr && lnors_spacearr->loops_pool)) {
    MemArena *mem;

    if (!lnors_spacearr->mem) {
      lnors_spacearr->mem = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
    }
    mem = lnors_spacearr->mem;
    if (numLoops > 0) {
      lnors_spacearr->lspacearr = static_cast<MLoopNorSpace **>(
          BLI_memarena_calloc(mem, sizeof(MLoopNorSpace *) * size_t(numLoops)));
      lnors_spacearr->loops_pool = static_cast<LinkNode *>(
          BLI_memarena_alloc(mem, sizeof(LinkNode) * size_t(numLoops)));
    }
    else {
      lnors_spacearr->lspacearr = nullptr;
      lnors_spacearr->loops_pool = nullptr;
    }

    lnors_spacearr->spaces_num = 0;
  }
  BLI_assert(ELEM(data_type, MLNOR_SPACEARR_BMLOOP_PTR, MLNOR_SPACEARR_LOOP_INDEX));
  lnors_spacearr->data_type = data_type;
}

void BKE_lnor_spacearr_tls_init(MLoopNorSpaceArray *lnors_spacearr,
                                MLoopNorSpaceArray *lnors_spacearr_tls)
{
  *lnors_spacearr_tls = *lnors_spacearr;
  lnors_spacearr_tls->mem = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
}

void BKE_lnor_spacearr_tls_join(MLoopNorSpaceArray *lnors_spacearr,
                                MLoopNorSpaceArray *lnors_spacearr_tls)
{
  BLI_assert(lnors_spacearr->data_type == lnors_spacearr_tls->data_type);
  BLI_assert(lnors_spacearr->mem != lnors_spacearr_tls->mem);
  lnors_spacearr->spaces_num += lnors_spacearr_tls->spaces_num;
  BLI_memarena_merge(lnors_spacearr->mem, lnors_spacearr_tls->mem);
  BLI_memarena_free(lnors_spacearr_tls->mem);
  lnors_spacearr_tls->mem = nullptr;
  BKE_lnor_spacearr_clear(lnors_spacearr_tls);
}

void BKE_lnor_spacearr_clear(MLoopNorSpaceArray *lnors_spacearr)
{
  lnors_spacearr->spaces_num = 0;
  lnors_spacearr->lspacearr = nullptr;
  lnors_spacearr->loops_pool = nullptr;
  if (lnors_spacearr->mem != nullptr) {
    BLI_memarena_clear(lnors_spacearr->mem);
  }
}

void BKE_lnor_spacearr_free(MLoopNorSpaceArray *lnors_spacearr)
{
  lnors_spacearr->spaces_num = 0;
  lnors_spacearr->lspacearr = nullptr;
  lnors_spacearr->loops_pool = nullptr;
  BLI_memarena_free(lnors_spacearr->mem);
  lnors_spacearr->mem = nullptr;
}

MLoopNorSpace *BKE_lnor_space_create(MLoopNorSpaceArray *lnors_spacearr)
{
  lnors_spacearr->spaces_num++;
  return static_cast<MLoopNorSpace *>(
      BLI_memarena_calloc(lnors_spacearr->mem, sizeof(MLoopNorSpace)));
}

/* The space without the fields that only C++ needs. */
static BloodSpace get_space(const MLoopNorSpace &lnor_space)
{
  BloodSpace space;
  copy_v3_v3(&space.lnor.x, lnor_space.vec_lnor);
  copy_v3_v3(&space.reference.x, lnor_space.vec_ref);
  copy_v3_v3(&space.ortho.x, lnor_space.vec_ortho);
  space.ref_alpha = lnor_space.ref_alpha;
  space.ref_beta = lnor_space.ref_beta;
  return space;
}

void BKE_lnor_space_define(MLoopNorSpace *lnor_space,
                           const float lnor[3],
                           const float vec_ref[3],
                           const float vec_other[3],
                           const Span<float3> edge_vectors)
{
  const BloodSpace space = bld_mesh_normals_space_define(
      reinterpret_cast<const BloodVec *>(lnor),
      reinterpret_cast<const BloodVec *>(vec_ref),
      reinterpret_cast<const BloodVec *>(vec_other),
      reinterpret_cast<const BloodVec *>(edge_vectors.data()),
      edge_vectors.size());
  copy_v3_v3(lnor_space->vec_lnor, &space.lnor.x);
  copy_v3_v3(lnor_space->vec_ref, &space.reference.x);
  copy_v3_v3(lnor_space->vec_ortho, &space.ortho.x);
  lnor_space->ref_alpha = space.ref_alpha;
  lnor_space->ref_beta = space.ref_beta;
}

void BKE_lnor_space_add_loop(MLoopNorSpaceArray *lnors_spacearr,
                             MLoopNorSpace *lnor_space,
                             const int corner,
                             void *bm_loop,
                             const bool is_single)
{
  BLI_assert((lnors_spacearr->data_type == MLNOR_SPACEARR_LOOP_INDEX && bm_loop == nullptr) ||
             (lnors_spacearr->data_type == MLNOR_SPACEARR_BMLOOP_PTR && bm_loop != nullptr));

  lnors_spacearr->lspacearr[corner] = lnor_space;
  if (bm_loop == nullptr) {
    bm_loop = POINTER_FROM_INT(corner);
  }
  if (is_single) {
    BLI_assert(lnor_space->loops == nullptr);
    lnor_space->flags |= MLNOR_SPACE_IS_SINGLE;
    lnor_space->loops = static_cast<LinkNode *>(bm_loop);
  }
  else {
    BLI_assert((lnor_space->flags & MLNOR_SPACE_IS_SINGLE) == 0);
    BLI_linklist_prepend_nlink(&lnor_space->loops, bm_loop, &lnors_spacearr->loops_pool[corner]);
  }
}

void BKE_lnor_space_custom_data_to_normal(const MLoopNorSpace *lnor_space,
                                          const short clnor_data[2],
                                          float r_custom_lnor[3])
{
  const BloodSpace space = get_space(*lnor_space);
  const BloodEncoded data = {clnor_data[0], clnor_data[1]};
  const BloodVec normal = bld_mesh_normals_space_decode(&space, &data);
  copy_v3_v3(r_custom_lnor, &normal.x);
}

void BKE_lnor_space_custom_normal_to_data(const MLoopNorSpace *lnor_space,
                                          const float custom_lnor[3],
                                          short r_clnor_data[2])
{
  const BloodSpace space = get_space(*lnor_space);
  const BloodEncoded data = bld_mesh_normals_space_encode(
      &space, reinterpret_cast<const BloodVec *>(custom_lnor));
  r_clnor_data[0] = data.x;
  r_clnor_data[1] = data.y;
}

namespace bke {

namespace mesh {

short2 corner_space_custom_normal_to_data(const CornerNormalSpace &lnor_space,
                                          const float3 &custom_lnor)
{
  const BloodEncoded data = bld_mesh_normals_space_encode(
      reinterpret_cast<const BloodSpace *>(&lnor_space), ptr(&custom_lnor));
  return short2(data.x, data.y);
}

void edges_sharp_from_angle_set(const OffsetIndices<int> faces,
                                const Span<int> corner_verts,
                                const Span<int> corner_edges,
                                const Span<float3> face_normals,
                                const RankedBitSpan & /*corner_to_face*/,
                                const Span<bool> sharp_faces,
                                const float split_angle,
                                MutableSpan<bool> sharp_edges)
{
  if (split_angle >= float(M_PI)) {
    /* Nothing to do! */
    return;
  }
  bld_mesh_normals_sharp_edges(offsets_ptr(faces),
                               faces.data().size(),
                               corner_verts.data(),
                               corner_verts.size(),
                               corner_edges.data(),
                               corner_edges.size(),
                               ptr(face_normals.data()),
                               faces.size(),
                               ptr(sharp_faces.data()),
                               sharp_faces.size(),
                               split_angle,
                               sharp_edges.data(),
                               sharp_edges.size());
}

struct CornerSpaceGroup {
  /* Maybe acyclic and unordered set of adjacent corners in same smooth group around vertex. */
  Array<int> fan_corners;
  CornerNormalSpace space;
};

/* Stores the space of a fan, called from Blood. */
static void add_space_fn(uint64_t userdata,
                         const BloodSpace *space,
                         const int32_t *corners,
                         size_t corners_num)
{
  auto &groups = *reinterpret_cast<Vector<CornerSpaceGroup, 0> *>(userdata);
  groups.append({Array<int>(Span<int>(corners, corners_num)),
                 *reinterpret_cast<const CornerNormalSpace *>(space)});
}

void normals_calc_corners(const Span<float3> vert_positions,
                          const OffsetIndices<int> faces,
                          const Span<int> corner_verts,
                          const Span<int> corner_edges,
                          const GroupedSpan<int> vert_to_face_map,
                          const Span<float3> face_normals,
                          const Span<bool> sharp_edges,
                          const Span<bool> sharp_faces,
                          const Span<short2> custom_normals,
                          CornerNormalSpaceArray *r_fan_spaces,
                          MutableSpan<float3> r_corner_normals)
{
  PRF_scope(ProfileCategory::Default);
  BLI_assert(corner_verts.size() == corner_edges.size());
  BLI_assert(custom_normals.is_empty() || corner_verts.size() == custom_normals.size());
  BLI_assert(corner_verts.size() == r_corner_normals.size());
  BLI_assert(corner_verts.size() == vert_to_face_map.offsets.total_size());

  /* Mesh is not empty, but there are no faces, so no normals. */
  if (corner_verts.is_empty()) {
    return;
  }

  threading::EnumerableThreadSpecific<Vector<CornerSpaceGroup, 0>> space_groups;

  threading::parallel_for(vert_positions.index_range(), 256, [&](const IndexRange range) {
    bld_mesh_normals_corners(ptr(vert_positions.data()),
                             vert_positions.size(),
                             offsets_ptr(faces),
                             faces.data().size(),
                             corner_verts.data(),
                             corner_verts.size(),
                             corner_edges.data(),
                             corner_edges.size(),
                             offsets_ptr(vert_to_face_map.offsets),
                             vert_to_face_map.offsets.data().size(),
                             vert_to_face_map.data.data(),
                             vert_to_face_map.data.size(),
                             ptr(face_normals.data()),
                             face_normals.size(),
                             ptr(sharp_edges.data()),
                             sharp_edges.size(),
                             ptr(sharp_faces.data()),
                             sharp_faces.size(),
                             reinterpret_cast<const BloodEncoded *>(custom_normals.data()),
                             custom_normals.size(),
                             range.start(),
                             range.one_after_last(),
                             r_fan_spaces ? uint64_t(add_space_fn) : 0,
                             r_fan_spaces ? uint64_t(&space_groups.local()) : 0,
                             ptr(r_corner_normals.data()));
  });

  if (!r_fan_spaces) {
    return;
  }

  Vector<int> space_groups_count;
  Vector<Vector<CornerSpaceGroup, 0>> all_space_groups;
  /* WARNING: can't use `auto` here, causes build failure on GCC 15.2, WITH_TBB=OFF. */
  for (Vector<CornerSpaceGroup, 0> &groups : space_groups) {
    space_groups_count.append(groups.size());
    all_space_groups.append(std::move(groups));
  }
  space_groups_count.append(0);
  const OffsetIndices<int> space_offsets = offset_indices::accumulate_counts_to_offsets(
      space_groups_count);

  r_fan_spaces->spaces.reinitialize(space_offsets.total_size());
  r_fan_spaces->corner_space_indices.reinitialize(corner_verts.size());
  if (r_fan_spaces->create_corners_by_space) {
    r_fan_spaces->corners_by_space.reinitialize(space_offsets.total_size());
  }

  /* Copy the data from each local data vector to the final array. it's expected that
   * multi-threading has some benefit here, even though the work is largely just copying memory,
   * but choose a large grain size to err on the size of less parallelization. */
  const int64_t mean_size = std::max<int64_t>(1,
                                              space_offsets.total_size() / space_offsets.size());
  const int64_t grain_size = std::max<int64_t>(1, 1024 * 16 / mean_size);
  threading::parallel_for(all_space_groups.index_range(), grain_size, [&](const IndexRange range) {
    for (const int thread_i : range) {
      Vector<CornerSpaceGroup, 0> &local_space_groups = all_space_groups[thread_i];
      for (const int group_i : local_space_groups.index_range()) {
        const int space_index = space_offsets[thread_i][group_i];
        r_fan_spaces->spaces[space_index] = local_space_groups[group_i].space;
        r_fan_spaces->corner_space_indices.as_mutable_span().fill_indices(
            local_space_groups[group_i].fan_corners.as_span(), space_index);
      }
      if (!r_fan_spaces->create_corners_by_space) {
        continue;
      }
      for (const int group_i : local_space_groups.index_range()) {
        const int space_index = space_offsets[thread_i][group_i];
        r_fan_spaces->corners_by_space[space_index] = std::move(
            local_space_groups[group_i].fan_corners);
      }
    }
  });
}

/**
 * Compute internal representation of given custom normals (as an array of float[2]).
 * It also makes sure the mesh matches those custom normals, by setting sharp edges flag as needed
 * to get a same custom lnor for all corners sharing the same smooth fan.
 * If use_vertices if true, r_custom_corner_normals is assumed to be per-vertex, not per-corner
 * (this allows to set whole vert's normals at once, useful in some cases).
 * r_custom_corner_normals is expected to have normalized normals, or zero ones,
 * in which case they will be replaced by default corner/vertex normal.
 */
static void mesh_normals_corner_custom_set(const Span<float3> positions,
                                           const OffsetIndices<int> faces,
                                           const Span<int> corner_verts,
                                           const Span<int> corner_edges,
                                           const GroupedSpan<int> vert_to_face_map,
                                           const Span<float3> vert_normals,
                                           const Span<float3> face_normals,
                                           const Span<bool> sharp_faces,
                                           const bool use_vertices,
                                           MutableSpan<float3> r_custom_corner_normals,
                                           MutableSpan<bool> sharp_edges,
                                           MutableSpan<short2> r_clnors_data)
{ /* This function *is not* performance-critical, since it is mostly expected to be called by IO
   * add-ons when importing custom normals, and modifier (and perhaps from some editing tools
   * later?). So better to keep some simplicity here, and just call
   * #bke::mesh::normals_calc_corners() twice! */
  CornerNormalSpaceArray lnors_spacearr;
  lnors_spacearr.create_corners_by_space = true;
  Array<float3> corner_normals(corner_verts.size());

  /* The corners of all fans in one array. */
  Array<int> fan_offsets;
  Array<int> fan_corners(corner_verts.size());
  const auto calc_fans = [&]() {
    normals_calc_corners(positions,
                         faces,
                         corner_verts,
                         corner_edges,
                         vert_to_face_map,
                         face_normals,
                         sharp_edges,
                         sharp_faces,
                         r_clnors_data,
                         &lnors_spacearr,
                         corner_normals);
    const Span<Array<int>> fans = lnors_spacearr.corners_by_space;
    fan_offsets.reinitialize(fans.size() + 1);
    int offset = 0;
    for (const int i : fans.index_range()) {
      fan_offsets[i] = offset;
      fan_corners.as_mutable_span().slice(offset, fans[i].size()).copy_from(fans[i]);
      offset += fans[i].size();
    }
    fan_offsets.last() = offset;
  };
  calc_fans();

  /* Set all given zero vectors to their default value. */
  const Span<float3> defaults = use_vertices ? vert_normals : corner_normals.as_span();
  const int normals_num = use_vertices ? positions.size() : corner_verts.size();
  bld_mesh_normals_fill_zero(
      ptr(defaults.data()), defaults.size(), ptr(r_custom_corner_normals.data()), normals_num);

  if (!use_vertices) {
    /* Add sharp edges where the corners of a fan have different normals. Then the fans that are
     * calculated next match the given normals. This *will never* unsharp edges! */
    bld_mesh_normals_split_fans(offsets_ptr(faces),
                                faces.data().size(),
                                corner_edges.data(),
                                corner_edges.size(),
                                fan_offsets.data(),
                                fan_offsets.size(),
                                fan_corners.data(),
                                fan_corners.size(),
                                ptr(r_custom_corner_normals.data()),
                                normals_num,
                                sharp_edges.data(),
                                sharp_edges.size());
    calc_fans();
  }

  /* Convert plain object-space custom normals to our lnor space-encoded ones. */
  bld_mesh_normals_encode_fans(corner_verts.data(),
                               use_vertices ? corner_verts.size() : 0,
                               reinterpret_cast<const BloodSpace *>(lnors_spacearr.spaces.data()),
                               lnors_spacearr.spaces.size(),
                               fan_offsets.data(),
                               fan_offsets.size(),
                               fan_corners.data(),
                               fan_corners.size(),
                               ptr(r_custom_corner_normals.data()),
                               normals_num,
                               reinterpret_cast<BloodEncoded *>(r_clnors_data.data()),
                               r_clnors_data.size());
}

void normals_corner_custom_set(const Span<float3> vert_positions,
                               const OffsetIndices<int> faces,
                               const Span<int> corner_verts,
                               const Span<int> corner_edges,
                               const GroupedSpan<int> vert_to_face_map,
                               const Span<float3> vert_normals,
                               const Span<float3> face_normals,
                               const Span<bool> sharp_faces,
                               MutableSpan<bool> sharp_edges,
                               MutableSpan<float3> r_custom_corner_normals,
                               MutableSpan<short2> r_clnors_data)
{
  mesh_normals_corner_custom_set(vert_positions,
                                 faces,
                                 corner_verts,
                                 corner_edges,
                                 vert_to_face_map,
                                 vert_normals,
                                 face_normals,
                                 sharp_faces,
                                 false,
                                 r_custom_corner_normals,
                                 sharp_edges,
                                 r_clnors_data);
}

void normals_corner_custom_set_from_verts(const Span<float3> vert_positions,
                                          const OffsetIndices<int> faces,
                                          const Span<int> corner_verts,
                                          const Span<int> corner_edges,
                                          const GroupedSpan<int> vert_to_face_map,
                                          const Span<float3> vert_normals,
                                          const Span<float3> face_normals,
                                          const Span<bool> sharp_faces,
                                          MutableSpan<bool> sharp_edges,
                                          MutableSpan<float3> r_custom_vert_normals,
                                          MutableSpan<short2> r_clnors_data)
{
  mesh_normals_corner_custom_set(vert_positions,
                                 faces,
                                 corner_verts,
                                 corner_edges,
                                 vert_to_face_map,
                                 vert_normals,
                                 face_normals,
                                 sharp_faces,
                                 true,
                                 r_custom_vert_normals,
                                 sharp_edges,
                                 r_clnors_data);
}

/**
 * Set the custom normals from normals in float3 free normal format, either on the face corner
 * domain or the vertex domain ( use_vertices == true).
 * The function always *creates* normals in the <short2> tangent space format. It takes into
 * account the sharp_faces attribute, and sets the sharp_edges attribute as needed to make the
 * appearance of the mesh match the normals.
 */
static void mesh_set_custom_normals(Mesh &mesh,
                                    MutableSpan<float3> r_custom_nors,
                                    const bool use_vertices)
{

  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const std::optional<AttributeMetaData> custom = attributes.lookup_meta_data("custom_normal");

  if (custom.has_value() && custom->data_type == AttrType::Float3) {
    mesh_custom_normals_to_tangent_space(mesh);
  }

  SpanAttributeWriter custom_normals = attributes.ensure_for_write_span<short2>(
      "custom_normal", AttrDomain::Corner);

  SpanAttributeWriter<bool> sharp_edges = attributes.ensure_for_write_span<bool>("sharp_edge",
                                                                                 AttrDomain::Edge);

  const VArraySpan sharp_faces = *attributes.lookup<bool>("sharp_face", AttrDomain::Face);

  mesh_normals_corner_custom_set(mesh.vert_positions(),
                                 mesh.faces(),
                                 mesh.corner_verts(),
                                 mesh.corner_edges(),
                                 mesh.vert_to_face_map(),
                                 mesh.vert_normals_true(),
                                 mesh.face_normals_true(),
                                 sharp_faces,
                                 use_vertices,
                                 r_custom_nors,
                                 sharp_edges.span,
                                 custom_normals.span);

  sharp_edges.finish();
  custom_normals.finish();
}

}  // namespace mesh

static void normalize_vecs(MutableSpan<float3> normals)
{
  threading::parallel_for(normals.index_range(), 4096, [&](const IndexRange range) {
    bld_mesh_normals_normalize(reinterpret_cast<BloodVec *>(normals.slice(range).data()),
                               range.size());
  });
}

void mesh_set_custom_normals(Mesh &mesh, MutableSpan<float3> corner_normals)
{
  normalize_vecs(corner_normals);
  mesh::mesh_set_custom_normals(mesh, corner_normals, false);
}

void mesh_set_custom_normals_normalized(Mesh &mesh, MutableSpan<float3> corner_normals)
{
  mesh::mesh_set_custom_normals(mesh, corner_normals, false);
}

void mesh_set_custom_normals_from_verts(Mesh &mesh, MutableSpan<float3> vert_normals)
{
  normalize_vecs(vert_normals);
  mesh::mesh_set_custom_normals(mesh, vert_normals, true);
}

void mesh_set_custom_normals_from_verts_normalized(Mesh &mesh, MutableSpan<float3> vert_normals)
{
  mesh::mesh_set_custom_normals(mesh, vert_normals, true);
}

void mesh_custom_normals_to_free(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  if (!attributes.contains("custom_normal")) {
    return;
  }
  auto *normals = new ImplicitSharedValue<Array<float3>>(mesh.corner_normals());
  attributes.add_override("custom_normal",
                          AttrDomain::Corner,
                          AttrType::Float3,
                          AttributeInitShared(normals->data.data(), *normals));
  normals->remove_user_and_delete_if_last();
}

void mesh_custom_normals_to_tangent_space(Mesh &mesh)
{
  MutableAttributeAccessor attributes = mesh.attributes_for_write();
  std::optional<bke::AttributeMetaData> meta_data = attributes.lookup_meta_data("custom_normal");
  if (!meta_data.has_value() || meta_data->data_type != bke::AttrType::Float3) {
    return;
  }
  Array<float3> corner_normals(mesh.corner_normals());
  attributes.remove("custom_normal");
  mesh_set_custom_normals_normalized(mesh, corner_normals);
}

namespace mesh {

constexpr AttributeMetaData CORNER_FAN_META_DATA{AttrDomain::Corner, AttrType::Int16_2D};

bool is_corner_fan_normals(const AttributeMetaData &meta_data)
{
  return meta_data == CORNER_FAN_META_DATA;
}

static bke::AttrDomain normal_domain_to_domain(bke::MeshNormalDomain domain)
{
  switch (domain) {
    case bke::MeshNormalDomain::Point:
      return bke::AttrDomain::Point;
    case bke::MeshNormalDomain::Face:
      return bke::AttrDomain::Face;
    case bke::MeshNormalDomain::Corner:
      return bke::AttrDomain::Corner;
  }
  BLI_assert_unreachable();
  return bke::AttrDomain::Point;
}

void NormalJoinInfo::add_no_custom_normals(const bke::MeshNormalDomain domain)
{
  this->add_domain(normal_domain_to_domain(domain));
}

void NormalJoinInfo::add_corner_fan_normals()
{
  this->add_domain(bke::AttrDomain::Corner);
  if (this->result_type == Output::None) {
    this->result_type = Output::CornerFan;
  }
}

void NormalJoinInfo::add_domain(const bke::AttrDomain domain)
{
  if (this->result_domain) {
    /* Any combination of point/face domains puts the result normals on the corner domain. */
    if (this->result_domain != domain) {
      this->result_domain = bke::AttrDomain::Corner;
    }
  }
  else {
    this->result_domain = domain;
  }
}

void NormalJoinInfo::add_free_normals(const bke::AttrDomain domain)
{
  this->add_domain(domain);
  this->result_type = Output::Free;
}

void NormalJoinInfo::add_mesh(const Mesh &mesh)
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  const std::optional<bke::AttributeMetaData> custom_normal = attributes.lookup_meta_data(
      "custom_normal");
  if (!custom_normal) {
    this->add_no_custom_normals(mesh.normals_domain());
    return;
  }
  if (custom_normal->data_type == bke::AttrType::Float3) {
    if (custom_normal->domain == bke::AttrDomain::Edge) {
      /* Skip invalid storage on the edge domain. */
      this->add_no_custom_normals(mesh.normals_domain());
      return;
    }
    this->add_free_normals(custom_normal->domain);
  }
  else if (*custom_normal == CORNER_FAN_META_DATA) {
    this->add_corner_fan_normals();
  }
}

}  // namespace mesh

}  // namespace bke

}  // namespace blender
