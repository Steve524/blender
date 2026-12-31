/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_uv_tangent.blood`: sockets, fields, threads and the exact method. */

#include "BKE_mesh.hh"
#include "BKE_mesh_tangent.hh"

#include "BLI_math_vector.hh"

#include "node_geometry_util.hh"

#include "blender_blood.h"

namespace blender::nodes::node_geo_uv_tangent_cc {

using BloodVec = blender_vec3_V3;

enum class Method {
  Exact = 0,
  Fast = 1,
};

static const EnumPropertyItem method_items[] = {
    {int(Method::Exact),
     "EXACT",
     0,
     N_("Exact"),
     N_("Calculation using the MikkTSpace library, consistent with tangents used elsewhere in "
        "Blender")},
    {int(Method::Fast),
     "FAST",
     0,
     N_("Fast"),
     N_("Significantly faster method that approximates tangents interpolated across face corners "
        "with matching UVs. For a value actually tangential to the surface, use the cross product "
        "with the normal.")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Method"_ustr).static_items(method_items).optional_label();
  b.add_input<decl::Vector>("UV"_ustr).dimensions(2).subtype(PROP_XYZ).structure_type(
      StructureType::Field);
  b.add_output<decl::Vector>("Tangent"_ustr)
      .structure_type(StructureType::Field)
      .propagate_references();
}

static void calc_uv_tangents_simple(const Span<float3> positions,
                                    const Span<int> corner_verts,
                                    const Span<int3> corner_tris,
                                    const GroupedSpan<int> vert_to_corners_map,
                                    const Span<float3> uvs,
                                    MutableSpan<float3> r_corner_tangents)
{
  BLI_assert(r_corner_tangents.size() == corner_verts.size());
  if (corner_verts.is_empty()) {
    return;
  }
  const BloodVec *uvs_ptr = reinterpret_cast<const BloodVec *>(uvs.data());
  BloodVec *tangents_ptr = reinterpret_cast<BloodVec *>(r_corner_tangents.data());

  threading::parallel_for(corner_tris.index_range(), 256, [&](const IndexRange range) {
    bld_uv_tangent_triangles(reinterpret_cast<const BloodVec *>(positions.data()),
                             positions.size(),
                             corner_verts.data(),
                             corner_verts.size(),
                             reinterpret_cast<const int (*)[3]>(&corner_tris[range.start()]),
                             range.size(),
                             uvs_ptr,
                             uvs.size(),
                             tangents_ptr,
                             r_corner_tangents.size());
  });

  /* Mix the tangent vectors in vertices where multiple corners share the same uv. */
  const Span<int> offsets = vert_to_corners_map.offsets.data();
  threading::parallel_for(positions.index_range(), 512, [&](const IndexRange range) {
    bld_uv_tangent_mix(&offsets[range.start()],
                       range.size() + 1,
                       vert_to_corners_map.data.data(),
                       vert_to_corners_map.data.size(),
                       uvs_ptr,
                       uvs.size(),
                       tangents_ptr,
                       r_corner_tangents.size());
  });
}

class TangentFieldInput final : public bke::MeshFieldInput {
 private:
  Method method_;
  Field<float3> uv_field_;

 public:
  TangentFieldInput(const Method method, Field<float3> uv)
      : bke::MeshFieldInput(CPPType::get<float3>(), "Tangent Field"),
        method_(method),
        uv_field_(std::move(uv))
  {
  }

  fn::FieldInputValues get_values_for_context(const Mesh &mesh,
                                              const AttrDomain domain,
                                              const IndexMask & /*mask*/) const override
  {
    const bke::AttributeAccessor attributes = mesh.attributes();

    const bke::MeshFieldContext corner_context{mesh, AttrDomain::Corner};
    FieldEvaluator evaluator{corner_context, mesh.corners_num};
    evaluator.add(uv_field_);
    evaluator.evaluate();
    const VArraySpan uvs = evaluator.get_evaluated<float3>(0);

    Array<float3> corner_tangents(mesh.corners_num);
    switch (method_) {
      case Method::Fast: {
        calc_uv_tangents_simple(mesh.vert_positions(),
                                mesh.corner_verts(),
                                mesh.corner_tris(),
                                mesh.vert_to_corner_map(),
                                uvs,
                                corner_tangents);
        break;
      }
      case Method::Exact: {
        const VArraySpan sharp_faces = *attributes.lookup<bool>("sharp_face",
                                                                bke::AttrDomain::Face);
        Array<float2> uvs_float2(uvs.size());
        threading::parallel_for(corner_tangents.index_range(), 4096, [&](const IndexRange range) {
          for (const int64_t corner : range) {
            uvs_float2[corner] = uvs[corner].xy();
          }
        });
        Array<Array<float4>> mikk_tangents = bke::mesh::calc_uv_tangents(mesh.vert_positions(),
                                                                         mesh.faces(),
                                                                         mesh.corner_verts(),
                                                                         mesh.corner_tris(),
                                                                         mesh.corner_tri_faces(),
                                                                         sharp_faces,
                                                                         mesh.vert_normals(),
                                                                         mesh.face_normals(),
                                                                         mesh.corner_normals(),
                                                                         {uvs_float2});
        threading::parallel_for(corner_tangents.index_range(), 4096, [&](const IndexRange range) {
          for (const int64_t corner : range) {
            corner_tangents[corner] = mikk_tangents[0][corner].xyz();
          }
        });
        break;
      }
    }

    return attributes.adapt_domain(VArray<float3>::from_container(std::move(corner_tangents)),
                                   bke::AttrDomain::Corner,
                                   domain);
  }

  void foreach_recursive_field(FunctionRef<void(const GField &)> fn) const override
  {
    fn(uv_field_);
  }

  void hash_unique(UniqueHashBytes &hash, fn::FieldHashDeep &deep_hash_cache) const override
  {
    static constexpr int8_t id = 0;
    hash.add(&id);
    hash.add(method_);
    hash.add(deep_hash_cache.ensure(uv_field_));
  }

  std::optional<AttrDomain> preferred_domain(const Mesh & /*mesh*/) const override
  {
    return AttrDomain::Corner;
  }
};

static void node_geo_exec(GeoNodeExecParams params)
{
  const Method method = params.extract_input<Method>("Method"_ustr);
  Field<float3> uv_field = params.extract_input<Field<float3>>("UV"_ustr);
  params.set_output("Tangent"_ustr,
                    Field<float3>::from_input<TangentFieldInput>(method, uv_field));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeUVTangent"_ustr);
  ntype.ui_name = "UV Tangent";
  ntype.ui_description = "Generate tangent directions based on a UV map";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_uv_tangent_cc
