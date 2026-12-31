/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_double_edge_mask.blood`: sockets, GPU code and registration. */

#include "COM_algorithm_jump_flooding.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_double_edge_mask_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Outer Mask"_ustr)
      .default_value(0.8f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Inner Mask"_ustr)
      .default_value(0.8f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Bool>("Image Edges"_ustr)
      .default_value(false)
      .description(
          "The edges of the image that intersects the outer mask will be considered edges of the "
          "outer mask. Otherwise, the outer mask will be considered open-ended");
  b.add_input<decl::Bool>("Only Inside Outer"_ustr)
      .default_value(false)
      .description(
          "Only edges of the inner mask that lie inside the outer mask will be considered. "
          "Otherwise, all edges of the inner mask will be considered");

  b.add_output<decl::Float>("Mask"_ustr).structure_type(StructureType::Dynamic);
}

using namespace blender::compositor;

class DoubleEdgeMaskOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &inner_mask = get_input("Inner Mask"_ustr);
    const Result &outer_mask = get_input("Outer Mask"_ustr);
    if (inner_mask.is_single_value() || outer_mask.is_single_value()) {
      this->allocate_default_remaining_outputs();
      return;
    }

    /* Compute an image that marks the boundary pixels of the masks as seed pixels in the format
     * expected by the jump flooding algorithm. */
    Result inner_boundary = context().create_result(ResultType::Int2, ResultPrecision::Half);
    Result outer_boundary = context().create_result(ResultType::Int2, ResultPrecision::Half);
    compute_boundary(inner_boundary, outer_boundary);

    /* Compute a jump flooding table for each mask boundary to get a distance transform to each of
     * the boundaries. */
    Result flooded_inner_boundary = context().create_result(ResultType::Int2,
                                                            ResultPrecision::Half);
    Result flooded_outer_boundary = context().create_result(ResultType::Int2,
                                                            ResultPrecision::Half);
    jump_flooding(context(), inner_boundary, flooded_inner_boundary);
    jump_flooding(context(), outer_boundary, flooded_outer_boundary);
    inner_boundary.reset();
    outer_boundary.reset();

    /* Compute the gradient based on the jump flooding table. */
    compute_gradient(flooded_inner_boundary, flooded_outer_boundary);
  }

  void compute_boundary(Result &inner_boundary, Result &outer_boundary)
  {
    if (this->context().use_gpu()) {
      this->compute_boundary_gpu(inner_boundary, outer_boundary);
    }
    else {
      this->compute_boundary_cpu(inner_boundary, outer_boundary);
    }
  }

  void compute_boundary_gpu(Result &inner_boundary, Result &outer_boundary)
  {
    gpu::Shader *shader = context().get_shader("compositor_double_edge_mask_compute_boundary",
                                               ResultPrecision::Half);
    GPU_shader_bind(shader);

    GPU_shader_uniform_1b(shader, "include_all_inner_edges", include_all_inner_edges());
    GPU_shader_uniform_1b(shader, "include_edges_of_image", include_edges_of_image());

    const Result &inner_mask = get_input("Inner Mask"_ustr);
    inner_mask.bind_as_texture(shader, "inner_mask_tx");

    const Result &outer_mask = get_input("Outer Mask"_ustr);
    outer_mask.bind_as_texture(shader, "outer_mask_tx");

    const Domain domain = compute_domain();

    inner_boundary.allocate_texture(domain);
    inner_boundary.bind_as_image(shader, "inner_boundary_img");

    outer_boundary.allocate_texture(domain);
    outer_boundary.bind_as_image(shader, "outer_boundary_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    inner_mask.unbind_as_texture();
    outer_mask.unbind_as_texture();
    inner_boundary.unbind_as_image();
    outer_boundary.unbind_as_image();
    GPU_shader_unbind();
  }

  void compute_boundary_cpu(Result &inner_boundary, Result &outer_boundary)
  {
    const bool include_all_inner_edges = this->include_all_inner_edges();
    const bool include_edges_of_image = this->include_edges_of_image();

    const Domain domain = compute_domain();
    inner_boundary.allocate_texture(domain);
    outer_boundary.allocate_texture(domain);

    const BloodSize size = blood_size(domain.data_size);
    const Span<float> inner = blood_pixels(get_input("Inner Mask"_ustr));
    const Span<float> outer = blood_pixels(get_input("Outer Mask"_ustr));
    int2 *inner_edges = inner_boundary.cpu_data_for_write().typed<int2>().data();
    int2 *outer_edges = outer_boundary.cpu_data_for_write().typed<int2>().data();
    threading::parallel_for(IndexRange(size.height), 1, [&](const IndexRange y_range) {
      const int64_t offset = y_range.start() * size.width;
      const int64_t length = y_range.size() * size.width * 2;
      bld_node_double_edge_mask_find_edges(inner.data(),
                                           inner.size(),
                                           outer.data(),
                                           outer.size(),
                                           &size,
                                           include_all_inner_edges,
                                           include_edges_of_image,
                                           y_range.start(),
                                           &inner_edges[offset].x,
                                           length,
                                           &outer_edges[offset].x,
                                           length);
    });
  }

  void compute_gradient(const Result &flooded_inner_boundary, const Result &flooded_outer_boundary)
  {
    if (this->context().use_gpu()) {
      this->compute_gradient_gpu(flooded_inner_boundary, flooded_outer_boundary);
    }
    else {
      this->compute_gradient_cpu(flooded_inner_boundary, flooded_outer_boundary);
    }
  }

  void compute_gradient_gpu(const Result &flooded_inner_boundary,
                            const Result &flooded_outer_boundary)
  {
    gpu::Shader *shader = context().get_shader("compositor_double_edge_mask_compute_gradient");
    GPU_shader_bind(shader);

    const Result &inner_mask = get_input("Inner Mask"_ustr);
    inner_mask.bind_as_texture(shader, "inner_mask_tx");

    const Result &outer_mask = get_input("Outer Mask"_ustr);
    outer_mask.bind_as_texture(shader, "outer_mask_tx");

    flooded_inner_boundary.bind_as_texture(shader, "flooded_inner_boundary_tx");
    flooded_outer_boundary.bind_as_texture(shader, "flooded_outer_boundary_tx");

    const Domain domain = compute_domain();
    Result &output = get_result("Mask"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    inner_mask.unbind_as_texture();
    outer_mask.unbind_as_texture();
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void compute_gradient_cpu(const Result &flooded_inner_boundary,
                            const Result &flooded_outer_boundary)
  {
    const Domain domain = compute_domain();
    Result &output = get_result("Mask"_ustr);
    output.allocate_texture(domain);

    const BloodSize size = blood_size(domain.data_size);
    const Span<float> inner = blood_pixels(get_input("Inner Mask"_ustr));
    const Span<float> outer = blood_pixels(get_input("Outer Mask"_ustr));
    const Span<int> near_inner = flooded_inner_boundary.cpu_data().typed<int2>().cast<int>();
    const Span<int> near_outer = flooded_outer_boundary.cpu_data().typed<int2>().cast<int>();
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_double_edge_mask_gradient(inner.data(),
                                         inner.size(),
                                         outer.data(),
                                         outer.size(),
                                         near_inner.data(),
                                         near_inner.size(),
                                         near_outer.data(),
                                         near_outer.size(),
                                         &size,
                                         first,
                                         rows.data(),
                                         rows.size());
    });
  }

  bool include_all_inner_edges()
  {
    return !this->get_input("Only Inside Outer"_ustr).get_single_value_default<bool>();
  }

  bool include_edges_of_image()
  {
    return this->get_input("Image Edges"_ustr).get_single_value_default<bool>();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DoubleEdgeMaskOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeDoubleEdgeMask"_ustr, CMP_NODE_DOUBLEEDGEMASK);
  ntype.ui_name = "Double Edge Mask";
  ntype.ui_description = "Create a gradient between two masks";
  ntype.enum_name_legacy = "DOUBLEEDGEMASK";
  ntype.nclass = NODE_CLASS_MATTE;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.default_width = bke::NodeWidth::_160;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_double_edge_mask_cc
