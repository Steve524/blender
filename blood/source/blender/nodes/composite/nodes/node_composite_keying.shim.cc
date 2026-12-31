/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_keying.blood`: sockets, GPU code and registration. */

#include "BLI_math_color_c.hh"
#include "BLI_math_vector_types.hh"

#include "DNA_scene_types.h"

#include "RNA_enum_types.hh"

#include "GPU_shader.hh"

#include "COM_algorithm_morphological_distance.hh"
#include "COM_algorithm_morphological_distance_feather.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_keying_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.8f, 0.8f, 0.8f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous();

  b.add_output<decl::Float>("Matte"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Float>("Edges"_ustr)
      .structure_type(StructureType::Dynamic)
      .translation_context(BLT_I18NCONTEXT_ID_IMAGE);

  b.add_input<decl::Color>("Key Color"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Dynamic);

  PanelDeclarationBuilder &preprocess_panel = b.add_panel("Preprocess"_ustr).default_closed(true);
  preprocess_panel.add_input<decl::Int>("Blur Size"_ustr, "Preprocess Blur Size"_ustr)
      .default_value(0)
      .subtype(PROP_PIXEL)
      .min(0)
      .description(
          "Blur the color of the input image in YCC color space before keying while leaving the "
          "luminance intact using a Gaussian blur of the given size");

  PanelDeclarationBuilder &key_panel = b.add_panel("Key"_ustr)
                                           .default_closed(true)
                                           .translation_context(BLT_I18NCONTEXT_ID_NODETREE);
  key_panel.add_input<decl::Float>("Balance"_ustr, "Key Balance"_ustr)
      .default_value(0.5f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Balances between the two non primary color channels that the primary channel compares "
          "against. 0 means the latter channel of the two is used, while 1 means the former of "
          "the two is used");

  PanelDeclarationBuilder &tweak_panel = b.add_panel("Tweak"_ustr).default_closed(true);
  tweak_panel.add_input<decl::Float>("Black Level"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "The matte gets remapped such matte values lower than the black level become black. "
          "Pixels at the identified edges are excluded from the remapping to preserve details");
  tweak_panel.add_input<decl::Float>("White Level"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "The matte gets remapped such matte values higher than the white level become white. "
          "Pixels at the identified edges are excluded from the remapping to preserve details");

  PanelDeclarationBuilder &edges_panel = tweak_panel.add_panel("Edges"_ustr)
                                             .default_closed(true)
                                             .translation_context(BLT_I18NCONTEXT_ID_IMAGE);
  edges_panel.add_input<decl::Int>("Size"_ustr, "Edge Search Size"_ustr)
      .subtype(PROP_PIXEL)
      .default_value(3)
      .min(0)
      .description(
          "Size of the search window used to identify edges. Higher search size corresponds to "
          "less noisy and higher quality edges, not necessarily bigger edges. Edge tolerance can "
          "be used to expend the size of the edges");
  edges_panel.add_input<decl::Float>("Tolerance"_ustr, "Edge Tolerance"_ustr)
      .default_value(0.1f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Pixels are considered part of the edges if more than 10% of the neighbouring pixels "
          "have matte values that differ from the pixel's matte value by this tolerance");

  PanelDeclarationBuilder &mask_panel = b.add_panel("Mask"_ustr).default_closed(true);
  mask_panel.add_input<decl::Float>("Garbage Matte"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Areas in the garbage matte mask are excluded from the matte");
  mask_panel.add_input<decl::Float>("Core Matte"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Areas in the core matte mask are included in the matte");

  PanelDeclarationBuilder &postprocess_panel =
      b.add_panel("Postprocess"_ustr).default_closed(true);
  postprocess_panel.add_input<decl::Int>("Blur Size"_ustr, "Postprocess Blur Size"_ustr)
      .subtype(PROP_PIXEL)
      .default_value(0)
      .min(0)
      .description("Blur the computed matte using a Gaussian blur of the given size");
  postprocess_panel.add_input<decl::Int>("Dilate Size"_ustr, "Postprocess Dilate Size"_ustr)
      .subtype(PROP_PIXEL)
      .default_value(0)
      .description(
          "Dilate or erode the computed matte using a circular structuring element of the "
          "specified size. Negative sizes means erosion while positive means dilation");
  postprocess_panel.add_input<decl::Int>("Feather Size"_ustr, "Postprocess Feather Size"_ustr)
      .subtype(PROP_PIXEL)
      .default_value(0)
      .description(
          "Dilate or erode the computed matte using an inverse distance operation evaluated at "
          "the given falloff of the specified size. Negative sizes means erosion while positive "
          "means dilation");
  postprocess_panel.add_input<decl::Menu>("Feather Falloff"_ustr)
      .default_value(PROP_SMOOTH)
      .static_items(rna_enum_proportional_falloff_curve_only_items)
      .optional_label()
      .translation_context(BLT_I18NCONTEXT_ID_CURVE_LEGACY);

  PanelDeclarationBuilder &despill_panel = b.add_panel("Despill"_ustr).default_closed(true);
  despill_panel.add_input<decl::Float>("Strength"_ustr, "Despill Strength"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description("Specifies the strength of the despill");
  despill_panel.add_input<decl::Float>("Balance"_ustr, "Despill Balance"_ustr)
      .default_value(0.5f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Defines the channel used for despill limiting. Balances between the two non primary "
          "color channels that the primary channel compares against. 0 means the latter channel "
          "of the two is used, while 1 means the former of the two is used");
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, only kept for forward compatibility. */
  NodeKeyingData *data = MEM_new<NodeKeyingData>(__func__);
  node->storage = data;
}

using namespace blender::compositor;

class KeyingOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input_image = get_input("Image"_ustr);
    if (input_image.is_single_value()) {
      if (this->is_result_needed("Image"_ustr)) {
        Result &output_image = get_result("Image"_ustr);
        output_image.share_data(input_image);
      }
      this->allocate_default_remaining_outputs();
      return;
    }

    Result blurred_input = compute_blurred_input();

    Result matte = compute_matte(blurred_input);
    blurred_input.reset();

    /* This also computes the edges output if needed. */
    Result tweaked_matte = compute_tweaked_matte(matte);
    matte.reset();

    if (this->is_result_needed("Image"_ustr) || this->is_result_needed("Matte"_ustr)) {
      Result blurred_matte = compute_blurred_matte(tweaked_matte);
      tweaked_matte.reset();

      Result morphed_matte = compute_morphed_matte(blurred_matte);
      blurred_matte.reset();

      Result feathered_matte = compute_feathered_matte(morphed_matte);
      morphed_matte.reset();

      if (this->is_result_needed("Image"_ustr)) {
        compute_image(feathered_matte);
      }

      if (this->is_result_needed("Matte"_ustr)) {
        Result &output_matte = this->get_result("Matte"_ustr);
        output_matte.share_data(feathered_matte);
      }
    }
  }

  Result compute_blurred_input()
  {
    /* No blur needed, return the original matte. We also increment the reference count of the
     * input because the caller will release it after the call, and we want to extend its life
     * since it is now returned as the output. */
    const float blur_size = this->get_preprocess_blur_size();
    if (blur_size == 0.0f) {
      Result output = this->context().create_result(ResultType::Color);
      output.share_data(this->get_input("Image"_ustr));
      return output;
    }

    Result chroma = extract_input_chroma();

    Result blurred_chroma = context().create_result(ResultType::Color);
    symmetric_separable_blur(
        context(), chroma, blurred_chroma, float2(blur_size) / 2, math::FilterKernel::Box);
    chroma.reset();

    return replace_input_chroma(blurred_chroma);
  }

  int get_preprocess_blur_size()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size = this->get_input("Preprocess Blur Size"_ustr).get_single_value_default<int>();
    return math::max(0, int(size * pixel_size));
  }

  Result extract_input_chroma()
  {
    if (this->context().use_gpu()) {
      return this->extract_input_chroma_gpu();
    }
    return this->extract_input_chroma_cpu();
  }

  Result extract_input_chroma_gpu()
  {
    gpu::Shader *shader = context().get_shader("compositor_keying_extract_chroma");
    GPU_shader_bind(shader);

    const Result &input = get_input("Image"_ustr);
    input.bind_as_texture(shader, "input_tx");

    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(input.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, input.domain().data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    output.unbind_as_image();

    return output;
  }

  Result extract_input_chroma_cpu()
  {
    const Result &input = get_input("Image"_ustr);

    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(input.domain());

    const Span<float> pixels = blood_pixels(input);
    const int64_t row_size = int64_t(input.domain().data_size.x) * 4;
    blood_parallel_rows(output, 16, [&](const int64_t y, MutableSpan<float> rows) {
      const Span<float> input_rows = pixels.slice(y * row_size, rows.size());
      bld_node_keying_extract_chroma(
          input_rows.data(), input_rows.size(), rows.data(), rows.size());
    });

    return output;
  }

  Result replace_input_chroma(Result &new_chroma)
  {
    if (this->context().use_gpu()) {
      return this->replace_input_chroma_gpu(new_chroma);
    }
    return this->replace_input_chroma_cpu(new_chroma);
  }

  Result replace_input_chroma_gpu(Result &new_chroma)
  {
    gpu::Shader *shader = context().get_shader("compositor_keying_replace_chroma");
    GPU_shader_bind(shader);

    const Result &input = get_input("Image"_ustr);
    input.bind_as_texture(shader, "input_tx");

    new_chroma.bind_as_texture(shader, "new_chroma_tx");

    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(input.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, input.domain().data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    new_chroma.unbind_as_texture();
    output.unbind_as_image();

    return output;
  }

  Result replace_input_chroma_cpu(Result &new_chroma)
  {
    const Result &input = get_input("Image"_ustr);

    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(input.domain());

    const Span<float> pixels = blood_pixels(input);
    const Span<float> chroma = blood_pixels(new_chroma);
    const int64_t row_size = int64_t(input.domain().data_size.x) * 4;
    blood_parallel_rows(output, 16, [&](const int64_t y, MutableSpan<float> rows) {
      const Span<float> input_rows = pixels.slice(y * row_size, rows.size());
      const Span<float> chroma_rows = chroma.slice(y * row_size, rows.size());
      bld_node_keying_replace_chroma(input_rows.data(),
                                     input_rows.size(),
                                     chroma_rows.data(),
                                     chroma_rows.size(),
                                     rows.data(),
                                     rows.size());
    });

    return output;
  }

  Result compute_matte(Result &input)
  {
    if (this->context().use_gpu()) {
      return this->compute_matte_gpu(input);
    }
    return this->compute_matte_cpu(input);
  }

  Result compute_matte_gpu(Result &input)
  {
    gpu::Shader *shader = context().get_shader("compositor_keying_compute_matte");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "key_balance", this->get_key_balance());

    input.bind_as_texture(shader, "input_tx");

    const Result &key_color = get_input("Key Color"_ustr);
    gpu::Texture *key_color_texture = key_color.bind_as_texture_or_single_value(shader, "key_tx");

    Result output = context().create_result(ResultType::Float);
    output.allocate_texture(input.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, input.domain().data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    key_color.unbind_as_texture_or_single_value(key_color_texture);
    output.unbind_as_image();

    return output;
  }

  Result compute_matte_cpu(Result &input)
  {
    const float key_balance = this->get_key_balance();

    Result output = context().create_result(ResultType::Float);
    output.allocate_texture(input.domain());

    const Span<float> pixels = blood_pixels(input);
    const Span<float> key = blood_pixels(this->get_input("Key Color"_ustr));
    const int64_t width = input.domain().data_size.x;
    blood_parallel_rows(output, 16, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_keying_compute_matte(pixels.data(),
                                    pixels.size(),
                                    key.data(),
                                    key.size(),
                                    key_balance,
                                    y * width,
                                    rows.data(),
                                    rows.size());
    });

    return output;
  }

  float get_key_balance()
  {
    return math::clamp(
        this->get_input("Key Balance"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  Result compute_tweaked_matte(Result &input_matte)
  {
    const float black_level = this->get_black_level();
    const float white_level = this->get_black_level();
    const Result &garbage_matte = this->get_input("Garbage Matte"_ustr);
    const Result &core_matte = this->get_input("Core Matte"_ustr);

    /* The edges output is not needed and the matte is not tweaked, so return the original matte.
     * We also increment the reference count of the input because the caller will release it after
     * the call, and we want to extend its life since it is now returned as the output. */
    if (!this->is_result_needed("Edges"_ustr) && black_level == 0.0f && white_level == 1.0f &&
        core_matte.get_single_value_default<float>() == 0.0f &&
        garbage_matte.get_single_value_default<float>() == 0.0f)
    {
      Result output_matte = this->context().create_result(ResultType::Float);
      output_matte.share_data(input_matte);
      return output_matte;
    }

    if (this->context().use_gpu()) {
      return this->compute_tweaked_matte_gpu(input_matte);
    }
    return this->compute_tweaked_matte_cpu(input_matte);
  }

  Result compute_tweaked_matte_gpu(Result &input_matte)
  {
    gpu::Shader *shader = context().get_shader(this->get_tweak_matte_shader_name());
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "edge_search_radius", this->get_edge_search_size());
    GPU_shader_uniform_1f(shader, "edge_tolerance", this->get_edge_tolerance());
    GPU_shader_uniform_1f(shader, "black_level", this->get_black_level());
    GPU_shader_uniform_1f(shader, "white_level", this->get_white_level());

    input_matte.bind_as_texture(shader, "input_matte_tx");

    const Result &garbage_matte = get_input("Garbage Matte"_ustr);
    gpu::Texture *garbage_matte_texture = garbage_matte.bind_as_texture_or_single_value(
        shader, "garbage_matte_tx");

    const Result &core_matte = get_input("Core Matte"_ustr);
    gpu::Texture *core_matte_texture = core_matte.bind_as_texture_or_single_value(shader,
                                                                                  "core_matte_tx");

    Result output_matte = context().create_result(ResultType::Float);
    output_matte.allocate_texture(input_matte.domain());
    output_matte.bind_as_image(shader, "output_matte_img");

    if (this->is_result_needed("Edges"_ustr)) {
      Result &output_edges = get_result("Edges"_ustr);
      output_edges.allocate_texture(input_matte.domain());
      output_edges.bind_as_image(shader, "output_edges_img");
    }

    compute_dispatch_threads_at_least(shader, input_matte.domain().data_size);

    GPU_shader_unbind();
    input_matte.unbind_as_texture();
    garbage_matte.unbind_as_texture_or_single_value(garbage_matte_texture);
    core_matte.unbind_as_texture_or_single_value(core_matte_texture);
    output_matte.unbind_as_image();
    if (this->is_result_needed("Edges"_ustr)) {
      Result &output_edges = get_result("Edges"_ustr);
      output_edges.unbind_as_image();
    }

    return output_matte;
  }

  const char *get_tweak_matte_shader_name()
  {
    return this->is_result_needed("Edges"_ustr) ? "compositor_keying_tweak_matte_with_edges" :
                                                  "compositor_keying_tweak_matte_without_edges";
  }

  Result compute_tweaked_matte_cpu(Result &input_matte)
  {
    Result output_matte = context().create_result(ResultType::Float);
    output_matte.allocate_texture(input_matte.domain());

    Result &output_edges = this->get_result("Edges"_ustr);
    const bool compute_edges = this->is_result_needed("Edges"_ustr);
    if (compute_edges) {
      output_edges.allocate_texture(input_matte.domain());
    }

    blender_nodes_composite_keying_Tweak options = {};
    options.size = blood_size(input_matte);
    options.search_radius = this->get_edge_search_size();
    options.tolerance = this->get_edge_tolerance();
    options.black = this->get_black_level();
    options.white = this->get_white_level();
    /* Edges are also needed to know where the levels don't apply. */
    options.find_edges = compute_edges || options.black != 0.0f || options.white != 1.0f;

    const Span<float> matte = blood_pixels(input_matte);
    const Span<float> garbage = blood_pixels(this->get_input("Garbage Matte"_ustr));
    const Span<float> core = blood_pixels(this->get_input("Core Matte"_ustr));
    threading::parallel_for(IndexRange(options.size.height), 1, [&](const IndexRange range) {
      const MutableSpan<float> rows = blood_rows<float>(output_matte, range);
      const MutableSpan<float> edges = compute_edges ? blood_rows<float>(output_edges, range) :
                                                       MutableSpan<float>();
      bld_node_keying_tweak_matte(matte.data(),
                                  matte.size(),
                                  garbage.data(),
                                  garbage.size(),
                                  core.data(),
                                  core.size(),
                                  &options,
                                  int(range.start()),
                                  rows.data(),
                                  rows.size(),
                                  edges.data(),
                                  edges.size());
    });

    return output_matte;
  }

  int get_edge_search_size()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size = this->get_input("Edge Search Size"_ustr).get_single_value_default<int>();
    return math::max(0, int(size * pixel_size));
  }

  float get_edge_tolerance()
  {
    return math::clamp(
        this->get_input("Edge Tolerance"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  float get_black_level()
  {
    return math::clamp(
        this->get_input("Black Level"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  float get_white_level()
  {
    return math::clamp(
        this->get_input("White Level"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  Result compute_blurred_matte(Result &input_matte)
  {
    const float blur_size = this->get_postprocess_blur_size();
    /* No blur needed, return the original matte. We also increment the reference count of the
     * input because the caller will release it after the call, and we want to extend its life
     * since it is now returned as the output. */
    if (blur_size == 0.0f) {
      Result output_matte = this->context().create_result(ResultType::Float);
      output_matte.share_data(input_matte);
      return output_matte;
    }

    Result blurred_matte = context().create_result(ResultType::Float);
    symmetric_separable_blur(
        context(), input_matte, blurred_matte, float2(blur_size) / 2, math::FilterKernel::Box);

    return blurred_matte;
  }

  int get_postprocess_blur_size()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size = this->get_input("Postprocess Blur Size"_ustr).get_single_value_default<int>();
    return math::max(0, int(size * pixel_size));
  }

  Result compute_morphed_matte(Result &input_matte)
  {
    const int distance = this->get_postprocess_dilate_size();
    /* No morphology needed, return the original matte. We also increment the reference count of
     * the input because the caller will release it after the call, and we want to extend its life
     * since it is now returned as the output. */
    if (distance == 0) {
      Result output_matte = this->context().create_result(ResultType::Float);
      output_matte.share_data(input_matte);
      return output_matte;
    }

    Result morphed_matte = context().create_result(ResultType::Float);
    morphological_distance(context(), input_matte, morphed_matte, distance);

    return morphed_matte;
  }

  int get_postprocess_dilate_size()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size =
        this->get_input("Postprocess Dilate Size"_ustr).get_single_value_default<int>();
    return int(size * pixel_size);
  }

  Result compute_feathered_matte(Result &input_matte)
  {
    const int distance = this->get_postprocess_feather_size();
    /* No feathering needed, return the original matte. We also increment the reference count of
     * the input because the caller will release it after the call, and we want to extend its life
     * since it is now returned as the output. */
    if (distance == 0) {
      Result output_matte = this->context().create_result(ResultType::Float);
      output_matte.share_data(input_matte);
      return output_matte;
    }

    Result feathered_matte = context().create_result(ResultType::Float);
    morphological_distance_feather(
        context(), input_matte, feathered_matte, distance, this->get_feather_falloff());

    return feathered_matte;
  }

  int get_postprocess_feather_size()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size =
        this->get_input("Postprocess Feather Size"_ustr).get_single_value_default<int>();
    return int(size * pixel_size);
  }

  int get_feather_falloff()
  {
    return this->get_input("Feather Falloff"_ustr).get_single_value_default<MenuValue>().value;
  }

  void compute_image(Result &matte)
  {
    if (this->context().use_gpu()) {
      this->compute_image_gpu(matte);
    }
    else {
      this->compute_image_cpu(matte);
    }
  }

  void compute_image_gpu(Result &matte)
  {
    gpu::Shader *shader = context().get_shader("compositor_keying_compute_image");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "despill_factor", this->get_despill_strength());
    GPU_shader_uniform_1f(shader, "despill_balance", this->get_despill_balance());

    const Result &input = get_input("Image"_ustr);
    input.bind_as_texture(shader, "input_tx");

    const Result &key = get_input("Key Color"_ustr);
    gpu::Texture *key_color_texture = key.bind_as_texture_or_single_value(shader, "key_tx");

    matte.bind_as_texture(shader, "matte_tx");

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(matte.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, input.domain().data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    key.unbind_as_texture_or_single_value(key_color_texture);
    matte.unbind_as_texture();
    output.unbind_as_image();
  }

  void compute_image_cpu(Result &matte_image)
  {
    const float despill_strength = this->get_despill_strength();
    const float despill_balance = this->get_despill_balance();

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(matte_image.domain());

    const Span<float> pixels = blood_pixels(this->get_input("Image"_ustr));
    const Span<float> key = blood_pixels(this->get_input("Key Color"_ustr));
    const Span<float> matte = blood_pixels(matte_image);
    const int64_t width = matte_image.domain().data_size.x;
    blood_parallel_rows(output, 16, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_keying_compute_image(pixels.data(),
                                    pixels.size(),
                                    key.data(),
                                    key.size(),
                                    matte.data(),
                                    matte.size(),
                                    despill_strength,
                                    despill_balance,
                                    y * width,
                                    rows.data(),
                                    rows.size());
    });
  }

  float get_despill_strength()
  {
    return math::max(0.0f,
                     this->get_input("Despill Strength"_ustr).get_single_value_default<float>());
  }

  float get_despill_balance()
  {
    return math::clamp(
        this->get_input("Despill Balance"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new KeyingOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeKeying"_ustr, CMP_NODE_KEYING);
  ntype.ui_name = "Keying";
  ntype.ui_description =
      "Perform both chroma keying (to remove the backdrop) and despill (to correct color cast "
      "from the backdrop)";
  ntype.enum_name_legacy = "KEYING";
  ntype.nclass = NODE_CLASS_MATTE;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeKeyingData",
                         node_free_standard_storage<NodeKeyingData>,
                         node_copy_standard_storage<NodeKeyingData>);
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.default_width = bke::NodeWidth::_160;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_keying_cc
