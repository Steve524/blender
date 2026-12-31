/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_glare.blood`: sockets, GPU code and registration. */

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include "MEM_guardedalloc.h"

#if defined(WITH_FFTW3)
#  include <fftw3.h>
#endif

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_fftw.hh"
#include "BLI_index_range.hh"
#include "BLI_math_angle_types.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"

#include "BKE_node_runtime.hh"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_algorithm_convolve.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"
#include "COM_utilities_diagonals.hh"

#include "node_composite_util.hh"

#include "image.hh"

#define MAX_GLARE_ITERATIONS 5

namespace blender::nodes::node_composite_glare_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_GLARE_BLOOM, "BLOOM", 0, N_("Bloom"), ""},
    {CMP_NODE_GLARE_GHOST, "GHOSTS", 0, N_("Ghosts"), ""},
    {CMP_NODE_GLARE_STREAKS, "STREAKS", 0, N_("Streaks"), ""},
    {CMP_NODE_GLARE_FOG_GLOW, "FOG_GLOW", 0, N_("Fog Glow"), ""},
    {CMP_NODE_GLARE_SIMPLE_STAR, "SIMPLE_STAR", 0, N_("Simple Star"), ""},
    {CMP_NODE_GLARE_SUN_BEAMS, "SUN_BEAMS", 0, N_("Sun Beams"), ""},
    {CMP_NODE_GLARE_KERNEL, "KERNEL", 0, N_("Kernel"), ""},
};

static const EnumPropertyItem quality_items[] = {
    {CMP_NODE_GLARE_QUALITY_HIGH, "HIGH", 0, N_("High"), ""},
    {CMP_NODE_GLARE_QUALITY_MEDIUM, "MEDIUM", 0, N_("Medium"), ""},
    {CMP_NODE_GLARE_QUALITY_LOW, "LOW", 0, N_("Low"), ""},
};

enum class KernelDataType : uint8_t {
  Float = 0,
  Color = 1,
};

static const EnumPropertyItem kernel_data_type_items[] = {
    {int(KernelDataType::Float),
     "FLOAT",
     0,
     N_("Float"),
     N_("The kernel is a float and will be convolved with all input channels")},
    {int(KernelDataType::Color),
     "COLOR",
     0,
     N_("Color"),
     N_("The kernel is a color and each channel of the kernel will be convolved with each "
        "respective channel in the input")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("The image with the generated glare added")
      .align_with_previous();

  b.add_output<decl::Color>("Glare"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("The generated glare");
  b.add_output<decl::Color>("Highlights"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("The extracted highlights from which the glare was generated");

  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_GLARE_STREAKS)
      .static_items(type_items)
      .optional_label();
  b.add_input<decl::Menu>("Quality"_ustr)
      .default_value(CMP_NODE_GLARE_QUALITY_MEDIUM)
      .static_items(quality_items)
      .optional_label();

  PanelDeclarationBuilder &highlights_panel = b.add_panel("Highlights"_ustr).default_closed(true);
  highlights_panel.add_input<decl::Float>("Threshold"_ustr, "Highlights Threshold"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description(
          "The brightness level at which pixels are considered part of the highlights that "
          "produce a glare");
  highlights_panel.add_input<decl::Float>("Smoothness"_ustr, "Highlights Smoothness"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("The smoothness of the extracted highlights");

  PanelDeclarationBuilder &supress_highlights_panel =
      highlights_panel.add_panel("Clamp"_ustr).default_closed(true);
  supress_highlights_panel.add_input<decl::Bool>("Clamp"_ustr, "Clamp Highlights"_ustr)
      .default_value(false)
      .panel_toggle()
      .description("Clamp bright highlights");
  supress_highlights_panel.add_input<decl::Float>("Maximum"_ustr, "Maximum Highlights"_ustr)
      .default_value(10.0f)
      .min(0.0f)
      .description(
          "Clamp bright highlights such that their brightness are not larger than this value");

  PanelDeclarationBuilder &mix_panel = b.add_panel("Adjust"_ustr);
  mix_panel.add_input<decl::Float>("Strength"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Adjusts the brightness of the glare");
  mix_panel.add_input<decl::Float>("Saturation"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Adjusts the saturation of the glare");
  mix_panel.add_input<decl::Color>("Tint"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .description("Tints the glare. Consider desaturating the glare for more accurate tinting");

  PanelDeclarationBuilder &glare_panel = b.add_panel("Glare"_ustr);
  glare_panel.add_input<decl::Float>("Size"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr,
                     {CMP_NODE_GLARE_FOG_GLOW, CMP_NODE_GLARE_BLOOM, CMP_NODE_GLARE_SUN_BEAMS})
      .description(
          "The size of the glare relative to the image. 1 means the glare covers the entire "
          "image, 0.5 means the glare covers half the image, and so on");
  glare_panel.add_input<decl::Int>("Streaks"_ustr)
      .default_value(4)
      .min(1)
      .max(16)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_STREAKS)
      .description("The number of streaks");
  glare_panel.add_input<decl::Float>("Streaks Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_STREAKS)
      .description("The angle that the first streak makes with the horizontal axis");
  glare_panel.add_input<decl::Int>("Iterations"_ustr)
      .default_value(3)
      .min(2)
      .max(5)
      .usage_by_menu("Type"_ustr,
                     {CMP_NODE_GLARE_SIMPLE_STAR, CMP_NODE_GLARE_GHOST, CMP_NODE_GLARE_STREAKS})
      .description(
          "The number of ghosts for Ghost glare or the quality and spread of Glare for Streaks "
          "and Simple Star");
  glare_panel.add_input<decl::Float>("Fade"_ustr)
      .default_value(0.9f)
      .min(0.75f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, {CMP_NODE_GLARE_SIMPLE_STAR, CMP_NODE_GLARE_STREAKS})
      .description("Streak fade-out factor");
  glare_panel.add_input<decl::Float>("Color Modulation"_ustr)
      .default_value(0.25)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, {CMP_NODE_GLARE_GHOST, CMP_NODE_GLARE_STREAKS})
      .description("Modulates colors of streaks and ghosts for a spectral dispersion effect");
  glare_panel.add_input<decl::Bool>("Diagonal"_ustr, "Diagonal Star"_ustr)
      .default_value(true)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_SIMPLE_STAR)
      .description("Align the star diagonally");
  glare_panel.add_input<decl::Vector>("Sun Position"_ustr)
      .subtype(PROP_FACTOR)
      .dimensions(2)
      .default_value({0.5f, 0.5f})
      .min(0.0f)
      .max(1.0f)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_SUN_BEAMS)
      .description(
          "The position of the source of the rays in normalized coordinates. 0 means lower left "
          "corner and 1 means upper right corner");
  glare_panel.add_input<decl::Float>("Jitter"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_SUN_BEAMS)
      .description(
          "The amount of jitter to introduce while computing rays, higher jitter can be faster "
          "but can produce grainy or noisy results");
  glare_panel.add_input<decl::Menu>("Kernel Data Type"_ustr)
      .default_value(KernelDataType::Float)
      .static_items(kernel_data_type_items)
      .usage_by_menu("Type"_ustr, CMP_NODE_GLARE_KERNEL)
      .optional_label();
  glare_panel.add_input<decl::Float>("Kernel"_ustr, "Float Kernel"_ustr)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .usage_by_menu("Kernel Data Type"_ustr, int(KernelDataType::Float))
      .compositor_realization_mode(CompositorInputRealizationMode::Transforms);
  glare_panel.add_input<decl::Color>("Kernel"_ustr, "Color Kernel"_ustr)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .usage_by_menu("Kernel Data Type"_ustr, int(KernelDataType::Color))
      .compositor_realization_mode(CompositorInputRealizationMode::Transforms);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, but kept for forward compatibility. */
  NodeGlare *ndg = MEM_new<NodeGlare>(__func__);
  node->storage = ndg;
}

static void node_update_glare_label(const bNodeTree *ntree, const bNode *node, MutableCStr label)
{
  ntree->ensure_topology_cache();
  const bNodeSocket *type_input = node->input_by_identifier("Type"_ustr);

  if (type_input->is_logically_linked()) {
    STRNCPY(label, IFACE_("Glare"));
    return;
  }

  const int type_value = type_input->default_value_typed<bNodeSocketValueMenu>()->value;

  for (const EnumPropertyItem &item : type_items) {
    if (item.value == type_value) {
      STRNCPY(label, IFACE_(item.name));
      return;
    }
  }
}

class SocketSearchOp {
 public:
  CMPNodeGlareType type = CMP_NODE_GLARE_SIMPLE_STAR;
  void operator()(LinkSearchOpParams &params)
  {
    bNode &node = params.add_node("CompositorNodeGlare"_ustr);
    bNodeSocket &type_socket = *bke::node_find_socket(node, SOCK_IN, "Type"_ustr);
    type_socket.default_value_typed<bNodeSocketValueMenu>()->value = this->type;
    params.update_and_connect_available_socket(node, "Image"_ustr);
  }
};

static void gather_link_searches(GatherLinkSearchOpParams &params)
{
  const eNodeSocketDatatype from_socket_type = params.other_socket().type;
  if (!params.node_tree().typeinfo->validate_link(from_socket_type, SOCK_RGBA)) {
    return;
  }

  params.add_item(IFACE_("Simple Star"), SocketSearchOp{CMP_NODE_GLARE_SIMPLE_STAR});
  params.add_item(IFACE_("Fog Glow"), SocketSearchOp{CMP_NODE_GLARE_FOG_GLOW});
  params.add_item(IFACE_("Streaks"), SocketSearchOp{CMP_NODE_GLARE_STREAKS});
  params.add_item(IFACE_("Ghost"), SocketSearchOp{CMP_NODE_GLARE_GHOST});
  params.add_item(IFACE_("Bloom"), SocketSearchOp{CMP_NODE_GLARE_BLOOM});
  params.add_item(IFACE_("Sun Beams"), SocketSearchOp{CMP_NODE_GLARE_SUN_BEAMS});
  params.add_item(IFACE_("Kernel"), SocketSearchOp{CMP_NODE_GLARE_KERNEL});
}

using namespace blender::compositor;

class GlareOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &image_input = this->get_input("Image"_ustr);
    if (image_input.is_single_value()) {
      if (this->is_result_needed("Image"_ustr)) {
        Result &image_output = this->get_result("Image"_ustr);
        image_output.share_data(image_input);
      }
      this->allocate_default_remaining_outputs();
      return;
    }

    Result highlights = this->compute_highlights();
    Result glare = this->compute_glare(highlights);

    if (this->is_result_needed("Highlights"_ustr)) {
      if (highlights.domain().data_size != image_input.domain().data_size) {
        /* The highlights were computed on a fraction of the image size, see the get_quality_factor
         * method. So we need to upsample them while writing as opposed to just stealing the
         * existing data. */
        this->write_highlights_output(highlights);
      }
      else {
        Result &highlights_output = this->get_result("Highlights"_ustr);
        highlights_output.share_data(highlights);
      }
    }
    highlights.reset();

    /* Combine the original input and the generated glare. */
    execute_mix(glare);

    if (this->is_result_needed("Glare"_ustr)) {
      this->write_glare_output(glare);
    }
  }

  /* -----------------
   * Glare Highlights.
   * ----------------- */

  Result compute_highlights()
  {
    if (this->context().use_gpu()) {
      return this->execute_highlights_gpu();
    }
    return this->execute_highlights_cpu();
  }

  Result execute_highlights_gpu()
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_highlights");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "threshold", this->get_threshold());
    GPU_shader_uniform_1f(shader, "highlights_smoothness", this->get_highlights_smoothness());
    GPU_shader_uniform_1f(shader, "max_brightness", this->get_maximum_brightness());
    GPU_shader_uniform_1i(shader, "quality", this->get_quality());

    const Result &input_image = get_input("Image"_ustr);
    GPU_texture_filter_mode(input_image, true);
    input_image.bind_as_texture(shader, "input_tx");

    const Domain highlights_domain = this->get_glare_image_domain();
    Result highlights_result = context().create_result(ResultType::Color);
    highlights_result.allocate_texture(highlights_domain);
    highlights_result.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, highlights_domain.data_size);

    GPU_shader_unbind();
    input_image.unbind_as_texture();
    highlights_result.unbind_as_image();

    return highlights_result;
  }

  Result execute_highlights_cpu()
  {
    const Result &input = get_input("Image"_ustr);

    const Domain highlights_size = this->get_glare_image_domain();
    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(highlights_size);

    blender_nodes_composite_glare_Highlights options = {};
    options.input_size = blood_size(input);
    options.size = blood_size(highlights_size.data_size);
    switch (this->get_quality()) {
      case CMP_NODE_GLARE_QUALITY_HIGH:
        options.quality = 0;
        break;
      case CMP_NODE_GLARE_QUALITY_MEDIUM:
        options.quality = 1;
        break;
      case CMP_NODE_GLARE_QUALITY_LOW:
        options.quality = 2;
        break;
    }
    options.threshold = this->get_threshold();
    options.smoothness = this->get_highlights_smoothness();
    options.max_brightness = this->get_maximum_brightness();

    const Span<float> pixels = blood_pixels(input);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_highlights(
          pixels.data(), pixels.size(), &options, int(y), rows.data(), rows.size());
    });

    return output;
  }

  float get_maximum_brightness()
  {
    /* Clamp disabled, return the maximum possible brightness. */
    if (!this->get_clamp_highlights()) {
      return std::numeric_limits<float>::max();
    }

    /* Brightness of the highlights are relative to the threshold, see execute_highlights_cpu, so
     * we add the threshold such that the maximum brightness corresponds to the actual brightness
     * of the computed highlights. */
    return this->get_threshold() + this->get_max_highlights();
  }

  float get_threshold()
  {
    return math::max(
        0.0f, this->get_input("Highlights Threshold"_ustr).get_single_value_default<float>());
  }

  float get_highlights_smoothness()
  {
    return math::max(
        0.0f, this->get_input("Highlights Smoothness"_ustr).get_single_value_default<float>());
  }

  bool get_clamp_highlights()
  {
    return this->get_input("Clamp Highlights"_ustr).get_single_value_default<bool>();
  }

  float get_max_highlights()
  {
    return math::max(0.0f,
                     this->get_input("Maximum Highlights"_ustr).get_single_value_default<float>());
  }

  /* Writes the given input highlights by upsampling it using bilinear interpolation to match the
   * size of the original input, allocating the highlights output and writing the result to it. */
  void write_highlights_output(const Result &highlights)
  {
    if (this->context().use_gpu()) {
      this->write_highlights_output_gpu(highlights);
    }
    else {
      this->write_highlights_output_cpu(highlights);
    }
  }

  void write_highlights_output_gpu(const Result &highlights)
  {
    gpu::Shader *shader = this->context().get_shader("compositor_glare_write_highlights_output");
    GPU_shader_bind(shader);

    GPU_texture_filter_mode(highlights, true);
    GPU_texture_extend_mode(highlights, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    highlights.bind_as_texture(shader, "input_tx");

    const Result &image_input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Highlights"_ustr);
    output.allocate_texture(image_input.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, output.domain().data_size);

    GPU_shader_unbind();
    output.unbind_as_image();
    highlights.unbind_as_texture();
  }

  /* Scale the input to the size of the output with bilinear interpolation. */
  static void resample_cpu(const Result &input, Result &output)
  {
    const Span<float> pixels = blood_pixels(input);
    const BloodSize input_size = blood_size(input);
    const BloodSize output_size = blood_size(output);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_resample(pixels.data(),
                              pixels.size(),
                              &input_size,
                              &output_size,
                              input.channels_count(),
                              int(y),
                              rows.data(),
                              rows.size());
    });
  }

  Result copy_cpu(const Result &input)
  {
    Result output = this->context().create_result(ResultType::Color);
    output.allocate_texture(input.domain().data_size);
    array_utils::copy(blood_pixels(input), blood_pixels_for_write(output));
    return output;
  }

  void write_highlights_output_cpu(const Result &highlights)
  {
    const Result &image_input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Highlights"_ustr);
    output.allocate_texture(image_input.domain());
    this->resample_cpu(highlights, output);
  }

  /* ------
   * Glare.
   * ------ */

  Result compute_glare(Result &highlights_result)
  {
    if (!this->should_compute_glare()) {
      return this->context().create_result(ResultType::Color);
    }

    switch (this->get_type()) {
      case CMP_NODE_GLARE_SIMPLE_STAR:
        return this->execute_simple_star(highlights_result);
      case CMP_NODE_GLARE_FOG_GLOW:
        return this->execute_fog_glow(highlights_result);
      case CMP_NODE_GLARE_STREAKS:
        return this->execute_streaks(highlights_result);
      case CMP_NODE_GLARE_GHOST:
        return this->execute_ghost(highlights_result);
      case CMP_NODE_GLARE_BLOOM:
        return this->execute_bloom(highlights_result);
      case CMP_NODE_GLARE_SUN_BEAMS:
        return this->execute_sun_beams(highlights_result);
      case CMP_NODE_GLARE_KERNEL:
        return this->execute_kernel(highlights_result);
    }

    return this->execute_simple_star(highlights_result);
  }

  /* Glare should be computed either because the glare output is needed directly or the image
   * output is needed. */
  bool should_compute_glare()
  {
    return this->is_result_needed("Glare"_ustr) || this->is_result_needed("Image"_ustr);
  }

  /* ------------------
   * Simple Star Glare.
   * ------------------ */

  Result execute_simple_star(const Result &highlights)
  {
    if (this->get_diagonal_star()) {
      return execute_simple_star_diagonal(highlights);
    }
    return execute_simple_star_axis_aligned(highlights);
  }

  Result execute_simple_star_axis_aligned(const Result &highlights)
  {
    Result horizontal_pass_result = execute_simple_star_horizontal_pass(highlights);
    return this->execute_simple_star_vertical_pass(highlights, horizontal_pass_result);
  }

  Result execute_simple_star_vertical_pass(const Result &highlights,
                                           const Result &horizontal_pass_result)
  {
    if (this->context().use_gpu()) {
      return this->execute_simple_star_vertical_pass_gpu(highlights, horizontal_pass_result);
    }
    return this->execute_simple_star_vertical_pass_cpu(highlights, horizontal_pass_result);
  }

  Result execute_simple_star_vertical_pass_gpu(const Result &highlights,
                                               const Result &horizontal_pass_result)
  {
    /* First, copy the highlights result to the output since we will be doing the computation
     * in-place. */
    const int2 size = highlights.domain().data_size;
    Result vertical_pass_result = context().create_result(ResultType::Color);
    vertical_pass_result.allocate_texture(size);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
    GPU_texture_copy(vertical_pass_result, highlights);

    gpu::Shader *shader = context().get_shader("compositor_glare_simple_star_vertical_pass");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "iterations", get_number_of_iterations());
    GPU_shader_uniform_1f(shader, "fade_factor", this->get_fade());

    horizontal_pass_result.bind_as_texture(shader, "horizontal_tx");

    vertical_pass_result.bind_as_image(shader, "vertical_img");

    /* Dispatch a thread for each column in the image. */
    const int width = size.x;
    compute_dispatch_threads_at_least(shader, int2(width, 1));

    horizontal_pass_result.unbind_as_texture();
    vertical_pass_result.unbind_as_image();
    GPU_shader_unbind();

    return vertical_pass_result;
  }

  /* Spread the highlights along every line, then add the pixels of another pass if there is one.
   * The function gets the index of a line. */
  template<typename Function>
  Result filter_lines_cpu(const Result &highlights,
                          const Span<float> other,
                          const int lines_count,
                          const Function &get_line)
  {
    Result output = this->copy_cpu(highlights);
    const MutableSpan<float> pixels = blood_pixels_for_write(output);
    const int iterations = this->get_number_of_iterations();
    const float fade_factor = this->get_fade();
    threading::parallel_for(IndexRange(lines_count), 1, [&](const IndexRange range) {
      for (const int64_t i : range) {
        const blender_nodes_composite_glare_Line line = get_line(i);
        bld_node_glare_filter_line(pixels.data(),
                                   pixels.size(),
                                   other.data(),
                                   other.size(),
                                   &line,
                                   iterations,
                                   fade_factor);
      }
    });
    return output;
  }

  Result execute_simple_star_vertical_pass_cpu(const Result &highlights,
                                               const Result &horizontal_pass_result)
  {
    const int2 size = highlights.domain().data_size;
    return this->filter_lines_cpu(
        highlights, blood_pixels(horizontal_pass_result), size.x, [&](const int64_t x) {
          return blender_nodes_composite_glare_Line{uint64_t(x), size.x, uint64_t(size.y)};
        });
  }

  Result execute_simple_star_horizontal_pass(const Result &highlights)
  {
    if (this->context().use_gpu()) {
      return this->execute_simple_star_horizontal_pass_gpu(highlights);
    }
    return this->execute_simple_star_horizontal_pass_cpu(highlights);
  }

  Result execute_simple_star_horizontal_pass_gpu(const Result &highlights)
  {
    /* First, copy the highlights result to the output since we will be doing the computation
     * in-place. */
    const int2 size = highlights.domain().data_size;
    Result horizontal_pass_result = context().create_result(ResultType::Color);
    horizontal_pass_result.allocate_texture(size);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
    GPU_texture_copy(horizontal_pass_result, highlights);

    gpu::Shader *shader = context().get_shader("compositor_glare_simple_star_horizontal_pass");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "iterations", get_number_of_iterations());
    GPU_shader_uniform_1f(shader, "fade_factor", this->get_fade());

    horizontal_pass_result.bind_as_image(shader, "horizontal_img");

    /* Dispatch a thread for each row in the image. */
    compute_dispatch_threads_at_least(shader, int2(size.y, 1));

    horizontal_pass_result.unbind_as_image();
    GPU_shader_unbind();

    return horizontal_pass_result;
  }

  Result execute_simple_star_horizontal_pass_cpu(const Result &highlights)
  {
    const int2 size = highlights.domain().data_size;
    return this->filter_lines_cpu(highlights, {}, size.y, [&](const int64_t y) {
      return blender_nodes_composite_glare_Line{uint64_t(y * size.x), 1, uint64_t(size.x)};
    });
  }

  Result execute_simple_star_diagonal(const Result &highlights)
  {
    Result diagonal_pass_result = execute_simple_star_diagonal_pass(highlights);
    return this->execute_simple_star_anti_diagonal_pass(highlights, diagonal_pass_result);
  }

  Result execute_simple_star_anti_diagonal_pass(const Result &highlights,
                                                const Result &diagonal_pass_result)
  {
    if (this->context().use_gpu()) {
      return this->execute_simple_star_anti_diagonal_pass_gpu(highlights, diagonal_pass_result);
    }
    return this->execute_simple_star_anti_diagonal_pass_cpu(highlights, diagonal_pass_result);
  }

  Result execute_simple_star_anti_diagonal_pass_gpu(const Result &highlights,
                                                    const Result &diagonal_pass_result)
  {
    /* First, copy the highlights result to the output since we will be doing the computation
     * in-place. */
    const int2 size = highlights.domain().data_size;
    Result anti_diagonal_pass_result = context().create_result(ResultType::Color);
    anti_diagonal_pass_result.allocate_texture(size);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
    GPU_texture_copy(anti_diagonal_pass_result, highlights);

    gpu::Shader *shader = context().get_shader("compositor_glare_simple_star_anti_diagonal_pass");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "iterations", get_number_of_iterations());
    GPU_shader_uniform_1f(shader, "fade_factor", this->get_fade());

    diagonal_pass_result.bind_as_texture(shader, "diagonal_tx");

    anti_diagonal_pass_result.bind_as_image(shader, "anti_diagonal_img");

    /* Dispatch a thread for each diagonal in the image. */
    compute_dispatch_threads_at_least(shader, int2(compute_number_of_diagonals(size), 1));

    diagonal_pass_result.unbind_as_texture();
    anti_diagonal_pass_result.unbind_as_image();
    GPU_shader_unbind();

    return anti_diagonal_pass_result;
  }

  Result execute_simple_star_anti_diagonal_pass_cpu(const Result &highlights,
                                                    const Result &diagonal_pass_result)
  {
    const int2 size = highlights.domain().data_size;
    return this->filter_lines_cpu(highlights,
                                  blood_pixels(diagonal_pass_result),
                                  compute_number_of_diagonals(size),
                                  [&](const int64_t i) {
                                    const int2 start = compute_anti_diagonal_start(size, i);
                                    return blender_nodes_composite_glare_Line{
                                        uint64_t(int64_t(start.y) * size.x + start.x),
                                        size.x - 1,
                                        uint64_t(compute_anti_diagonal_length(size, i))};
                                  });
  }

  Result execute_simple_star_diagonal_pass(const Result &highlights)
  {
    if (this->context().use_gpu()) {
      return this->execute_simple_star_diagonal_pass_gpu(highlights);
    }
    return this->execute_simple_star_diagonal_pass_cpu(highlights);
  }

  Result execute_simple_star_diagonal_pass_gpu(const Result &highlights)
  {
    /* First, copy the highlights result to the output since we will be doing the computation
     * in-place. */
    const int2 size = highlights.domain().data_size;
    Result diagonal_pass_result = context().create_result(ResultType::Color);
    diagonal_pass_result.allocate_texture(size);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
    GPU_texture_copy(diagonal_pass_result, highlights);

    gpu::Shader *shader = context().get_shader("compositor_glare_simple_star_diagonal_pass");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "iterations", get_number_of_iterations());
    GPU_shader_uniform_1f(shader, "fade_factor", this->get_fade());

    diagonal_pass_result.bind_as_image(shader, "diagonal_img");

    /* Dispatch a thread for each diagonal in the image. */
    compute_dispatch_threads_at_least(shader, int2(compute_number_of_diagonals(size), 1));

    diagonal_pass_result.unbind_as_image();
    GPU_shader_unbind();

    return diagonal_pass_result;
  }

  Result execute_simple_star_diagonal_pass_cpu(const Result &highlights)
  {
    const int2 size = highlights.domain().data_size;
    return this->filter_lines_cpu(
        highlights, {}, compute_number_of_diagonals(size), [&](const int64_t i) {
          const int2 start = compute_diagonal_start(size, i);
          return blender_nodes_composite_glare_Line{uint64_t(int64_t(start.y) * size.x + start.x),
                                                    size.x + 1,
                                                    uint64_t(compute_diagonal_length(size, i))};
        });
  }

  bool get_diagonal_star()
  {
    return this->get_input("Diagonal Star"_ustr).get_single_value_default<bool>();
  }

  /* --------------
   * Streaks Glare.
   * -------------- */

  Result execute_streaks(const Result &highlights)
  {
    /* Create an initially zero image where streaks will be accumulated. */
    const int2 size = highlights.domain().data_size;
    Result accumulated_streaks_result = context().create_result(ResultType::Color);
    accumulated_streaks_result.allocate_texture(size);
    if (this->context().use_gpu()) {
      const float4 zero_color = float4(0.0f);
      GPU_texture_clear(accumulated_streaks_result, GPU_DATA_FLOAT, zero_color);
    }
    else {
      blood_pixels_for_write(accumulated_streaks_result).fill(0.0f);
    }

    /* For each streak, compute its direction and apply a streak filter in that direction, then
     * accumulate the result into the accumulated streaks result. */
    for (const int streak_index : IndexRange(get_number_of_streaks())) {
      const float2 streak_direction = compute_streak_direction(streak_index);
      Result streak_result = apply_streak_filter(highlights, streak_direction);
      this->accumulate_streak(streak_result, accumulated_streaks_result);
    }

    return accumulated_streaks_result;
  }

  Result apply_streak_filter(const Result &highlights, const float2 &streak_direction)
  {
    if (this->context().use_gpu()) {
      return this->apply_streak_filter_gpu(highlights, streak_direction);
    }
    return this->apply_streak_filter_cpu(highlights, streak_direction);
  }

  Result apply_streak_filter_gpu(const Result &highlights, const float2 &streak_direction)
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_streaks_filter");
    GPU_shader_bind(shader);

    /* Initialize the first input buffer with the highlights. */
    const int2 size = highlights.domain().data_size;
    Result input_streak_result = context().create_result(ResultType::Color);
    input_streak_result.allocate_texture(size);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
    GPU_texture_copy(input_streak_result, highlights);

    Result output_streak_result = context().create_result(ResultType::Color);
    output_streak_result.allocate_texture(size);

    /* Alternate the input and output buffers so each iteration reads the result of the previous
     * iteration without copying it. */
    const IndexRange iterations_range = IndexRange(get_number_of_iterations());
    for (const int iteration : iterations_range) {
      const bool even_iteration = (iteration % 2 == 0);
      Result &read_result = even_iteration ? input_streak_result : output_streak_result;
      Result &write_result = even_iteration ? output_streak_result : input_streak_result;

      const float color_modulator = compute_streak_color_modulator(iteration);
      const float iteration_magnitude = compute_streak_iteration_magnitude(iteration);
      const float3 fade_factors = compute_streak_fade_factors(iteration_magnitude);
      const float2 streak_vector = streak_direction * iteration_magnitude;

      GPU_shader_uniform_1f(shader, "color_modulator", color_modulator);
      GPU_shader_uniform_3fv(shader, "fade_factors", fade_factors);
      GPU_shader_uniform_2fv(shader, "streak_vector", streak_vector);

      GPU_texture_filter_mode(read_result, true);
      GPU_texture_extend_mode(read_result, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
      read_result.bind_as_texture(shader, "input_streak_tx");

      write_result.bind_as_image(shader, "output_streak_img");

      compute_dispatch_threads_at_least(shader, size);

      read_result.unbind_as_texture();
      write_result.unbind_as_image();
    }

    GPU_shader_unbind();

    /* The last iteration writes to the second buffer for odd iteration counts and to the first
     * buffer for even iteration counts. */
    if (iterations_range.size() % 2 == 1) {
      return output_streak_result;
    }

    return input_streak_result;
  }

  Result apply_streak_filter_cpu(const Result &highlights, const float2 &streak_direction)
  {
    const int2 size = highlights.domain().data_size;
    Result input = this->copy_cpu(highlights);
    Result output = this->context().create_result(ResultType::Color);
    output.allocate_texture(size);

    /* Alternate the input and output buffers so each iteration reads the result of the previous
     * iteration without copying it. */
    const IndexRange iterations_range = IndexRange(this->get_number_of_iterations());
    for (const int iteration : iterations_range) {
      const bool even_iteration = (iteration % 2 == 0);
      Result &read_result = even_iteration ? input : output;
      Result &write_result = even_iteration ? output : input;

      const float iteration_magnitude = this->compute_streak_iteration_magnitude(iteration);
      blender_nodes_composite_glare_Streak options = {};
      options.size = blood_size(size);
      copy_v2_v2(options.vector, streak_direction * iteration_magnitude);
      options.modulator = this->compute_streak_color_modulator(iteration);
      copy_v3_v3(options.fades, this->compute_streak_fade_factors(iteration_magnitude));

      const Span<float> pixels = blood_pixels(read_result);
      blood_parallel_rows(write_result, 1, [&](const int64_t y, MutableSpan<float> rows) {
        bld_node_glare_filter_streak(
            pixels.data(), pixels.size(), &options, int(y), rows.data(), rows.size());
      });
    }

    /* The last iteration writes to the second buffer for odd iteration counts and to the first
     * buffer for even iteration counts. */
    if (iterations_range.size() % 2 == 1) {
      return output;
    }

    return input;
  }

  void accumulate_streak(const Result &streak_result, Result &accumulated_streaks_result)
  {
    if (this->context().use_gpu()) {
      this->accumulate_streak_gpu(streak_result, accumulated_streaks_result);
    }
    else {
      this->accumulate_streak_cpu(streak_result, accumulated_streaks_result);
    }
  }

  void accumulate_streak_gpu(const Result &streak_result, Result &accumulated_streaks_result)
  {
    gpu::Shader *shader = this->context().get_shader("compositor_glare_streaks_accumulate");
    GPU_shader_bind(shader);

    const float attenuation_factor = this->compute_streak_attenuation_factor();
    GPU_shader_uniform_1f(shader, "attenuation_factor", attenuation_factor);

    streak_result.bind_as_texture(shader, "streak_tx");
    accumulated_streaks_result.bind_as_image(shader, "accumulated_streaks_img", true);

    compute_dispatch_threads_at_least(shader, streak_result.domain().data_size);

    streak_result.unbind_as_texture();
    accumulated_streaks_result.unbind_as_image();
    GPU_shader_unbind();
  }

  void accumulate_streak_cpu(const Result &streak, Result &accumulated_streaks)
  {
    const float attenuation_factor = this->compute_streak_attenuation_factor();
    const Span<float> pixels = blood_pixels(streak);
    const int64_t row_size = int64_t(streak.domain().data_size.x) * 4;
    blood_parallel_rows(accumulated_streaks, 16, [&](const int64_t y, MutableSpan<float> rows) {
      const Span<float> streak_rows = pixels.slice(y * row_size, rows.size());
      bld_node_glare_accumulate(
          streak_rows.data(), streak_rows.size(), attenuation_factor, rows.data(), rows.size());
    });
  }

  /* As the number of iterations increase, the streaks spread farther and their intensity decrease.
   * To maintain similar intensities regardless of the number of iterations, streaks with lower
   * number of iteration are linearly attenuated. When the number of iterations is maximum, we need
   * not attenuate, so the denominator should be one, and when the number of iterations is one, we
   * need the attenuation to be maximum. This can be modeled as a simple decreasing linear equation
   * by substituting the two aforementioned cases. */
  float compute_streak_attenuation_factor()
  {
    return 1.0f / (MAX_GLARE_ITERATIONS + 1 - get_number_of_iterations());
  }

  /* Given the index of the streak in the [0, Number Of Streaks - 1] range, compute the unit
   * direction vector defining the streak. The streak directions should make angles with the x-axis
   * that are equally spaced and covers the whole two pi range, starting with the user supplied
   * angle. */
  float2 compute_streak_direction(int streak_index)
  {
    const int number_of_streaks = get_number_of_streaks();
    const float start_angle = this->get_streaks_angle();
    const float angle = start_angle + (float(streak_index) / number_of_streaks) * (M_PI * 2.0f);
    return float2(math::cos(angle), math::sin(angle));
  }

  /* Different color channels of the streaks can be modulated by being multiplied by the color
   * modulator computed by this method. The color modulation is expected to be maximum when the
   * modulation factor is 1 and non existent when it is zero. But since the color modulator is
   * multiplied to the channel and the multiplicative identity is 1, we invert the modulation
   * factor. Moreover, color modulation should be less visible on higher iterations because they
   * produce the farther more faded away parts of the streaks. To achieve that, the modulation
   * factor is raised to the power of the iteration, noting that the modulation value is in the
   * [0, 1] range so the higher the iteration the lower the resulting modulation factor. The plus
   * one makes sure the power starts at one. */
  float compute_streak_color_modulator(int iteration)
  {
    return 1.0f - std::pow(this->get_color_modulation(), iteration + 1);
  }

  /* Streaks are computed by iteratively applying a filter that samples 3 neighboring pixels in the
   * direction of the streak. Those neighboring pixels are then combined using a weighted sum. The
   * weights of the neighbors are the fade factors computed by this method. Farther neighbors are
   * expected to have lower weights because they contribute less to the combined result. Since the
   * iteration magnitude represents how far the neighbors are, as noted in the description of the
   * compute_streak_iteration_magnitude method, the fade factor for the closest neighbor is
   * computed as the user supplied fade parameter raised to the power of the magnitude, noting that
   * the fade value is in the [0, 1] range while the magnitude is larger than or equal one, so the
   * higher the power the lower the resulting fade factor. Furthermore, the other two neighbors are
   * just squared and cubed versions of the fade factor for the closest neighbor to get even lower
   * fade factors for those farther neighbors. */
  float3 compute_streak_fade_factors(float iteration_magnitude)
  {
    const float fade_factor = std::pow(this->get_fade(), iteration_magnitude);
    return float3(fade_factor, std::pow(fade_factor, 2.0f), std::pow(fade_factor, 3.0f));
  }

  /* Streaks are computed by iteratively applying a filter that samples the neighboring pixels in
   * the direction of the streak. Each higher iteration samples pixels that are farther away, the
   * magnitude computed by this method describes how farther away the neighbors are sampled. The
   * magnitude exponentially increase with the iteration. A base of 4, was chosen as compromise
   * between better quality and performance, since a lower base corresponds to more tightly spaced
   * neighbors but would require more iterations to produce a streak of the same length. */
  float compute_streak_iteration_magnitude(int iteration)
  {
    return std::pow(4.0f, iteration);
  }

  int get_number_of_streaks()
  {
    return math::clamp(this->get_input("Streaks"_ustr).get_single_value_default<int>(), 1, 16);
  }

  float get_streaks_angle()
  {
    return this->get_input("Streaks Angle"_ustr).get_single_value_default<float>();
  }

  /* ------------
   * Ghost Glare.
   * ------------ */

  Result execute_ghost(const Result &highlights)
  {
    Result base_ghost_result = compute_base_ghost(highlights);
    Result accumulated_ghosts_result = context().create_result(ResultType::Color);
    if (this->context().use_gpu()) {
      this->accumulate_ghosts_gpu(base_ghost_result, accumulated_ghosts_result);
    }
    else {
      this->accumulate_ghosts_cpu(base_ghost_result, accumulated_ghosts_result);
    }

    return accumulated_ghosts_result;
  }

  void accumulate_ghosts_gpu(const Result &base_ghost_result, Result &accumulated_ghosts_result)
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_ghost_accumulate");
    GPU_shader_bind(shader);

    /* Color modulators are constant across iterations. */
    std::array<float4, 4> color_modulators = compute_ghost_color_modulators();
    GPU_shader_uniform_4fv_array(shader,
                                 "color_modulators",
                                 color_modulators.size(),
                                 (const float (*)[4])color_modulators.data());

    /* Zero initialize output image where ghosts will be accumulated. */
    const float4 zero_color = float4(0.0f);
    const int2 size = base_ghost_result.domain().data_size;
    accumulated_ghosts_result.allocate_texture(size);
    GPU_texture_clear(accumulated_ghosts_result, GPU_DATA_FLOAT, zero_color);

    /* Copy the highlights result into a new result because the output will be copied to the input
     * after each iteration. */
    Result input_ghost_result = context().create_result(ResultType::Color);
    input_ghost_result.allocate_texture(size);
    GPU_texture_copy(input_ghost_result, base_ghost_result);

    /* For the given number of iterations, accumulate four ghosts with different scales and color
     * modulators. The result of the previous iteration is used as the input of the current
     * iteration. We start from index 1 because we are not interested in the scales produced for
     * the first iteration according to visual judgment, see the compute_ghost_scales method. */
    const IndexRange iterations_range = IndexRange(get_number_of_iterations()).drop_front(1);
    for (const int i : iterations_range) {
      std::array<float, 4> scales = compute_ghost_scales(i);
      GPU_shader_uniform_4fv(shader, "scales", scales.data());

      input_ghost_result.bind_as_texture(shader, "input_ghost_tx");
      accumulated_ghosts_result.bind_as_image(shader, "accumulated_ghost_img", true);

      compute_dispatch_threads_at_least(shader, size);

      input_ghost_result.unbind_as_texture();
      accumulated_ghosts_result.unbind_as_image();

      /* The accumulated result serves as the input for the next iteration, so copy the result to
       * the input result since it can't be used for reading and writing simultaneously. Skip
       * copying for the last iteration since it is not needed. */
      if (i != iterations_range.last()) {
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
        GPU_texture_copy(input_ghost_result, accumulated_ghosts_result);
      }
    }

    GPU_shader_unbind();
  }

  void accumulate_ghosts_cpu(const Result &base_ghost, Result &accumulated_ghosts_result)
  {
    /* Zero initialize output image where ghosts will be accumulated. */
    const int2 size = base_ghost.domain().data_size;
    accumulated_ghosts_result.allocate_texture(size);
    blood_pixels_for_write(accumulated_ghosts_result).fill(0.0f);

    /* Copy the highlights result into a new result because the output will be copied to the input
     * after each iteration. */
    Result input = this->copy_cpu(base_ghost);

    /* For the given number of iterations, accumulate four ghosts with different scales and color
     * modulators. The result of the previous iteration is used as the input of the current
     * iteration. We start from index 1 because we are not interested in the scales produced for
     * the first iteration according to visual judgment, see the compute_ghost_scales method. */
    const float modulator = this->get_ghost_color_modulation_factor();
    const IndexRange iterations_range = IndexRange(this->get_number_of_iterations()).drop_front(1);
    for (const int i : iterations_range) {
      const std::array<float, 4> scales = compute_ghost_scales(i);
      const Span<float> pixels = blood_pixels(input);
      const BloodSize image_size = blood_size(size);
      blood_parallel_rows(
          accumulated_ghosts_result, 1, [&](const int64_t y, MutableSpan<float> rows) {
            bld_node_glare_add_ghosts(pixels.data(),
                                      pixels.size(),
                                      &image_size,
                                      scales.data(),
                                      scales.size(),
                                      modulator,
                                      int(y),
                                      rows.data(),
                                      rows.size());
          });

      /* The accumulated result serves as the input for the next iteration, so copy the result to
       * the input result since it can't be used for reading and writing simultaneously. Skip
       * copying for the last iteration since it is not needed. */
      if (i != iterations_range.last()) {
        array_utils::copy(blood_pixels(accumulated_ghosts_result), blood_pixels_for_write(input));
      }
    }
  }

  /* Computes two ghosts by blurring the highlights with two different radii, then adds them into a
   * single base ghost image after scaling them by some factor and flipping the bigger ghost along
   * the center of the image. */
  Result compute_base_ghost(const Result &highlights)
  {
    Result small_ghost_result = context().create_result(ResultType::Color);
    symmetric_separable_blur(context(),
                             highlights,
                             small_ghost_result,
                             float2(get_small_ghost_radius()),
                             math::FilterKernel::Gauss);

    Result big_ghost_result = context().create_result(ResultType::Color);
    symmetric_separable_blur(context(),
                             highlights,
                             big_ghost_result,
                             float2(get_big_ghost_radius()),
                             math::FilterKernel::Gauss);

    Result base_ghost_result = context().create_result(ResultType::Color);
    if (this->context().use_gpu()) {
      this->compute_base_ghost_gpu(small_ghost_result, big_ghost_result, base_ghost_result);
    }
    else {
      this->compute_base_ghost_cpu(small_ghost_result, big_ghost_result, base_ghost_result);
    }

    return base_ghost_result;
  }

  void compute_base_ghost_gpu(const Result &small_ghost_result,
                              const Result &big_ghost_result,
                              Result &base_ghost_result)
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_ghost_base");
    GPU_shader_bind(shader);

    GPU_texture_filter_mode(small_ghost_result, true);
    GPU_texture_extend_mode(small_ghost_result, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
    small_ghost_result.bind_as_texture(shader, "small_ghost_tx");

    GPU_texture_filter_mode(big_ghost_result, true);
    GPU_texture_extend_mode(big_ghost_result, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
    big_ghost_result.bind_as_texture(shader, "big_ghost_tx");

    base_ghost_result.allocate_texture(small_ghost_result.domain());
    base_ghost_result.bind_as_image(shader, "combined_ghost_img");

    compute_dispatch_threads_at_least(shader, base_ghost_result.domain().data_size);

    GPU_shader_unbind();
    small_ghost_result.unbind_as_texture();
    big_ghost_result.unbind_as_texture();
    base_ghost_result.unbind_as_image();
  }

  void compute_base_ghost_cpu(const Result &small_ghost_result,
                              const Result &big_ghost_result,
                              Result &combined_ghost)
  {
    const int2 size = small_ghost_result.domain().data_size;
    combined_ghost.allocate_texture(size);

    const Span<float> small = blood_pixels(small_ghost_result);
    const Span<float> big = blood_pixels(big_ghost_result);
    const BloodSize image_size = blood_size(size);
    blood_parallel_rows(combined_ghost, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_combine_ghosts(small.data(),
                                    small.size(),
                                    big.data(),
                                    big.size(),
                                    &image_size,
                                    int(y),
                                    rows.data(),
                                    rows.size());
    });
  }

  /* In each iteration of ghost accumulation, four ghosts are accumulated, each of which might be
   * modulated by multiplying by some color modulator, this function generates a color modulator
   * for each of the four ghosts. The first ghost is always unmodulated, so is the multiplicative
   * identity of 1. The second ghost gets only its green and blue channels modulated, the third
   * ghost gets only its red and green channels modulated, and the fourth ghost gets only its red
   * and blue channels modulated. */
  std::array<float4, 4> compute_ghost_color_modulators()
  {
    const float color_modulation_factor = get_ghost_color_modulation_factor();

    std::array<float4, 4> color_modulators;
    color_modulators[0] = float4(1.0f);
    color_modulators[1] = float4(1.0f, color_modulation_factor, color_modulation_factor, 1.0f);
    color_modulators[2] = float4(color_modulation_factor, color_modulation_factor, 1.0f, 1.0f);
    color_modulators[3] = float4(color_modulation_factor, 1.0f, color_modulation_factor, 1.0f);

    return color_modulators;
  }

  /* In each iteration of ghost accumulation, four ghosts with different scales are accumulated.
   * Given the index of a certain iteration, this method computes the 4 scales for it. Assuming we
   * have n number of iterations, that means the total number of accumulations is 4 * n. To get a
   * variety of scales, we generate an arithmetic progression that starts from 2.1 and ends at zero
   * exclusive, containing 4 * n elements. The start scale of 2.1 is chosen arbitrarily using
   * visual judgment. To get more scale variations, every other scale is inverted with a slight
   * change in scale such that it alternates between scaling down and up, additionally every other
   * ghost is flipped across the image center by negating its scale. Finally, to get variations
   * across the number of iterations, a shift of 0.5 is introduced when the number of iterations is
   * odd, that way, the user will get variations when changing the number of iterations as opposed
   * to just getting less or more ghosts. */
  std::array<float, 4> compute_ghost_scales(int iteration)
  {
    /* Shift scales by 0.5 for odd number of iterations as discussed in the method description.
     */
    const float offset = (get_number_of_iterations() % 2 == 1) ? 0.5f : 0.0f;

    std::array<float, 4> scales;
    for (const int i : IndexRange(scales.size())) {
      /* Global index in all accumulations. */
      const int global_i = iteration * 4 + i;
      /* Arithmetic progression in the range [0, 1) + offset. */
      const float progression = (global_i + offset) / (get_number_of_iterations() * 4);
      /* Remap range [0, 1) to [1, 0) and multiply to remap to [2.1, 0). */
      scales[i] = 2.1f * (1.0f - progression);

      /* Invert the scale with a slight variation and flip it across the image center through
       * negation for odd scales as discussed in the method description. */
      if (i % 2 == 1) {
        scales[i] = -0.99f / scales[i];
      }
    }

    return scales;
  }

  /* The operation computes two base ghosts by blurring the highlights with two different radii,
   * this method computes the blur radius for the smaller one. The value is chosen using visual
   * judgment. Make sure to take the quality factor into account, see the get_quality_factor method
   * for more information. */
  float get_small_ghost_radius()
  {
    return 16.0f / get_quality_factor();
  }

  /* Computes the blur radius of the bigger ghost, which is double the blur radius if the smaller
   * one, see the get_small_ghost_radius for more information. */
  float get_big_ghost_radius()
  {
    return get_small_ghost_radius() * 2.0f;
  }

  /* The color channels of the glare can be modulated by being multiplied by this factor. In the
   * user interface, 0 means no modulation and 1 means full modulation. But since the factor is
   * multiplied, 1 corresponds to no modulation and 0 corresponds to full modulation, so we
   * subtract from one. */
  float get_ghost_color_modulation_factor()
  {
    return 1.0f - this->get_color_modulation();
  }

  /* ------------
   * Bloom Glare.
   * ------------ */

  /* Bloom is computed by first progressively half-down-sampling the highlights down to a certain
   * size, then progressively double-up-sampling the last down-sampled result up to the original
   * size of the highlights, adding the down-sampled result of the same size in each up-sampling
   * step. This can be illustrated as follows:
   *
   *             Highlights   ---+--->  Bloom
   *                  |                   |
   *             Down-sampled ---+---> Up-sampled
   *                  |                   |
   *             Down-sampled ---+---> Up-sampled
   *                  |                   |
   *             Down-sampled ---+---> Up-sampled
   *                  |                   ^
   *                 ...                  |
   *            Down-sampled  ------------'
   *
   * The smooth down-sampling followed by smooth up-sampling can be thought of as a cheap way to
   * approximate a large radius blur, and adding the corresponding down-sampled result while
   * up-sampling is done to counter the attenuation that happens during down-sampling.
   *
   * Smaller down-sampled results contribute to larger glare size, so controlling the size can be
   * done by stopping down-sampling down to a certain size, where the maximum possible size is
   * achieved when down-sampling happens down to the smallest size of 2. */
  Result execute_bloom(Result &highlights)
  {
    const int chain_length = this->compute_bloom_chain_length();

    /* If the chain length is less than 2, that means no down-sampling will happen, so we just
     * return a copy of the highlights. This is a sanitization of a corner case, so no need to
     * worry about optimizing the copy away. */
    if (chain_length < 2) {
      Result bloom_result = context().create_result(ResultType::Color);
      bloom_result.allocate_texture(highlights.domain());
      if (this->context().use_gpu()) {
        GPU_texture_copy(bloom_result, highlights);
      }
      else {
        array_utils::copy(blood_pixels(highlights), blood_pixels_for_write(bloom_result));
      }
      return bloom_result;
    }

    Vector<Result> downsample_chain = compute_bloom_downsample_chain(highlights, chain_length);

    /* Notice that for a chain length of n, we need (n - 1) up-sampling passes. */
    const IndexRange upsample_passes_range(chain_length - 1);

    for (const int i : upsample_passes_range) {
      Result &input = downsample_chain[upsample_passes_range.last() - i + 1];
      Result &output = downsample_chain[upsample_passes_range.last() - i];
      if (this->context().use_gpu()) {
        this->compute_bloom_upsample_gpu(input, output);
      }
      else {
        this->compute_bloom_upsample_cpu(input, output);
      }
      input.reset();
    }

    Result bloom_output = this->context().create_result(ResultType::Color);
    bloom_output.share_data(downsample_chain[0]);
    return bloom_output;
  }

  void compute_bloom_upsample_gpu(const Result &input, Result &output)
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_bloom_upsample");
    GPU_shader_bind(shader);

    GPU_texture_filter_mode(input, true);
    input.bind_as_texture(shader, "input_tx");

    output.bind_as_image(shader, "output_img", true);

    compute_dispatch_threads_at_least(shader, output.domain().data_size);

    input.unbind_as_texture();
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void compute_bloom_upsample_cpu(const Result &input, Result &output)
  {
    const Span<float> pixels = blood_pixels(input);
    const BloodSize input_size = blood_size(input);
    const BloodSize output_size = blood_size(output);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_add_upsampled(pixels.data(),
                                   pixels.size(),
                                   &input_size,
                                   &output_size,
                                   int(y),
                                   rows.data(),
                                   rows.size());
    });
  }

  /* Progressively down-sample the given result into a result with half the size for the given
   * chain length, returning an array containing the chain of down-sampled results. The first
   * result of the chain is the given result itself for easier handling. The chain length is
   * expected not to exceed the binary logarithm of the smaller dimension of the given result,
   * because that would result in down-sampling passes that produce useless textures with just
   * one pixel. */
  Vector<Result> compute_bloom_downsample_chain(const Result &highlights, int chain_length)
  {
    Vector<Result> downsample_chain;
    downsample_chain.reserve(chain_length);
    for (int i = 0; i < chain_length; i++) {
      downsample_chain.append(this->context().create_result(ResultType::Color));
    }

    /* We copy the original highlights result to the first result of the chain to make the code
     * easier. */
    Result &base_layer = downsample_chain[0];
    base_layer.allocate_texture(highlights.domain());
    if (this->context().use_gpu()) {
      GPU_texture_copy(base_layer, highlights);
    }
    else {
      array_utils::copy(blood_pixels(highlights), blood_pixels_for_write(base_layer));
    }

    /* In turn, the number of passes is one less than the chain length, because the first result
     * needn't be computed. */
    const IndexRange downsample_passes_range(chain_length - 1);

    for (const int i : downsample_passes_range) {
      /* For the first down-sample pass, we use a special "Karis" down-sample pass that applies a
       * form of local tone mapping to reduce the contributions of fireflies, see the shader for
       * more information. Later passes use a simple average down-sampling filter because
       * fireflies doesn't service the first pass. */
      const bool use_karis_average = i == downsample_passes_range.first();
      if (this->context().use_gpu()) {
        this->compute_bloom_downsample_gpu(
            downsample_chain[i], downsample_chain[i + 1], use_karis_average);
      }
      else {
        this->compute_bloom_downsample_cpu(
            downsample_chain[i], downsample_chain[i + 1], use_karis_average);
      }
    }

    return downsample_chain;
  }

  void compute_bloom_downsample_gpu(const Result &input,
                                    Result &output,
                                    const bool use_karis_average)
  {
    gpu::Shader *shader = context().get_shader(
        use_karis_average ? "compositor_glare_bloom_downsample_karis_average" :
                            "compositor_glare_bloom_downsample_simple_average");
    GPU_shader_bind(shader);

    GPU_texture_filter_mode(input, true);
    input.bind_as_texture(shader, "input_tx");

    output.allocate_texture(input.domain().data_size / 2);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, output.domain().data_size);

    input.unbind_as_texture();
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void compute_bloom_downsample_cpu(const Result &input,
                                    Result &output,
                                    const bool use_karis_average)
  {
    output.allocate_texture(input.domain().data_size / 2);
    const Span<float> pixels = blood_pixels(input);
    const BloodSize input_size = blood_size(input);
    const BloodSize output_size = blood_size(output);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_downsample(pixels.data(),
                                pixels.size(),
                                &input_size,
                                &output_size,
                                use_karis_average,
                                int(y),
                                rows.data(),
                                rows.size());
    });
  }

  /* The maximum possible glare size is achieved when we down-sampled down to the smallest size of
   * 2, which would result in a down-sampling chain length of the binary logarithm of the smaller
   * dimension of the size of the highlights.
   *
   * However, as users might want a smaller glare size, we reduce the chain length by the size
   * supplied by the user. Also make sure that log2 does not get zero. */
  int compute_bloom_chain_length()
  {
    const int2 image_size = this->get_glare_image_domain().data_size;
    const int smaller_dimension = math::reduce_min(image_size);
    const float scaled_dimension = smaller_dimension * this->get_size();
    return int(std::log2(math::max(1.0f, scaled_dimension)));
  }

  /* ---------------
   * Fog Glow Glare.
   * --------------- */

  Result execute_fog_glow(const Result &highlights)
  {
#if defined(WITH_FFTW3)

    const int kernel_size = int(math::reduce_max(highlights.domain().data_size));

    /* Since we will be doing a circular convolution, we need to zero pad our input image by
     * the kernel size to avoid the kernel affecting the pixels at the other side of image.
     * Therefore, zero boundary is assumed. */
    const int needed_padding_amount = kernel_size;
    const int2 image_size = highlights.domain().data_size;
    const int2 needed_spatial_size = image_size + needed_padding_amount - 1;
    const int2 spatial_size = fftw::optimal_size_for_real_transform(needed_spatial_size);

    /* The FFTW real to complex transforms utilizes the hermitian symmetry of real transforms and
     * stores only half the output since the other half is redundant, so we only allocate half of
     * the first dimension. See Section 4.3.4 Real-data DFT Array Format in the FFTW manual for
     * more information. */
    const int2 frequency_size = int2(spatial_size.x / 2 + 1, spatial_size.y);

    /* We only process the color channels, the alpha channel is written to the output as is. */
    const int channels_count = 3;
    const int image_channels_count = 4;
    const int64_t spatial_pixels_per_channel = int64_t(spatial_size.x) * spatial_size.y;
    const int64_t frequency_pixels_per_channel = int64_t(frequency_size.x) * frequency_size.y;
    const int64_t spatial_pixels_count = spatial_pixels_per_channel * channels_count;
    const int64_t frequency_pixels_count = frequency_pixels_per_channel * channels_count;

    float *image_spatial_domain = fftwf_alloc_real(spatial_pixels_count);
    std::complex<float> *image_frequency_domain = reinterpret_cast<std::complex<float> *>(
        fftwf_alloc_complex(frequency_pixels_count));

    /* Create a real to complex plan to transform the image to the frequency domain. */
    fftwf_plan forward_plan = fftwf_plan_dft_r2c_2d(
        spatial_size.y,
        spatial_size.x,
        image_spatial_domain,
        reinterpret_cast<fftwf_complex *>(image_frequency_domain),
        FFTW_ESTIMATE);

    const float *highlights_buffer = nullptr;
    if (this->context().use_gpu()) {
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      highlights_buffer = static_cast<const float *>(
          GPU_texture_read(highlights, GPU_DATA_FLOAT, 0));
    }
    else {
      highlights_buffer = static_cast<const float *>(highlights.cpu_data().data());
    }

    /* Zero pad the image to the required spatial domain size, storing each channel in planar
     * format for better cache locality, that is, RRRR...GGGG...BBBB. */
    const Span<float> highlights_pixels(
        highlights_buffer, int64_t(image_size.x) * image_size.y * image_channels_count);
    MutableSpan<float> planes(image_spatial_domain, spatial_pixels_count);
    const BloodSize glow_size = blood_size(image_size);
    threading::parallel_for(IndexRange(spatial_size.y), 1, [&](const IndexRange sub_y_range) {
      for (const int64_t channel : IndexRange(channels_count)) {
        MutableSpan<float> rows = planes.slice(spatial_pixels_per_channel * channel +
                                                   sub_y_range.start() * spatial_size.x,
                                               sub_y_range.size() * spatial_size.x);
        bld_node_glare_channel_to_plane(highlights_pixels.data(),
                                        highlights_pixels.size(),
                                        &glow_size,
                                        spatial_size.x,
                                        channel,
                                        int(sub_y_range.start()),
                                        rows.data(),
                                        rows.size());
      }
    });

    threading::parallel_for(IndexRange(channels_count), 1, [&](const IndexRange sub_range) {
      for (const int64_t channel : sub_range) {
        fftwf_execute_dft_r2c(forward_plan,
                              image_spatial_domain + spatial_pixels_per_channel * channel,
                              reinterpret_cast<fftwf_complex *>(image_frequency_domain) +
                                  frequency_pixels_per_channel * channel);
      }
    });

    const FogGlowKernel &fog_glow_kernel = context().cache_manager().fog_glow_kernels.get(
        kernel_size, spatial_size, this->compute_fog_glow_field_of_view());

    /* Multiply the kernel and the image in the frequency domain to perform the convolution. The
     * FFT is not normalized, meaning the result of the FFT followed by an inverse FFT will result
     * in an image that is scaled by a factor of the product of the width and height, so we take
     * that into account by dividing by that scale. See Section 4.8.6 Multi-dimensional Transforms
     * of the FFTW manual for more information. */
    const float normalization_scale = float(spatial_size.x) * spatial_size.y *
                                      fog_glow_kernel.normalization_factor();
    const float *kernel_frequencies = reinterpret_cast<const float *>(
        fog_glow_kernel.frequencies());
    float *image_frequencies = reinterpret_cast<float *>(image_frequency_domain);
    threading::parallel_for(IndexRange(frequency_size.y), 1, [&](const IndexRange sub_y_range) {
      /* Complex numbers are two floats. */
      const int64_t start = sub_y_range.start() * frequency_size.x * 2;
      const int64_t size = sub_y_range.size() * frequency_size.x * 2;
      for (const int64_t channel : IndexRange(channels_count)) {
        bld_node_glare_multiply_frequencies(kernel_frequencies + start,
                                            size,
                                            normalization_scale,
                                            image_frequencies +
                                                frequency_pixels_per_channel * channel * 2 + start,
                                            size);
      }
    });

    /* Create a complex to real plan to transform the image to the real domain. */
    fftwf_plan backward_plan = fftwf_plan_dft_c2r_2d(
        spatial_size.y,
        spatial_size.x,
        reinterpret_cast<fftwf_complex *>(image_frequency_domain),
        image_spatial_domain,
        FFTW_ESTIMATE);

    threading::parallel_for(IndexRange(channels_count), 1, [&](const IndexRange sub_range) {
      for (const int64_t channel : sub_range) {
        fftwf_execute_dft_c2r(backward_plan,
                              reinterpret_cast<fftwf_complex *>(image_frequency_domain) +
                                  frequency_pixels_per_channel * channel,
                              image_spatial_domain + spatial_pixels_per_channel * channel);
      }
    });

    Result fog_glow_result = context().create_result(ResultType::Color);
    fog_glow_result.allocate_texture(highlights.domain());

    /* For GPU, write the output to a buffer then upload to the result after, while for CPU, write
     * to the result directly. Not to the existing highlights_buffer, as Blood doesn't allow the
     * output to be the input. */
    Array<float> gpu_output(this->context().use_gpu() ? highlights_pixels.size() : 0,
                            NoInitialization());
    float *output = this->context().use_gpu() ?
                        gpu_output.data() :
                        static_cast<float *>(fog_glow_result.cpu_data_for_write().data());

    /* Copy the result to the output. */
    MutableSpan<float> output_pixels(output, highlights_pixels.size());
    threading::parallel_for(IndexRange(image_size.y), 1, [&](const IndexRange sub_y_range) {
      const int64_t row_size = int64_t(image_size.x) * image_channels_count;
      MutableSpan<float> rows = output_pixels.slice(sub_y_range.start() * row_size,
                                                    sub_y_range.size() * row_size);
      bld_node_glare_planes_to_colors(planes.data(),
                                      planes.size(),
                                      spatial_size.x,
                                      spatial_pixels_per_channel,
                                      highlights_pixels.data(),
                                      highlights_pixels.size(),
                                      &glow_size,
                                      int(sub_y_range.start()),
                                      rows.data(),
                                      rows.size());
    });

    if (this->context().use_gpu()) {
      GPU_texture_update(fog_glow_result, GPU_DATA_FLOAT, output);
      /* CPU reads the highlights directly, so no need to free them. */
      MEM_delete(highlights_buffer);
    }

    fftwf_destroy_plan(forward_plan);
    fftwf_destroy_plan(backward_plan);
    fftwf_free(image_spatial_domain);
    fftwf_free(image_frequency_domain);
#else
    Result fog_glow_result = context().create_result(ResultType::Color);
    fog_glow_result.allocate_texture(highlights.domain());
    if (this->context().use_gpu()) {
      GPU_texture_copy(fog_glow_result, highlights);
    }
    else {
      parallel_for(fog_glow_result.domain().data_size, [&](const int2 texel) {
        fog_glow_result.store_pixel(texel, highlights.load_pixel<float4>(texel));
      });
    }
#endif

    return fog_glow_result;
  }

  /* Computes the field of view of the glare based on the give size as per:
   *
   *   Spencer, Greg, et al. "Physically-Based Glare Effects for Digital Images."
   *   Proceedings of the 22nd Annual Conference on Computer Graphics and Interactive Techniques,
   *   1995.
   *
   * We choose a minimum field of view of 10 degrees using visual judgement on typical setups,
   * otherwise, a too small field of view would make the evaluation domain of the glare lie almost
   * entirely in the central Gaussian of the function, losing the exponential characteristic of the
   * function. Additionally, we take the power of the size with 1/3 to adjust the rate of change of
   * the size to make the apparent size of the glare more linear with respect to the size input. */
  math::AngleRadian compute_fog_glow_field_of_view()
  {
    return math::AngleRadian::from_degree(
        math::interpolate(180.0f, 10.0f, math::pow(this->get_size(), 1.0f / 3.0f)));
  }

  /* ----------
   * Sun Beams.
   * ---------- */

  Result execute_sun_beams(Result &highlights)
  {
    const int2 input_size = highlights.domain().data_size;
    const int max_steps = int(this->get_size() * math::length(input_size));
    if (max_steps == 0) {
      Result sun_beams_result = context().create_result(ResultType::Color);
      sun_beams_result.allocate_texture(highlights.domain());
      if (this->context().use_gpu()) {
        GPU_texture_copy(sun_beams_result, highlights);
      }
      else {
        parallel_for(sun_beams_result.domain().data_size, [&](const int2 texel) {
          sun_beams_result.store_pixel(texel, highlights.load_pixel<Color>(texel));
        });
      }
      return sun_beams_result;
    }

    if (this->context().use_gpu()) {
      return this->execute_sun_beams_gpu(highlights, max_steps);
    }
    else {
      return this->execute_sun_beams_cpu(highlights, max_steps);
    }
  }

  Result execute_sun_beams_gpu(Result &highlights, const int max_steps)
  {
    gpu::Shader *shader = context().get_shader(this->get_compositor_sun_beams_shader());
    GPU_shader_bind(shader);

    GPU_shader_uniform_2fv(shader, "source", this->get_sun_position());
    GPU_shader_uniform_1f(shader, "jitter_factor", this->get_jitter_factor());
    GPU_shader_uniform_1i(shader, "max_steps", max_steps);

    GPU_texture_filter_mode(highlights, true);
    GPU_texture_extend_mode(highlights, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
    highlights.bind_as_texture(shader, "input_tx");

    Result output_image = context().create_result(ResultType::Color);
    const Domain domain = highlights.domain();
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    highlights.unbind_as_texture();
    return output_image;
  }

  const char *get_compositor_sun_beams_shader()
  {
    if (this->get_use_jitter()) {
      return "compositor_glare_sun_beams_jitter";
    }
    return "compositor_glare_sun_beams";
  }

  Result execute_sun_beams_cpu(Result &highlights, const int max_steps)
  {
    Result output = context().create_result(ResultType::Color);
    output.allocate_texture(highlights.domain());

    blender_nodes_composite_glare_Beams options = {};
    options.size = blood_size(highlights);
    copy_v2_v2(options.source, this->get_sun_position());
    options.jitter = this->get_jitter_factor();
    options.max_steps = max_steps;

    const Span<float> pixels = blood_pixels(highlights);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_sun_beams(
          pixels.data(), pixels.size(), &options, int(y), rows.data(), rows.size());
    });

    return output;
  }

  /* Returns an index for a position along the path between the texel and the source.
   *
   * When jitter is enabled, the position index is computed using the Global Shift
   * sampling technique: a hash-based global shift is applied to the indices which is then
   * factored to cover the range [0, steps].
   * Without jitter, the integer index `i` is returned
   * directly.
   */

  bool get_use_jitter()
  {
    return this->get_jitter_factor() != 0.0f;
  }

  float get_jitter_factor()
  {
    return math::clamp(
        this->get_input("Jitter"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  /* ----------
   * Kernel.
   * ---------- */

  Result execute_kernel(const Result &highlights)
  {
    const Result &kernel = this->get_kernel_input();
    Result kernel_result = this->context().create_result(ResultType::Color);

    if (kernel.is_single_value()) {
      kernel_result.allocate_texture(highlights.domain());
      if (this->context().use_gpu()) {
        GPU_texture_copy(kernel_result, highlights);
      }
      else {
        array_utils::copy(blood_pixels(highlights), blood_pixels_for_write(kernel_result));
      }
      return kernel_result;
    }

    if (this->get_quality() == CMP_NODE_GLARE_QUALITY_HIGH) {
      convolve(this->context(), highlights, kernel, kernel_result, true);
    }
    else {
      Result downsampled_kernel = this->downsample_kernel(kernel);
      convolve(this->context(), highlights, downsampled_kernel, kernel_result, true);
    }

    return kernel_result;
  }

  Result downsample_kernel(const Result &kernel)
  {
    if (this->context().use_gpu()) {
      return this->downsample_kernel_gpu(kernel);
    }

    return this->downsample_kernel_cpu(kernel);
  }

  Result downsample_kernel_cpu(const Result &kernel)
  {
    Result downsampled_kernel = this->context().create_result(kernel.type());
    downsampled_kernel.allocate_texture(kernel.domain().data_size / this->get_quality_factor());
    this->resample_cpu(kernel, downsampled_kernel);
    return downsampled_kernel;
  }

  Result downsample_kernel_gpu(const Result &kernel)
  {
    Result downsampled_kernel = this->context().create_result(kernel.type());
    const int2 size = kernel.domain().data_size / this->get_quality_factor();
    downsampled_kernel.allocate_texture(size);

    gpu::Shader *shader = context().get_shader(this->get_kernel_downsample_shader_name(kernel));
    GPU_shader_bind(shader);

    GPU_texture_filter_mode(kernel, true);
    kernel.bind_as_texture(shader, "input_tx");

    if (kernel.type() == ResultType::Float) {
      downsampled_kernel.bind_as_image(shader, "output_float_img");
    }
    else {
      downsampled_kernel.bind_as_image(shader, "output_float4_img");
    }

    compute_dispatch_threads_at_least(shader, size);

    GPU_shader_unbind();
    kernel.unbind_as_texture();
    downsampled_kernel.unbind_as_image();

    return downsampled_kernel;
  }

  const char *get_kernel_downsample_shader_name(const Result &kernel)
  {
    if (kernel.type() == ResultType::Float) {
      return "compositor_glare_kernel_downsample_float";
    }
    return "compositor_glare_kernel_downsample_float4";
  }

  const Result &get_kernel_input()
  {
    switch (this->get_kernel_data_type()) {
      case KernelDataType::Float:
        return this->get_input("Float Kernel"_ustr);
      case KernelDataType::Color:
        return this->get_input("Color Kernel"_ustr);
    }

    return this->get_input("Float Kernel"_ustr);
  }

  KernelDataType get_kernel_data_type()
  {
    return KernelDataType(
        this->get_input("Kernel Data Type"_ustr).get_single_value_default<MenuValue>().value);
  }

  /* ----------
   * Glare Mix.
   * ---------- */

  void execute_mix(const Result &glare_result)
  {
    if (!this->is_result_needed("Image"_ustr)) {
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_mix_gpu(glare_result);
    }
    else {
      this->execute_mix_cpu(glare_result);
    }
  }

  void execute_mix_gpu(const Result &glare_result)
  {
    gpu::Shader *shader = context().get_shader("compositor_glare_mix");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "saturation", this->get_saturation());
    GPU_shader_uniform_3fv(shader, "tint", this->get_corrected_tint());

    const Result &input_image = get_input("Image"_ustr);
    input_image.bind_as_texture(shader, "input_tx");

    GPU_texture_filter_mode(glare_result, true);
    glare_result.bind_as_texture(shader, "glare_tx");

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    input_image.unbind_as_texture();
    glare_result.unbind_as_texture();
  }

  /* Adjust and scale the glare, and add it to the pixels if there are any. */
  void mix_cpu(const Span<float> pixels, const Result &glare, Result &output)
  {
    blender_nodes_composite_glare_Mix options = {};
    options.size = blood_size(output);
    options.glare_size = blood_size(glare);
    options.saturation = this->get_saturation();
    copy_v3_v3(options.tint, this->get_corrected_tint());

    const Span<float> glare_pixels = blood_pixels(glare);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_glare_mix(pixels.data(),
                         pixels.size(),
                         glare_pixels.data(),
                         glare_pixels.size(),
                         &options,
                         int(y),
                         rows.data(),
                         rows.size());
    });
  }

  void execute_mix_cpu(const Result &glare_result)
  {
    const Result &input = get_input("Image"_ustr);

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(compute_domain());
    this->mix_cpu(blood_pixels(input), glare_result, output);
  }

  /* Writes the given input glare by adjusting it as needed and upsampling it using bilinear
   * interpolation to match the size of the original input, allocating the glare output and writing
   * the result to it. */
  void write_glare_output(const Result &glare)
  {
    if (this->context().use_gpu()) {
      this->write_glare_output_gpu(glare);
    }
    else {
      this->write_glare_output_cpu(glare);
    }
  }

  void write_glare_output_gpu(const Result &glare)
  {
    gpu::Shader *shader = this->context().get_shader("compositor_glare_write_glare_output");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "saturation", this->get_saturation());
    GPU_shader_uniform_3fv(shader, "tint", this->get_corrected_tint());

    GPU_texture_filter_mode(glare, true);
    GPU_texture_extend_mode(glare, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    glare.bind_as_texture(shader, "input_tx");

    const Result &image_input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Glare"_ustr);
    output.allocate_texture(image_input.domain());
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, output.domain().data_size);

    GPU_shader_unbind();
    output.unbind_as_image();
    glare.unbind_as_texture();
  }

  void write_glare_output_cpu(const Result &glare)
  {
    const Result &image_input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Glare"_ustr);
    output.allocate_texture(image_input.domain());
    this->mix_cpu({}, glare, output);
  }

  /* Combine the tint, strength, and normalization scale into a single factor that can be
   * multiplied to the glare. */
  float3 get_corrected_tint()
  {
    return this->get_tint() * this->get_strength() / this->get_normalization_scale();
  }

  /* The computed glare might need to be normalized to be energy conserving or be in a reasonable
   * range, instead of doing that in a separate step as part of the glare computation, we delay the
   * normalization until the mixing step as an optimization, since we multiply by the tint and
   * strength anyway. */
  float get_normalization_scale()
  {
    switch (this->get_type()) {
      case CMP_NODE_GLARE_BLOOM:
        /* Bloom adds a number of passes equal to the chain length, if the input is constant, each
         * of those passes will hold the same constant, so we need to normalize by the chain
         * length, see the bloom code for more information. If the chain length is less than 1,
         * then no bloom will be generated, so we can return 1 in this case to avoid zero division
         * later on. */
        return math::max(1, this->compute_bloom_chain_length());
      case CMP_NODE_GLARE_SIMPLE_STAR:
      case CMP_NODE_GLARE_FOG_GLOW:
      case CMP_NODE_GLARE_STREAKS:
      case CMP_NODE_GLARE_GHOST:
      case CMP_NODE_GLARE_SUN_BEAMS:
      case CMP_NODE_GLARE_KERNEL:
        return 1.0f;
    }

    return 1.0f;
  }

  /* -------
   * Common.
   * ------- */

  CMPNodeGlareType get_type()
  {
    return CMPNodeGlareType(
        this->get_input("Type"_ustr).get_single_value_default<MenuValue>().value);
  }

  float get_strength()
  {
    return math::max(0.0f, this->get_input("Strength"_ustr).get_single_value_default<float>());
  }

  float get_saturation()
  {
    return math::max(0.0f, this->get_input("Saturation"_ustr).get_single_value_default<float>());
  }

  float3 get_tint()
  {
    return float4(this->get_input("Tint"_ustr).get_single_value_default<Color>()).xyz();
  }

  float get_size()
  {
    return math::clamp(this->get_input("Size"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  int get_number_of_iterations()
  {
    return math::clamp(this->get_input("Iterations"_ustr).get_single_value_default<int>(), 2, 5);
  }

  float get_fade()
  {
    return math::clamp(
        this->get_input("Fade"_ustr).get_single_value_default<float>(), 0.75f, 1.0f);
  }

  float get_color_modulation()
  {
    return math::clamp(
        this->get_input("Color Modulation"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  float2 get_sun_position()
  {
    return this->get_input("Sun Position"_ustr).get_single_value_default<float2>();
  }

  /* As a performance optimization, the operation can compute the glare on a fraction of the input
   * image size, so the input is downsampled then upsampled at the end, and this method returns the
   * domain after downsampling. */
  Domain get_glare_image_domain()
  {
    Domain domain = this->compute_domain();
    const int2 quality_factor = int2(this->get_quality_factor());
    domain.data_size = math::divide_ceil(domain.data_size, quality_factor);
    domain.display_size = math::divide_ceil(domain.display_size, quality_factor);
    domain.data_offset = domain.data_offset / quality_factor;
    return domain;
  }

  /* The glare node can compute the glare on a fraction of the input image size to improve
   * performance. The quality values and their corresponding quality factors are as follows:
   *
   * - High Quality   => Quality Value: 0 => Quality Factor: 1.
   * - Medium Quality => Quality Value: 1 => Quality Factor: 2.
   * - Low Quality    => Quality Value: 2 => Quality Factor: 4.
   *
   * Dividing the image size by the quality factor gives the size where the glare should be
   * computed. The glare algorithm should also take the quality factor into account to compensate
   * for the reduced sized, perhaps by dividing blur radii and similar values by the quality
   * factor. */
  int get_quality_factor()
  {
    return 1 << this->get_quality();
  }

  CMPNodeGlareQuality get_quality()
  {
    return CMPNodeGlareQuality(
        this->get_input("Quality"_ustr).get_single_value_default<MenuValue>().value);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new GlareOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeGlare"_ustr, CMP_NODE_GLARE);
  ntype.ui_name = "Glare";
  ntype.ui_description = "Add lens flares, fog and glows around bright parts of the image";
  ntype.enum_name_legacy = "GLARE";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.labelfunc = node_update_glare_label;
  ntype.gather_link_search_ops = gather_link_searches;
  bke::node_type_storage(ntype,
                         "NodeGlare",
                         node_free_standard_storage<NodeGlare>,
                         node_copy_standard_storage<NodeGlare>);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_glare_cc
