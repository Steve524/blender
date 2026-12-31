/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

/* C++ side of `path_templates.blood`. Has the variables, and puts them in the paths. */

#include "BLT_translation.hh"

#include "BLI_math_base.hh"
#include "BLI_path_utils.hh"
#include "BLI_span.hh"

#include "BKE_blender_project.hh"
#include "BKE_context.hh"
#include "BKE_idprop.hh"
#include "BKE_library.hh"
#include "BKE_main.hh"
#include "BKE_path_templates.hh"
#include "BKE_scene.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "DNA_ID_enums.h"
#include "DNA_node_types.h"

#include "blender_blood.h"

namespace blender {

namespace bke::path_templates {

bool VariableMap::contains(StringRef name) const
{
  if (this->strings_.contains(name)) {
    return true;
  }
  if (this->filepaths_.contains(name)) {
    return true;
  }
  if (this->integers_.contains(name)) {
    return true;
  }
  if (this->floats_.contains(name)) {
    return true;
  }
  return false;
}

bool VariableMap::remove(StringRef name)
{
  if (this->strings_.remove(name)) {
    return true;
  }
  if (this->filepaths_.remove(name)) {
    return true;
  }
  if (this->integers_.remove(name)) {
    return true;
  }
  if (this->floats_.remove(name)) {
    return true;
  }
  return false;
}

bool VariableMap::add_string(StringRef name, StringRef value)
{
  if (this->contains(name)) {
    return false;
  }
  this->strings_.add_new(name, value);
  return true;
}

bool VariableMap::add_filepath(StringRef name, StringRef value)
{
  if (this->contains(name)) {
    return false;
  }
  this->filepaths_.add_new(name, value);
  return true;
}

bool VariableMap::add_integer(StringRef name, const int64_t value)
{
  if (this->contains(name)) {
    return false;
  }
  this->integers_.add_new(name, value);
  return true;
}

bool VariableMap::add_float(StringRef name, const double value)
{
  if (this->contains(name)) {
    return false;
  }
  this->floats_.add_new(name, value);
  return true;
}

std::optional<StringRefNull> VariableMap::get_string(StringRef name) const
{
  const std::string *value = this->strings_.lookup_ptr(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  return StringRefNull(*value);
}

std::optional<StringRefNull> VariableMap::get_filepath(StringRef name) const
{
  const std::string *value = this->filepaths_.lookup_ptr(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  return StringRefNull(*value);
}

std::optional<int64_t> VariableMap::get_integer(StringRef name) const
{
  const int64_t *value = this->integers_.lookup_ptr(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  return *value;
}

std::optional<double> VariableMap::get_float(StringRef name) const
{
  const double *value = this->floats_.lookup_ptr(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  return *value;
}

bool VariableMap::add_filename_only(StringRef var_name,
                                    StringRefNull full_path,
                                    StringRef fallback)
{
  const char *file_name = BLI_path_basename(full_path.c_str());
  const char *file_name_end = BLI_path_extension_or_end(file_name);

  if (file_name[0] == '\0') {
    /* If there is no file name, default to the fallback. */
    return this->add_filepath(var_name, fallback);
  }
  if (file_name_end == file_name) {
    /* When the filename has no extension, but starts with a period. */
    return this->add_filepath(var_name, StringRef(file_name));
  }
  /* Normal case. */
  return this->add_filepath(var_name, StringRef(file_name, file_name_end));
}

bool VariableMap::add_path_up_to_file(StringRef var_name,
                                      StringRefNull full_path,
                                      StringRef fallback)
{
  /* Empty path. */
  if (full_path.is_empty()) {
    return this->add_filepath(var_name, fallback);
  }

  /* No filename at the end. */
  if (BLI_path_basename(full_path.c_str()) == full_path.end()) {
    return this->add_filepath(var_name, full_path);
  }

  Vector<char> dir_path(full_path.size() + 1);
  full_path.copy_unsafe(dir_path.data());

  const bool success = BLI_path_parent_dir(dir_path.data());

  if (!success || dir_path[0] == '\0') {
    /* If no path before the filename, default to the fallback. */
    return this->add_filepath(var_name, fallback);
  }

  return this->add_filepath(var_name, dir_path.data());
}

bool operator==(const Error &left, const Error &right)
{
  return left.type == right.type && left.byte_range == right.byte_range;
}

}  // namespace bke::path_templates

using namespace bke::path_templates;

std::optional<VariableMap> BKE_build_template_variables_for_prop(const bContext *C,
                                                                 PointerRNA *ptr,
                                                                 PropertyRNA *prop)
{
  /*
   * This function should be maintained such that it always produces variables
   * consistent with the variables produced elsewhere in the code base for the
   * same property. For example, render paths are processed in the rendering
   * code and the variables for that purpose are built there; this function
   * should produce variables consistent with that for the same render path
   * properties here.
   *
   * This function is organized into two sections: a `switch` giving each
   * purpose its "general" and "purpose-specific" variables, and one for
   * "type-specific" variables. (See the top-level documentation in
   * BKE_path_templates.hh for details on what that means).
   *
   * To add support for additional variables here:
   *
   * - For "general" variables, simply add them to
   *   #BKE_add_template_variables_general(). Nothing else special needs to be
   *   done.
   * - For "purpose-specific" variables, add them to the appropriate
   *   purpose-specific function (e.g.
   *   #BKE_add_template_variables_for_render_path()). If no function exists
   *   for your purpose yet, add a new enum item to #PropertyPathTemplateType
   *   and a corresponding new function, add your variable to the new function,
   *   and then call it from the `switch` on #RNA_property_path_template_type()
   *   below.
   * - For "type-specific" variables, add them to the appropriate type-specific
   *   function (e.g. #BKE_add_template_variables_for_node()). If no function
   *   exists for that type yet, create a new function for it, add the variable
   *   there, and then call it from the bottom section of this function, with an
   *   appropriate guard on the struct type.
   */

  /* No property passed, or it doesn't support path templates. */
  if (ptr == nullptr || prop == nullptr ||
      (RNA_property_flag(prop) & PROP_PATH_SUPPORTS_TEMPLATES) == 0)
  {
    return std::nullopt;
  }

  VariableMap variables;
  const Main *bmain = CTX_data_main(C);

  /* General and purpose-specific variables. */
  switch (RNA_property_path_template_type(prop)) {
    case PROP_VARIABLES_NONE: {
      BKE_blender_project_read_callback(bmain, [&](const bke::BlenderProject *project) {
        BKE_add_template_variables_general(variables, ptr->owner_id, project);
      });
      break;
    }

    /* Scene render output path, the compositor's File Output node's paths, etc. */
    case PROP_VARIABLES_RENDER_OUTPUT: {
      BKE_blender_project_read_callback(bmain, [&](const bke::BlenderProject *project) {
        BKE_add_template_variables_general(variables, ptr->owner_id, project);
      });

      const Scene *scene;
      if (GS(ptr->owner_id->name) == ID_SCE) {
        scene = reinterpret_cast<const Scene *>(ptr->owner_id);
      }
      else {
        scene = CTX_data_scene(C);
      }

      BKE_add_template_variables_for_render_path(variables, *scene);
      break;
    }

    /* Project settings. */
    case PROP_VARIABLES_PROJECT: {
      BKE_blender_project_read_callback(bmain, [&](const bke::BlenderProject *project) {
        if (project) {
          BKE_add_template_variables_for_project(variables, *project);
        }
      });
      break;
    }
  }

  /* Type-specific variables. */

  /* Nodes. */
  if (std::optional<AncestorPointerRNA> node_rna_ptr = RNA_struct_search_closest_ancestor_by_type(
          ptr, RNA_Node))
  {
    const bNode *bnode = reinterpret_cast<const bNode *>(node_rna_ptr->data);
    BKE_add_template_variables_for_node(variables, *bnode);
  }

  return variables;
}

void BKE_add_template_variables_for_project(VariableMap &variables,
                                            const bke::BlenderProject &project)
{
  variables.add_string("project_name", project.get_name());

  variables.add_filepath("project_root", project.get_root_path());

  for (const std::unique_ptr<bke::ProjectVariable> &var : project.variables) {
    switch (var->type_get()) {
      case bke::ProjectVariableType::STRING: {
        if (var->string_subtype_get() == bke::ProjectVariableStringSubtype::FILEPATH) {
          variables.add_filepath(var->name_get(), var->value_string_get());
        }
        else {
          variables.add_string(var->name_get(), var->value_string_get());
        }
        break;
      }

      case bke::ProjectVariableType::INT:
        variables.add_integer(var->name_get(), var->value_int_get());
        break;

      case bke::ProjectVariableType::FLOAT:
        variables.add_float(var->name_get(), var->value_float_get());
        break;
    }
  }
}

void BKE_add_template_variables_general(bke::path_templates::VariableMap &variables,
                                        const ID *path_owner_id,
                                        const bke::BlenderProject *project)
{
  /* Project variables. */
  if (project) {
    BKE_add_template_variables_for_project(variables, *project);
  }

  /* Global blend filepath (a.k.a. path to the blend file that's currently
   * open). */
  {
    const char *g_blend_file_path = BKE_main_blendfile_path_from_global();

    variables.add_filename_only("blend_name", g_blend_file_path, StringRef(DATA_("Unsaved")));

    /* Note: fallback to `./` for unsaved files, which if used at the start of a
     * path is equivalent to the current working directory. This is consistent
     * with how `//` works. */
    variables.add_path_up_to_file("blend_dir", g_blend_file_path, StringRef("./"));
  }

  /* Library blend filepath (a.k.a. path to the blend file that actually owns the ID). */
  if (path_owner_id) {
    const char *lib_blend_file_path = ID_BLEND_PATH_FROM_GLOBAL(path_owner_id);
    variables.add_filename_only(
        "blend_name_lib", lib_blend_file_path, StringRef(DATA_("Unsaved")));

    /* Note: fallback to `./` for unsaved files, which if used at the start of a
     * path is equivalent to the current working directory. This is consistent
     * with how `//` works. */
    variables.add_path_up_to_file("blend_dir_lib", lib_blend_file_path, StringRef("./"));
  }
}

void BKE_add_template_variables_for_render_path(VariableMap &variables, const Scene &scene)
{
  /* Resolution variables. */
  int res_x, res_y;
  BKE_render_resolution(&scene.r, false, &res_x, &res_y);
  variables.add_integer("resolution_x", res_x);
  variables.add_integer("resolution_y", res_y);

  /* FPS variable.
   *
   * FPS eval code copied from #BKE_cachefile_filepath_get().
   *
   * TODO: should probably use one function for this everywhere to ensure that
   * fps is computed consistently, but at the time of writing no such function
   * seems to exist. Every place in the code base just has its own bespoke
   * code, using different precision, etc. */
  const double fps = double(scene.r.frs_sec) / double(scene.r.frs_sec_base);
  variables.add_float("fps", fps);

  /* Scene name variable. */
  variables.add_string("scene_name", scene.id.name + 2);

  /* Camera name variable. */
  if (scene.camera) {
    variables.add_string("camera_name", scene.camera->id.name + 2);
  }
}

void BKE_add_template_variables_for_node(bke::path_templates::VariableMap &variables,
                                         const bNode &owning_node)
{
  variables.add_string("node_name", owning_node.name);
}

/* -------------------------------------------------------------------- */

/* Set to FILE_MAX to ensure that it can handle all path variables. */
#define FORMAT_BUFFER_SIZE FILE_MAX

namespace {

using FormatSpecifier = blender_path_templates_Format;
using Token = blender_path_templates_Token;

/* The values in `path_templates.blood`. */
enum { FORMAT_NONE = 0, FORMAT_INTEGER = 1, FORMAT_FLOAT = 2, FORMAT_SYNTAX_ERROR = 3 };
enum {
  /** Either "{variable_name}" or "{variable_name:format_spec}". */
  TOKEN_VARIABLE_EXPRESSION = 0,
  /** "{{", which is an escaped "{". */
  TOKEN_LEFT_CURLY_BRACE = 1,
  /** "}}", which is an escaped "}". */
  TOKEN_RIGHT_CURLY_BRACE = 2,
  /** A syntax error in a variable expression. */
  TOKEN_VARIABLE_SYNTAX_ERROR = 3,
  /** An unescaped curly brace in an invalid position. */
  TOKEN_UNESCAPED_CURLY_BRACE_ERROR = 4,
};

}  // namespace

static const uint8_t *text_data(const StringRef text)
{
  return reinterpret_cast<const uint8_t *>(text.data());
}

static void format_int_to_string(const FormatSpecifier &format,
                                 const int64_t value,
                                 char r_output_string[FORMAT_BUFFER_SIZE])
{
  bld_path_templates_format_int(
      &format, value, reinterpret_cast<uint8_t *>(r_output_string), FORMAT_BUFFER_SIZE);
}

static void format_float_to_string(const FormatSpecifier &format,
                                   const double value,
                                   char r_output_string[FORMAT_BUFFER_SIZE])
{
  bld_path_templates_format_float(
      &format, value, reinterpret_cast<uint8_t *>(r_output_string), FORMAT_BUFFER_SIZE);
}

/** Parse e.g. the "##.###" in "{name:##.###}". */
static FormatSpecifier parse_format_specifier(const StringRef format_specifier)
{
  return bld_path_templates_parse_format(text_data(format_specifier),
                                         size_t(format_specifier.size()));
}

static std::optional<Token> next_token(const StringRef path, const int64_t from_char)
{
  Token token = {};
  if (!bld_path_templates_next_token(
          text_data(path), size_t(path.size()), uint64_t(from_char), &token))
  {
    return std::nullopt;
  }
  return token;
}

static IndexRange token_range(const Token &token)
{
  return IndexRange::from_begin_end(int64_t(token.start), int64_t(token.end));
}

static StringRef token_variable_name(const Token &token, const StringRef path)
{
  return path.substr(int64_t(token.name_start), int64_t(token.name_end - token.name_start));
}

namespace bke::path_templates {

std::optional<ExpressionInfo> next_template_variable_expression(StringRef text,
                                                                size_t starting_offset)
{
  while (const std::optional<Token> token = next_token(text, int64_t(starting_offset))) {
    switch (token->kind) {
      case TOKEN_LEFT_CURLY_BRACE:
      case TOKEN_RIGHT_CURLY_BRACE: {
        starting_offset = token->end;
        continue;
      }

      case TOKEN_VARIABLE_EXPRESSION: {
        ExpressionInfo info;
        info.byte_range = token_range(*token);
        info.variable_name = token_variable_name(*token, text);
        return info;
      }

      case TOKEN_VARIABLE_SYNTAX_ERROR:
      case TOKEN_UNESCAPED_CURLY_BRACE_ERROR: {
        return std::nullopt;
      }
    }
  }

  return std::nullopt;
}

}  // namespace bke::path_templates

/* Parse the given template and return the list of tokens found, in the same
 * order as they appear in the template. */
static Vector<Token> parse_template(StringRef path)
{
  Vector<Token> tokens;

  for (int64_t bytes_read = 0; bytes_read < path.size();) {
    const std::optional<Token> token = next_token(path, bytes_read);

    if (!token.has_value()) {
      break;
    }

    bytes_read = int64_t(token->end);
    tokens.append(*token);
  }

  return tokens;
}

/* Convert a token to its corresponding syntax error. If the token doesn't have
 * an error, returns nullopt. */
static std::optional<Error> token_to_syntax_error(const Token &token)
{
  switch (token.kind) {
    case TOKEN_VARIABLE_SYNTAX_ERROR: {
      if (token.format.kind == FORMAT_SYNTAX_ERROR) {
        return {{ErrorType::FORMAT_SPECIFIER, token_range(token)}};
      }
      return {{ErrorType::VARIABLE_SYNTAX, token_range(token)}};
    }

    case TOKEN_UNESCAPED_CURLY_BRACE_ERROR: {
      return {{ErrorType::UNESCAPED_CURLY_BRACE, token_range(token)}};
    }

    /* Non-errors. */
    case TOKEN_VARIABLE_EXPRESSION:
    case TOKEN_LEFT_CURLY_BRACE:
    case TOKEN_RIGHT_CURLY_BRACE:
      return std::nullopt;
  }

  BLI_assert_msg(false, "Unhandled token type.");
  return std::nullopt;
}

bool BKE_path_contains_template_syntax(StringRef path)
{
  return path.find_first_of("{}") != std::string_view::npos;
}

std::string BKE_path_template_escape(const StringRef text)
{
  std::string escaped;
  escaped.reserve(text.size());

  for (const char c : text) {
    escaped.push_back(c);
    if (ELEM(c, '{', '}')) {
      escaped.push_back(c);
    }
  }

  return escaped;
}

/**
 * Evaluates the path template in `in_path` and writes the result to `r_out_path`
 * if provided.
 *
 * \param r_out_path: string to write the evaluated path to. May be null, in which
 * case writing is skipped, and this function just acts to validate the
 * templating in the path. If there are errors returned, there are no guarantees
 * about the string's contents.
 *
 * \param template_variables: map of variables and their values to use during
 * template substitution.
 *
 * \return An empty vector on success, or a vector of templating errors on
 * failure. Note that even if there are errors, `out_path` may get modified, and
 * it should be treated as bogus data in that case.
 */
static Vector<Error> eval_template(std::string *r_out_path,
                                   StringRef in_path,
                                   const VariableMap &template_variables)
{
  if (r_out_path) {
    /* Just in case. */
    r_out_path->clear();
  }

  const Vector<Token> tokens = parse_template(in_path);

  if (tokens.is_empty()) {
    /* No tokens found, so the output is the same as the input. */
    if (r_out_path) {
      r_out_path->append(in_path);
    }
    return {};
  }

  /* Accumulates errors as we process the tokens. */
  Vector<Error> errors;

  /* Byte index of our position in the input path, to track where we are while
   * copying things over. */
  int64_t in_head = 0;

  for (const Token &token : tokens) {
    /* Syntax errors. */
    if (std::optional<Error> error = token_to_syntax_error(token)) {
      errors.append(*error);
      continue;
    }

    const IndexRange byte_range = token_range(token);
    const StringRef variable_name = token_variable_name(token, in_path);
    char replacement_string[FORMAT_BUFFER_SIZE];

    switch (token.kind) {
      /* Syntax errors should have been handled above. */
      case TOKEN_VARIABLE_SYNTAX_ERROR:
      case TOKEN_UNESCAPED_CURLY_BRACE_ERROR: {
        BLI_assert_msg(false, "Unhandled syntax error.");
        continue;
      }

      /* Curly brace escapes. */
      case TOKEN_LEFT_CURLY_BRACE: {
        ARRAY_SET_ITEMS(replacement_string, '{', '\0');
        break;
      }
      case TOKEN_RIGHT_CURLY_BRACE: {
        ARRAY_SET_ITEMS(replacement_string, '}', '\0');
        break;
      }

      /* Expand variable expression into the variable's value. */
      case TOKEN_VARIABLE_EXPRESSION: {
        if (std::optional<StringRefNull> string_value = template_variables.get_string(
                variable_name))
        {
          if (token.format.kind != FORMAT_NONE) {
            /* String variables don't take format specifiers: error. */
            errors.append({ErrorType::FORMAT_SPECIFIER, byte_range});
            continue;
          }
          STRNCPY(replacement_string, string_value->c_str());
          BLI_path_make_safe_filename(replacement_string);
          break;
        }

        if (std::optional<StringRefNull> path_value = template_variables.get_filepath(
                variable_name))
        {
          if (token.format.kind != FORMAT_NONE) {
            /* Path variables don't take format specifiers: error. */
            errors.append({ErrorType::FORMAT_SPECIFIER, byte_range});
            continue;
          }
          STRNCPY(replacement_string, path_value->c_str());
          break;
        }

        if (std::optional<int64_t> integer_value = template_variables.get_integer(variable_name)) {
          /* Integer variable found. */
          format_int_to_string(token.format, *integer_value, replacement_string);
          break;
        }

        if (std::optional<double> float_value = template_variables.get_float(variable_name)) {
          /* Float variable found. */
          format_float_to_string(token.format, *float_value, replacement_string);
          break;
        }

        /* No matching variable found: error. */
        errors.append({ErrorType::UNKNOWN_VARIABLE, byte_range});
        continue;
      }
    }

    if (r_out_path) {
      /* Copy over any non-token text that precedes the token. */
      r_out_path->append(in_path.substr(in_head, byte_range.start() - in_head));

      /* Copy over the token replacement text. */
      r_out_path->append(StringRef(replacement_string));
    }
    in_head = byte_range.one_after_last();
  }

  /* Copy any remaining non-token text after the last token. */
  if (r_out_path) {
    r_out_path->append(in_path.substr(in_head));
  }

  return errors;
}

Vector<Error> BKE_path_validate_template(
    StringRef path, const bke::path_templates::VariableMap &template_variables)
{
  return eval_template(nullptr, path, template_variables);
}

Vector<Error> BKE_path_apply_template(MutableCStr path, const VariableMap &template_variables)
{
  BLI_assert(path.data() != nullptr);

  std::string evaluated_path;
  const Vector<Error> errors = eval_template(&evaluated_path, path.data(), template_variables);

  if (errors.is_empty()) {
    /* No errors, so copy the modified path back to the original. */
    STRNCPY(path, evaluated_path.c_str());
  }
  return errors;
}

Vector<Error> BKE_path_apply_template_alloc(char **path,
                                            int path_maxncpy,
                                            const VariableMap &template_variables)
{
  BLI_assert(path != nullptr);
  BLI_assert(*path != nullptr);

  std::string evaluated_path;
  const Vector<Error> errors = eval_template(&evaluated_path, *path, template_variables);

  if (!errors.is_empty()) {
    return errors;
  }

  const int buffer_size = math::min(int(evaluated_path.size()) + 1, path_maxncpy);
  char *buffer = MEM_new_array_uninitialized<char>(buffer_size, __func__);
  BLI_strncpy(buffer, evaluated_path.c_str(), buffer_size);

  MEM_delete(*path);
  *path = buffer;

  return {};
}

std::string BKE_path_template_error_to_string(const Error &error, StringRef path)
{
  StringRef subpath = path.substr(error.byte_range.start(), error.byte_range.size());

  switch (error.type) {
    case ErrorType::UNESCAPED_CURLY_BRACE: {
      return std::string("Unescaped curly brace '") + subpath + "'.";
    }

    case ErrorType::VARIABLE_SYNTAX: {
      return std::string("Invalid or incomplete template expression '") + subpath + "'.";
    }

    case ErrorType::FORMAT_SPECIFIER: {
      return std::string("Invalid format specifier in template expression '") + subpath + "'.";
    }

    case ErrorType::UNKNOWN_VARIABLE: {
      return std::string("Unknown variable referenced in template expression '") + subpath + "'.";
    }
  }

  BLI_assert_msg(false, "Unhandled error type.");
  return "Unknown error.";
}

void BKE_report_path_template_errors(ReportList *reports,
                                     const eReportType report_type,
                                     StringRef path,
                                     Span<Error> errors)
{
  BLI_assert(!errors.is_empty());

  std::string error_message = "Parse errors in path '" + path + "':";
  for (const Error &error : errors) {
    error_message += "\n- " + BKE_path_template_error_to_string(error, path);
  }

  BKE_report(reports, report_type, error_message.c_str());
}

std::optional<std::string> BKE_path_template_format_float(const StringRef format_specifier,
                                                          const double value)
{
  const FormatSpecifier format = parse_format_specifier(format_specifier);
  if (format.kind == FORMAT_SYNTAX_ERROR) {
    return std::nullopt;
  }
  char buffer[FORMAT_BUFFER_SIZE];
  format_float_to_string(format, value, buffer);
  return buffer;
}

std::optional<std::string> BKE_path_template_format_int(const StringRef format_specifier,
                                                        const int64_t value)
{
  const FormatSpecifier format = parse_format_specifier(format_specifier);
  if (format.kind == FORMAT_SYNTAX_ERROR) {
    return std::nullopt;
  }
  char buffer[FORMAT_BUFFER_SIZE];
  format_int_to_string(format, value, buffer);
  return buffer;
}

}  // namespace blender
