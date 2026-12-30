/* SPDX-FileCopyrightText: 2018 Blender Authors, Alexander Gavrilov. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `expr_pylike_eval.blood`. Stores the parsed instructions. */

#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_alloca.hh"
#include "BLI_expr_pylike_eval.hh"
#include "BLI_vector.hh"

#include "blender_blood.h"

namespace blender {

/* The values used in `expr_pylike_eval.blood`. */
static_assert(EXPR_PYLIKE_SUCCESS == 0 && EXPR_PYLIKE_DIV_BY_ZERO == 1 &&
              EXPR_PYLIKE_MATH_ERROR == 2 && EXPR_PYLIKE_FATAL_ERROR == 4);

struct ExprPyLike_Parsed {
  Vector<blender_expr_pylike_Op> ops;
  int max_stack = 0;
};

void BLI_expr_pylike_free(ExprPyLike_Parsed *expr)
{
  MEM_delete(expr);
}

bool BLI_expr_pylike_is_valid(const ExprPyLike_Parsed *expr)
{
  return expr != nullptr && !expr->ops.is_empty();
}

bool BLI_expr_pylike_is_constant(const ExprPyLike_Parsed *expr)
{
  return expr != nullptr &&
         bld_expr_pylike_is_constant(expr->ops.data(), size_t(expr->ops.size()));
}

bool BLI_expr_pylike_is_using_param(const ExprPyLike_Parsed *expr, int index)
{
  return expr != nullptr &&
         bld_expr_pylike_is_using_param(expr->ops.data(), size_t(expr->ops.size()), index);
}

ExprPyLike_Parsed *BLI_expr_pylike_parse(const char *expression,
                                         const char **param_names,
                                         int param_names_len)
{
  /* Join the names, each with its terminating zero. */
  Vector<char> names;
  for (int i = 0; i < param_names_len; i++) {
    names.extend(param_names[i], int64_t(strlen(param_names[i])) + 1);
  }

  /* Always return a non-null pointer so that parse failure can be cached. */
  ExprPyLike_Parsed *expr = MEM_new<ExprPyLike_Parsed>(__func__);

  const size_t text_len = strlen(expression);
  Vector<blender_expr_pylike_Op> ops(int64_t(text_len) + 1);
  const size_t ops_len = bld_expr_pylike_parse(reinterpret_cast<const uint8_t *>(expression),
                                               text_len,
                                               reinterpret_cast<const uint8_t *>(names.data()),
                                               size_t(names.size()),
                                               ops.data(),
                                               size_t(ops.size()),
                                               &expr->max_stack);
  expr->ops.extend(ops.data(), int64_t(ops_len));
  return expr;
}

eExprPyLike_EvalStatus BLI_expr_pylike_eval(ExprPyLike_Parsed *expr,
                                            const double *param_values,
                                            int param_values_len,
                                            double *r_result)
{
  *r_result = 0.0;
  if (!BLI_expr_pylike_is_valid(expr)) {
    return EXPR_PYLIKE_INVALID;
  }
  /* Check the stack requirement is at least remotely sane and allocate on the actual stack. */
  if (expr->max_stack <= 0 || expr->max_stack > 1000) {
    return EXPR_PYLIKE_FATAL_ERROR;
  }
  double *stack = BLI_array_alloca(stack, expr->max_stack);
  /* `r_result` may be one of the parameters. */
  double result = 0.0;
  const int status = bld_expr_pylike_eval(expr->ops.data(),
                                          size_t(expr->ops.size()),
                                          param_values,
                                          size_t(param_values_len),
                                          stack,
                                          size_t(expr->max_stack),
                                          &result);
  *r_result = result;
  return eExprPyLike_EvalStatus(status);
}

}  // namespace blender
