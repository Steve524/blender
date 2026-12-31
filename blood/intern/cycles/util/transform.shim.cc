/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `transform.blood`. */

#include "util/transform.h"
#include "util/projection.h"

#include "util/boundbox.h"

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(Transform) == sizeof(cycles_transform_Transform));
static_assert(sizeof(DecomposedTransform) == sizeof(cycles_transform_Decomposed));
static_assert(sizeof(float4) == sizeof(cycles_boundbox_V4));

/* These only combine inline functions, which are shared with the kernel. */

Transform transform_transposed_inverse(const Transform &tfm)
{
  const ProjectionTransform iprojection(transform_inverse(tfm));
  return projection_to_transform(projection_transpose(iprojection));
}

Transform transform_from_viewplane(const BoundBox2D &viewplane)
{
  return transform_scale(1.0f / (viewplane.right - viewplane.left),
                         1.0f / (viewplane.top - viewplane.bottom),
                         1.0f) *
         transform_translate(-viewplane.left, -viewplane.bottom, 0.0f);
}

float4 transform_to_quat(const Transform &tfm)
{
  float4 quaternion = zero_float4();
  bld_transform_to_quat(reinterpret_cast<const cycles_transform_Transform *>(&tfm),
                        reinterpret_cast<cycles_boundbox_V4 *>(&quaternion));
  return quaternion;
}

void transform_motion_decompose(DecomposedTransform *decomp,
                                const Transform *motion,
                                const size_t size)
{
  if (size == 0) {
    return;
  }
  bld_transform_motion_decompose(reinterpret_cast<const cycles_transform_Transform *>(motion),
                                 size,
                                 reinterpret_cast<cycles_transform_Decomposed *>(decomp),
                                 size);
}

CCL_NAMESPACE_END
