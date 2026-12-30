/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `octree.blood`. Reads the triangles, and passes the result to the callbacks. */

#include "octree.h"

#include <Eigen/Dense>

#include <algorithm>
#include <vector>

#include "blender_blood.h"

/* All state is in Blood, so this only stores the settings. */
Octree::Octree(ModelReader *mr,
               DualConAllocOutput alloc_output_func,
               DualConAddVert add_vert_func,
               DualConAddQuad add_quad_func,
               DualConFlags flags,
               DualConMode dualcon_mode,
               int depth,
               float threshold,
               float sharpness)
    : root(nullptr),
      reader(mr),
      cubes(nullptr),
      maxDepth(depth),
      use_flood_fill(flags & DUALCON_FLOOD_FILL),
      thresh(threshold),
      use_manifold(false),
      hermite_num(sharpness),
      mode(dualcon_mode),
      alloc_output(alloc_output_func),
      add_vert(add_vert_func),
      add_quad(add_quad_func),
      output_mesh(nullptr)
{
  range = reader->getBoundingBox(origin);
}

Octree::~Octree() = default;

/* From http://eigen.tuxfamily.org/bz/show_bug.cgi?id=257 */
static void pseudo_inverse(const Eigen::Matrix3f &a, Eigen::Matrix3f &result, float tolerance)
{
  const int Options = Eigen::ComputeFullU | Eigen::ComputeFullV;
  Eigen::JacobiSVD<Eigen::Matrix3f, Options> svd = a.jacobiSvd<Options>();

  result = svd.matrixV() *
           Eigen::Vector3f((svd.singularValues().array().abs() > tolerance)
                               .select(svd.singularValues().array().inverse(), 0))
               .asDiagonal() *
           svd.matrixU().adjoint();
}

/* `Host.least_squares` in `octree.blood`. */
static void least_squares(const float half_a[6],
                          const float b[3],
                          const float middle[3],
                          float r_result[3])
{
  Eigen::Matrix3f A, pinv;
  A << half_a[0], half_a[1], half_a[2], half_a[1], half_a[3], half_a[4], half_a[2], half_a[4],
      half_a[5];
  pseudo_inverse(A, pinv, 0.1f);

  Eigen::Vector3f b2(b), mp(middle), result;
  b2 = b2 + A * -mp;
  result = pinv * b2 + mp;

  for (int i = 0; i < 3; i++) {
    r_result[i] = result(i);
  }
}

namespace {
struct Output {
  DualConAllocOutput alloc;
  DualConAddVert add_vert;
  DualConAddQuad add_quad;
  void *mesh = nullptr;
};
}  // namespace

/* `Host.output` in `octree.blood`. `userdata` is an `Output`. */
static void write_output(uint64_t userdata,
                         const float (*vertices)[3],
                         size_t vertices_num,
                         const int32_t (*quads)[4],
                         size_t quads_num,
                         int32_t quad_count)
{
  Output &output = *reinterpret_cast<Output *>(userdata);
  output.mesh = output.alloc(int(vertices_num), quad_count);
  for (size_t i = 0; i < vertices_num; i++) {
    output.add_vert(output.mesh, vertices[i]);
  }
  for (size_t i = 0; i < quads_num; i++) {
    output.add_quad(output.mesh, quads[i]);
  }
}

void Octree::scanConvert()
{
  std::vector<blender_dualcon_Triangle> triangles;
  triangles.reserve(size_t(std::max(reader->getNumTriangles(), 0)));
  while (Triangle *triangle = reader->getNextTriangle()) {
    blender_dualcon_Triangle t = {};
    for (int i = 0; i < 9; i++) {
      t.v[i] = triangle->vt[i / 3][i % 3];
    }
    triangles.push_back(t);
    delete triangle;
  }

  blender_dualcon_Settings settings = {};
  std::copy_n(origin, 3, settings.origin);
  settings.range = range;
  settings.mode = mode;
  settings.depth = maxDepth;
  settings.remove_small = use_flood_fill != 0;
  settings.threshold = thresh;
  settings.hermite = hermite_num;

  Output output{alloc_output, add_vert, add_quad};
  bld_dualcon_remesh(&settings,
                     triangles.data(),
                     triangles.size(),
                     uint64_t(least_squares),
                     uint64_t(write_output),
                     uint64_t(&output));
  if (output.mesh == nullptr) {
    output.mesh = alloc_output(0, 0);
  }
  output_mesh = output.mesh;
}
