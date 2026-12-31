/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `camera_intrinsics.blood`.
 *
 * The loops that warp images are templates in a header, and others can use those too. So the
 * versions here are only for types that no other file has: the two functions for the directions,
 * which the header has in an unnamed namespace, and the pixel types below. The C functions in
 * `camera_intrinsics.cc` get those pixel types, and the rest of that file is used as it is. */

#include <vector>

#include "intern/camera_intrinsics.h"
#include "intern/utildefines.h"
#include "libmv/simple_pipeline/camera_intrinsics.h"
#include "libmv/threading/parallel_for.h"

#include "blender_blood.h"

namespace libmv {
namespace internal {

namespace {

using BloodOffset = blender_libmv_warp_WarpOffset;

/* Only names for the templates. The pixels are always read and written as what they are. */
struct BloodByte;
struct BloodFloat;

const BloodByte* blood_pixels(const unsigned char* pixels)
{
  return reinterpret_cast<const BloodByte*>(pixels);
}
BloodByte* blood_pixels(unsigned char* pixels)
{
  return reinterpret_cast<BloodByte*>(pixels);
}
const BloodFloat* blood_pixels(const float* pixels)
{
  return reinterpret_cast<const BloodFloat*>(pixels);
}
BloodFloat* blood_pixels(float* pixels)
{
  return reinterpret_cast<BloodFloat*>(pixels);
}

blender_libmv_warp_WarpImage to_blood(const CameraIntrinsics& intrinsics,
                                      int width,
                                      int height,
                                      double overscan)
{
  blender_libmv_warp_WarpImage image = {};
  image.width = width;
  image.height = height;
  image.camera_width = intrinsics.image_width();
  image.camera_height = intrinsics.image_height();
  image.overscan = overscan;
  return image;
}

/* Returns false for models without a formula. */
bool to_blood(const CameraIntrinsics& intrinsics, blender_libmv_warp_WarpCamera& camera)
{
  camera = {};
  camera.model = int(intrinsics.GetDistortionModelType());
  camera.focal_x = intrinsics.focal_length_x();
  camera.focal_y = intrinsics.focal_length_y();
  camera.center_x = intrinsics.principal_point_x();
  camera.center_y = intrinsics.principal_point_y();
  static_assert(DISTORTION_MODEL_POLYNOMIAL == 0 && DISTORTION_MODEL_DIVISION == 1 &&
                    DISTORTION_MODEL_BROWN == 3,
                "");
  switch (intrinsics.GetDistortionModelType()) {
    case DISTORTION_MODEL_POLYNOMIAL: {
      const auto& model = static_cast<const PolynomialCameraIntrinsics&>(intrinsics);
      camera.k1 = model.k1();
      camera.k2 = model.k2();
      camera.k3 = model.k3();
      camera.p1 = model.p1();
      camera.p2 = model.p2();
      return true;
    }
    case DISTORTION_MODEL_DIVISION: {
      const auto& model = static_cast<const DivisionCameraIntrinsics&>(intrinsics);
      camera.k1 = model.k1();
      camera.k2 = model.k2();
      return true;
    }
    case DISTORTION_MODEL_BROWN: {
      const auto& model = static_cast<const BrownCameraIntrinsics&>(intrinsics);
      camera.k1 = model.k1();
      camera.k2 = model.k2();
      camera.k3 = model.k3();
      camera.k4 = model.k4();
      camera.p1 = model.p1();
      camera.p2 = model.p2();
      return true;
    }
    case DISTORTION_MODEL_NUKE:
      return false;
  }
  return false;
}

/* For directions that need a solver, which is in C++. */
template<typename WarpFunction>
void compute_solved(const CameraIntrinsics& intrinsics,
                    const blender_libmv_warp_WarpImage& image,
                    BloodOffset* offsets)
{
  parallel_for(0, image.height, [&](const int y) {
    std::vector<double> points(size_t(image.width) * 2);
    double(*row)[2] = reinterpret_cast<double(*)[2]>(points.data());
    bld_libmv_warp_camera_row(&image, y, row, size_t(image.width));
    for (int x = 0; x < image.width; x++) {
      double warp_x, warp_y;
      WarpFunction(intrinsics, row[x][0], row[x][1], &warp_x, &warp_y);
      row[x][0] = warp_x;
      row[x][1] = warp_y;
    }
    bld_libmv_warp_solved_row(&image,
                              y,
                              row,
                              size_t(image.width),
                              offsets + size_t(y) * image.width,
                              size_t(image.width));
  });
}

}  // namespace

template<>
void LookupWarpGrid::Compute<InvertIntrinsicsFunction>(const CameraIntrinsics& intrinsics,
                                                       int width,
                                                       int height,
                                                       double overscan)
{
  static_assert(sizeof(Offset) == sizeof(BloodOffset), "");
  compute_solved<InvertIntrinsicsFunction>(intrinsics,
                                           to_blood(intrinsics, width, height, overscan),
                                           reinterpret_cast<BloodOffset*>(offset_));
}

template<>
void LookupWarpGrid::Compute<ApplyIntrinsicsFunction>(const CameraIntrinsics& intrinsics,
                                                      int width,
                                                      int height,
                                                      double overscan)
{
  const blender_libmv_warp_WarpImage image = to_blood(intrinsics, width, height, overscan);
  BloodOffset* offsets = reinterpret_cast<BloodOffset*>(offset_);
  blender_libmv_warp_WarpCamera camera;
  if (!to_blood(intrinsics, camera)) {
    compute_solved<ApplyIntrinsicsFunction>(intrinsics, image, offsets);
    return;
  }
  parallel_for(0, height, [&](const int y) {
    bld_libmv_warp_undistort_row(
        &image, &camera, y, offsets + size_t(y) * width, size_t(width));
  });
}

template<>
void LookupWarpGrid::Apply(const BloodByte* input_buffer,
                           int width,
                           int height,
                           int channels,
                           BloodByte* output_buffer)
{
  const unsigned char* input = reinterpret_cast<const unsigned char*>(input_buffer);
  unsigned char* output = reinterpret_cast<unsigned char*>(output_buffer);
  const size_t row_size = size_t(width) * channels;
  parallel_for(0, height, [&](const int y) {
    bld_libmv_warp_bytes(input,
                         row_size * height,
                         width,
                         channels,
                         y,
                         reinterpret_cast<const BloodOffset*>(offset_) + size_t(y) * width,
                         size_t(width),
                         output + row_size * y,
                         row_size);
  });
}

template<>
void LookupWarpGrid::Apply(const BloodFloat* input_buffer,
                           int width,
                           int height,
                           int channels,
                           BloodFloat* output_buffer)
{
  const float* input = reinterpret_cast<const float*>(input_buffer);
  float* output = reinterpret_cast<float*>(output_buffer);
  const size_t row_size = size_t(width) * channels;
  parallel_for(0, height, [&](const int y) {
    bld_libmv_warp_floats(input,
                          row_size * height,
                          width,
                          channels,
                          y,
                          reinterpret_cast<const BloodOffset*>(offset_) + size_t(y) * width,
                          size_t(width),
                          output + row_size * y,
                          row_size);
  });
}

}  // namespace internal
}  // namespace libmv

#define UndistortBuffer(source, width, height, overscan, channels, destination) \
  UndistortBuffer(libmv::internal::blood_pixels(source), \
                  width, \
                  height, \
                  overscan, \
                  channels, \
                  libmv::internal::blood_pixels(destination))
#define DistortBuffer(source, width, height, overscan, channels, destination) \
  DistortBuffer(libmv::internal::blood_pixels(source), \
                width, \
                height, \
                overscan, \
                channels, \
                libmv::internal::blood_pixels(destination))
#include "intern/camera_intrinsics.cc"
#undef UndistortBuffer
#undef DistortBuffer
