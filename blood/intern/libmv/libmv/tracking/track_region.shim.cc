// Copyright (c) 2012 libmv authors.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
// sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

// C++ side of `track_region.blood`.
//
// Most of the tracker is the solver, which stays in C++. So this makes its own
// versions of two functions first, and then includes the upstream file as it is.

#include "libmv/tracking/track_region.h"

#include <functional>

namespace libmv {
namespace {

struct TranslationWarp;
struct TranslationScaleWarp;
struct TranslationRotationWarp;
struct TranslationRotationScaleWarp;
struct AffineWarp;
struct HomographyWarp;

template <typename Warp>
bool BruteTranslationOnlyInitialize(const FloatImage& image1,
                                    const FloatImage* image1_mask,
                                    const FloatImage& image2,
                                    const int num_extra_points,
                                    const bool use_normalized_intensities,
                                    const double* x1,
                                    const double* y1,
                                    double* x2,
                                    double* y2);

#define BLOOD_FOR_EACH_WARP(DO)                                                \
  DO(TranslationWarp)                                                          \
  DO(TranslationScaleWarp)                                                     \
  DO(TranslationRotationWarp)                                                  \
  DO(TranslationRotationScaleWarp)                                             \
  DO(AffineWarp)                                                               \
  DO(HomographyWarp)

#define BLOOD_DECLARE(Warp)                                                    \
  template <>                                                                  \
  bool BruteTranslationOnlyInitialize<Warp>(const FloatImage&,                 \
                                            const FloatImage*,                 \
                                            const FloatImage&,                 \
                                            const int,                         \
                                            const bool,                        \
                                            const double*,                     \
                                            const double*,                     \
                                            double*,                           \
                                            double*);
BLOOD_FOR_EACH_WARP(BLOOD_DECLARE)
#undef BLOOD_DECLARE

}  // namespace

// Only used when the patch shares memory with the image or the mask.
bool UpstreamSamplePlanarPatch(const FloatImage& image,
                               const double* xs,
                               const double* ys,
                               int num_samples_x,
                               int num_samples_y,
                               FloatImage* mask,
                               FloatImage* patch,
                               double* warped_position_x,
                               double* warped_position_y);

}  // namespace libmv

#define SamplePlanarPatch UpstreamSamplePlanarPatch
#include "libmv/tracking/track_region.cc"
#undef SamplePlanarPatch

#include "blender_blood.h"

namespace libmv {
namespace {

template <typename Warp>
bool BloodBruteTranslationOnlyInitialize(const FloatImage& image1,
                                         const FloatImage* image1_mask,
                                         const FloatImage& image2,
                                         const int num_extra_points,
                                         const bool use_normalized_intensities,
                                         const double* x1,
                                         const double* y1,
                                         double* x2,
                                         double* y2) {
  // Create the pattern to match in the space of image2, assuming our inital
  // guess isn't too far from the template in image1. If there is no image1
  // mask, then the resulting mask is binary.
  FloatArray pattern;
  FloatArray mask;
  int origin_x = -1, origin_y = -1;
  CreateBrutePattern<Warp>(x1,
                           y1,
                           x2,
                           y2,
                           image1,
                           image1_mask,
                           &pattern,
                           &mask,
                           &origin_x,
                           &origin_y);

  // For normalization, premultiply the pattern by the inverse pattern mean.
  double mask_sum = 1.0;
  if (use_normalized_intensities) {
    mask_sum = mask.sum();
    double inverse_pattern_mean = mask_sum / ((mask * pattern).sum());
    pattern *= inverse_pattern_mean;
  }

  blender_libmv_track_region_RegionSearch search = {};
  search.width = int(pattern.cols());
  search.height = int(pattern.rows());
  search.image_width = image2.Width();
  search.image_height = image2.Height();
  search.normalize = use_normalized_intensities;
  search.mask_sum = mask_sum;
  int best[2] = {-1, -1};
  if (!bld_libmv_track_region_search(&search,
                                     pattern.data(),
                                     size_t(pattern.size()),
                                     mask.data(),
                                     size_t(mask.size()),
                                     image2.Data(),
                                     size_t(image2.Size()),
                                     best,
                                     2)) {
    return false;
  }

  LG << "Brute force translation found a shift. "
     << "best_c: " << best[0] << ", best_r: " << best[1] << ", "
     << "origin_x: " << origin_x << ", origin_y: " << origin_y << ".";

  // Apply the shift.
  for (int i = 0; i < 4 + num_extra_points; ++i) {
    x2[i] += best[0] - origin_x;
    y2[i] += best[1] - origin_y;
  }
  return true;
}

#define BLOOD_DEFINE(Warp)                                                     \
  template <>                                                                  \
  bool BruteTranslationOnlyInitialize<Warp>(                                   \
      const FloatImage& image1,                                                \
      const FloatImage* image1_mask,                                           \
      const FloatImage& image2,                                                \
      const int num_extra_points,                                              \
      const bool use_normalized_intensities,                                   \
      const double* x1,                                                        \
      const double* y1,                                                        \
      double* x2,                                                              \
      double* y2) {                                                            \
    return BloodBruteTranslationOnlyInitialize<Warp>(                          \
        image1,                                                                \
        image1_mask,                                                           \
        image2,                                                                \
        num_extra_points,                                                      \
        use_normalized_intensities,                                            \
        x1,                                                                    \
        y1,                                                                    \
        x2,                                                                    \
        y2);                                                                   \
  }
BLOOD_FOR_EACH_WARP(BLOOD_DEFINE)
#undef BLOOD_DEFINE
#undef BLOOD_FOR_EACH_WARP

blender_libmv_sample_MvImage to_blood(const FloatImage& image) {
  return {image.Width(), image.Height(), image.Depth()};
}

bool Overlaps(const FloatImage& a, const FloatImage& b) {
  const std::less<const float*> less;
  return less(a.Data(), b.Data() + b.Size()) &&
         less(b.Data(), a.Data() + a.Size());
}

}  // namespace

bool SamplePlanarPatch(const FloatImage& image,
                       const double* xs,
                       const double* ys,
                       int num_samples_x,
                       int num_samples_y,
                       FloatImage* mask,
                       FloatImage* patch,
                       double* warped_position_x,
                       double* warped_position_y) {
  const auto use_upstream = [&]() {
    return UpstreamSamplePlanarPatch(image,
                                     xs,
                                     ys,
                                     num_samples_x,
                                     num_samples_y,
                                     mask,
                                     patch,
                                     warped_position_x,
                                     warped_position_y);
  };
  if (patch == &image) {
    // Resizing the patch would change the image before upstream checks it.
    return use_upstream();
  }

  // Bail early if the points are outside the image.
  if (!AllInBounds(image, xs, ys)) {
    LG << "Can't sample patch: out of bounds.";
    return false;
  }

  // Make the patch have the appropriate size, and match the depth of image.
  patch->Resize(num_samples_y, num_samples_x, image.Depth());
  if (Overlaps(*patch, image) || (mask && Overlaps(*patch, *mask))) {
    return use_upstream();
  }

  // Compute the warp from rectangular coordinates.
  const Mat3 canonical_homography =
      ComputeCanonicalHomography(xs, ys, num_samples_x, num_samples_y);
  double warp[9];
  for (int i = 0; i < 9; ++i) {
    warp[i] = canonical_homography(i / 3, i % 3);
  }

  const blender_libmv_sample_MvImage size = to_blood(image);
  const blender_libmv_sample_MvImage mask_size = to_blood(mask ? *mask : image);
  bld_libmv_sample_patch(&size,
                         image.Data(),
                         size_t(image.Size()),
                         &mask_size,
                         mask ? mask->Data() : nullptr,
                         mask ? size_t(mask->Size()) : 0,
                         warp,
                         9,
                         num_samples_x,
                         patch->Data(),
                         size_t(patch->Size()));

  Vec3 warped_position = canonical_homography.inverse() * Vec3(xs[4], ys[4], 1);
  warped_position /= warped_position(2);

  *warped_position_x = warped_position(0);
  *warped_position_y = warped_position(1);

  return true;
}

}  // namespace libmv
