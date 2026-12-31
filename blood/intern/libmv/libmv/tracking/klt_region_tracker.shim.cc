// Copyright (c) 2007, 2008, 2009, 2011 libmv authors.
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

// C++ side of `klt_region_tracker.blood`.

#include "libmv/tracking/klt_region_tracker.h"

#include "libmv/image/convolve.h"
#include "libmv/image/image.h"
#include "libmv/logging/logging.h"

#include "blender_blood.h"

namespace libmv {

static blender_libmv_sample_MvImage to_blood(const FloatImage& image) {
  return {image.Width(), image.Height(), image.Depth()};
}

static bool RegionIsInBounds(const FloatImage& image1,
                             double x,
                             double y,
                             int half_window_size) {
  // Check the minimum coordinates.
  int min_x = floor(x) - half_window_size - 1;
  int min_y = floor(y) - half_window_size - 1;
  if (min_x < 0.0 || min_y < 0.0) {
    return false;
  }

  // Check the maximum coordinates.
  int max_x = ceil(x) + half_window_size + 1;
  int max_y = ceil(y) + half_window_size + 1;
  if (max_x > image1.cols() || max_y > image1.rows()) {
    return false;
  }

  // Ok, we're good.
  return true;
}

bool KltRegionTracker::Track(const FloatImage& image1,
                             const FloatImage& image2,
                             double x1,
                             double y1,
                             double* x2,
                             double* y2) const {
  if (!RegionIsInBounds(image1, x1, y1, half_window_size)) {
    LG << "Fell out of image1's window with x1=" << x1 << ", y1=" << y1
       << ", hw=" << half_window_size << ".";
    return false;
  }

  Array3Df image_and_gradient1;
  Array3Df image_and_gradient2;
  BlurredImageAndDerivativesChannels(image1, sigma, &image_and_gradient1);
  BlurredImageAndDerivativesChannels(image2, sigma, &image_and_gradient2);

  blender_libmv_klt_KltSettings settings = {};
  settings.half_window_size = half_window_size;
  settings.max_iterations = max_iterations;
  settings.min_determinant = min_determinant;
  settings.min_update_squared_distance = min_update_squared_distance;
  const blender_libmv_sample_MvImage size1 = to_blood(image_and_gradient1);
  const blender_libmv_sample_MvImage size2 = to_blood(image_and_gradient2);
  const double from[2] = {x1, y1};
  double to[2] = {*x2, *y2};
  const int result = bld_libmv_klt_track(&settings,
                                         &size1,
                                         image_and_gradient1.Data(),
                                         size_t(image_and_gradient1.Size()),
                                         &size2,
                                         image_and_gradient2.Data(),
                                         size_t(image_and_gradient2.Size()),
                                         from,
                                         2,
                                         to,
                                         2);
  *x2 = to[0];
  *y2 = to[1];

  switch (result) {
    case 0: LG << "Successful track."; return true;
    case 1:
      LG << "Fell out of image2's window with x2=" << *x2 << ", y2=" << *y2
         << ", hw=" << half_window_size << ".";
      return false;
    case 2:
      // The determinant, which indicates the trackiness of the point, is too
      // small, so fail out.
      LG << "Determinant is too small; failing tracking.";
      return false;
  }
  LG << "Too many iterations; max is set to " << max_iterations << ".";
  return false;
}

}  // namespace libmv
