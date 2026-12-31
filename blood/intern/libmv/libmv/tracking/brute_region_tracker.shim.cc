// Copyright (c) 2011 libmv authors.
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

// C++ side of `brute_region_tracker.blood`.

#include "libmv/tracking/brute_region_tracker.h"

#include "libmv/image/convolve.h"
#include "libmv/image/image.h"
#include "libmv/logging/logging.h"

#include "blender_blood.h"

namespace libmv {
namespace {

bool RegionIsInBounds(const FloatImage& image1,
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

static blender_libmv_sample_MvImage to_blood(const FloatImage& image) {
  return {image.Width(), image.Height(), image.Depth()};
}

}  // namespace

// TODO(keir): Compare the "sharpness" of the peak around the best pixel. It's
// probably worth plotting a few examples to see what the histogram of SAD
// values for every hypothesis looks like.
//
// TODO(keir): Priority queue for multiple hypothesis.
bool BruteRegionTracker::Track(const FloatImage& image1,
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
  BlurredImageAndDerivativesChannels(image1, 0.9, &image_and_gradient1);
  BlurredImageAndDerivativesChannels(image2, 0.9, &image_and_gradient2);

  // Try all possible locations inside the search area. Yes, everywhere.
  const blender_libmv_sample_MvImage size1 = to_blood(image_and_gradient1);
  const blender_libmv_sample_MvImage size2 = to_blood(image_and_gradient2);
  const double from[2] = {x1, y1};
  int best[2] = {-1, -1};
  CHECK(bld_libmv_brute_search(&size1,
                               image_and_gradient1.Data(),
                               size_t(image_and_gradient1.Size()),
                               &size2,
                               image_and_gradient2.Data(),
                               size_t(image_and_gradient2.Size()),
                               from,
                               2,
                               half_window_size,
                               best,
                               2));

  *x2 = best[0] + half_window_size;
  *y2 = best[1] + half_window_size;

  // Calculate the shift done by the fine tracker.
  double dx2 = *x2 - x1;
  double dy2 = *y2 - y1;
  double fine_shift = sqrt(dx2 * dx2 + dy2 * dy2);
  LG << "Brute shift: dx=" << dx2 << " dy=" << dy2 << ", d=" << fine_shift;

  if (minimum_correlation <= 0) {
    // No correlation checking requested; nothing else to do.
    LG << "No correlation checking; returning success.";
    return true;
  }

  // Compute the Pearson product-moment correlation coefficient to check
  // for sanity.
  const double to[2] = {*x2, *y2};
  double correlation =
      bld_libmv_brute_correlation(&size1,
                                  image_and_gradient1.Data(),
                                  size_t(image_and_gradient1.Size()),
                                  &size2,
                                  image_and_gradient2.Data(),
                                  size_t(image_and_gradient2.Size()),
                                  from,
                                  2,
                                  to,
                                  2,
                                  half_window_size);

  LG << "Final correlation: " << correlation;

  if (correlation < minimum_correlation) {
    LG << "Correlation " << correlation << " greater than "
       << minimum_correlation << "; bailing.";
    return false;
  }
  return true;
}

}  // namespace libmv
