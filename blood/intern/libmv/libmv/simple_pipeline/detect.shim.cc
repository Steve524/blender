/****************************************************************************
**
** Copyright (c) 2011 libmv authors.
**
** Permission is hereby granted, free of charge, to any person obtaining a copy
** of this software and associated documentation files (the "Software"), to
** deal in the Software without restriction, including without limitation the
** rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
** sell copies of the Software, and to permit persons to whom the Software is
** furnished to do so, subject to the following conditions:
**
** The above copyright notice and this permission notice shall be included in
** all copies or substantial portions of the Software.
**
** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
** IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
** FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
** AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
** LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
** FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
** IN THE SOFTWARE.
**
****************************************************************************/

// C++ side of `detect.blood`.

#include "libmv/simple_pipeline/detect.h"

#include <queue>

#include "libmv/image/array_nd.h"
#include "libmv/image/convolve.h"
#include "libmv/logging/logging.h"

#include "blender_blood.h"

namespace libmv {

namespace {

// Default value for FAST minimal trackness in the DetectOptions structure.
// TODO(sergey): Think of a better default value here.
int kDefaultFastMinTrackness = 128;

// Default value for Harris threshold in the DetectOptions structure.
// TODO(sergey): Think of a better default value here.
double kDefaultHarrisThreshold = 1e-5;

class FeatureComparison {
 public:
  bool operator()(const Feature& left, const Feature& right) const {
    return right.score > left.score;
  }
};

using BloodFeature = blender_libmv_detect_MvFeature;
static_assert(sizeof(BloodFeature) == sizeof(Feature), "");

// Called by Blood with the features it found.
void StoreFeatures(uint64_t userdata,
                   const BloodFeature* features,
                   size_t num_features) {
  vector<Feature>& result = *reinterpret_cast<vector<Feature>*>(userdata);
  for (size_t i = 0; i < num_features; ++i) {
    const BloodFeature& f = features[i];
    result.push_back(Feature(f.x, f.y, f.score, f.size));
  }
}

// Filter the features so there are no features closer than
// minimal distance to each other.
void FilterFeaturesByDistance(const vector<Feature>& all_features,
                              int min_distance,
                              vector<Feature>* detected_features) {
  // Use priority queue to sort the features by their score.
  std::priority_queue<Feature, std::vector<Feature>, FeatureComparison>
      priority_features;
  for (int i = 0; i < all_features.size(); i++) {
    priority_features.push(all_features.at(i));
  }
  std::vector<BloodFeature> sorted;
  sorted.reserve(all_features.size());
  while (!priority_features.empty()) {
    const Feature& f = priority_features.top();
    sorted.push_back({f.x, f.y, f.score, f.size});
    priority_features.pop();
  }

  const int num_before = int(detected_features->size());
  std::vector<BloodFeature> kept(num_before + sorted.size(), BloodFeature{});
  for (int i = 0; i < num_before; i++) {
    const Feature& f = detected_features->at(i);
    kept[i] = {f.x, f.y, f.score, f.size};
  }
  const int num_kept = bld_libmv_filter_by_distance(sorted.data(),
                                                    sorted.size(),
                                                    min_distance,
                                                    kept.data(),
                                                    kept.size(),
                                                    num_before);
  StoreFeatures(uint64_t(detected_features),
                kept.data() + num_before,
                size_t(num_kept - num_before));
}

void DetectFAST(const FloatImage& grayscale_image,
                const DetectOptions& options,
                vector<Feature>* detected_features) {
  (void)grayscale_image;    // Ignored.
  (void)options;            // Ignored.
  (void)detected_features;  // Ignored.
  LOG(FATAL) << "FAST detector is disabled in this build.";
}

void DetectMORAVEC(const FloatImage& grayscale_image,
                   const DetectOptions& options,
                   vector<Feature>* detected_features) {
  blender_libmv_detect_MoravecSettings settings = {};
  settings.width = grayscale_image.Width();
  settings.min_distance = options.min_distance;
  settings.margin = options.margin;
  settings.max_count = options.moravec_max_count;
  bld_libmv_moravec(grayscale_image.Data(),
                    size_t(grayscale_image.Size()),
                    &settings,
                    options.moravec_pattern,
                    options.moravec_pattern ? 16 * 16 : 0,
                    uint64_t(StoreFeatures),
                    uint64_t(detected_features));
}

void MultiplyImages(const FloatImage& a, const FloatImage& b, FloatImage* c) {
  c->ResizeLike(a);
  bld_libmv_multiply(a.Data(),
                     size_t(a.Size()),
                     b.Data(),
                     size_t(b.Size()),
                     c->Data(),
                     size_t(c->Size()));
}

void DetectHarris(const FloatImage& grayscale_image,
                  const DetectOptions& options,
                  vector<Feature>* detected_features) {
  const double sigma = 0.9;

  const int min_distance = options.min_distance;
  const int margin = options.margin;
  const double threshold = options.harris_threshold;

  FloatImage gradient_x, gradient_y;
  ImageDerivatives(grayscale_image, sigma, &gradient_x, &gradient_y);

  FloatImage gradient_xx, gradient_yy, gradient_xy;
  MultiplyImages(gradient_x, gradient_x, &gradient_xx);
  MultiplyImages(gradient_y, gradient_y, &gradient_yy);
  MultiplyImages(gradient_x, gradient_y, &gradient_xy);

  FloatImage gradient_xx_blurred, gradient_yy_blurred, gradient_xy_blurred;
  ConvolveGaussian(gradient_xx, sigma, &gradient_xx_blurred);
  ConvolveGaussian(gradient_yy, sigma, &gradient_yy_blurred);
  ConvolveGaussian(gradient_xy, sigma, &gradient_xy_blurred);

  vector<Feature> all_features;
  bld_libmv_harris(gradient_xx_blurred.Data(),
                   size_t(gradient_xx_blurred.Size()),
                   gradient_yy_blurred.Data(),
                   size_t(gradient_yy_blurred.Size()),
                   gradient_xy_blurred.Data(),
                   size_t(gradient_xy_blurred.Size()),
                   gradient_xx_blurred.Width(),
                   margin,
                   threshold,
                   uint64_t(StoreFeatures),
                   uint64_t(&all_features));

  FilterFeaturesByDistance(all_features, min_distance, detected_features);
}

}  // namespace

DetectOptions::DetectOptions()
    : type(DetectOptions::HARRIS),
      margin(0),
      min_distance(120),
      fast_min_trackness(kDefaultFastMinTrackness),
      moravec_max_count(0),
      moravec_pattern(NULL),
      harris_threshold(kDefaultHarrisThreshold) {
}

void Detect(const FloatImage& image,
            const DetectOptions& options,
            vector<Feature>* detected_features) {
  // Currently all the detectors requires image to be grayscale.
  // Do it here to avoid code duplication.
  FloatImage grayscale_image;
  if (image.Depth() != 1) {
    // Any channels after the first three are ignored.
    assert(image.Depth() >= 3);
    grayscale_image.Resize(image.Height(), image.Width());
    bld_libmv_rgb_to_gray(image.Data(),
                          size_t(image.Size()),
                          image.Depth(),
                          grayscale_image.Data(),
                          size_t(grayscale_image.Size()));
  } else {
    // TODO(sergey): Find a way to avoid such image duplication/
    grayscale_image = image;
  }

  if (options.type == DetectOptions::FAST) {
    DetectFAST(grayscale_image, options, detected_features);
  } else if (options.type == DetectOptions::MORAVEC) {
    DetectMORAVEC(grayscale_image, options, detected_features);
  } else if (options.type == DetectOptions::HARRIS) {
    DetectHarris(grayscale_image, options, detected_features);
  } else {
    LOG(FATAL) << "Unknown detector has been passed to featur detection";
  }
}

std::ostream& operator<<(std::ostream& os, const Feature& feature) {
  os << "x: " << feature.x << ", y: " << feature.y;
  os << ", score: " << feature.score;
  os << ", size: " << feature.size;
  return os;
}

}  // namespace libmv
