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
//
// Only the Harris detector is in Blood. So this includes the upstream file as it
// is, and uses that for the others.

#include "libmv/simple_pipeline/detect.h"

namespace libmv {

void UpstreamDetect(const FloatImage& image,
                    const DetectOptions& options,
                    vector<Feature>* detected_features);

}  // namespace libmv

#define Detect UpstreamDetect
#include "libmv/simple_pipeline/detect.cc"
#undef Detect

#include "blender_blood.h"

namespace libmv {

namespace {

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
void BloodFilterFeaturesByDistance(const vector<Feature>& all_features,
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

void MultiplyImages(const FloatImage& a, const FloatImage& b, FloatImage* c) {
  c->ResizeLike(a);
  bld_libmv_multiply(a.Data(),
                     size_t(a.Size()),
                     b.Data(),
                     size_t(b.Size()),
                     c->Data(),
                     size_t(c->Size()));
}

void BloodDetectHarris(const FloatImage& grayscale_image,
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

  BloodFilterFeaturesByDistance(all_features, min_distance, detected_features);
}

}  // namespace

void Detect(const FloatImage& image,
            const DetectOptions& options,
            vector<Feature>* detected_features) {
  if (options.type != DetectOptions::HARRIS) {
    UpstreamDetect(image, options, detected_features);
    return;
  }
  if (image.Depth() == 1) {
    BloodDetectHarris(image, options, detected_features);
    return;
  }
  // Any channels after the first three are ignored.
  assert(image.Depth() >= 3);
  FloatImage grayscale_image(image.Height(), image.Width());
  bld_libmv_rgb_to_gray(image.Data(),
                        size_t(image.Size()),
                        image.Depth(),
                        grayscale_image.Data(),
                        size_t(grayscale_image.Size()));
  BloodDetectHarris(grayscale_image, options, detected_features);
}

}  // namespace libmv
