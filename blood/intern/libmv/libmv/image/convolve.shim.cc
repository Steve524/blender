// Copyright (c) 2007, 2008 libmv authors.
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

// C++ side of `convolve.blood`.
//
// This makes its own versions of the loops, and includes the upstream file for
// the rest. Upstream also does the filters when the input is the output.

#include "libmv/image/convolve.h"

#include <functional>

#include "libmv/image/image.h"

namespace libmv {

template <bool vertical>
void Convolve(const Array3Df& in,
              const Vec& kernel,
              Array3Df* out_pointer,
              int plane);
template <>
void Convolve<false>(const Array3Df&, const Vec&, Array3Df*, int);
template <>
void Convolve<true>(const Array3Df&, const Vec&, Array3Df*, int);

void UpstreamBoxFilterHorizontal(const Array3Df& in,
                                 int window_size,
                                 Array3Df* out_pointer);
void UpstreamBoxFilterVertical(const Array3Df& in,
                               int window_size,
                               Array3Df* out_pointer);
void UpstreamBoxFilter(const Array3Df& in, int box_width, Array3Df* out);
void UpstreamLaplaceFilter(unsigned char* src,
                           unsigned char* dst,
                           int width,
                           int height,
                           int strength);

}  // namespace libmv

#define BoxFilterHorizontal UpstreamBoxFilterHorizontal
#define BoxFilterVertical UpstreamBoxFilterVertical
#define BoxFilter UpstreamBoxFilter
#define LaplaceFilter UpstreamLaplaceFilter
#include "libmv/image/convolve.cc"
#undef BoxFilterHorizontal
#undef BoxFilterVertical
#undef BoxFilter
#undef LaplaceFilter

#include "blender_blood.h"

namespace libmv {

namespace {

template <typename T>
bool Overlaps(const T* a, const T* b, size_t size) {
  const std::less<const T*> less;
  return less(a, b + size) && less(b, a + size);
}

void BloodConvolve(const Array3Df& in,
                   const Vec& kernel,
                   Array3Df* out_pointer,
                   int plane,
                   bool vertical) {
  Array3Df& out = *out_pointer;
  if (plane == -1) {
    out.ResizeLike(in);
    plane = 0;
  }

  assert(kernel.size() % 2 == 1);
  assert(&in != out_pointer);

  bld_libmv_convolve(in.Data(),
                     size_t(in.Size()),
                     in.Depth(),
                     in.Width(),
                     kernel.data(),
                     size_t(kernel.size()),
                     vertical,
                     out.Data(),
                     size_t(out.Size()),
                     out.Depth(),
                     plane);
}

}  // namespace

template <>
void Convolve<false>(const Array3Df& in,
                     const Vec& kernel,
                     Array3Df* out_pointer,
                     int plane) {
  BloodConvolve(in, kernel, out_pointer, plane, false);
}

template <>
void Convolve<true>(const Array3Df& in,
                    const Vec& kernel,
                    Array3Df* out_pointer,
                    int plane) {
  BloodConvolve(in, kernel, out_pointer, plane, true);
}

void BoxFilterHorizontal(const Array3Df& in,
                         int window_size,
                         Array3Df* out_pointer) {
  Array3Df& out = *out_pointer;
  out.ResizeLike(in);
  if (Overlaps(in.Data(), out.Data(), size_t(in.Size()))) {
    UpstreamBoxFilterHorizontal(in, window_size, out_pointer);
    return;
  }
  bld_libmv_box_filter_horizontal(in.Data(),
                                  size_t(in.Size()),
                                  in.Depth(),
                                  in.Width(),
                                  (window_size - 1) / 2,
                                  out.Data(),
                                  size_t(out.Size()));
}

void BoxFilterVertical(const Array3Df& in,
                       int window_size,
                       Array3Df* out_pointer) {
  Array3Df& out = *out_pointer;
  out.ResizeLike(in);
  if (Overlaps(in.Data(), out.Data(), size_t(in.Size()))) {
    UpstreamBoxFilterVertical(in, window_size, out_pointer);
    return;
  }
  bld_libmv_box_filter_vertical(in.Data(),
                                size_t(in.Size()),
                                in.Depth(),
                                in.Width(),
                                (window_size - 1) / 2,
                                out.Data(),
                                size_t(out.Size()));
}

void BoxFilter(const Array3Df& in, int box_width, Array3Df* out) {
  Array3Df tmp;
  BoxFilterHorizontal(in, box_width, &tmp);
  BoxFilterVertical(tmp, box_width, out);
}

void LaplaceFilter(unsigned char* src,
                   unsigned char* dst,
                   int width,
                   int height,
                   int strength) {
  const size_t size = size_t(width) * size_t(height);
  if (Overlaps(src, dst, size)) {
    UpstreamLaplaceFilter(src, dst, width, height, strength);
    return;
  }
  bld_libmv_laplace_filter(src, size, dst, size, width, strength);
}

}  // namespace libmv
