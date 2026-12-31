/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `sequencer_scopes.blood`: color management and threads. */

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"

#include "sequencer_scopes.hh"

#include "blender_blood.h"

namespace blender::ed::vse {

SeqScopes::~SeqScopes()
{
  cleanup();
}

void SeqScopes::cleanup()
{
  histogram.data.reinitialize(0);
  last_ibuf = nullptr;
  last_timeline_frame = 0;
}

void ScopeHistogram::calc_from_ibuf(const ImBuf *ibuf,
                                    const ColorManagedViewSettings &view_settings,
                                    const ColorManagedDisplaySettings &display_settings)
{
  /* Use scope space so that the histogram matches the waveform/parade encoding,
   * with proper HDR and wide gamut handling. */
  std::optional<ColormanageProcessor> cm_processor =
      ColormanageProcessor::display_processor_for_imbuf(
          ibuf, &view_settings, &display_settings, DISPLAY_SPACE_SCOPE);

  /* Calculate histogram of input image with parallel reduction:
   * process in chunks, and merge their histograms. */
  Array<uint3> counts(NUM_BINS, uint3(0));
  data = threading::parallel_reduce(
      IndexRange(IMB_get_pixel_count(ibuf)),
      16 * 1024,
      counts,
      [&](const IndexRange range, const Array<uint3> &init) {
        Array<uint3> res = init;

        uint32_t *bins = &res.data()->x;
        const int64_t bins_num = res.size() * 3;
        const int64_t start = range.first() * 4;
        const int64_t size = range.size() * 4;
        const float *src_float = ibuf->float_data();
        const uchar *src_byte = ibuf->byte_data();

        if (!cm_processor) {
          if (src_float) {
            bld_sequencer_scopes_count_premul(src_float + start, size, bins, bins_num);
          }
          else {
            bld_sequencer_scopes_count_bytes(src_byte + start, size, bins, bins_num);
          }
          return res;
        }

        Array<float> pixels(size, NoInitialization());
        if (src_float) {
          bld_sequencer_scopes_premul_to_straight(src_float + start, size, pixels.data(), size);
        }
        else {
          bld_sequencer_scopes_bytes_to_floats(src_byte + start, size, pixels.data(), size);
        }
        cm_processor->apply(pixels.data(), range.size(), 1, 4, false);
        bld_sequencer_scopes_count(pixels.data(), size, bins, bins_num);
        return res;
      },
      /* Merge histograms computed per-thread. */
      [&](const Array<uint3> &a, const Array<uint3> &b) {
        BLI_assert(a.size() == b.size());
        Array<uint3> res(a.size());
        for (int i = 0; i < a.size(); i++) {
          res[i] = a[i] + b[i];
        }
        return res;
      });

  bld_sequencer_scopes_largest(&data.data()->x, data.size() * 3, &max_value.x, 3);
}

}  // namespace blender::ed::vse
