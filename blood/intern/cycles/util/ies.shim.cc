/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `ies.blood`: reads the text. */

#include <algorithm>

#include "util/ies.h"
#include "util/math.h"
#include "util/string.h"

#include "blender_blood.h"

CCL_NAMESPACE_BEGIN

// NOTE: For some reason gcc-7.2 does not instantiate this version of the
// allocator here (used in IESTextParser). Works fine for gcc-6, gcc-7.3 and
// gcc-8.
//
// TODO(sergey): Get to the root of this issue, or confirm this is a compiler
// issue.
template class GuardedAllocator<char>;

bool IESFile::load(const string &ies)
{
  clear();
  if (!parse(ies) || !process()) {
    clear();
    return false;
  }
  return true;
}

void IESFile::clear()
{
  intensity.clear();
  v_angles.clear();
  h_angles.clear();
}

int IESFile::packed_size()
{
  if (!v_angles.empty() && !h_angles.empty()) {
    return 2 + h_angles.size() + v_angles.size() + h_angles.size() * v_angles.size();
  }
  return 0;
}

void IESFile::pack(float *data)
{
  if (!v_angles.empty() && !h_angles.empty()) {
    *(data++) = __int_as_float(h_angles.size());
    *(data++) = __int_as_float(v_angles.size());

    memcpy(data, h_angles.data(), h_angles.size() * sizeof(float));
    data += h_angles.size();
    memcpy(data, v_angles.data(), v_angles.size() * sizeof(float));
    data += v_angles.size();

    for (int h = 0; h < intensity.size(); h++) {
      memcpy(data, intensity[h].data(), v_angles.size() * sizeof(float));
      data += v_angles.size();
    }
  }
}

class IESTextParser {
 public:
  string text;
  char *data;
  bool error = false;

  IESTextParser(const string &str) : text(str)
  {
    std::replace(text.begin(), text.end(), ',', ' ');
    data = strstr(text.data(), "\nTILT=");
  }

  bool eof()
  {
    return (data == nullptr) || (data[0] == '\0');
  }

  bool has_error()
  {
    return error;
  }

  double get_double()
  {
    if (eof()) {
      error = true;
      return 0.0;
    }
    char *old_data = data;
    const double val = strtod(data, &data);
    if (data == old_data) {
      data = nullptr;
      error = true;
      return 0.0;
    }
    return val;
  }

  long get_long()
  {
    if (eof()) {
      error = true;
      return 0;
    }
    char *old_data = data;
    const long val = strtol(data, &data, 10);
    if (data == old_data) {
      data = nullptr;
      error = true;
      return 0;
    }
    return val;
  }
};

bool IESFile::parse(const string &ies)
{
  if (ies.empty()) {
    return false;
  }

  IESTextParser parser(ies);
  if (parser.eof()) {
    return false;
  }

  /* Handle the tilt data block. */
  if (strncmp(parser.data, "\nTILT=INCLUDE", 13) == 0) {
    parser.data += 13;
    parser.get_double();                    /* Lamp to Luminaire geometry */
    const int num_tilt = parser.get_long(); /* Amount of tilt angles and factors */
    /* Skip over angles and factors. */
    for (int i = 0; i < 2 * num_tilt; i++) {
      parser.get_double();
    }
  }
  else {
    /* Skip to next line. */
    parser.data = strstr(parser.data + 1, "\n");
  }

  if (parser.eof()) {
    return false;
  }
  parser.data++;

  parser.get_long();                          /* Number of lamps */
  parser.get_double();                        /* Lumens per lamp */
  double factor = parser.get_double();        /* Candela multiplier */
  const int v_angles_num = parser.get_long(); /* Number of vertical angles */
  const int h_angles_num = parser.get_long(); /* Number of horizontal angles */
  type = (IESType)parser.get_long();          /* Photometric type */

  if (type != TYPE_A && type != TYPE_B && type != TYPE_C) {
    return false;
  }

  parser.get_long();             /* Unit of the geometry data */
  parser.get_double();           /* Width */
  parser.get_double();           /* Length */
  parser.get_double();           /* Height */
  factor *= parser.get_double(); /* Ballast factor */
  factor *= parser.get_double(); /* Ballast-Lamp Photometric factor */
  parser.get_double();           /* Input Watts */

  /* Intensity values in IES files are specified in candela (lumen/sr), a
   * photometric quantity. Cycles expects radiometric quantities, though, which
   * requires a conversion. However, the Luminous efficacy (ratio of lumens per
   * Watt) depends on the spectral distribution of the light source since lumens
   * take human perception into account. Since this spectral distribution is not
   * known from the IES file, a typical one must be assumed. The D65 standard
   * illuminant has a Luminous efficacy of 177.83, which is used here to convert
   * to Watt/sr. A more advanced approach would be to add a Blackbody
   * Temperature input to the node and numerically integrate the Luminous
   * efficacy from the resulting spectral distribution. Also, the Watt/sr value
   * must be multiplied by 4*pi to get the Watt value that Cycles expects for
   * lamp strength. Therefore, the conversion here uses 4*pi/177.83 as a Candela
   * to Watt factor.
   */
  factor *= 0.0706650768394;

  v_angles.reserve(v_angles_num);
  for (int i = 0; i < v_angles_num; i++) {
    v_angles.push_back((float)parser.get_double());
  }

  h_angles.reserve(h_angles_num);
  for (int i = 0; i < h_angles_num; i++) {
    h_angles.push_back((float)parser.get_double());
  }

  intensity.resize(h_angles_num);
  for (int i = 0; i < h_angles_num; i++) {
    intensity[i].reserve(v_angles_num);
    for (int j = 0; j < v_angles_num; j++) {
      intensity[i].push_back((float)(factor * parser.get_double()));
    }
  }

  return !parser.has_error();
}

bool IESFile::process()
{
  if (h_angles.empty() || v_angles.empty()) {
    return false;
  }

  const size_t num_h = h_angles.size();
  const size_t num_v = v_angles.size();
  vector<float> values;
  values.reserve(num_h * num_v);
  for (const vector<float> &row : intensity) {
    values.insert(values.end(), row.begin(), row.end());
  }

  /* Type B swaps the directions. */
  const size_t max_h = 4 * (type == TYPE_B ? num_v : num_h) + 2;
  const size_t max_v = 4 * (type == TYPE_B ? num_h : num_v) + 2;
  vector<float> new_h_angles(max_h);
  vector<float> new_v_angles(max_v);
  vector<float> new_values(max_h * max_v);
  cycles_ies_Size size = {};
  bld_ies_process(type,
                  h_angles.data(),
                  num_h,
                  v_angles.data(),
                  num_v,
                  values.data(),
                  values.size(),
                  &size,
                  new_h_angles.data(),
                  max_h,
                  new_v_angles.data(),
                  max_v,
                  new_values.data(),
                  new_values.size());

  h_angles.assign(new_h_angles.begin(), new_h_angles.begin() + size.h);
  v_angles.assign(new_v_angles.begin(), new_v_angles.begin() + size.v);
  intensity.resize(size.h);
  for (int i = 0; i < size.h; i++) {
    const auto row = new_values.begin() + size_t(i) * size.v;
    intensity[i].assign(row, row + size.v);
  }
  return true;
}

IESFile::~IESFile()
{
  clear();
}

CCL_NAMESPACE_END
