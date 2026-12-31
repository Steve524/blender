/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `ConverterFunctions.blood`. */

#include "respec/ConverterFunctions.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

/** The source and target can be the same, which Blood does not allow. Then this copies parts of the source,
 * starting at the side where the target does not get ahead of it. */
template <typename S, typename T>
static void convert(void (*function)(const S*, size_t, T*, size_t), data_t* target, data_t* source, int length)
{
	if(length <= 0)
		return;

	const size_t num = size_t(length);
	const S* from = reinterpret_cast<const S*>(source);
	T* to = reinterpret_cast<T*>(target);

	if(source + num * sizeof(S) <= target || target + num * sizeof(T) <= source)
	{
		function(from, num, to, num);
		return;
	}

	const size_t part = 512;
	S copy[part];
	for(size_t done = 0; done < num;)
	{
		const size_t count = std::min(part, num - done);
		const size_t start = sizeof(T) > sizeof(S) ? num - done - count : done;
		std::memcpy(copy, from + start, count * sizeof(S));
		function(copy, count, to + start, count);
		done += count;
	}
}

void convert_u8_s16(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_s16, target, source, length);
}

void convert_u8_s24_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_s24_be, target, source, length);
}

void convert_u8_s24_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_s24_le, target, source, length);
}

void convert_u8_s32(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_s32, target, source, length);
}

void convert_u8_float(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_float, target, source, length);
}

void convert_u8_double(data_t* target, data_t* source, int length)
{
	convert(bld_aud_u8_double, target, source, length);
}

void convert_s16_u8(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_u8, target, source, length);
}

void convert_s16_s24_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_s24_be, target, source, length);
}

void convert_s16_s24_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_s24_le, target, source, length);
}

void convert_s16_s32(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_s32, target, source, length);
}

void convert_s16_float(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_float, target, source, length);
}

void convert_s16_double(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s16_double, target, source, length);
}

void convert_s24_u8_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_u8_be, target, source, length);
}

void convert_s24_u8_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_u8_le, target, source, length);
}

void convert_s24_s16_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_s16_be, target, source, length);
}

void convert_s24_s16_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_s16_le, target, source, length);
}

void convert_s24_s24(data_t* target, data_t* source, int length)
{
	std::memmove(target, source, length * 3);
}

void convert_s24_s32_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_s32_be, target, source, length);
}

void convert_s24_s32_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_s32_le, target, source, length);
}

void convert_s24_float_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_float_be, target, source, length);
}

void convert_s24_float_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_float_le, target, source, length);
}

void convert_s24_double_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_double_be, target, source, length);
}

void convert_s24_double_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s24_double_le, target, source, length);
}

void convert_s32_u8(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_u8, target, source, length);
}

void convert_s32_s16(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_s16, target, source, length);
}

void convert_s32_s24_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_s24_be, target, source, length);
}

void convert_s32_s24_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_s24_le, target, source, length);
}

void convert_s32_float(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_float, target, source, length);
}

void convert_s32_double(data_t* target, data_t* source, int length)
{
	convert(bld_aud_s32_double, target, source, length);
}

void convert_float_u8(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_u8, target, source, length);
}

void convert_float_s16(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_s16, target, source, length);
}

void convert_float_s24_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_s24_be, target, source, length);
}

void convert_float_s24_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_s24_le, target, source, length);
}

void convert_float_s32(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_s32, target, source, length);
}

void convert_float_double(data_t* target, data_t* source, int length)
{
	convert(bld_aud_float_double, target, source, length);
}

void convert_double_u8(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_u8, target, source, length);
}

void convert_double_s16(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_s16, target, source, length);
}

void convert_double_s24_be(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_s24_be, target, source, length);
}

void convert_double_s24_le(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_s24_le, target, source, length);
}

void convert_double_s32(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_s32, target, source, length);
}

void convert_double_float(data_t* target, data_t* source, int length)
{
	convert(bld_aud_double_float, target, source, length);
}

AUD_NAMESPACE_END
