/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `Mixer.blood`. Has the buffer that all sounds are added to. */

#include "respec/Mixer.h"

#include <algorithm>
#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

Mixer::Mixer(DeviceSpecs specs)
{
	setSpecs(specs);
}

DeviceSpecs Mixer::getSpecs() const
{
	return m_specs;
}

void Mixer::setSpecs(Specs specs)
{
	m_specs.specs = specs;
}

void Mixer::setSpecs(DeviceSpecs specs)
{
	m_specs = specs;

	switch(m_specs.format)
	{
	case FORMAT_U8:
		m_convert = convert_float_u8;
		break;
	case FORMAT_S16:
		m_convert = convert_float_s16;
		break;
	case FORMAT_S24:

#ifdef __BIG_ENDIAN__
		m_convert = convert_float_s24_be;
#else
		m_convert = convert_float_s24_le;
#endif
		break;
	case FORMAT_S32:
		m_convert = convert_float_s32;
		break;
	case FORMAT_FLOAT32:
		m_convert = convert_copy<float>;
		break;
	case FORMAT_FLOAT64:
		m_convert = convert_float_double;
		break;
	default:
		break;
	}
}

void Mixer::clear(int length)
{
	m_buffer.assureSize(length * AUD_SAMPLE_SIZE(m_specs));

	m_length = length;

	std::memset(m_buffer.getBuffer(), 0, length * AUD_SAMPLE_SIZE(m_specs));
}

void Mixer::mix(sample_t* buffer, int start, int length, float volume)
{
	sample_t* out = m_buffer.getBuffer();

	length = (std::min(m_length, length + start) - start) * m_specs.channels;
	start *= m_specs.channels;

	for(int i = 0; i < length; i++)
		out[i + start] += buffer[i] * volume;
}

void Mixer::mix(sample_t* buffer, int start, int length, float volume_to, float volume_from)
{
	sample_t* out = m_buffer.getBuffer();

	length = (std::min(m_length, length + start) - start);

	const size_t channels = m_specs.channels;
	if(length > 0)
		bld_aud_mix_ramp(buffer, length * channels, channels, volume_from, volume_to, out + start * channels, length * channels);
}

void Mixer::read(data_t* buffer, float volume)
{
	sample_t* out = m_buffer.getBuffer();

	bld_aud_scale(volume, out, size_t(m_length) * m_specs.channels);

	m_convert(buffer, (data_t*) out, m_length * m_specs.channels);
}

AUD_NAMESPACE_END
