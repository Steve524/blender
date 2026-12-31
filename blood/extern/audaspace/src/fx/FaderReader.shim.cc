/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `FaderReader.blood`. Reads the sound. */

#include "fx/FaderReader.h"

#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

FaderReader::FaderReader(std::shared_ptr<IReader> reader, FadeType type, double start, double length) :
		EffectReader(reader),
		m_type(type),
		m_start(start),
		m_length(length)
{
}

void FaderReader::read(int& length, bool& eos, sample_t* buffer)
{
	int position = m_reader->getPosition();
	Specs specs = m_reader->getSpecs();
	int samplesize = AUD_SAMPLE_SIZE(specs);

	m_reader->read(length, eos, buffer);
	if(length <= 0)
		return;

	if((position + length) / specs.rate <= m_start)
	{
		if(m_type != FADE_OUT)
		{
			std::memset(buffer, 0, length * samplesize);
		}
	}
	else if(position / specs.rate >= m_start+m_length)
	{
		if(m_type == FADE_OUT)
		{
			std::memset(buffer, 0, length * samplesize);
		}
	}
	else
	{
		bld_aud_fade(specs.channels, position, specs.rate, m_start, m_length, m_type == FADE_OUT, buffer, size_t(length) * specs.channels);
	}
}

AUD_NAMESPACE_END
