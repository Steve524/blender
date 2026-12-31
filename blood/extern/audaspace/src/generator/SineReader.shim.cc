/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `SineReader.blood`. Knows where the wave is. */

#include "generator/SineReader.h"

#include <cmath>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

SineReader::SineReader(float frequency, SampleRate sampleRate) :
	m_frequency(frequency),
	m_position(0),
	m_sampleRate(sampleRate)
{
}

void SineReader::setFrequency(float frequency)
{
	m_frequency = frequency;
}

bool SineReader::isSeekable() const
{
	return true;
}

void SineReader::seek(int position)
{
	m_position = position;
}

int SineReader::getLength() const
{
	return -1;
}

int SineReader::getPosition() const
{
	return m_position;
}

Specs SineReader::getSpecs() const
{
	Specs specs;
	specs.rate = m_sampleRate;
	specs.channels = CHANNELS_MONO;
	return specs;
}

void SineReader::read(int& length, bool& eos, sample_t* buffer)
{
	if(length > 0)
		bld_aud_sine(m_position, m_frequency, m_sampleRate, buffer, size_t(length));

	m_position += length;
	eos = false;
}

AUD_NAMESPACE_END
