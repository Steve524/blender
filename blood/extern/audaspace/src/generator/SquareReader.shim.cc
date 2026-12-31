/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `SquareReader.blood`. Knows where the wave is. */

#include "generator/SquareReader.h"

#include <cmath>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

SquareReader::SquareReader(float frequency, SampleRate sampleRate) :
	m_frequency(frequency),
	m_position(0),
	m_sample(0),
	m_sampleRate(sampleRate)
{
}

void SquareReader::setFrequency(float frequency)
{
	m_frequency = frequency;
}

bool SquareReader::isSeekable() const
{
	return true;
}

void SquareReader::seek(int position)
{
	m_position = position;
	m_sample = std::fmod(m_position * m_frequency / (float)m_sampleRate, 2.0f);
}

int SquareReader::getLength() const
{
	return -1;
}

int SquareReader::getPosition() const
{
	return m_position;
}

Specs SquareReader::getSpecs() const
{
	Specs specs;
	specs.rate = m_sampleRate;
	specs.channels = CHANNELS_MONO;
	return specs;
}

void SquareReader::read(int& length, bool& eos, sample_t* buffer)
{
	float k = 2.0 * m_frequency / m_sampleRate;

	if(length > 0)
		bld_aud_square(k, &m_sample, buffer, size_t(length));

	m_position += length;
	eos = false;
}

AUD_NAMESPACE_END
