/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `TriangleReader.blood`. Knows where the wave is. */

#include "generator/TriangleReader.h"

#include <cmath>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

TriangleReader::TriangleReader(float frequency, SampleRate sampleRate) :
	m_frequency(frequency),
	m_position(0),
	m_sample(0.5f),
	m_sampleRate(sampleRate)
{
}

void TriangleReader::setFrequency(float frequency)
{
	m_frequency = frequency;
}

bool TriangleReader::isSeekable() const
{
	return true;
}

void TriangleReader::seek(int position)
{
	m_position = position;
	m_sample = std::fmod(m_position * m_frequency / (float)m_sampleRate + 1.5f, 2.0f) - 1.0f;
}

int TriangleReader::getLength() const
{
	return -1;
}

int TriangleReader::getPosition() const
{
	return m_position;
}

Specs TriangleReader::getSpecs() const
{
	Specs specs;
	specs.rate = m_sampleRate;
	specs.channels = CHANNELS_MONO;
	return specs;
}

void TriangleReader::read(int& length, bool& eos, sample_t* buffer)
{
	float k = 2.0 * m_frequency / m_sampleRate;

	if(length > 0)
		bld_aud_triangle(k, &m_sample, buffer, size_t(length));

	m_position += length;
	eos = false;
}

AUD_NAMESPACE_END
