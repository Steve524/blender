/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `SawtoothReader.blood`. Knows where the wave is. */

#include "generator/SawtoothReader.h"

#include <cmath>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

SawtoothReader::SawtoothReader(float frequency, SampleRate sampleRate) :
	m_frequency(frequency),
	m_position(0),
	m_sample(0),
	m_sampleRate(sampleRate)
{
}

void SawtoothReader::setFrequency(float frequency)
{
	m_frequency = frequency;
}

bool SawtoothReader::isSeekable() const
{
	return true;
}

void SawtoothReader::seek(int position)
{
	m_position = position;
	m_sample = std::fmod(m_position * m_frequency / (float)m_sampleRate + 1.0f, 2.0f) - 1.0f;
}

int SawtoothReader::getLength() const
{
	return -1;
}

int SawtoothReader::getPosition() const
{
	return m_position;
}

Specs SawtoothReader::getSpecs() const
{
	Specs specs;
	specs.rate = m_sampleRate;
	specs.channels = CHANNELS_MONO;
	return specs;
}

void SawtoothReader::read(int& length, bool& eos, sample_t* buffer)
{
	float k = 2.0 * m_frequency / m_sampleRate;

	if(length > 0)
		bld_aud_sawtooth(k, &m_sample, buffer, size_t(length));

	m_position += length;
	eos = false;
}

AUD_NAMESPACE_END
