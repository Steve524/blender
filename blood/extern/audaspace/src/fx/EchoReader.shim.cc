/* SPDX-FileCopyrightText: 2009-2025 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `EchoReader.blood`. Reads the sound, and has the ring. */

#include "fx/EchoReader.h"

#include <algorithm>
#include <cstring>

#include "IReader.h"

#include "util/Buffer.h"

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

EchoReader::EchoReader(std::shared_ptr<IReader> reader, float delay, float feedback, float mix, bool resetBuffer) :
    EffectReader(reader), m_delay(delay), m_feedback(feedback), m_mix(mix), m_resetBuffer(resetBuffer)
{
}

void EchoReader::read(int& length, bool& eos, sample_t* buffer)
{
	auto specs = m_reader->getSpecs();
	auto delaySamples = static_cast<int>(m_delay * specs.rate);

	m_inBuffer.assureSize(length * AUD_SAMPLE_SIZE(specs));

	// Note: should this ever do something another time than in the beginning,
	// it will likely cause an audible glitch, as samples are not reordered
	m_delayBuffer.assureSize(delaySamples * AUD_SAMPLE_SIZE(specs));

	m_reader->read(length, eos, m_inBuffer.getBuffer());

	if(length <= 0)
		return;

	sample_t* delayBuffer = m_delayBuffer.getBuffer();

	// without a delay there is no echo, C++ would divide by zero here
	if(delaySamples <= 0)
	{
		std::copy_n(m_inBuffer.getBuffer(), size_t(length) * specs.channels, buffer);
		return;
	}

	const size_t samples = size_t(length) * specs.channels;
	bld_aud_echo(m_inBuffer.getBuffer(), samples, specs.channels, m_feedback, m_mix, size_t(m_writePosition % delaySamples), size_t(m_samplesAvailable), delayBuffer, size_t(delaySamples) * specs.channels, buffer, samples);

	m_writePosition = (m_writePosition + length) % delaySamples;
	m_samplesAvailable = std::min(delaySamples, m_samplesAvailable + length);
}

void EchoReader::seek(int position)
{
	m_reader->seek(position);

	if(m_resetBuffer)
	{
		m_samplesAvailable = 0;
		m_writePosition = 0;
	}
}

AUD_NAMESPACE_END
