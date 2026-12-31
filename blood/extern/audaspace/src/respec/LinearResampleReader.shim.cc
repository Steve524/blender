/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `LinearResampleReader.blood`. Reads the sound, and keeps its last samples. */

#include "respec/LinearResampleReader.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

LinearResampleReader::LinearResampleReader(std::shared_ptr<IReader> reader, SampleRate rate) :
	ResampleReader(reader, rate),
	m_channels(reader->getSpecs().channels),
	m_cache_pos(0),
	m_cache_ok(false)
{
	Specs specs = { rate, m_channels };
	m_cache.resize(2 * AUD_SAMPLE_SIZE(specs));
}

void LinearResampleReader::seek(int position)
{
	position = std::floor(position * double(m_reader->getSpecs().rate) / double(m_rate));
	m_reader->seek(position);
	m_cache_ok = false;
	m_cache_pos = 0;
}

int LinearResampleReader::getLength() const
{
	return std::floor(m_reader->getLength() * double(m_rate) / double(m_reader->getSpecs().rate));
}

int LinearResampleReader::getPosition() const
{
	return std::floor((m_reader->getPosition() + (m_cache_ok ? m_cache_pos - 1 : 0))
				 * m_rate / m_reader->getSpecs().rate);
}

Specs LinearResampleReader::getSpecs() const
{
	Specs specs = m_reader->getSpecs();
	specs.rate = m_rate;
	return specs;
}

void LinearResampleReader::read(int& length, bool& eos, sample_t* buffer)
{
	if(length <= 0)
		return;

	Specs specs = m_reader->getSpecs();

	int samplesize = AUD_SAMPLE_SIZE(specs);
	int size = length;
	float factor = m_rate / m_reader->getSpecs().rate;
	float spos = 0.0f;
	sample_t low, high;
	eos = false;

	// check for channels changed

	if(specs.channels != m_channels)
	{
		m_cache.resize(2 * samplesize);
		m_channels = specs.channels;
		m_cache_ok = false;
	}

	if(factor == 1 && (!m_cache_ok || m_cache_pos == 1))
	{
		// can read directly!
		m_reader->read(length, eos, buffer);

		if(length > 0)
		{
			std::memcpy(m_cache.getBuffer() + m_channels, buffer + m_channels * (length - 1), samplesize);
			m_cache_pos = 1;
			m_cache_ok = true;
		}

		return;
	}

	// With such a pitch, C++ makes integers that are too big. There is nothing to hear, so give silence, and go
	// on from here when the pitch is fine again.
	if(!std::isfinite(factor) || !(factor > 0) || !((length / double(factor) + 3) * samplesize < INT_MAX))
	{
		std::memset(buffer, 0, size_t(length) * samplesize);
		return;
	}

	int len;
	sample_t* buf;

	if(m_cache_ok)
	{
		int need = std::ceil(length / factor + m_cache_pos) - 1;

		len = need;

		m_buffer.assureSize((len + 2) * samplesize);
		buf = m_buffer.getBuffer();

		std::memcpy(buf, m_cache.getBuffer(), 2 * samplesize);
		m_reader->read(len, eos, buf + 2 * m_channels);

		if(len < need)
			length = std::min(float(length), std::floor((len + 1 - m_cache_pos) * factor));
	}
	else
	{
		m_cache_pos = 1 - 1 / factor;

		int need = std::ceil(length / factor + m_cache_pos);

		len = need;

		m_buffer.assureSize((len + 1) * samplesize);
		buf = m_buffer.getBuffer();

		std::memset(buf, 0, samplesize);
		m_reader->read(len, eos, buf + m_channels);

		if(len == 0)
		{
			length = 0;
			return;
		}

		if(len < need)
		{
			length = std::min(float(length), std::floor((len - m_cache_pos) * factor));
		}

		m_cache_ok = true;
	}

	if(length <= 0)
		return;

	spos = length / factor + m_cache_pos;
	bld_aud_linear_resample(buf, size_t(m_buffer.getSize()) / sizeof(sample_t), size_t(m_channels), factor, m_cache_pos, buffer, size_t(length) * m_channels);

	if(std::floor(spos) == spos)
	{
		std::memcpy(m_cache.getBuffer() + m_channels, buf + int(std::floor(spos)) * m_channels, samplesize);
		m_cache_pos = 1;
	}
	else
	{
		std::memcpy(m_cache.getBuffer(), buf + int(std::floor(spos)) * m_channels, 2 * samplesize);
		m_cache_pos = spos - std::floor(spos);
	}

	eos &= length < size;
}

AUD_NAMESPACE_END
