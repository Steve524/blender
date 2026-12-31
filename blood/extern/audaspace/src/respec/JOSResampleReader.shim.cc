/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `JOSResampleReader.blood`. Reads the sound, and keeps the samples that are still needed. */

#include "respec/JOSResampleReader.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

#define RATE_MAX 256

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

/// The coefficients in the order that Blood uses. Makes them the first time that a quality is used.
template<ResampleQuality quality>
static const std::vector<float>& sortedTable(const float* coeff, int len, int L)
{
	static const std::vector<float> rows = [&]
	{
		std::vector<float> r(size_t(L + 2) * (len / L + 2));
		bld_aud_jos_sort_table(coeff, size_t(len) + 1, size_t(L), r.data(), r.size());
		return r;
	}();
	return rows;
}

JOSResampleReader::JOSResampleReader(std::shared_ptr<IReader> reader, SampleRate rate, ResampleQuality quality) :
	ResampleReader(reader, rate),
	m_channels(CHANNELS_INVALID),
	m_n(0),
	m_P(0),
	m_cache_valid(0),
	m_last_factor(0)
{
	switch(quality)
	{
	case ResampleQuality::LOW:
		m_len = m_len_low;
		m_L = m_L_low;
		m_coeff = m_coeff_low;
		// makes it now, as reading has to be fast
		sortedTable<ResampleQuality::LOW>(m_coeff, m_len, m_L);
		break;
	case ResampleQuality::MEDIUM:
		m_len = m_len_medium;
		m_L = m_L_medium;
		m_coeff = m_coeff_medium;
		sortedTable<ResampleQuality::MEDIUM>(m_coeff, m_len, m_L);
		break;
	case ResampleQuality::HIGH:
		m_len = m_len_high;
		m_L = m_L_high;
		m_coeff = m_coeff_high;
		sortedTable<ResampleQuality::HIGH>(m_coeff, m_len, m_L);
		break;
	default:
		m_len = m_len_low;
		m_L = m_L_low;
		m_coeff = m_coeff_low;
	}
}

void JOSResampleReader::reset()
{
	m_cache_valid = 0;
	m_n = 0;
	m_P = 0;
	m_last_factor = 0;
}

void JOSResampleReader::updateBuffer(int size, double factor, int samplesize)
{
	unsigned int len;
	double num_samples = double(m_len) / double(m_L);
	// first calculate what length we need right now
	if(factor >= 1)
		len = std::ceil(num_samples);
	else
		len = (unsigned int)(std::ceil(num_samples / factor));

	// then check if afterwards the length is enough for the maximum rate
	if(len + size < num_samples * RATE_MAX)
		len = num_samples * RATE_MAX - size;

	if(m_n > len)
	{
		sample_t* buf = m_buffer.getBuffer();
		len = m_n - len;
		std::memmove(buf, buf + len * m_channels, (m_cache_valid - len) * samplesize);
		m_n -= len;
		m_cache_valid -= len;
	}

	m_buffer.assureSize((m_cache_valid + size) * samplesize, true);
}

void JOSResampleReader::resample_generic(double target_factor, int length, sample_t* buffer)
{
	m_sums.assureSize(m_channels * sizeof(double));
	blender_aud_jos_State state = {};
	state.n = m_n;
	state.rest = m_P;
	const std::vector<float>& rows = m_coeff == m_coeff_high ? sortedTable<ResampleQuality::HIGH>(m_coeff, m_len, m_L) :
		m_coeff == m_coeff_medium ? sortedTable<ResampleQuality::MEDIUM>(m_coeff, m_len, m_L) : sortedTable<ResampleQuality::LOW>(m_coeff, m_len, m_L);
	bld_aud_jos_resample(m_coeff, size_t(m_len) + 1, rows.data(), rows.size(), m_L, m_buffer.getBuffer(), size_t(m_buffer.getSize()) / sizeof(sample_t), size_t(m_channels), m_cache_valid, m_last_factor, target_factor, reinterpret_cast<double*>(m_sums.getBuffer()), size_t(m_channels), &state, buffer, size_t(length) * m_channels);
	m_n = state.n;
	m_P = state.rest;
}

void JOSResampleReader::seek(int position)
{
	position = std::floor(position * double(m_reader->getSpecs().rate) / double(m_rate));
	m_reader->seek(position);
	reset();
}

int JOSResampleReader::getLength() const
{
	return std::floor(m_reader->getLength() * double(m_rate) / double(m_reader->getSpecs().rate));
}

int JOSResampleReader::getPosition() const
{
	return std::floor((m_reader->getPosition() + double(m_P)) * m_rate / m_reader->getSpecs().rate);
}

Specs JOSResampleReader::getSpecs() const
{
	Specs specs = m_reader->getSpecs();
	specs.rate = m_rate;
	return specs;
}

void JOSResampleReader::read(int& length, bool& eos, sample_t* buffer)
{
	if(length <= 0)
		return;

	Specs specs = m_reader->getSpecs();

	int samplesize = AUD_SAMPLE_SIZE(specs);
	double target_factor = double(m_rate) / double(specs.rate);
	eos = false;
	int len;
	double num_samples = double(m_len) / double(m_L);

	// check for channels changed
	if(specs.channels != m_channels)
	{
		m_channels = specs.channels;
		reset();

		m_resample = &JOSResampleReader::resample_generic;
	}

	// With such a pitch, C++ divides by zero or makes integers that are too big. There is nothing to hear, so
	// give silence, and go on from here when the pitch is fine again.
	const double least_factor = m_last_factor == 0 ? target_factor : std::min(target_factor, m_last_factor);
	const double needed = (length + num_samples + 2) / std::min(least_factor, 1.0) + m_cache_valid;
	if(!std::isfinite(target_factor) || !(least_factor * m_L * 4096 > 0.5) || !(needed * samplesize < INT_MAX))
	{
		std::memset(buffer, 0, size_t(length) * samplesize);
		return;
	}

	if(m_last_factor == 0)
		m_last_factor = target_factor;

	if(target_factor == 1 && m_last_factor == 1 && (m_P == 0))
	{
		// can read directly!

		len = length - (m_cache_valid - m_n);

		updateBuffer(len, target_factor, samplesize);
		sample_t* buf = m_buffer.getBuffer();

		m_reader->read(len, eos, buf + m_cache_valid * m_channels);
		m_cache_valid += len;

		length = m_cache_valid - m_n;

		if(length > 0)
		{
			std::memcpy(buffer, buf + m_n * m_channels, length * samplesize);
			m_n += length;
		}

		return;
	}

	// use minimum for the following calculations
	double factor = std::min(target_factor, m_last_factor);

	if(factor >= 1)
		len = (int(m_n) - m_cache_valid) + int(std::ceil(length / factor)) + std::ceil(num_samples);
	else
		len = (int(m_n) - m_cache_valid) + int(std::ceil(length / factor) + std::ceil(num_samples / factor));

	if(len > 0)
	{
		int should = len;

		updateBuffer(len, factor, samplesize);

		m_reader->read(len, eos, m_buffer.getBuffer() + m_cache_valid * m_channels);
		m_cache_valid += len;

		if(len < should)
		{
			if(len == 0 && eos)
				length = 0;
			else
			{
				// use maximum for the following calculations
				factor = std::max(target_factor, m_last_factor);

				if(eos)
				{
					// end of stream, let's check how many more samples we can produce
					length = std::min(double(length), std::floor((m_cache_valid - m_n) * factor));
				}
				else
				{
					// not enough data available yet, so we recalculate how 				many samples we can calculate
					if(factor >= 1)
						length = std::min(double(length), std::floor((num_samples + m_cache_valid - m_n) * factor));
					else
						length = std::min(double(length), std::floor((num_samples * factor + m_cache_valid - m_n) * factor));
				}
			}
		}
	}

	if(length > 0)
		(this->*m_resample)(target_factor, length, buffer);

	m_last_factor = target_factor;

	if(m_n > m_cache_valid)
	{
		m_n = m_cache_valid;
	}

	eos = eos && ((m_n == m_cache_valid) || (length == 0));
}

AUD_NAMESPACE_END
