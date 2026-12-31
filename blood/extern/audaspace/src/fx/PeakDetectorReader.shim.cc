/* SPDX-FileCopyrightText: 2026 Mayank
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `PeakDetectorReader.blood`. Reads the sound. */

#include "fx/PeakDetectorReader.h"

#include <algorithm>
#include <cmath>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

PeakDetectorReader::PeakDetectorReader(std::shared_ptr<IReader> reader) : EffectReader(reader)
{
}

void PeakDetectorReader::read(int& length, bool& eos, sample_t* buffer)
{
	Specs specs = m_reader->getSpecs();
	const Channels channels = specs.channels;

	if(channels == CHANNELS_MONO)
	{
		m_reader->read(length, eos, buffer);
		if(length > 0)
			bld_aud_absolute(buffer, size_t(length));

		return;
	}

	m_buffer.assureSize(length * AUD_SAMPLE_SIZE(specs));
	sample_t* buf = m_buffer.getBuffer();
	m_reader->read(length, eos, buf);
	if(length <= 0)
		return;

	bld_aud_peaks(buf, size_t(length) * channels, size_t(channels), buffer, size_t(length));
}

Specs PeakDetectorReader::getSpecs() const
{
	Specs specs = m_reader->getSpecs();
	specs.channels = CHANNELS_MONO;
	return specs;
}

AUD_NAMESPACE_END
