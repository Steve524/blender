/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `ReverseReader.blood`. Reads the sound. */

#include "fx/ReverseReader.h"
#include "Exception.h"

#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

ReverseReader::ReverseReader(std::shared_ptr<IReader> reader) :
		EffectReader(reader),
		m_length(reader->getLength()),
		m_position(0)
{
	if(m_length < 0 || !reader->isSeekable())
		AUD_THROW(StateException, "A reader has to be seekable and have finite length to be reversible.");
}

void ReverseReader::seek(int position)
{
	m_position = position;
}

int ReverseReader::getLength() const
{
	return m_length;
}

int ReverseReader::getPosition() const
{
	return m_position;
}

void ReverseReader::read(int& length, bool& eos, sample_t* buffer)
{
	// first correct the length
	if(m_position + length > m_length)
		length = m_length - m_position;

	if(length <= 0)
	{
		length = 0;
		eos = true;
		return;
	}

	const Specs specs = getSpecs();
	const int samplesize = AUD_SAMPLE_SIZE(specs);

	int len = length;

	// read from reader
	m_reader->seek(m_length - m_position - len);
	m_reader->read(len, eos, buffer);

	// set null if reader didn't give enough data
	if(len < length)
		std::memset(buffer, 0, (length - len) * samplesize);

	// copy the samples reverted
	bld_aud_reverse(specs.channels, size_t(len), size_t(length / 2), buffer, size_t(length) * specs.channels);

	m_position += length;
	eos = false;
}

AUD_NAMESPACE_END
