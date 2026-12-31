/* SPDX-FileCopyrightText: 2015-2016 Juan Francisco Crespo Galán
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `VolumeReader.blood`. Reads the sound. */

#include "fx/VolumeReader.h"

#include <cstring>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

VolumeReader::VolumeReader(std::shared_ptr<IReader> reader, std::shared_ptr<VolumeStorage> volumeStorage) :
	m_reader(reader), m_volumeStorage(volumeStorage)
{
}

bool VolumeReader::isSeekable() const
{
	return m_reader->isSeekable();
}

void VolumeReader::seek(int position)
{
	m_reader->seek(position);
}

int VolumeReader::getLength() const
{
	return m_reader->getLength();
}

int VolumeReader::getPosition() const
{
	return m_reader->getPosition();
}

Specs VolumeReader::getSpecs() const
{
	return m_reader->getSpecs();
}

void VolumeReader::read(int& length, bool& eos, sample_t* buffer)
{
	m_reader->read(length, eos, buffer);
	if(length <= 0)
		return;

	bld_aud_volume(m_volumeStorage->getVolume(), buffer, size_t(length) * m_reader->getSpecs().channels);
}

AUD_NAMESPACE_END