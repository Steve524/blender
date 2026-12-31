/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `ChannelMapperReader.blood`. Has the speakers of each layout. */

#include "respec/ChannelMapperReader.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

ChannelMapperReader::ChannelMapperReader(std::shared_ptr<IReader> reader,
												 Channels channels) :
		EffectReader(reader), m_target_channels(channels),
	m_source_channels(CHANNELS_INVALID), m_mapping(nullptr), m_map_size(0), m_mono_angle(0)
{
}

ChannelMapperReader::~ChannelMapperReader()
{
	delete[] m_mapping;
}

Channels ChannelMapperReader::getSourceChannels() const
{
	return m_reader->getSpecs().channels;
}

Channels ChannelMapperReader::getChannels() const
{
	return m_target_channels;
}

void ChannelMapperReader::setChannels(Channels channels)
{
	m_target_channels = channels;
	calculateMapping();
}

float ChannelMapperReader::getMapping(int source, int target)
{
	Channels source_channels = m_reader->getSpecs().channels;
	if(source_channels != m_source_channels)
	{
		m_source_channels = source_channels;
		calculateMapping();
	}

	if(source < 0 || source >= source_channels || target < 0 || target >= m_target_channels)
		return std::numeric_limits<float>::quiet_NaN();

	return m_mapping[target * source_channels + source];
}

void ChannelMapperReader::setMonoAngle(float angle)
{
	if(angle != angle)
		angle = 0;
	m_mono_angle = angle;
	if(m_source_channels == CHANNELS_MONO)
		calculateMapping();
}

static int findLFE(const Channel* channels, int count)
{
	for(int i = 0; i < count; i++)
	{
		if(channels[i] == CHANNEL_LFE)
			return i;
	}
	return -1;
}

void ChannelMapperReader::calculateMapping()
{
	if(m_map_size < m_source_channels * m_target_channels)
	{
		delete[] m_mapping;
		m_mapping = new float[m_source_channels * m_target_channels];
		m_map_size = m_source_channels * m_target_channels;
	}

	const Channels source_channel_count = std::min(m_source_channels, CHANNELS_SURROUND71);
	const Channels target_channel_count = std::min(m_target_channels, CHANNELS_SURROUND71);

	const Channel* source_channels = CHANNEL_MAPS[source_channel_count - 1];
	const Channel* target_channels = CHANNEL_MAPS[target_channel_count - 1];

	const float* source_angles = CHANNEL_ANGLES[source_channel_count - 1];
	const float* target_angles = CHANNEL_ANGLES[target_channel_count - 1];

	if(source_channel_count == CHANNELS_MONO)
		source_angles = &m_mono_angle;

	bld_aud_channels_mapping(source_angles, size_t(source_channel_count), findLFE(source_channels, source_channel_count),
		target_angles, size_t(target_channel_count), findLFE(target_channels, target_channel_count),
		size_t(m_source_channels), m_mapping, size_t(m_source_channels) * m_target_channels);
}

Specs ChannelMapperReader::getSpecs() const
{
	Specs specs = m_reader->getSpecs();
	specs.channels = m_target_channels;
	return specs;
}

void ChannelMapperReader::read(int& length, bool& eos, sample_t* buffer)
{
	Channels channels = m_reader->getSpecs().channels;
	if(channels != m_source_channels)
	{
		m_source_channels = channels;
		calculateMapping();
	}

	if(m_source_channels == m_target_channels)
	{
		m_reader->read(length, eos, buffer);
		return;
	}

	m_buffer.assureSize(length * channels * sizeof(sample_t));

	sample_t* in = m_buffer.getBuffer();

	m_reader->read(length, eos, in);

	if(length > 0)
		bld_aud_channels_map(in, size_t(length) * m_source_channels, size_t(m_source_channels), m_mapping, size_t(m_source_channels) * m_target_channels, buffer, size_t(length) * m_target_channels);
}

const Channel ChannelMapperReader::MONO_MAP[] =
{
	CHANNEL_FRONT_CENTER
};

const Channel ChannelMapperReader::STEREO_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT
};

const Channel ChannelMapperReader::STEREO_LFE_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_LFE
};

const Channel ChannelMapperReader::SURROUND4_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_REAR_LEFT,
	CHANNEL_REAR_RIGHT
};

const Channel ChannelMapperReader::SURROUND5_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_FRONT_CENTER,
	CHANNEL_REAR_LEFT,
	CHANNEL_REAR_RIGHT
};

const Channel ChannelMapperReader::SURROUND51_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_FRONT_CENTER,
	CHANNEL_LFE,
	CHANNEL_REAR_LEFT,
	CHANNEL_REAR_RIGHT
};

const Channel ChannelMapperReader::SURROUND61_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_FRONT_CENTER,
	CHANNEL_LFE,
	CHANNEL_REAR_CENTER,
	CHANNEL_REAR_LEFT,
	CHANNEL_REAR_RIGHT
};

const Channel ChannelMapperReader::SURROUND71_MAP[] =
{
	CHANNEL_FRONT_LEFT,
	CHANNEL_FRONT_RIGHT,
	CHANNEL_FRONT_CENTER,
	CHANNEL_LFE,
	CHANNEL_REAR_LEFT,
	CHANNEL_REAR_RIGHT,
	CHANNEL_SIDE_LEFT,
	CHANNEL_SIDE_RIGHT
};

const Channel* ChannelMapperReader::CHANNEL_MAPS[] =
{
	ChannelMapperReader::MONO_MAP,
	ChannelMapperReader::STEREO_MAP,
	ChannelMapperReader::STEREO_LFE_MAP,
	ChannelMapperReader::SURROUND4_MAP,
	ChannelMapperReader::SURROUND5_MAP,
	ChannelMapperReader::SURROUND51_MAP,
	ChannelMapperReader::SURROUND61_MAP,
	ChannelMapperReader::SURROUND71_MAP
};

constexpr float deg2rad(double angle)
{
	return float(angle * M_PI / 180.0);
}

const float ChannelMapperReader::MONO_ANGLES[] =
{
	deg2rad(0.0)
};

const float ChannelMapperReader::STEREO_ANGLES[] =
{
	deg2rad(-90.0),
	deg2rad( 90.0)
};

const float ChannelMapperReader::STEREO_LFE_ANGLES[] =
{
	deg2rad(-90.0),
	deg2rad( 90.0),
	deg2rad(  0.0)
};

const float ChannelMapperReader::SURROUND4_ANGLES[] =
{
	deg2rad( -45.0),
	deg2rad(  45.0),
	deg2rad(-135.0),
	deg2rad( 135.0)
};

const float ChannelMapperReader::SURROUND5_ANGLES[] =
{
	deg2rad( -30.0),
	deg2rad(  30.0),
	deg2rad(   0.0),
	deg2rad(-110.0),
	deg2rad( 110.0)
};

const float ChannelMapperReader::SURROUND51_ANGLES[] =
{
	deg2rad( -30.0),
	deg2rad(  30.0),
	deg2rad(   0.0),
	deg2rad(   0.0),
	deg2rad(-110.0),
	deg2rad( 110.0)
};

const float ChannelMapperReader::SURROUND61_ANGLES[] =
{
	deg2rad( -30.0),
	deg2rad(  30.0),
	deg2rad(   0.0),
	deg2rad(   0.0),
	deg2rad( 180.0),
	deg2rad(-110.0),
	deg2rad( 110.0)
};

const float ChannelMapperReader::SURROUND71_ANGLES[] =
{
	deg2rad( -30.0),
	deg2rad(  30.0),
	deg2rad(   0.0),
	deg2rad(   0.0),
	deg2rad(-110.0),
	deg2rad( 110.0),
	deg2rad(-150.0),
	deg2rad( 150.0)
};

const float* ChannelMapperReader::CHANNEL_ANGLES[] =
{
	ChannelMapperReader::MONO_ANGLES,
	ChannelMapperReader::STEREO_ANGLES,
	ChannelMapperReader::STEREO_LFE_ANGLES,
	ChannelMapperReader::SURROUND4_ANGLES,
	ChannelMapperReader::SURROUND5_ANGLES,
	ChannelMapperReader::SURROUND51_ANGLES,
	ChannelMapperReader::SURROUND61_ANGLES,
	ChannelMapperReader::SURROUND71_ANGLES
};

AUD_NAMESPACE_END
