/* SPDX-FileCopyrightText: 2009-2016 Jörg Müller
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `ADSRReader.blood`. Reads the sound. */

#include "fx/ADSRReader.h"

#include "blender_blood.h"

AUD_NAMESPACE_BEGIN

ADSRReader::ADSRReader(std::shared_ptr<IReader> reader, float attack, float decay, float sustain, float release) :
	EffectReader(reader),
	m_attack(attack), m_decay(decay), m_sustain(sustain), m_release(release), m_level(0)
{
	nextState(ADSR_STATE_ATTACK);
}

ADSRReader::~ADSRReader()
{
}

void ADSRReader::nextState(ADSRState state)
{
	blender_aud_adsr_Envelope envelope = {m_attack, m_decay, m_sustain, m_release, m_level, int(state)};
	bld_aud_adsr_start(int(state), &envelope);
	m_level = envelope.level;
	m_state = ADSRState(envelope.state);
}

void ADSRReader::read(int & length, bool &eos, sample_t* buffer)
{
	Specs specs = m_reader->getSpecs();
	m_reader->read(length, eos, buffer);

	if(length <= 0)
		return;

	blender_aud_adsr_Envelope envelope = {m_attack, m_decay, m_sustain, m_release, m_level, int(m_state)};
	length = int(bld_aud_adsr(specs.channels, specs.rate, &envelope, buffer, size_t(length) * specs.channels));
	m_level = envelope.level;
	m_state = ADSRState(envelope.state);
}

void ADSRReader::release()
{
	nextState(ADSR_STATE_RELEASE);
}

AUD_NAMESPACE_END
