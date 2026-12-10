#include <algorithm>
#include <cmath>

#include "mountainCar.h"

void MountainCar::setPosition(double newValue)
{
	this->dataSources.at(0).setScalarAt<double>(newValue, 0);
}

void MountainCar::setVelocity(double newValue)
{
	this->dataSources.at(0).setScalarAt<double>(newValue, 1);
}

double MountainCar::getPosition() const
{
	return this->dataSources.at(0).view().getScalarAt<double>(0);
}

double MountainCar::getVelocity() const
{
	return this->dataSources.at(0).view().getScalarAt<double>(1);
}

void MountainCar::reset(size_t seed)
{
	this->rng.setSeed(seed);

	// Reset states
	this->setPosition(this->rng.getDouble(INIT_POSITION_MIN, INIT_POSITION_MAX));
	this->setVelocity(0.0);

	this->lastReward = 0.0;
}

void MountainCar::applyAction(const Data::DataValue& action)
{
	// Force of the engine: the action times POWER (continuous), or a push of FORCE to the left, none, or to the
	// right (discretized).
	double force;
	double actionValue = 0.0;
	if (this->discretizedActions) {
		force = ((double)action.getScalar<size_t>() - 1) * FORCE;
	}
	else {
		actionValue = std::clamp(action.view().getScalarAt<double>(0), -1.0, 1.0);
		force = actionValue * POWER;
	}

	double newVelocity = this->getVelocity() + force - std::cos(3 * this->getPosition()) * GRAVITY;
	newVelocity = std::clamp(newVelocity, MIN_VELOCITY, MAX_VELOCITY);
	double newPosition = std::clamp(this->getPosition() + newVelocity, MIN_POSITION, MAX_POSITION);
	if (newPosition == MIN_POSITION && newVelocity < 0) {
		newVelocity = 0;
	}

	// Set states
	this->setPosition(newPosition);
	this->setVelocity(newVelocity);

	// Reward: -1 per action (discretized), or +100 at the goal minus the squared action (continuous).
	if (this->discretizedActions) {
		this->lastReward = TIME_PENALTY;
	}
	else {
		this->lastReward = (this->isTerminal() ? GOAL_REWARD : 0.0) - ACTION_PENALTY * actionValue * actionValue;
	}
}

double MountainCar::getLastReward() const
{
	return this->lastReward;
}

bool MountainCar::isCopyable() const
{
	return true;
}

std::shared_ptr<Evaluation::ReinforcementEnvironment> MountainCar::cloneSharedPtr() const
{
	// The data sources cannot be copied, a new environment is built (it is reset before each evaluation).
	return std::make_shared<MountainCar>(this->discretizedActions);
}

bool MountainCar::isTerminal() const
{
	const double goalPosition = this->discretizedActions ? GOAL_POSITION_DISCRETIZED : GOAL_POSITION;
	return (this->getPosition() >= goalPosition) && (this->getVelocity() >= GOAL_VELOCITY);
}
