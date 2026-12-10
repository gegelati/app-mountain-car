#ifndef MOUNTAIN_CAR_H
#define MOUNTAIN_CAR_H

#include <gegelati.h>

/**
 * \brief Mountain Car environment, with the actions and rewards of gymnasium.
 *
 * The car starts at rest at the bottom of a valley and must swing back and
 * forth to reach the flag on the right hill.
 *
 * The data source is an array of two doubles:
 * - index 0: horizontal position, in [-1.2, 0.6];
 * - index 1: horizontal velocity, in [-0.07, 0.07].
 *
 * As gymnasium, the actions are continuous or discretized (see the constructor):
 * - continuous (MountainCarContinuous-v0): one double in [-1, 1], the force
 *   pushing the car (negative: left). The reward is +100 when the goal is
 *   reached, minus 0.1 times the squared action at each action, the goal is at
 *   0.45, and an episode lasts at most 999 actions.
 * - discretized (MountainCar-v0): one action among 3: 0 push left, 1 do
 *   nothing, 2 push right. The reward is -1 per action, the goal is at 0.5,
 *   and an episode lasts at most 200 actions.
 *
 * An episode ends when the car reaches the goal with a non-negative velocity.
 */
class MountainCar : public Evaluation::ReinforcementEnvironment
{
private:
	/// Left wall of the track.
	static constexpr double MIN_POSITION = -1.2;
	/// Right end of the track.
	static constexpr double MAX_POSITION = 0.6;
	/// Lower bound of the random initial position.
	static constexpr double INIT_POSITION_MIN = -0.6;
	/// Upper bound of the random initial position.
	static constexpr double INIT_POSITION_MAX = -0.4;
	/// Position at which the goal is reached, with continuous actions.
	static constexpr double GOAL_POSITION = 0.45;
	/// Position at which the goal is reached, with discretized actions.
	static constexpr double GOAL_POSITION_DISCRETIZED = 0.5;
	/// Minimum velocity required to consider the goal reached.
	static constexpr double GOAL_VELOCITY = 0.0;
	/// Minimum velocity reachable by the car.
	static constexpr double MIN_VELOCITY = -0.07;
	/// Maximum velocity reachable by the car.
	static constexpr double MAX_VELOCITY = 0.07;
	/// Engine power, multiplied by the action, with continuous actions.
	static constexpr double POWER = 0.0015;
	/// Engine force of a push, with discretized actions.
	static constexpr double FORCE = 0.001;
	/// Gravity coefficient of the valley slope.
	static constexpr double GRAVITY = 0.0025;
	/// Reward for reaching the goal, with continuous actions.
	static constexpr double GOAL_REWARD = 100.0;
	/// Factor of the squared action in the penalty, with continuous actions.
	static constexpr double ACTION_PENALTY = 0.1;
	/// Reward of each action, with discretized actions.
	static constexpr double TIME_PENALTY = -1.0;

	/// Whether the actions are discretized (one action among 3) or continuous (one double).
	const bool discretizedActions;

	/// Randomness control
	RNG::RNG rng;

	/// Reward of the last action.
	double lastReward = 0.0;

	/// Setter for the position.
	void setPosition(double newValue);

	/// Setter for the velocity.
	void setVelocity(double newValue);

protected:
	/// Inherited via ReinforcementEnvironment
	virtual void applyAction(const Data::DataValue& action) override;

public:
	/// Maximum number of actions per episode with continuous actions (as gymnasium).
	static constexpr uint64_t MAX_STEPS = 999;

	/// Maximum number of actions per episode with discretized actions (as gymnasium).
	static constexpr uint64_t MAX_STEPS_DISCRETIZED = 200;

	/**
	 * \brief Constructor, the environment is reset with the seed 0.
	 *
	 * \param[in] discretizedActions whether the actions are discretized
	 * (MountainCar-v0) or continuous (MountainCarContinuous-v0, the default).
	 */
	MountainCar(bool discretizedActions = false)
		: ReinforcementEnvironment(
			{Dimensions::Requirement(Data::DataType::type<double>({2}))},
			discretizedActions
				? Dimensions::Requirement(Data::DataType::type<size_t>(),
					Constraints::NumericRange<size_t>::between(0, 2))
				: Dimensions::Requirement(Data::DataType::type<double>({1}),
					Constraints::NumericRange<double>::between(-1.0, 1.0)),
			discretizedActions ? MAX_STEPS_DISCRETIZED : MAX_STEPS),
		discretizedActions{discretizedActions}
	{
		this->dataSources.push_back(Data::DataValue::array1d(std::vector<double>{0.0, 0.0}));
		this->reset(0);
	};

	/// Getter for the position.
	double getPosition() const;

	/// Getter for the velocity.
	double getVelocity() const;

	/**
	 * \brief Reset the environment for a new episode.
	 *
	 * Seeds the RNG, draws a random initial position in [-0.6, -0.4] and sets
	 * the velocity to zero.
	 */
	virtual void reset(size_t seed = 0) override;

	/// Inherited via ReinforcementEnvironment
	virtual double getLastReward() const override;

	/// Inherited via ReinforcementEnvironment
	virtual bool isCopyable() const override;

	/// Inherited via ReinforcementEnvironment
	virtual std::shared_ptr<Evaluation::ReinforcementEnvironment> cloneSharedPtr() const override;

	/**
	 * \brief Is the goal reached with a non-negative velocity (the episode
	 * also stops after the maximum number of actions).
	 */
	virtual bool isTerminal() const override;
};

#endif // MOUNTAIN_CAR_H
