#pragma once

#include <vector>
#include <queue>
#include <utility>

struct carState {
    float x;
    float y;
    float theta;
    float v;
};

struct trajectory {
    struct control_input {
        float steering;
        float acceleration;
    };

    std::vector<control_input> input; // control input at EACH timestep
    float cost;
};

struct all_trajectories {
    std::priority_queue<std::pair<float, int>> costs; // max heap: (cost, trajectory index)
    std::vector<trajectory> trajs;                    // stored based on index
};

// main function that runs the CUDA processes and returns all generated trajectories along with their costs
all_trajectories generate_trajectories_and_costs(carState state, const trajectory& prev_traj = trajectory{});

// helper functions
trajectory get_average_trajectory(all_trajectories all);
