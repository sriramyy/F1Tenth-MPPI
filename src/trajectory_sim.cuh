#pragma once
#include "trajectory_generator.h"
#include <curand_kernel.h>

#define THREADS_PER_BLOCK 256

const float MAX_VELOCITY {1.5f};
const float MIN_VELOCITY {-1.0f};

struct device_trajectories {
    float* d_noise;           // shape: [NUM_TRAJECTORIES][PREDICTION_HORIZON][2]
    float* d_ref_steering;    // shape: [PREDICTION_HORIZON]
    float* d_ref_accel;       // shape: [PREDICTION_HORIZON]
    float* d_states;          // shape: [NUM_TRAJECTORIES][PREDICTION_HORIZON][4]
    float* d_costs;           // shape: [NUM_TRAJECTORIES]
    bool* d_collision_flags;
    float* d_centerline_x;
    float* d_centerline_y;
    float* d_centerline_width;  // per-point safe half-width
    float track_bounds_x_min;
    float track_bounds_x_max;
    float track_bounds_y_min;
    float track_bounds_y_max;
};

__global__ void generate_noise_kernel(float* d_noise, int num_trajs, int horizon);

__global__ void simulate_and_cost_kernel(
    float* d_noise,
    const float* d_ref_steering,
    const float* d_ref_accel,
    float* d_states,
    float* d_costs,
    bool* d_collision_flags,
    float init_x, float init_y, float init_theta, float init_v,
    float* d_centerline_x,
    float* d_centerline_y,
    float* d_centerline_width,
    int centerline_size,
    float bounds_x_min, float bounds_x_max,
    float bounds_y_min, float bounds_y_max,
    float dt, float wheelbase, float max_vel, float min_vel,
    int num_trajs,
    int horizon
);

device_trajectories allocate_device_memory(int centerline_size);
void free_device_memory(device_trajectories& dev);
void free_persistent_device_memory();
void run_gpu_pipeline(device_trajectories& dev, carState state, const trajectory& prev_traj, int centerline_size);