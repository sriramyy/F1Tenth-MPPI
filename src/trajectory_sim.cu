#include "track_handler.h"
#include "trajectory_sim.cuh"
#include "mppi_node.h"
#include <curand_kernel.h>
#include <cmath>

extern TrackHandler* g_track_handler;  // declared in mppi_node.cpp

// Noise generation kernel
__global__ void generate_noise_kernel(float* d_noise, int num_trajs, int horizon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= num_trajs * horizon * 2) return;
    
    curandState state;
    curand_init(clock64() + idx, idx, 0, &state);
    
    int param_id = idx % 2;
    
    if(param_id == 0) {
        // Steering noise
        d_noise[idx] = curand_normal(&state) * RANDOM_STEERING;
    } else {
        // Acceleration noise
        d_noise[idx] = curand_normal(&state) * RANDOM_ACCEL;
    }
}

// Dynamics simulation + cost calculation kernel
__global__ void simulate_and_cost_kernel(
    float* d_noise,
    float* d_states,
    float* d_costs,
    bool* d_collision_flags,
    float init_x, float init_y, float init_theta, float init_v,
    float* d_centerline_x,
    float* d_centerline_y,
    int centerline_size,
    float bounds_x_min, float bounds_x_max,
    float bounds_y_min, float bounds_y_max,
    float dt, float wheelbase, float max_vel, float min_vel,
    int num_trajs,
    int horizon
) {
    int traj_id = blockIdx.x * blockDim.x + threadIdx.x;
    if(traj_id >= num_trajs) return;
    
    // Initialize state
    float x = init_x, y = init_y, theta = init_theta, v = init_v;
    float total_cost = 0.0f;
    bool collision_detected = false;
    
    for(int t = 0; t < horizon; t++) {
        // If collision already detected, skip remaining timesteps
        if(collision_detected) {
            break;
        }

        float step_cost = 0.0f;
        
        // Get control inputs (noise) with zero reference control
        int noise_idx = traj_id * horizon * 2 + t * 2;
        float ref_steering = 0.0f;  // Zero control reference
        float ref_accel = 0.0f;     // Zero control reference
        
        float steering = ref_steering + d_noise[noise_idx];
        float accel = ref_accel + d_noise[noise_idx + 1];
        
        x += v * cosf(theta) * dt;
        y += v * sinf(theta) * dt;
        theta += (v / wheelbase) * tanf(steering) * dt;
        v += accel * dt;

        v = fmaxf(min_vel, fminf(v, max_vel));
        
        // Store state
        int state_idx = traj_id * horizon * 4 + t * 4;
        d_states[state_idx + 0] = x;
        d_states[state_idx + 1] = y;
        d_states[state_idx + 2] = theta;
        d_states[state_idx + 3] = v;
        
        // collision detection with early termination
        if(x < bounds_x_min || x > bounds_x_max || y < bounds_y_min || y > bounds_y_max) {
            total_cost += W_COLLISION * 10000.0f;  // big penalty for collision
            collision_detected = true;
            break;
        }
        
        // compute centerline distance at THIS timestep
        float min_centerline_dist = 1e6f;
        if(centerline_size > 0) {
            for(int i = 0; i < centerline_size; i++) {
                float dx = x - d_centerline_x[i];
                float dy = y - d_centerline_y[i];
                float dist = sqrtf(dx * dx + dy * dy);
                min_centerline_dist = fminf(min_centerline_dist, dist);
            }
        }
        
        // Control smoothness
        step_cost += W_CONTROL * (fabsf(steering) + fabsf(accel));
        
        // Track progress (centerline distance)
        step_cost += W_TRACK * min_centerline_dist;
        
        // Speed reward
        step_cost += W_SPEED * (max_vel - v);
        
        total_cost += step_cost;
    }
    
    d_costs[traj_id] = total_cost;
    d_collision_flags[traj_id] = collision_detected;
}

// alloc gpu mem
device_trajectories allocate_device_memory(int centerline_size) {
    device_trajectories dev;
    size_t noise_size = NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 * sizeof(float);
    size_t states_size = NUM_TRAJECTORIES * PREDICTION_HORIZON * 4 * sizeof(float);
    size_t costs_size = NUM_TRAJECTORIES * sizeof(float);
    size_t flags_size = NUM_TRAJECTORIES * sizeof(bool);
    size_t centerline_size_bytes = centerline_size * sizeof(float);
    
    cudaError_t err;
    
    err = cudaMalloc(&dev.d_noise, noise_size);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_noise: %s\n", cudaGetErrorString(err));
    
    err = cudaMalloc(&dev.d_states, states_size);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_states: %s\n", cudaGetErrorString(err));
    
    err = cudaMalloc(&dev.d_costs, costs_size);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_costs: %s\n", cudaGetErrorString(err));
    
    err = cudaMalloc(&dev.d_collision_flags, flags_size);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_collision_flags: %s\n", cudaGetErrorString(err));
    
    err = cudaMalloc(&dev.d_centerline_x, centerline_size_bytes);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_centerline_x: %s\n", cudaGetErrorString(err));
    
    err = cudaMalloc(&dev.d_centerline_y, centerline_size_bytes);
    if(err != cudaSuccess) printf("CUDA malloc failed for d_centerline_y: %s\n", cudaGetErrorString(err));
    
    return dev;
}

// Free GPU memory
void free_device_memory(device_trajectories& dev) {
    cudaFree(dev.d_noise);
    cudaFree(dev.d_states);
    cudaFree(dev.d_costs);
    cudaFree(dev.d_collision_flags);
    cudaFree(dev.d_centerline_x);
    cudaFree(dev.d_centerline_y);
}

// Run the full GPU pipeline
void run_gpu_pipeline(device_trajectories& dev, carState state, int centerline_size) {
    // Generate noise
    int blocks = (NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    generate_noise_kernel<<<blocks, THREADS_PER_BLOCK>>>(dev.d_noise, NUM_TRAJECTORIES, PREDICTION_HORIZON);
    cudaDeviceSynchronize();
    
    // Simulate and calculate costs
    blocks = (NUM_TRAJECTORIES + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    simulate_and_cost_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        dev.d_noise,
        dev.d_states,
        dev.d_costs,
        dev.d_collision_flags,
        state.x, state.y, state.theta, state.v,
        dev.d_centerline_x,
        dev.d_centerline_y,
        centerline_size,
        dev.track_bounds_x_min, dev.track_bounds_x_max,
        dev.track_bounds_y_min, dev.track_bounds_y_max,
        DT, WHEELBASE, MAX_VELOCITY, MIN_VELOCITY,
        NUM_TRAJECTORIES,
        PREDICTION_HORIZON
    );
    
    cudaDeviceSynchronize();
}