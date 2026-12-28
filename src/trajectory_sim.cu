#include "track_handler.h"
#include "trajectory_sim.cuh"
#include "mppi_node.h"
#include <curand_kernel.h>
#include <cmath>
#include <vector>

extern TrackHandler* g_track_handler;

__global__ void generate_noise_kernel(float* d_noise, int num_trajs, int horizon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= num_trajs * horizon * 2) return;
    
    curandState state;
    curand_init(clock64() + idx, idx, 0, &state);
    
    if(idx % 2 == 0) {
        d_noise[idx] = curand_normal(&state) * RANDOM_STEERING;
    } else {
        d_noise[idx] = curand_normal(&state) * RANDOM_ACCEL;
    }
}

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
) {
    int traj_id = blockIdx.x * blockDim.x + threadIdx.x;
    if(traj_id >= num_trajs) return;
    
    float x = init_x, y = init_y, theta = init_theta, v = init_v;
    float total_cost = 0.0f;
    bool collision_detected = false;
    
    for(int t = 0; t < horizon; t++) {
        if(collision_detected) break;

        int noise_idx = traj_id * horizon * 2 + t * 2;
        float steering = fmaxf(-0.42f, fminf(0.42f, d_ref_steering[t] + d_noise[noise_idx]));
        float accel = fmaxf(-1.5f, fminf(1.5f, d_ref_accel[t] + d_noise[noise_idx + 1]));

        // Store full applied control back so host reads (ref + noise)
        d_noise[noise_idx] = steering;
        d_noise[noise_idx + 1] = accel;
        
        x += v * cosf(theta) * dt;
        y += v * sinf(theta) * dt;
        theta += (v / wheelbase) * tanf(steering) * dt;
        v = fmaxf(min_vel, fminf(v + accel * dt, max_vel));
        
        int state_idx = traj_id * horizon * 4 + t * 4;
        d_states[state_idx + 0] = x;
        d_states[state_idx + 1] = y;
        d_states[state_idx + 2] = theta;
        d_states[state_idx + 3] = v;
        
        if(x < bounds_x_min || x > bounds_x_max || y < bounds_y_min || y > bounds_y_max) {
            total_cost += W_COLLISION * 1000.0f * static_cast<float>(horizon - t);
            collision_detected = true;
            break;
        }
        
        float min_centerline_dist = 1e6f;
        int nearest_idx = 0;
        if(centerline_size > 0) {
            for(int i = 0; i < centerline_size; i++) {
                float dx = x - d_centerline_x[i];
                float dy = y - d_centerline_y[i];
                float dist = sqrtf(dx * dx + dy * dy);
                if(dist < min_centerline_dist) {
                    min_centerline_dist = dist;
                    nearest_idx = i;
                }
            }
            float max_half_width = d_centerline_width[nearest_idx];
            if(min_centerline_dist > max_half_width) {
                total_cost += W_COLLISION * 1000.0f * static_cast<float>(horizon - t);
                collision_detected = true;
                break;
            }
        }
        
        float step_cost = 0.0f;
        step_cost += W_CONTROL * (fabsf(steering) + fabsf(accel));
        step_cost += W_TRACK * min_centerline_dist;
        step_cost += W_SPEED * (max_vel - v);
        total_cost += step_cost;
    }
    
    d_costs[traj_id] = total_cost;
    d_collision_flags[traj_id] = collision_detected;
}

device_trajectories allocate_device_memory(int centerline_size) {
    device_trajectories dev;
    size_t noise_size = NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 * sizeof(float);
    size_t ref_size = PREDICTION_HORIZON * sizeof(float);
    size_t states_size = NUM_TRAJECTORIES * PREDICTION_HORIZON * 4 * sizeof(float);
    size_t costs_size = NUM_TRAJECTORIES * sizeof(float);
    size_t flags_size = NUM_TRAJECTORIES * sizeof(bool);
    size_t centerline_size_bytes = centerline_size * sizeof(float);
    
    cudaMalloc(&dev.d_noise, noise_size);
    cudaMalloc(&dev.d_ref_steering, ref_size);
    cudaMalloc(&dev.d_ref_accel, ref_size);
    cudaMalloc(&dev.d_states, states_size);
    cudaMalloc(&dev.d_costs, costs_size);
    cudaMalloc(&dev.d_collision_flags, flags_size);
    cudaMalloc(&dev.d_centerline_x, centerline_size_bytes);
    cudaMalloc(&dev.d_centerline_y, centerline_size_bytes);
    cudaMalloc(&dev.d_centerline_width, centerline_size_bytes);
    
    return dev;
}

void free_device_memory(device_trajectories& dev) {
    cudaFree(dev.d_noise);
    cudaFree(dev.d_ref_steering);
    cudaFree(dev.d_ref_accel);
    cudaFree(dev.d_states);
    cudaFree(dev.d_costs);
    cudaFree(dev.d_collision_flags);
    cudaFree(dev.d_centerline_x);
    cudaFree(dev.d_centerline_y);
    cudaFree(dev.d_centerline_width);
}

void run_gpu_pipeline(device_trajectories& dev, carState state, const trajectory& prev_traj, int centerline_size) {
    // Shift previous optimal trajectory by 1 step to warm-start this cycle
    std::vector<float> h_ref_steering(PREDICTION_HORIZON, 0.0f);
    std::vector<float> h_ref_accel(PREDICTION_HORIZON, 0.0f);
    for (int t = 0; t < PREDICTION_HORIZON - 1; t++) {
        if (t + 1 < static_cast<int>(prev_traj.input.size())) {
            h_ref_steering[t] = prev_traj.input[t + 1].steering;
            h_ref_accel[t] = prev_traj.input[t + 1].acceleration;
        }
    }
    cudaMemcpy(dev.d_ref_steering, h_ref_steering.data(), PREDICTION_HORIZON * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dev.d_ref_accel, h_ref_accel.data(), PREDICTION_HORIZON * sizeof(float), cudaMemcpyHostToDevice);

    int blocks = (NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    generate_noise_kernel<<<blocks, THREADS_PER_BLOCK>>>(dev.d_noise, NUM_TRAJECTORIES, PREDICTION_HORIZON);
    cudaDeviceSynchronize();
    
    blocks = (NUM_TRAJECTORIES + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    simulate_and_cost_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        dev.d_noise,
        dev.d_ref_steering,
        dev.d_ref_accel,
        dev.d_states,
        dev.d_costs,
        dev.d_collision_flags,
        state.x, state.y, state.theta, state.v,
        dev.d_centerline_x,
        dev.d_centerline_y,
        dev.d_centerline_width,
        centerline_size,
        dev.track_bounds_x_min, dev.track_bounds_x_max,
        dev.track_bounds_y_min, dev.track_bounds_y_max,
        DT, WHEELBASE, MAX_VELOCITY, MIN_VELOCITY,
        NUM_TRAJECTORIES,
        PREDICTION_HORIZON
    );
    cudaDeviceSynchronize();
}