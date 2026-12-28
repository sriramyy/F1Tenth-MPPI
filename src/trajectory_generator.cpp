#include "track_handler.h"
extern TrackHandler* g_track_handler;
#include <iostream>
#include "trajectory_generator.h"
#include "mppi_node.h"
#include <list>
#include <queue>
#include <unordered_map>
#include <vector>
#include <utility>
#include "trajectory_sim.cuh"
#include <cmath>
#include <algorithm>

using std::list, std::priority_queue, std::unordered_map, std::vector, std::pair;

namespace {
    device_trajectories g_dev{};
    bool g_dev_initialized = false;
    size_t g_cached_centerline_size = 0;
    const TrackHandler* g_cached_handler = nullptr;
}

void free_persistent_device_memory() {
    if (g_dev_initialized) {
        free_device_memory(g_dev);
        g_dev_initialized = false;
        g_cached_centerline_size = 0;
        g_cached_handler = nullptr;
    }
}

// returns the costs of all of the trajectories in a max heap (using CUDA in parallel)
all_trajectories generate_trajectories_and_costs(carState state, const trajectory& prev_traj) {
    const auto& centerline = g_track_handler->get_centerline();

    if (!g_dev_initialized || g_cached_handler != g_track_handler || g_cached_centerline_size != centerline.size()) {
        free_persistent_device_memory();
        g_dev = allocate_device_memory(centerline.size());
        g_dev.track_bounds_x_min = g_track_handler->get_bounds_x_min();
        g_dev.track_bounds_x_max = g_track_handler->get_bounds_x_max();
        g_dev.track_bounds_y_min = g_track_handler->get_bounds_y_min();
        g_dev.track_bounds_y_max = g_track_handler->get_bounds_y_max();

        std::vector<float> h_centerline_x(centerline.size());
        std::vector<float> h_centerline_y(centerline.size());
        std::vector<float> h_centerline_w(centerline.size());
        for (size_t i = 0; i < centerline.size(); i++) {
            h_centerline_x[i] = centerline[i].x;
            h_centerline_y[i] = centerline[i].y;
            float min_side = std::min(centerline[i].left_width, centerline[i].right_width);
            h_centerline_w[i] = std::max(0.20f, min_side - 0.15f);
        }
        cudaMemcpy(g_dev.d_centerline_x, h_centerline_x.data(), centerline.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(g_dev.d_centerline_y, h_centerline_y.data(), centerline.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(g_dev.d_centerline_width, h_centerline_w.data(), centerline.size() * sizeof(float), cudaMemcpyHostToDevice);
        g_dev_initialized = true;
        g_cached_centerline_size = centerline.size();
        g_cached_handler = g_track_handler;
    }

    // Pass previous trajectory into GPU pipeline
    run_gpu_pipeline(g_dev, state, prev_traj, centerline.size());

    float* h_costs = new float[NUM_TRAJECTORIES];
    float* h_noise = new float[NUM_TRAJECTORIES * PREDICTION_HORIZON * 2];
    cudaMemcpy(h_costs, g_dev.d_costs, NUM_TRAJECTORIES * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_noise, g_dev.d_noise, NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 * sizeof(float), cudaMemcpyDeviceToHost);

    all_trajectories result;
    result.trajs.resize(NUM_TRAJECTORIES);

    for(int i = 0; i < NUM_TRAJECTORIES; i++) {
        result.trajs[i].cost = h_costs[i];
        result.trajs[i].input.resize(PREDICTION_HORIZON);

        for(int t = 0; t < PREDICTION_HORIZON; t++) {
            int noise_idx = i * PREDICTION_HORIZON * 2 + t * 2;
            result.trajs[i].input[t].steering = h_noise[noise_idx];
            result.trajs[i].input[t].acceleration = h_noise[noise_idx + 1];
        }

        result.costs.push({h_costs[i], i});
        if(static_cast<int>(result.costs.size()) > TOP_TRAJECTORIES_NUM) {
            result.costs.pop();
        }
    }

    delete[] h_costs;
    delete[] h_noise;

    return result;
}

trajectory get_average_trajectory(all_trajectories all) {
    trajectory avg;
    avg.input.resize(PREDICTION_HORIZON);

    std::vector<int> top_indices;
    top_indices.reserve(TOP_TRAJECTORIES_NUM);
    while(!all.costs.empty() && static_cast<int>(top_indices.size()) < TOP_TRAJECTORIES_NUM) {
        top_indices.push_back(all.costs.top().second);
        all.costs.pop();
    }

    if(top_indices.empty()) {
        return avg;
    }

    float min_cost = all.trajs[top_indices[0]].cost;
    for(int idx : top_indices) {
        if(all.trajs[idx].cost < min_cost) min_cost = all.trajs[idx].cost;
    }

    const float lambda = 5.0f;
    std::vector<float> weights(top_indices.size());
    float weight_sum = 0.0f;
    for(size_t i = 0; i < top_indices.size(); i++) {
        weights[i] = std::exp(-(all.trajs[top_indices[i]].cost - min_cost) / lambda);
        weight_sum += weights[i];
    }

    for(int t = 0; t < PREDICTION_HORIZON; t++) {
        float avg_steering = 0.0f, avg_accel = 0.0f;
        for(size_t i = 0; i < top_indices.size(); i++) {
            int idx = top_indices[i];
            avg_steering += weights[i] * all.trajs[idx].input[t].steering;
            avg_accel += weights[i] * all.trajs[idx].input[t].acceleration;
        }
        avg.input[t].steering = avg_steering / weight_sum;
        avg.input[t].acceleration = avg_accel / weight_sum;
    }

    return avg;
}
