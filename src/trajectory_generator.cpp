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

// this file should 
//  generate random trajectory noise -> evaluate the dynamics at each timestep -> calculate the cost at each timestep

using std::list, std::priority_queue, std::unordered_map, std::vector, std::pair;


// returns the costs of all of the trajectories in a max heap (using CUDA to run in parallel)
all_trajectories generate_trajectories_and_costs(carState state) {
    device_trajectories dev = allocate_device_memory(g_track_handler->get_centerline().size());
    
    // Copy track bounds
    dev.track_bounds_x_min = g_track_handler->get_bounds_x_min();
    dev.track_bounds_x_max = g_track_handler->get_bounds_x_max();
    dev.track_bounds_y_min = g_track_handler->get_bounds_y_min();
    dev.track_bounds_y_max = g_track_handler->get_bounds_y_max();
    
    // Copy centerline to GPU
    const auto& centerline = g_track_handler->get_centerline();
    float* h_centerline_x = new float[centerline.size()];
    float* h_centerline_y = new float[centerline.size()];
    
    float* h_costs = new float[NUM_TRAJECTORIES];
    float* h_noise = new float[NUM_TRAJECTORIES * PREDICTION_HORIZON * 2];

    cudaMemcpy(h_costs, dev.d_costs, NUM_TRAJECTORIES * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_noise, dev.d_noise, NUM_TRAJECTORIES * PREDICTION_HORIZON * 2 * sizeof(float), cudaMemcpyDeviceToHost);

    for(size_t i = 0; i < centerline.size(); i++) {
        h_centerline_x[i] = centerline[i].x;
        h_centerline_y[i] = centerline[i].y;
    }
    
    cudaMemcpy(dev.d_centerline_x, h_centerline_x, centerline.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dev.d_centerline_y, h_centerline_y, centerline.size() * sizeof(float), cudaMemcpyHostToDevice);
    
    delete[] h_centerline_x;
    delete[] h_centerline_y;
    
    // put into our structs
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
    }
    
    // delete the original
    delete[] h_costs;
    delete[] h_noise;
    free_device_memory(dev);
    
    return result;
}

// gets the top n trajectories and average both the accel and steering of each to return the average trajectory
trajectory get_average_trajectory(all_trajectories all) {
    trajectory avg;
    avg.input.resize(PREDICTION_HORIZON);
    
    for(int t = 0; t < PREDICTION_HORIZON; t++) {
        float avg_steering = 0, avg_accel = 0;
        for(int i = 0; i < TOP_TRAJECTORIES_NUM && !all.costs.empty(); i++) {
            auto [cost, idx] = all.costs.top();
            all.costs.pop();
            avg_steering += all.trajs[idx].input[t].steering;
            avg_accel += all.trajs[idx].input[t].acceleration;
        }
        avg.input[t].steering = avg_steering / TOP_TRAJECTORIES_NUM;
        avg.input[t].acceleration = avg_accel / TOP_TRAJECTORIES_NUM;
    }
    
    return avg;
}



