#include <cstdio>
#include "mppi_node.h"
#include "trajectory_generator.h"
#include "track_handler.h"
#include "ros_functions.h"
#include <chrono>
#include <thread>

TrackHandler* g_track_handler = nullptr;

int main(int argc, char* argv[]) {

    rclcpp::init(argc, argv);
    rosFunctions ros;

g_track_handler = new TrackHandler(MAP_CENTERLINE_FILE, MAP_YAML_FILE);
    if(g_track_handler->get_centerline().empty()) {
        ros.print_error("Failed to load track centerline!");
        rclcpp::shutdown();
        return 1;
    }

    ros.publish_centerline(g_track_handler->get_centerline());

    trajectory current_trajectory;
    current_trajectory.input.resize(PREDICTION_HORIZON);

    auto last_execution = std::chrono::steady_clock::now();
    auto control_period = std::chrono::milliseconds(50); // 20 Hz control loop
    
    carState state; 
    bool master_running = true;

    while (master_running && rclcpp::ok()) {
        state = ros.get_current_car_state();
        if (!ros.has_odom()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        auto now = std::chrono::steady_clock::now();
        if(now - last_execution >= control_period) {
            auto gen_start = std::chrono::steady_clock::now();
            
            // 2. Replan on every tick (receding-horizon MPPI)
            auto all_trajs = generate_trajectories_and_costs(state, current_trajectory);
            current_trajectory = get_average_trajectory(all_trajs);
            auto gen_end = std::chrono::steady_clock::now();
            auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                gen_end - gen_start
            ).count();

            // 3. Execute first control action and publish planned path + pose to RViz
            ros.execute_trajectory(current_trajectory);
            ros.publish_optimal_trajectory(state, current_trajectory);
            
            char step_buf[128];
            std::snprintf(step_buf, sizeof(step_buf),
                "replan (%ldms): steering=%.3f, accel=%.3f",
                static_cast<long>(gen_ms),
                current_trajectory.input[0].steering,
                current_trajectory.input[0].acceleration);
            ros.print(step_buf);
            
            last_execution = now;
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    
    delete g_track_handler;
    rclcpp::shutdown();
    return 0;
}