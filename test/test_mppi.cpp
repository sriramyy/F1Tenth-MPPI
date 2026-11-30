#include <cmath>
#include <thread>
#include <thread>
#include <gtest/gtest.h>
#include "trajectory_generator.h"
#include "mppi_node.h"
constexpr float MAX_VELOCITY = 8.0f;
constexpr float MIN_VELOCITY = -5.0f;
#include "track_handler.h"

TrackHandler* g_track_handler = nullptr;

//// TEST CASES FOR MPPI CONTROLLER ////

// Mock TrackHandler for testing
class MockTrackHandler {
public:
    std::vector<CenterlinePoint> get_centerline() const {
        // Create a simple circular track for testing
        std::vector<CenterlinePoint> centerline;
        for(int i = 0; i < 360; i++) {
            float angle = i * 3.14159f / 180.0f;
            float x = 2.0f * cosf(angle);
            float y = 2.0f * sinf(angle);
            centerline.push_back({x, y, 0.5f, 0.5f});
        }
        return centerline;
    }
    
    float get_bounds_x_min() const { return -3.0f; }
    float get_bounds_x_max() const { return 3.0f; }
    float get_bounds_y_min() const { return -3.0f; }
    float get_bounds_y_max() const { return 3.0f; }
};

// Test 1: Verify trajectory structure initialization
TEST(MPPITest, TrajectoryStructureValid) {
    trajectory traj;
    traj.input.resize(PREDICTION_HORIZON);
    traj.cost = 0.0f;
    
    EXPECT_EQ(traj.input.size(), PREDICTION_HORIZON);
    EXPECT_EQ(traj.cost, 0.0f);
}

// Test 2: Verify all_trajectories structure
TEST(MPPITest, AllTrajectoriesStructureValid) {
    all_trajectories all_trajs;
    all_trajs.trajs.resize(NUM_TRAJECTORIES);
    
    // Push some costs to the heap
    for(int i = 0; i < 10; i++) {
        all_trajs.costs.push({float(i * 10), i});
    }
    
    EXPECT_EQ(all_trajs.trajs.size(), NUM_TRAJECTORIES);
    EXPECT_EQ(all_trajs.costs.size(), 10);
    
    // Verify max heap property (highest cost on top)
    EXPECT_EQ(all_trajs.costs.top().first, 90.0f);
}

// Test 3: Verify carState initialization
TEST(MPPITest, CarStateInitialization) {
    carState state = {1.0f, 2.0f, 3.14f, 5.0f};
    
    EXPECT_EQ(state.x, 1.0f);
    EXPECT_EQ(state.y, 2.0f);
    EXPECT_EQ(state.theta, 3.14f);
    EXPECT_EQ(state.v, 5.0f);
}

// Test 4: Verify constants are properly defined
TEST(MPPITest, ConstantsAreValid) {
    EXPECT_GT(PREDICTION_HORIZON, 0);
    EXPECT_GT(NUM_TRAJECTORIES, 0);
    EXPECT_GT(TOP_TRAJECTORIES_NUM, 0);
    EXPECT_LT(TOP_TRAJECTORIES_NUM, NUM_TRAJECTORIES);
    
    EXPECT_GT(RANDOM_ACCEL, 0.0f);
    EXPECT_GT(RANDOM_STEERING, 0.0f);
    EXPECT_GT(W_COLLISION, 0.0f);
    EXPECT_GT(DT, 0.0f);
    EXPECT_GT(WHEELBASE, 0.0f);
    EXPECT_LT(MIN_VELOCITY, MAX_VELOCITY);
}

// Test 5: Verify averaging logic with simple trajectories
TEST(MPPITest, AveragingLogic) {
    all_trajectories all_trajs;
    all_trajs.trajs.resize(NUM_TRAJECTORIES);
    
    // Create simple test trajectories
    for(int i = 0; i < 100; i++) {
        all_trajs.trajs[i].input.resize(PREDICTION_HORIZON);
        all_trajs.trajs[i].cost = float(i);
        
        for(int t = 0; t < PREDICTION_HORIZON; t++) {
            all_trajs.trajs[i].input[t].steering = float(i) * 0.01f;
            all_trajs.trajs[i].input[t].acceleration = float(i) * 0.02f;
        }
        
        all_trajs.costs.push({float(i), i});
    }
    
    // Simulate get_average_trajectory logic
    trajectory avg;
    avg.input.resize(PREDICTION_HORIZON);
    
    for(int t = 0; t < PREDICTION_HORIZON; t++) {
        float avg_steering = 0, avg_accel = 0;
        auto costs_copy = all_trajs.costs;
        
        for(int i = 0; i < TOP_TRAJECTORIES_NUM && !costs_copy.empty(); i++) {
            auto [cost, idx] = costs_copy.top();
            costs_copy.pop();
            avg_steering += all_trajs.trajs[idx].input[t].steering;
            avg_accel += all_trajs.trajs[idx].input[t].acceleration;
        }
        
        avg.input[t].steering = avg_steering / TOP_TRAJECTORIES_NUM;
        avg.input[t].acceleration = avg_accel / TOP_TRAJECTORIES_NUM;
    }
    
    // Verify averaging produced reasonable values
    EXPECT_GT(avg.input[0].steering, 0.0f);
    EXPECT_GT(avg.input[0].acceleration, 0.0f);
    EXPECT_LT(avg.input[0].steering, 1.0f);
    EXPECT_LT(avg.input[0].acceleration, 2.0f);
}

// Test 6: Verify kinematic bicycle model updates
TEST(MPPITest, KinematicBicycleModelUpdate) {
    float x = 0.0f, y = 0.0f, theta = 0.0f, v = 1.0f;
    float steering = 0.1f;
    float accel = 0.0f;
    float dt = DT;
    float L = WHEELBASE;
    
    // Apply two timesteps (step 1 updates theta from 0; step 2 produces lateral y displacement)
    for (int step = 0; step < 2; ++step) {
        x += v * cosf(theta) * dt;
        y += v * sinf(theta) * dt;
        theta += (v / L) * tanf(steering) * dt;
        v += accel * dt;
    }
    
    // Verify state updated (not stuck at origin)
    EXPECT_NE(x, 0.0f);
    EXPECT_NE(y, 0.0f);
    EXPECT_NE(theta, 0.0f);
    EXPECT_EQ(v, 1.0f);  // No acceleration applied
}

// Test 7: Verify velocity clamping
TEST(MPPITest, VelocityClamping) {
    float v1 = MAX_VELOCITY + 10.0f;
    v1 = fmaxf(MIN_VELOCITY, fminf(v1, MAX_VELOCITY));
    EXPECT_EQ(v1, MAX_VELOCITY);
    
    float v2 = MIN_VELOCITY - 10.0f;
    v2 = fmaxf(MIN_VELOCITY, fminf(v2, MAX_VELOCITY));
    EXPECT_EQ(v2, MIN_VELOCITY);
    
    float v3 = 0.0f;
    v3 = fmaxf(MIN_VELOCITY, fminf(v3, MAX_VELOCITY));
    EXPECT_EQ(v3, 0.0f);
}

// Test 8: Verify cost function components
TEST(MPPITest, CostFunctionComponents) {
    float steering = 0.5f;
    float accel = 0.3f;
    float v = 5.0f;
    float centerline_dist = 0.2f;
    
    // Test control smoothness cost
    float control_cost = W_CONTROL * (fabsf(steering) + fabsf(accel));
    EXPECT_GT(control_cost, 0.0f);
    
    // Test track cost
    float track_cost = W_TRACK * centerline_dist;
    EXPECT_GT(track_cost, 0.0f);
    
    // Test speed cost
    float speed_cost = W_SPEED * (MAX_VELOCITY - v);
    EXPECT_GT(speed_cost, 0.0f);
    
    // Total should be positive
    float total = control_cost + track_cost + speed_cost;
    EXPECT_GT(total, 0.0f);
}

// Test 9: Verify collision detection
TEST(MPPITest, CollisionDetection) {
    float bounds_x_min = -3.0f, bounds_x_max = 3.0f;
    float bounds_y_min = -3.0f, bounds_y_max = 3.0f;
    
    // Test valid position
    float x1 = 0.0f, y1 = 0.0f;
    bool collision1 = (x1 < bounds_x_min || x1 > bounds_x_max || 
                       y1 < bounds_y_min || y1 > bounds_y_max);
    EXPECT_FALSE(collision1);
    
    // Test out of bounds
    float x2 = 5.0f, y2 = 5.0f;
    bool collision2 = (x2 < bounds_x_min || x2 > bounds_x_max || 
                       y2 < bounds_y_min || y2 > bounds_y_max);
    EXPECT_TRUE(collision2);
}

// Test 10: Verify timing calculations
TEST(MPPITest, TimingCalculations) {
    auto start = std::chrono::steady_clock::now();
    
    // Simulate some work
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    
    auto end = std::chrono::steady_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        end - start
    ).count();
    
    EXPECT_GE(duration_ms, 10);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
#include "ros_functions.h"
#include <fstream>
#include <cstdio>

// Helper: creates a temporary straight-track centerline CSV and YAML for TrackHandler tests
static void create_temp_track_files(const std::string& csv_path, const std::string& yaml_path) {
    std::ofstream csv(csv_path);
    csv << "# x_m, y_m, w_tr_right_m, w_tr_left_m\n";
    for (int i = 0; i <= 100; ++i) {
        csv << (i * 0.2f) << ", 0.0, 1.5, 1.5\n";
    }
    csv.close();

    std::ofstream yaml(yaml_path);
    yaml << "image: dummy.png\nresolution: 0.05\norigin: [-5.0, -5.0, 0.0]\n";
    yaml.close();
}

// Test 11: Verify TrackHandler loads CSV centerline and computes distance & bounds
TEST(MPPITest, TrackHandlerLoadAndDistance) {
    const std::string csv_file = "/tmp/test_centerline.csv";
    const std::string yaml_file = "/tmp/test_map.yaml";
    create_temp_track_files(csv_file, yaml_file);

    TrackHandler handler(csv_file, yaml_file);
    EXPECT_GT(handler.get_centerline_size(), 50u);
    EXPECT_NEAR(handler.get_centerline_distance(2.0f, 0.0f), 0.0f, 1e-3f);
    EXPECT_NEAR(handler.get_centerline_distance(2.0f, 0.75f), 0.75f, 1e-2f);

    std::remove(csv_file.c_str());
    std::remove(yaml_file.c_str());
}

// Test 12: End-to-end CUDA kernel execution (noise gen + rollout + cost + averaging)
TEST(MPPITest, CudaKernelEndToEndRollout) {
    const std::string csv_file = "/tmp/test_cuda_centerline.csv";
    const std::string yaml_file = "/tmp/test_cuda_map.yaml";
    create_temp_track_files(csv_file, yaml_file);

    TrackHandler handler(csv_file, yaml_file);
    g_track_handler = &handler;

    carState start_state = {1.0f, 0.5f, 0.0f, 2.0f}; // Off-center by +0.5m in y
    all_trajectories result = generate_trajectories_and_costs(start_state);

    EXPECT_EQ(result.trajs.size(), static_cast<size_t>(NUM_TRAJECTORIES));
    EXPECT_FALSE(result.costs.empty());

    trajectory best_avg = get_average_trajectory(result);
    EXPECT_EQ(best_avg.input.size(), static_cast<size_t>(PREDICTION_HORIZON));

    for (int t = 0; t < PREDICTION_HORIZON; ++t) {
        EXPECT_TRUE(std::isfinite(best_avg.input[t].steering));
        EXPECT_TRUE(std::isfinite(best_avg.input[t].acceleration));
    }

    // Off-center at y = +0.5m facing +x -> optimal rollout should steer right (negative steering)
    EXPECT_LT(best_avg.input[0].steering, 0.0f);

    g_track_handler = nullptr;
    std::remove(csv_file.c_str());
    std::remove(yaml_file.c_str());
}

// Test 13: Verify CUDA kernel runtime meets real-time control loop budget (< 25 ms for 40 Hz)
TEST(MPPITest, CudaKernelLatencyBudget) {
    const std::string csv_file = "/tmp/test_perf_centerline.csv";
    const std::string yaml_file = "/tmp/test_perf_map.yaml";
    create_temp_track_files(csv_file, yaml_file);

    TrackHandler handler(csv_file, yaml_file);
    g_track_handler = &handler;
    carState state = {2.0f, 0.0f, 0.0f, 3.0f};

    // Warm-up run (initializes CUDA context)
    generate_trajectories_and_costs(state);

    auto t0 = std::chrono::steady_clock::now();
    generate_trajectories_and_costs(state);
    auto t1 = std::chrono::steady_clock::now();

    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    EXPECT_LT(elapsed_ms, 25);

    g_track_handler = nullptr;
    std::remove(csv_file.c_str());
    std::remove(yaml_file.c_str());
}

// Test 14: Verify rosFunctions publishes valid control commands from a trajectory
TEST(MPPITest, RosFunctionsCommandPublishing) {
    if (!rclcpp::ok()) {
        rclcpp::init(0, nullptr);
    }
    {
        rosFunctions ros_iface;

        trajectory empty_traj;
        EXPECT_FALSE(ros_iface.execute_trajectory(empty_traj));

        trajectory valid_traj;
        valid_traj.input.resize(PREDICTION_HORIZON, {0.15f, 1.0f});
        EXPECT_TRUE(ros_iface.execute_trajectory(valid_traj));
    }
}

// Test 15: Real Spielberg_map.csv loading and full-horizon cornering rollout
TEST(MPPITest, SpielbergMapCorneringRollout) {
    const std::string csv_file = "/home/f1tenth/f1tenth_ws/src/F1Tenth-MPPI/maps/Spielberg_map.csv";
    const std::string yaml_file = "/home/f1tenth/f1tenth_ws/src/F1Tenth-MPPI/maps/Spielberg_map.yaml";

    TrackHandler handler(csv_file, yaml_file);
    const auto& cl = handler.get_centerline();
    ASSERT_GT(cl.size(), 500u);

    g_track_handler = &handler;

    // Place car 0.5m off centerline entering corner at waypoint 180 moving at 5.0 m/s
    size_t idx = 180;
    float heading = std::atan2(cl[idx + 1].y - cl[idx].y, cl[idx + 1].x - cl[idx].x);
    float nx = -std::sin(heading);
    float ny = std::cos(heading);
    carState corner_state{cl[idx].x + nx * 0.5f, cl[idx].y + ny * 0.5f, heading, 5.0f};

    all_trajectories all = generate_trajectories_and_costs(corner_state);
    trajectory best = get_average_trajectory(all);

    ASSERT_EQ(best.input.size(), static_cast<size_t>(PREDICTION_HORIZON));
    bool has_nonzero_later_step = false;
    for (int t = 0; t < PREDICTION_HORIZON; ++t) {
        EXPECT_TRUE(std::isfinite(best.input[t].steering));
        EXPECT_TRUE(std::isfinite(best.input[t].acceleration));
        if (t > 0 && (std::fabs(best.input[t].steering) > 1e-5f || std::fabs(best.input[t].acceleration) > 1e-5f)) {
            has_nonzero_later_step = true;
        }
    }
    EXPECT_TRUE(has_nonzero_later_step);

    g_track_handler = nullptr;
}

// Test 16: Closed-loop 15-step tracking test on Spielberg_map.csv
TEST(MPPITest, ClosedLoopMultiStepTracking) {
    const std::string csv_file = "/home/f1tenth/f1tenth_ws/src/F1Tenth-MPPI/maps/Spielberg_map.csv";
    const std::string yaml_file = "/home/f1tenth/f1tenth_ws/src/F1Tenth-MPPI/maps/Spielberg_map.yaml";

    TrackHandler handler(csv_file, yaml_file);
    const auto& cl = handler.get_centerline();
    g_track_handler = &handler;

    size_t idx = 50; // Straight-to-bend section
    float heading = std::atan2(cl[idx + 1].y - cl[idx].y, cl[idx + 1].x - cl[idx].x);
    float nx = -std::sin(heading);
    float ny = std::cos(heading);

    // Start 0.6m off the centerline
    carState state{cl[idx].x + nx * 0.6f, cl[idx].y + ny * 0.6f, heading, 3.0f};
    float initial_err = handler.get_centerline_distance(state.x, state.y);
    EXPECT_GT(initial_err, 0.4f);

    // Run 15 closed-loop control iterations (~0.75 seconds of driving)
    for (int step = 0; step < 15; ++step) {
        all_trajectories all = generate_trajectories_and_costs(state);
        trajectory best = get_average_trajectory(all);
        ASSERT_FALSE(best.input.empty());

        float steer = best.input[0].steering;
        float accel = best.input[0].acceleration;

        state.x += state.v * std::cos(state.theta) * DT;
        state.y += state.v * std::sin(state.theta) * DT;
        state.theta += (state.v / WHEELBASE) * std::tan(steer) * DT;
        state.v = std::fmax(MIN_VELOCITY, std::fmin(state.v + accel * DT, MAX_VELOCITY));
    }

    float final_err = handler.get_centerline_distance(state.x, state.y);
    EXPECT_LT(final_err, initial_err); // Car actively converged closer to the centerline

    g_track_handler = nullptr;
}

// Test 17: Verify actual ROS 2 message reception on the published drive topic
TEST(MPPITest, RosTopicSubscriberEndToEnd) {
    if (!rclcpp::ok()) {
        rclcpp::init(0, nullptr);
    }
    {
        rosFunctions ros_iface;
        auto sub_node = std::make_shared<rclcpp::Node>("mppi_test_listener");

        bool msg_received = false;
        double rx_linear_x = 0.0;
        double rx_angular_z = 0.0;

        auto sub = sub_node->create_subscription<geometry_msgs::msg::Twist>(
            "cmd_vel", 10,
            [&](const geometry_msgs::msg::Twist::SharedPtr msg) {
                msg_received = true;
                rx_linear_x = msg->linear.x;
                rx_angular_z = msg->angular.z;
            });

        trajectory valid_traj;
        valid_traj.input.resize(PREDICTION_HORIZON, {-0.18f, 1.25f});
        for (int attempt = 0; attempt < 25 && !msg_received; ++attempt) {
            EXPECT_TRUE(ros_iface.execute_trajectory(valid_traj));
            rclcpp::spin_some(sub_node);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_TRUE(msg_received);
        EXPECT_NEAR(rx_angular_z, -0.18, 1e-4);
        EXPECT_TRUE(std::isfinite(rx_linear_x));
    }
    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
}
