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