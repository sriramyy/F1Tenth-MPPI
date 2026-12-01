#include "ros_functions.h"
#include "mppi_node.h"
#include "trajectory_sim.cuh"
#include <cmath>
#include <algorithm>

rosFunctions::rosFunctions() {
    // Initialize ROS 2 node
    node_ = std::make_shared<rclcpp::Node>("mppi_controller");
    
    // Create publisher for velocity commands
    drive_pub_ = node_->create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/drive", 10);
    
    // Create subscriber for odometry (car state)
    odom_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
        "/odom", 10,
        std::bind(&rosFunctions::odom_callback, this, std::placeholders::_1)
    );
    
    // Create subscriber for laser scan
    laser_sub_ = node_->create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", 10,
        std::bind(&rosFunctions::laser_callback, this, std::placeholders::_1)
    );

    centerline_pub_ = node_->create_publisher<nav_msgs::msg::Path>(
        "/mppi/centerline", rclcpp::QoS(1).transient_local());
    optimal_path_pub_ = node_->create_publisher<nav_msgs::msg::Path>("/mppi/optimal_path", 10);
    rollouts_pub_ = node_->create_publisher<visualization_msgs::msg::Marker>("/mppi/sampled_rollouts", 10);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node_);

    scan_matcher_ = new ScanMatcher();
    current_state_ = {0.0f, 0.0f, 0.0f, 0.0f};
    odometry_estimate_ = {0.0f, 0.0f, 0.0f, 0.0f};
    
    RCLCPP_INFO(node_->get_logger(), "MPPI Controller initialized");
}

rosFunctions::~rosFunctions() {
    delete scan_matcher_;
}

void rosFunctions::publish_centerline(const std::vector<CenterlinePoint>& centerline) {
    nav_msgs::msg::Path path_msg;
    path_msg.header.frame_id = "map";
    path_msg.header.stamp = node_->now();
    for (const auto& pt : centerline) {
        geometry_msgs::msg::PoseStamped pose;
        pose.header = path_msg.header;
        pose.pose.position.x = pt.x;
        pose.pose.position.y = pt.y;
        pose.pose.orientation.w = 1.0;
        path_msg.poses.push_back(pose);
    }
    centerline_pub_->publish(path_msg);
}

void rosFunctions::publish_optimal_trajectory(const carState& state, const trajectory& best_traj) {
    auto now = node_->now();

    // 1. Broadcast map -> base_link TF so RViz renders the car pose and LiDAR scan in map frame
    geometry_msgs::msg::TransformStamped tf_msg;
    tf_msg.header.stamp = now;
    tf_msg.header.frame_id = "map";
    tf_msg.child_frame_id = "mppi_pose";
    tf_msg.transform.translation.x = state.x;
    tf_msg.transform.translation.y = state.y;
    tf_msg.transform.rotation.z = std::sin(state.theta * 0.5f);
    tf_msg.transform.rotation.w = std::cos(state.theta * 0.5f);
    tf_broadcaster_->sendTransform(tf_msg);

    // 2. Roll forward best_traj using the bicycle model to visualize the 50-step planned path
    nav_msgs::msg::Path opt_path;
    opt_path.header.frame_id = "map";
    opt_path.header.stamp = now;

    float x = state.x, y = state.y, theta = state.theta, v = state.v;
    for (const auto& u : best_traj.input) {
        v = std::clamp(v + u.acceleration * DT, MIN_VELOCITY, MAX_VELOCITY);
        x += v * std::cos(theta) * DT;
        y += v * std::sin(theta) * DT;
        theta += (v / WHEELBASE) * std::tan(u.steering) * DT;

        geometry_msgs::msg::PoseStamped pose;
        pose.header = opt_path.header;
        pose.pose.position.x = x;
        pose.pose.position.y = y;
        pose.pose.orientation.z = std::sin(theta * 0.5f);
        pose.pose.orientation.w = std::cos(theta * 0.5f);
        opt_path.poses.push_back(pose);
    }
    optimal_path_pub_->publish(opt_path);
}

void rosFunctions::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    
    odometry_estimate_.x = msg->pose.pose.position.x;
    odometry_estimate_.y = msg->pose.pose.position.y;
    odometry_estimate_.v = msg->twist.twist.linear.x;
    
    // Extract orientation (quaternion to yaw)
    double siny_cosp = 2 * (msg->pose.pose.orientation.w * msg->pose.pose.orientation.z +
                            msg->pose.pose.orientation.x * msg->pose.pose.orientation.y);
    double cosy_cosp = 1 - 2 * (msg->pose.pose.orientation.y * msg->pose.pose.orientation.y +
                                msg->pose.pose.orientation.z * msg->pose.pose.orientation.z);
    odometry_estimate_.theta = std::atan2(siny_cosp, cosy_cosp);
}

void rosFunctions::laser_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
    LaserScan scan;
    scan.ranges.assign(msg->ranges.begin(), msg->ranges.end());
    scan.angle_min = msg->angle_min;
    scan.angle_max = msg->angle_max;
    scan.angle_increment = msg->angle_increment;
    
    std::lock_guard<std::mutex> lock(state_mutex_);
    // Correct odometry with scan matching
    current_state_ = scan_matcher_->update(odometry_estimate_, scan);
}

bool rosFunctions::execute_trajectory(trajectory traj) {
    if(traj.input.empty()) {
        RCLCPP_WARN(node_->get_logger(), "Empty trajectory received");
        return false;
    }
    
    ackermann_msgs::msg::AckermannDriveStamped msg;

    msg.header.stamp = node_->now();
    msg.header.frame_id = "base_link";
    msg.drive.steering_angle = traj.input[0].steering;
    float target_v = current_state_.v;
    int lookahead_steps = std::min<int>(15, traj.input.size());
    for (int i = 0; i < lookahead_steps; ++i) {
        target_v += traj.input[i].acceleration * DT;
    }
    if (target_v > 0.01f && target_v < 0.5f) {
        target_v = 0.5f; // Overcome VESC static friction deadband
    }
    msg.drive.speed = std::clamp(target_v, MIN_VELOCITY, MAX_VELOCITY);
    
    drive_pub_->publish(msg);
    
    RCLCPP_DEBUG(node_->get_logger(), 
        "Executed control: accel=%.3f, steering=%.3f",
        traj.input[0].acceleration, traj.input[0].steering
    );
    
    return true;
}

carState rosFunctions::get_current_car_state() {
    rclcpp::spin_some(node_);  // Process callbacks
    std::lock_guard<std::mutex> lock(state_mutex_);
    return current_state_;
}

void rosFunctions::print(const std::string& message) {
    RCLCPP_INFO(node_->get_logger(), "%s", message.c_str());
}

void rosFunctions::print_info(const std::string& message) {
    RCLCPP_INFO(node_->get_logger(), "%s", message.c_str());
}

void rosFunctions::print_warn(const std::string& message) {
    RCLCPP_WARN(node_->get_logger(), "%s", message.c_str());
}

void rosFunctions::print_error(const std::string& message) {
    RCLCPP_ERROR(node_->get_logger(), "%s", message.c_str());
}