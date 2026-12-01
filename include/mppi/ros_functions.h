#pragma once

#include "trajectory_generator.h"
#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include "scan_matcher.h"
#include <memory>
#include <mutex>
#include "nav_msgs/msg/path.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "tf2_ros/transform_broadcaster.h"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "track_handler.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

class rosFunctions {
private:
    std::shared_ptr<rclcpp::Node> node_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr drive_pub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr laser_sub_;
    carState current_state_;
    carState odometry_estimate_;
    ScanMatcher* scan_matcher_;
    mutable std::mutex state_mutex_;
    
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void laser_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg);

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;


    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr centerline_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr optimal_path_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr rollouts_pub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    

public:
    rosFunctions();
    ~rosFunctions();
    
    bool execute_trajectory(trajectory traj);
    carState get_current_car_state();

    void publish_centerline(const std::vector<CenterlinePoint>& centerline);
    void publish_optimal_trajectory(const carState& state, const trajectory& best_traj);

    // Logging functions
    void print(const std::string& message);
    void print_info(const std::string& message);
    void print_warn(const std::string& message);
    void print_error(const std::string& message);
};