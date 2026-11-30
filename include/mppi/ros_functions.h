#pragma once

#include "trajectory_generator.h"
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include "scan_matcher.h"
#include <memory>
#include <mutex>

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
    
public:
    rosFunctions();
    ~rosFunctions();
    
    bool execute_trajectory(trajectory traj);
    carState get_current_car_state();
    
    // Logging functions
    void print(const std::string& message);
    void print_info(const std::string& message);
    void print_warn(const std::string& message);
    void print_error(const std::string& message);
};