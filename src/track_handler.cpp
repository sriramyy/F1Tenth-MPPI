#include "track_handler.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <yaml-cpp/yaml.h>
#include <rclcpp/rclcpp.hpp>

TrackHandler::TrackHandler(const std::string& centerline_file, const std::string& yaml_file) {
    std::ifstream csv_file(centerline_file);
    if(!csv_file.is_open()) {
        RCLCPP_ERROR(rclcpp::get_logger("TrackHandler"), 
                     "Could not open centerline file: %s", centerline_file.c_str());
        return;
    }
    
    std::string line;
    while(std::getline(csv_file, line)) {
        std::stringstream ss(line);
        std::string x_str, y_str, left_str, right_str;
        
        if(std::getline(ss, x_str, ',') && std::getline(ss, y_str, ',') && 
            std::getline(ss, left_str, ',') && std::getline(ss, right_str, ',')) {
            try {
                float x = std::stof(x_str);
                float y = std::stof(y_str);
                float left = std::stof(left_str);
                float right = std::stof(right_str);
                centerline.push_back({x, y, left, right});
            } catch(const std::exception& e) {
                RCLCPP_WARN(rclcpp::get_logger("TrackHandler"), 
                           "Failed to parse line: %s", e.what());
                continue;
            }
        }
    }
    csv_file.close();
    
    if(!centerline.empty()) {
        float min_x = centerline[0].x, max_x = centerline[0].x;
        float min_y = centerline[0].y, max_y = centerline[0].y;
        float max_width = 0.0f;
        
        for(const auto& point : centerline) {
            min_x = fminf(min_x, point.x);
            max_x = fmaxf(max_x, point.x);
            min_y = fminf(min_y, point.y);
            max_y = fmaxf(max_y, point.y);
            max_width = fmaxf(max_width, fmaxf(point.left_width, point.right_width));
        }
        
        track_bounds_x_min = min_x - max_width;
        track_bounds_x_max = max_x + max_width;
        track_bounds_y_min = min_y - max_width;
        track_bounds_y_max = max_y + max_width;
        
        RCLCPP_INFO(rclcpp::get_logger("TrackHandler"), 
                   "Loaded %zu centerline points", centerline.size());
    }
}

float TrackHandler::get_centerline_distance(float x, float y) const {
    if(centerline.empty()) return 0.0f;
    
    float min_dist = 1e6;
    for(const auto& point : centerline) {
        float dx = x - point.x;
        float dy = y - point.y;
        float dist = std::sqrt(dx * dx + dy * dy);
        if(dist < min_dist) min_dist = dist;
    }
    return min_dist;
}

bool TrackHandler::is_in_bounds(float x, float y) const {
    return x >= track_bounds_x_min && x <= track_bounds_x_max &&
           y >= track_bounds_y_min && y <= track_bounds_y_max;
}