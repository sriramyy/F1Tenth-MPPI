cmake_minimum_required(VERSION 3.16)
project(mppi LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_ARCHITECTURES "72")
string(APPEND CMAKE_CUDA_FLAGS " -std=c++17 -gencode arch=compute_72,code=sm_72")
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)

set(MPPI_COMMON_SOURCES
    src/trajectory_generator.cpp
    src/trajectory_sim.cu
    src/ros_functions.cpp
    src/track_handler.cpp
    src/scan_matcher.cpp
)

set(MPPI_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mppi
    ${EIGEN3_INCLUDE_DIR}
    /usr/local/cuda/include
)

set(MPPI_ROS_DEPS
    ament_index_cpp
    rclcpp
    geometry_msgs
    nav_msgs
    sensor_msgs
    ackermann_msgs
    tf2_ros
    visualization_msgs
)

# Main ROS 2 MPPI node
add_executable(mppi_node
    src/mppi_node.cpp
    ${MPPI_COMMON_SOURCES}
)
target_include_directories(mppi_node PRIVATE ${MPPI_INCLUDE_DIRS})
ament_target_dependencies(mppi_node ${MPPI_ROS_DEPS})
target_link_libraries(mppi_node yaml-cpp)

# Install executable and map assets so `ros2 run mppi mppi_node` finds both
install(TARGETS
    mppi_node
    DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
    maps
    DESTINATION share/${PROJECT_NAME}
)

# Unit test suite
if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(mppi_test
        test/test_mppi.cpp
        ${MPPI_COMMON_SOURCES}
    )
    target_include_directories(mppi_test PRIVATE ${MPPI_INCLUDE_DIRS})
    ament_target_dependencies(mppi_test ${MPPI_ROS_DEPS})
    target_link_libraries(mppi_test yaml-cpp)
endif()

ament_package()