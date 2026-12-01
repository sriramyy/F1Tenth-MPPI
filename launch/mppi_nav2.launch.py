import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    repo_dir = os.path.expanduser('~/f1tenth_ws/src/F1Tenth-MPPI')
    map_yaml = os.path.join(repo_dir, 'maps', 'gar_maeb.yaml')

    return LaunchDescription([
        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            output='screen',
            parameters=[{'yaml_filename': map_yaml}]
        ),
        Node(
            package='nav2_amcl',
            executable='amcl',
            name='amcl',
            output='screen',
            parameters=[{
                'set_initial_pose': True,
                'initial_pose': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0},
                'base_frame_id': 'base_link',
                'odom_frame_id': 'odom',
                'global_frame_id': 'map',
                'scan_topic': '/scan',
                'min_particles': 500,
                'max_particles': 2000,
                'update_min_d': 0.05,
                'update_min_a': 0.05,
                'laser_model_type': 'likelihood_field',
            }]
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_localization',
            output='screen',
            parameters=[{
                'autostart': True,
                'node_names': ['map_server', 'amcl']
            }]
        ),
        Node(
            package='mppi',
            executable='mppi_node',
            name='mppi_controller',
            cwd=repo_dir,
            output='screen'
        ),
    ])