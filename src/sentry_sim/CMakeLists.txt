cmake_minimum_required(VERSION 3.8)
project(sentry_sim)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(gazebo REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(sentry_gimbal_stabilizer SHARED src/gimbal/sentry_gimbal_stabilizer.cpp)
add_library(sentry_omni_drive SHARED src/chassis/sentry_omni_drive.cpp)

foreach(target IN ITEMS sentry_gimbal_stabilizer sentry_omni_drive)
  target_compile_features(${target} PUBLIC cxx_std_17)
  target_include_directories(${target} PRIVATE include ${GAZEBO_INCLUDE_DIRS})
  target_link_libraries(${target} ${GAZEBO_LIBRARIES})
  ament_target_dependencies(${target} gazebo_ros rclcpp sensor_msgs geometry_msgs)
  install(TARGETS ${target} LIBRARY DESTINATION lib)
  ament_export_libraries(${target})
endforeach()

ament_target_dependencies(sentry_gimbal_stabilizer std_msgs)
ament_target_dependencies(sentry_omni_drive nav_msgs tf2_ros)

install(PROGRAMS
  scripts/mock_referee_panel.py
  scripts/sentry_arena_marker.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY patrol DESTINATION share/${PROJECT_NAME} FILES_MATCHING PATTERN "*.dae")
install(DIRECTORY worlds urdf launch config rviz
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE
  PATTERN "*.bak" EXCLUDE
)

ament_package()
