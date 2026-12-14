cmake_minimum_required(VERSION 3.8)
project(vision_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(robomini_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED)
include_directories(
  include
  ${OpenCV_INCLUDE_DIRS}
  )

add_executable(vision_node src/vision_control.cpp)
target_link_libraries(vision_node PRIVATE ${OpenCV_LIBS})
ament_target_dependencies(vision_node PUBLIC rclcpp sensor_msgs robomini_interfaces)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

install(TARGETS vision_node DESTINATION lib/${PROJECT_NAME})

ament_package()
