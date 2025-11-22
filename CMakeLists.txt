cmake_minimum_required(VERSION 3.10)
project(object_detection)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Find OpenCV packages
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV REQUIRED opencv4)

include_directories(${OPENCV_INCLUDE_DIRS})
link_directories(${OPENCV_LIBRARY_DIRS})

set(HEADERS
    include/opencv_detection.hpp
    include/utils.hpp
)

SET(SOURCES
    src/main.cpp
    src/opencv_detection.cpp
    src/utils.cpp
)

add_executable(object_detection ${HEADERS} ${SOURCES})
include_directories(include)
target_link_libraries(object_detection ${OPENCV_LIBRARIES})