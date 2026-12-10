cmake_minimum_required(VERSION 3.22)
project(typhoon_kokkos_clipper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Kokkos REQUIRED)

add_library(typhoon_kokkos SHARED
    src/typhoon_kokkos_clipper.cpp
)

target_include_directories(typhoon_kokkos
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(typhoon_kokkos
    PUBLIC
        Kokkos::kokkos
)

set_target_properties(typhoon_kokkos PROPERTIES
    OUTPUT_NAME "typhoon_kokkos"
    CXX_VISIBILITY_PRESET default
)
