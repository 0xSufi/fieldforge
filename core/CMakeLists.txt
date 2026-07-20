# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(ffdtd LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# sm_61 = Quadro P5000 dev canary, sm_86 = RTX 3090 primary (ROADMAP P1)
set(CMAKE_CUDA_ARCHITECTURES "61;86")

add_library(ffdtd SHARED src/yee1d.cu src/yee3d.cu
    src/yee3d_ports.cu
    src/yee3d_march.cu
    src/yee3d_debye.cu
    src/yee3d_sibc.cu
    src/yee3d_render.cu
    src/yee3d_halo.cu)
set_target_properties(ffdtd PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF)

install(TARGETS ffdtd LIBRARY DESTINATION lib)
