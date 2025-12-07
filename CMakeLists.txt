cmake_minimum_required(VERSION 3.20)

project(cuda-cpp LANGUAGES CXX CUDA)


add_executable(cuda_cpp 
  main.cu
  random_gen.cpp
)

if (NOT DEFINED KERNEL_ITER)
  set(KERNEL_ITER 10)
endif()
target_compile_definitions(cuda_cpp PRIVATE KERNEL_ITER=${KERNEL_ITER})
message(STATUS "KERNEL_ITER: ${KERNEL_ITER}")


set_property(TARGET cuda_cpp PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# Probably there is a better way to get information that this is a debug mode,
# but this is the only way that worked for all compilers that have been checked.
if (NOT DEFINED CMAKE_BUILD_TYPE OR "${CMAKE_BUILD_TYPE}" STREQUAL "")
  set(build_type "debug")
else()
  string(TOLOWER "${CMAKE_BUILD_TYPE}" build_type)
endif()

if(${build_type} STREQUAL "debug")
  message("DEBUG: ENABLED")
  target_compile_options(cuda_cpp PRIVATE -DDEBUG)
else()
  message("DEBUG: DISABLED")
endif()

