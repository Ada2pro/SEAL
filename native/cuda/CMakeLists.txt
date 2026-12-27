# Licensed under the MIT license.

find_package(CUDAToolkit 11.2 REQUIRED)

add_library(seal_cuda STATIC
    src/arithmetic.cu
    src/ntt.cu
    src/ntttables.cpp
    src/runtime.cpp)
add_library(SEAL::seal_cuda ALIAS seal_cuda)
target_compile_features(seal_cuda PUBLIC cxx_std_17 PRIVATE cuda_std_17)
set_target_properties(seal_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared POSITION_INDEPENDENT_CODE ON)
target_link_libraries(seal_cuda PRIVATE CUDA::cudart)
if(TARGET SEAL::seal)
    target_link_libraries(seal_cuda PUBLIC SEAL::seal)
else()
    target_link_libraries(seal_cuda PUBLIC SEAL::seal_shared)
endif()

if(SEAL_BUILD_TESTS)
    add_executable(seal_cuda_test tests/arithmetic.cpp tests/ntt.cpp)
    target_include_directories(seal_cuda_test PRIVATE src)
    target_link_libraries(seal_cuda_test PRIVATE SEAL::seal_cuda CUDA::cudart GTest::gtest_main)
endif()
