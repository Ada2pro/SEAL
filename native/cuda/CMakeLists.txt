# Licensed under the MIT license.

# Stream-ordered pools appeared in 11.2. The peak usage attribute requires 11.3.
find_package(CUDAToolkit 11.3 REQUIRED)

add_library(seal_cuda STATIC
    src/arithmetic.cu
    src/context.cpp
    src/evaluate.cu
    src/evaluator.cpp
    src/keys.cpp
    src/levels.cpp
    src/ntt.cu
    src/ntttables.cpp
    src/rns.cu
    src/runtime.cpp)
add_library(SEAL::seal_cuda ALIAS seal_cuda)
target_include_directories(seal_cuda PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
    $<INSTALL_INTERFACE:${SEAL_INCLUDES_INSTALL_DIR}>)
target_compile_features(seal_cuda PUBLIC cxx_std_17 PRIVATE cuda_std_17)
set_target_properties(seal_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared POSITION_INDEPENDENT_CODE ON)
target_link_libraries(seal_cuda PRIVATE CUDA::cudart)
if(TARGET SEAL::seal)
    target_link_libraries(seal_cuda PUBLIC SEAL::seal)
else()
    target_link_libraries(seal_cuda PUBLIC SEAL::seal_shared)
endif()

option(SEAL_BUILD_CUDA_BOOTSTRAP "Build the experimental CUDA CKKS circuits" OFF)
if(SEAL_BUILD_CUDA_BOOTSTRAP)
    add_library(seal_cuda_ckks STATIC
        ckks/bootstrap.cpp ckks/dft.cpp ckks/diagonal.cu ckks/eval_mod.cpp ckks/linear_transform.cpp ckks/modulus_raise.cpp)
    add_library(SEAL::seal_cuda_ckks ALIAS seal_cuda_ckks)
    target_compile_features(seal_cuda_ckks PUBLIC cxx_std_17 PRIVATE cuda_std_17)
    target_include_directories(seal_cuda_ckks PRIVATE src)
    set_target_properties(seal_cuda_ckks PROPERTIES CUDA_RUNTIME_LIBRARY Shared POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(seal_cuda_ckks PUBLIC SEAL::seal_cuda PRIVATE CUDA::cudart)
    install(TARGETS seal_cuda_ckks EXPORT SEALCudaTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES include/seal/cuda/bootstrap.h include/seal/cuda/linear_transform.h include/seal/cuda/modular_reduction.h
        DESTINATION "${SEAL_INCLUDES_INSTALL_DIR}/seal/cuda")
endif()

if(SEAL_BUILD_TESTS)
    if(NOT TARGET GTest::gtest_main)
        find_package(GTest CONFIG REQUIRED)
    endif()
    add_executable(seal_cuda_test tests/arithmetic.cpp tests/evaluator.cpp tests/keys.cpp tests/ntt.cpp)
    target_include_directories(seal_cuda_test PRIVATE src)
    target_link_libraries(seal_cuda_test PRIVATE SEAL::seal_cuda CUDA::cudart GTest::gtest_main)
    if(SEAL_BUILD_CUDA_BOOTSTRAP)
        target_sources(seal_cuda_test PRIVATE tests/diagonal.cpp tests/linear_transform.cpp tests/modular_reduction.cpp)
        target_include_directories(seal_cuda_test PRIVATE ckks)
        target_link_libraries(seal_cuda_test PRIVATE SEAL::seal_cuda_ckks)
    endif()
endif()

if(SEAL_BUILD_BENCH)
    if(NOT TARGET benchmark::benchmark)
        find_package(benchmark CONFIG REQUIRED)
    endif()
    add_executable(seal_cuda_bench bench/weighted_sum.cpp bench/keys.cpp)
    target_link_libraries(seal_cuda_bench PRIVATE SEAL::seal_cuda benchmark::benchmark)
    if(SEAL_BUILD_CUDA_BOOTSTRAP)
        add_executable(seal_cuda_bootstrap_bench bench/bootstrap.cpp)
        target_link_libraries(seal_cuda_bootstrap_bench PRIVATE SEAL::seal_cuda_ckks)
    endif()
endif()

if(SEAL_BUILD_EXAMPLES)
    add_executable(seal_cuda_example examples/weighted_sum.cpp)
    target_link_libraries(seal_cuda_example PRIVATE SEAL::seal_cuda)
    add_executable(seal_cuda_distance examples/distance.cpp)
    target_link_libraries(seal_cuda_distance PRIVATE SEAL::seal_cuda)
    if(SEAL_BUILD_CUDA_BOOTSTRAP)
        add_executable(seal_cuda_bootstrap examples/bootstrap.cpp)
        target_link_libraries(seal_cuda_bootstrap PRIVATE SEAL::seal_cuda_ckks)
    endif()
endif()

# Keep CUDA dependencies out of the CPU package, even when both are installed.
set(SEAL_CUDA_CONFIG_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/SEALCuda")
configure_package_config_file(
    cmake/SEALCudaConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/SEALCudaConfig.cmake"
    INSTALL_DESTINATION "${SEAL_CUDA_CONFIG_DIR}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SEALCudaConfigVersion.cmake"
    VERSION "${SEAL_VERSION}" COMPATIBILITY SameMinorVersion)
install(TARGETS seal_cuda EXPORT SEALCudaTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/seal/cuda.h DESTINATION "${SEAL_INCLUDES_INSTALL_DIR}/seal")
install(EXPORT SEALCudaTargets NAMESPACE SEAL:: DESTINATION "${SEAL_CUDA_CONFIG_DIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SEALCudaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/SEALCudaConfigVersion.cmake" DESTINATION "${SEAL_CUDA_CONFIG_DIR}")
