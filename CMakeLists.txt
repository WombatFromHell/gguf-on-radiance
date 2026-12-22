cmake_minimum_required(VERSION 3.21)
project(coder_gguf_plugins LANGUAGES CXX)
set(CMAKE_HIP_STANDARD 17)
enable_language(HIP)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(radiance REQUIRED)

# See exports.map. Every plugin here goes through this.
function(q4g_local_symbols target)
  target_link_options(${target} PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
endfunction()

rad_add_plugin(ggufimport quantizers
  SOURCES
    plugins/ggufimport/ggufimport.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant ${CMAKE_CURRENT_SOURCE_DIR}/plugins/ggufimport
)

# P2: Radiance 2.9.0's qwen4exp_fp8, serving a GGUF's own blocks. The local arch/ directory comes
# first, so <arch/rad_block_{gdn,moe}_q.h> are the changed copies; their quoted siblings come from
# the SDK's include/radiance/arch.
rad_add_plugin(qwen4exp_gguf architectures
  SOURCES
    plugins/qwen4exp_gguf/qwen4exp_gguf.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES
    vendor/libquant)
target_compile_definitions(qwen4exp_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
target_include_directories(qwen4exp_gguf BEFORE PRIVATE
  plugins/qwen4exp_gguf
  ${RADIANCE_INCLUDE_DIR}/arch)

q4g_local_symbols(ggufimport)
q4g_local_symbols(qwen4exp_gguf)


# P6: stock museglimmer (dense, bf16/compressed-tensors) serving a GGUF's own blocks. Same mirror
# as qwen4exp_gguf: local arch/rad_gemma_linear.h first for the ggml branch in G4Linear.
rad_add_plugin(museglimmer_gguf architectures
  SOURCES
    plugins/museglimmer_gguf/museglimmer.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES
    vendor/libquant)
target_compile_definitions(museglimmer_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
target_include_directories(museglimmer_gguf BEFORE PRIVATE
  plugins/museglimmer_gguf
  ${RADIANCE_INCLUDE_DIR}/arch)
q4g_local_symbols(museglimmer_gguf)
set(Q4G_LIBQUANT ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant)
rad_add_plugin(q4g_kernels kernels
  SOURCES plugins/q4g_kernels/q4g_plugin.cpp plugins/q4g_kernels/q4g_layout.cpp
          ${Q4G_LIBQUANT}/lq_ggml_planes.cpp ${Q4G_LIBQUANT}/lq_ggml_tables.cpp
  HIP_SOURCES plugins/q4g_kernels/q4g_kernels.hip plugins/q4g_kernels/q4g_fam_i8.hip plugins/q4g_kernels/q4g_wmma.hip
              plugins/q4g_kernels/q4g_hc.hip plugins/q4g_kernels/q4g_fam_gemv.hip plugins/q4g_kernels/q4g_fam_gemvx.hip
  INCLUDES ${Q4G_LIBQUANT} ${CMAKE_CURRENT_SOURCE_DIR}/plugins/q4g_kernels
  GPU_TARGETS gfx1201)
# -DQ4G_FMA in the flags builds the kernels with fused multiply-add (-ffp-contract=fast) to size what
# the exact (unfused, llama.cpp-rounded) arithmetic costs. NOT the same bits; a sizing build only.
if(CMAKE_HIP_FLAGS MATCHES "Q4G_FMA")
  target_compile_options(q4g_kernels PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=fast>)
else()
  target_compile_options(q4g_kernels PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>)
endif()
q4g_local_symbols(q4g_kernels)

# Test only: not for a server's RADIANCE_HOME.
rad_add_plugin(q4g_ref kernels
  SOURCES plugins/q4g_ref/q4g_ref.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/plugins/q4g_kernels)
q4g_local_symbols(q4g_ref)
target_link_options(q4g_kernels PRIVATE -Wl,--no-undefined)
set_target_properties(q4g_ref PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/ref_home/kernels)
find_package(OpenMP REQUIRED)
target_link_libraries(q4g_ref PRIVATE OpenMP::OpenMP_CXX)
