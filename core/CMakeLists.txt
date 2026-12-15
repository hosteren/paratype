cmake_minimum_required(VERSION 3.16)
project(paratype_core LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(PARATYPE_CUDA "Enable GGML CUDA backend" OFF)
option(PARATYPE_VULKAN "Enable GGML Vulkan backend" OFF)

if (PARATYPE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    enable_language(CUDA)
endif()

if (PARATYPE_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_compile_definitions(GGML_MAX_NAME=128)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)

set(PARAKEET_SRCS
    parakeet/audio_io.cpp
    parakeet/backend.cpp
    parakeet/common.cpp
    parakeet/conformer.cpp
    parakeet/ctc_decoder.cpp
    parakeet/encoder.cpp
    parakeet/fft.cpp
    parakeet/ggml_graph.cpp
    parakeet/joint.cpp
    parakeet/mel.cpp
    parakeet/mel_gpu.cpp
    parakeet/model.cpp
    parakeet/model_loader.cpp
    parakeet/parakeet.cpp
    parakeet/parakeet_capi.cpp
    parakeet/pos_enc.cpp
    parakeet/prediction.cpp
    parakeet/prompt_kernel.cpp
    parakeet/relpos_attention.cpp
    parakeet/rnnt.cpp
    parakeet/search.cpp
    parakeet/streaming.cpp
    parakeet/streaming_encoder.cpp
    parakeet/subsampling.cpp
    parakeet/tdt.cpp
    parakeet/tokenizer.cpp
    parakeet/transcription.cpp
    parakeet/transcription_json.cpp
    parakeet/transducer_batch.cpp
)

set(BONSAI_SRCS
    bonsai/bonsai_tokenizer.cpp
    bonsai/bonsai_model.cpp
    bonsai/bonsai_infer.cpp
)

set(WHISPER_SRCS
    whisper/src/whisper.cpp
    whisper/src/aneforge/whisper-aneforge.cpp
)

add_library(paratype_core SHARED
    ${PARAKEET_SRCS}
    ${BONSAI_SRCS}
    ${WHISPER_SRCS}
    src/paratype_core.cpp
)

target_compile_definitions(paratype_core PRIVATE
    WHISPER_VERSION="1.9.6"
)

target_include_directories(paratype_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/parakeet
    ${CMAKE_CURRENT_SOURCE_DIR}/parakeet/include
    ${CMAKE_CURRENT_SOURCE_DIR}/bonsai
    ${CMAKE_CURRENT_SOURCE_DIR}/bonsai/include
    ${CMAKE_CURRENT_SOURCE_DIR}/whisper/include
    ${CMAKE_CURRENT_SOURCE_DIR}/whisper/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/src
)

target_link_libraries(paratype_core PRIVATE
    ggml
    ggml-cpu
    ggml-base
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if (TARGET ggml-cuda)
    target_link_libraries(paratype_core PRIVATE ggml-cuda)
    target_compile_definitions(paratype_core PRIVATE GGML_USE_CUDA)
endif()

if (TARGET ggml-vulkan)
    target_link_libraries(paratype_core PRIVATE ggml-vulkan)
    target_compile_definitions(paratype_core PRIVATE GGML_USE_VULKAN)
endif()

add_executable(paratype-bench src/paratype_bench.cpp)
target_link_libraries(paratype-bench PRIVATE paratype_core)
set_target_properties(paratype-bench PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

# Built on request: cmake --build core/build --target parakeet-header-test
add_executable(parakeet-header-test EXCLUDE_FROM_ALL tests/parakeet_header_test.cpp)
target_include_directories(parakeet-header-test PRIVATE parakeet)
target_link_libraries(parakeet-header-test PRIVATE paratype_core ggml ggml-base)
set_target_properties(parakeet-header-test PROPERTIES
    BUILD_RPATH "$ORIGIN"
)

add_executable(bonsai-bench src/bonsai_bench.cpp)
target_link_libraries(bonsai-bench PRIVATE paratype_core)
set_target_properties(bonsai-bench PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

add_executable(paratype-whisper-quantize tools/whisper_quantize.cpp)
target_link_libraries(paratype-whisper-quantize PRIVATE
    ggml
    ggml-base
    Threads::Threads
)
set_target_properties(paratype-whisper-quantize PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
