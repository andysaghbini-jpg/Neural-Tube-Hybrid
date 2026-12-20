cmake_minimum_required(VERSION 3.22)
project(NeuralTubePlugin VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Required so static libs (RTNeural, BinaryData) link into shared .vst3 on Linux
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Skip auto-copying into system folders on CI or Windows (avoids permission errors)
if(WIN32 OR DEFINED ENV{CI})
    set(SHOULD_COPY_PLUGIN FALSE)
else()
    set(SHOULD_COPY_PLUGIN TRUE)
endif()

# Gate AU format strictly to macOS
set(PLUGIN_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND PLUGIN_FORMATS AU)
endif()

# Configure RTNeural to use XSIMD (ARM NEON on Apple Silicon / SSE-AVX on x86)
set(RTNEURAL_XSIMD ON CACHE BOOL "Use XSIMD backend" FORCE)
set(RTNEURAL_EIGEN OFF CACHE BOOL "Disable Eigen backend" FORCE)
set(RTNEURAL_STL   OFF CACHE BOOL "Disable STL backend" FORCE)

add_subdirectory(external/JUCE)
add_subdirectory(external/RTNeural)

# C++20 DSP Header Library (Zero JUCE dependency so tests stay fast & headless)
add_library(NeuralTubeDSP INTERFACE)
target_include_directories(NeuralTubeDSP INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/dsp
)
target_link_libraries(NeuralTubeDSP INTERFACE RTNeural)

# Main VST3 / AU / Standalone Plugin Target
juce_add_plugin(NeuralTubePlugin
    COMPANY_NAME "YourAudioLab"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD TRUE
    PLUGIN_MANUFACTURER_CODE YLab
    PLUGIN_CODE NTub
    FORMATS AU VST3 Standalone
    PRODUCT_NAME "NeuralTube Hybrid"
    COPY_PLUGIN_AFTER_BUILD ${SHOULD_COPY_PLUGIN}
    FORMATS ${PLUGIN_FORMATS}
)

target_sources(NeuralTubePlugin PRIVATE
    plugin/PluginProcessor.cpp
    plugin/PluginEditor.cpp
)

target_include_directories(NeuralTubePlugin PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin
)

target_compile_definitions(NeuralTubePlugin PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
)

# Embed trained weights & cabinet IR into the binary once generated
set(ASSET_WEIGHTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/weights/tube_gru_h16.json")
set(ASSET_IR      "${CMAKE_CURRENT_SOURCE_DIR}/assets/irs/cab_4x12_48k.wav")

if(EXISTS "${ASSET_WEIGHTS}" AND EXISTS "${ASSET_IR}")
    juce_add_binary_data(NeuralTubeAssets
        SOURCES
            "${ASSET_WEIGHTS}"
            "${ASSET_IR}"
    )
    # Required for linking static BinaryData into shared .vst3 on Linux CI
    set_target_properties(NeuralTubeAssets PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
    target_link_libraries(NeuralTubePlugin PRIVATE NeuralTubeAssets)
    target_compile_definitions(NeuralTubePlugin PRIVATE HAS_EMBEDDED_ASSETS=1)
endif()

target_link_libraries(NeuralTubePlugin
    PRIVATE
        NeuralTubeDSP
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# Headless Catch2 Unit Tests
include(CTest)
if(BUILD_TESTING)
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
    if(TEST_SOURCES)
        add_subdirectory(external/Catch2)
        add_executable(NeuralTubeTests ${TEST_SOURCES})
        target_link_libraries(NeuralTubeTests PRIVATE
            NeuralTubeDSP
            Catch2::Catch2WithMain
        )
        target_compile_definitions(NeuralTubeTests PRIVATE
            PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        include(Catch)
        catch_discover_tests(NeuralTubeTests)
    endif()
endif()

# headless Real-Time Latency Benchmark (run with --preset release!)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_inference.cpp")
    add_executable(NeuralTubeBench benchmarks/bench_inference.cpp)
    target_link_libraries(NeuralTubeBench PRIVATE NeuralTubeDSP)
    target_compile_definitions(NeuralTubeBench PRIVATE
        PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()