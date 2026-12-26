cmake_minimum_required(VERSION 3.22)
project(NeuralTubePlugin VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Required so static libs (RTNeural, BinaryData) link into shared .vst3 on Linux
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Auto-install only optimized Release plugins on macOS so Debug/Sanitizer builds never
# overwrite DAW plugins with unoptimized binaries (and Linux/Windows avoid permission errors)
if(APPLE AND CMAKE_BUILD_TYPE STREQUAL "Release")
    set(SHOULD_COPY_PLUGIN TRUE)
else()
    set(SHOULD_COPY_PLUGIN FALSE)
endif()

# Gate AU format strictly to macOS
set(PLUGIN_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND PLUGIN_FORMATS AU)
endif()

# Configure RTNeural to use XSIMD (ARM NEON on Apple Silicon / SSE-AVX on x86)
# Match RTNEURAL_USE_AVX when the compiler already targets AVX (e.g. GCC x86-64-v3)
# so RTNEURAL_DEFAULT_ALIGNMENT (32B) matches xsimd's 256-bit batch alignment
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#if !defined(__AVX__)
#error no avx
#endif
int main() { return 0; }
" COMPILER_DEFAULTS_TO_AVX)
if(COMPILER_DEFAULTS_TO_AVX)
    set(RTNEURAL_USE_AVX ON CACHE BOOL "Compiler targets AVX; enable 32-byte alignment" FORCE)
endif()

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
if(WIN32)
    target_compile_definitions(NeuralTubeDSP INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    target_compile_options(NeuralTubeDSP INTERFACE /utf-8 /bigobj)
endif()

# Cross-platform app icon assets (macOS .icns / Windows .ico / Linux window icon)
set(ASSET_ICON_BIG   "${CMAKE_CURRENT_SOURCE_DIR}/assets/icons/app_icon_1024.png")
set(ASSET_ICON_SMALL "${CMAKE_CURRENT_SOURCE_DIR}/assets/icons/app_icon_128.png")

# Main VST3 / AU / Standalone Plugin Target
juce_add_plugin(NeuralTubePlugin
    COMPANY_NAME "The Cotton Candy Universe"
    BUNDLE_ID "com.thecottoncandyuniverse.neuraltubehybrid"
    ICON_BIG "${ASSET_ICON_BIG}"
    ICON_SMALL "${ASSET_ICON_SMALL}"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    PLUGIN_MANUFACTURER_CODE YLab
    PLUGIN_CODE NTub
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

# Embed trained weights, cabinet IR, and OFL UI fonts into the binary
set(ASSET_WEIGHTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/weights/tube_gru_h16.json")
set(ASSET_IR      "${CMAKE_CURRENT_SOURCE_DIR}/assets/irs/cab_4x12_48k.wav")
set(ASSET_FONTS
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/Michroma-Regular.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/IBMPlexMono-Regular.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/IBMPlexMono-Bold.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/Jost-Medium.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/Jost-SemiBold.ttf"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/ShareTechMono-Regular.ttf"
)

set(BINARY_ASSET_SOURCES)
if(EXISTS "${ASSET_WEIGHTS}" AND EXISTS "${ASSET_IR}")
    list(APPEND BINARY_ASSET_SOURCES "${ASSET_WEIGHTS}" "${ASSET_IR}")
    target_compile_definitions(NeuralTubePlugin PRIVATE HAS_EMBEDDED_ASSETS=1)
endif()

set(ALL_FONTS_PRESENT TRUE)
foreach(FONT_PATH IN LISTS ASSET_FONTS)
    if(NOT EXISTS "${FONT_PATH}")
        set(ALL_FONTS_PRESENT FALSE)
    endif()
endforeach()

if(ALL_FONTS_PRESENT)
    list(APPEND BINARY_ASSET_SOURCES ${ASSET_FONTS})
    target_compile_definitions(NeuralTubePlugin PRIVATE HAS_EMBEDDED_FONTS=1)
endif()

if(EXISTS "${ASSET_ICON_SMALL}")
    list(APPEND BINARY_ASSET_SOURCES "${ASSET_ICON_SMALL}")
    target_compile_definitions(NeuralTubePlugin PRIVATE HAS_EMBEDDED_ICON=1)
endif()

if(BINARY_ASSET_SOURCES)
    juce_add_binary_data(NeuralTubeAssets SOURCES ${BINARY_ASSET_SOURCES})
    set_target_properties(NeuralTubeAssets PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
    target_link_libraries(NeuralTubePlugin PRIVATE NeuralTubeAssets)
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