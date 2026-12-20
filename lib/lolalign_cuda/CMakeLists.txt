cmake_minimum_required(VERSION 3.24)
project(lolalign_cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Backends: CUDA where a CUDA compiler exists, Metal (Apple GPUs) on macOS.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(LOLCUDA_HAVE_CUDA_DEFAULT ON)
else()
    set(LOLCUDA_HAVE_CUDA_DEFAULT OFF)
endif()
option(LOLCUDA_BUILD_CUDA "Build the CUDA backend" ${LOLCUDA_HAVE_CUDA_DEFAULT})
option(LOLCUDA_BUILD_METAL "Build the Metal backend (Apple GPUs)" ${APPLE})

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(LOLCUDA_X86 ON)
    set(LOLCUDA_SIMD_FLAGS -mavx2 -mfma)
else()
    set(LOLCUDA_X86 OFF)
    set(LOLCUDA_SIMD_FLAGS "")
endif()

if(LOLCUDA_BUILD_CUDA)
    # Target A100 (sm_80) and H100/H200 (sm_90) natively by default.
    # For RTX 50xx (sm_120) with CUDA >= 12.8 pass -DCMAKE_CUDA_ARCHITECTURES="80;90;120".
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
        set(CMAKE_CUDA_ARCHITECTURES "80;90")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
endif()

set(FOLDSEEK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../foldseek" CACHE PATH "Foldseek source tree (CPU reference)")
option(LOLCUDA_BUILD_REFERENCE "Build CPU reference from Foldseek sources (needed for tests)" ON)

# host-side tables must be computed with the same (FMA-contracting) arithmetic as the CPU code
if(LOLCUDA_X86)
    set_source_files_properties(src/lolalign_host.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-ffp-contract=fast")
else()
    set_source_files_properties(src/lolalign_host.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=fast")
endif()
set_source_files_properties(src/cpuexact_host.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off")

# ---------------------------------------------------------------- CUDA library
if(LOLCUDA_BUILD_CUDA)
    add_library(lolcuda STATIC src/fwbw_batch.cu src/lolalign_kernel.cu src/lolalign_host.cpp src/cpuexact_host.cpp src/fwbw_exact_api.cu src/fwbw_variants_bench.cu)
    target_include_directories(lolcuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(lolcuda PUBLIC CUDA::cudart)
    target_compile_options(lolcuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)
    set_target_properties(lolcuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
    # LOL_A100_TUNING (fwbw_device.cuh) and lolalignFastKernel (fwbw_fast.cuh) use 32-bit scratch indices:
    # the host checks pair sizes when building for sm_80 or sm_90 (or when LOL_A100_TUNING=1 is forced).
    set(LOLCUDA_IDX32_GUARD 0)
    foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        if(arch MATCHES "^(80|90)")
            set(LOLCUDA_IDX32_GUARD 1)
        endif()
    endforeach()
    if(CMAKE_CUDA_FLAGS MATCHES "LOL_A100_TUNING=1")
        set(LOLCUDA_IDX32_GUARD 1)
    endif()
    target_compile_definitions(lolcuda PRIVATE LOLCUDA_IDX32_GUARD=${LOLCUDA_IDX32_GUARD})
endif()

# ---------------------------------------------------------------- Metal library
if(LOLCUDA_BUILD_METAL)
    # The kernels are compiled at run time (no Xcode / offline metal compiler needed): the sources are
    # embedded as one string. LOLMETAL_SRC_DIR=src/metal loads them from disk instead (development).
    set(LM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/lm_shared.h
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/fwbw.metal
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/lolalign.metal)
    set(LM_EMBEDDED ${CMAKE_CURRENT_BINARY_DIR}/metal_gen/lm_kernel_source.cpp)
    string(REPLACE ";" "|" LM_SOURCES_ARG "${LM_SOURCES}")
    add_custom_command(
        OUTPUT ${LM_EMBEDDED}
        COMMAND ${CMAKE_COMMAND} "-DIN=${LM_SOURCES_ARG}" -DOUT=${LM_EMBEDDED}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake
        DEPENDS ${LM_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake
        COMMENT "Embedding the Metal kernel sources"
        VERBATIM)
    add_library(lolmetal STATIC src/metal/lolalign_metal.mm ${LM_EMBEDDED} src/lolalign_host.cpp src/cpuexact_host.cpp)
    target_include_directories(lolmetal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/metal)
    set_source_files_properties(src/metal/lolalign_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(lolmetal PUBLIC "-framework Metal" "-framework Foundation" "-framework IOKit"
                                          "-framework CoreFoundation")
endif()

# ---------------------------------------------------------------- CPU reference
if(LOLCUDA_BUILD_REFERENCE)
    set(MM ${FOLDSEEK_DIR}/lib/mmseqs)
    if(NOT EXISTS ${MM}/src/alignment/Fwbw.cpp)
        message(FATAL_ERROR "Foldseek sources not found at FOLDSEEK_DIR=${FOLDSEEK_DIR}")
    endif()
    # Fwbw.cpp minus the trailing `int fwbw(int argc, ...)` module entry point (needs the whole mmseqs DB layer).
    set(FWBW_TRIMMED ${CMAKE_CURRENT_BINARY_DIR}/ref_gen/Fwbw_trimmed.cpp)
    add_custom_command(
        OUTPUT ${FWBW_TRIMMED}
        COMMAND ${CMAKE_COMMAND} -DIN=${MM}/src/alignment/Fwbw.cpp -DOUT=${FWBW_TRIMMED}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/trim_fwbw.cmake
        DEPENDS ${MM}/src/alignment/Fwbw.cpp ${CMAKE_CURRENT_SOURCE_DIR}/cmake/trim_fwbw.cmake
        COMMENT "Trimming Fwbw.cpp for the CPU reference")
    # LoLAlign.cpp with trace hooks (ref/lol_dump.h). The hooks match the reference revision of
    # docs/NOTES.md; LOLCUDA_INSTRUMENT_REF=OFF builds another Foldseek revision without them.
    option(LOLCUDA_INSTRUMENT_REF "Insert the trace hooks into LoLAlign.cpp" ON)
    if(LOLCUDA_INSTRUMENT_REF)
        set(LOLALIGN_INSTR ${CMAKE_CURRENT_BINARY_DIR}/ref_gen/LoLAlign_instr.cpp)
        add_custom_command(
            OUTPUT ${LOLALIGN_INSTR}
            COMMAND ${CMAKE_COMMAND} -DIN=${FOLDSEEK_DIR}/src/strucclustutils/LoLAlign.cpp -DOUT=${LOLALIGN_INSTR}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/instrument_lolalign.cmake
            DEPENDS ${FOLDSEEK_DIR}/src/strucclustutils/LoLAlign.cpp ${CMAKE_CURRENT_SOURCE_DIR}/cmake/instrument_lolalign.cmake
            COMMENT "Instrumenting LoLAlign.cpp for the CPU reference")
    else()
        set(LOLALIGN_INSTR ${FOLDSEEK_DIR}/src/strucclustutils/LoLAlign.cpp)
    endif()
    add_library(lolref STATIC
        ${FWBW_TRIMMED} ${LOLALIGN_INSTR}
        ${MM}/src/commons/Sequence.cpp ${MM}/src/commons/SubstitutionMatrix.cpp ${MM}/src/commons/BaseMatrix.cpp
        ${MM}/src/commons/LambdaCalculation.cpp ${MM}/src/commons/Util.cpp ${MM}/src/commons/Debug.cpp
        ${MM}/src/commons/MemoryMapped.cpp ${MM}/src/commons/MemoryTracker.cpp
        ref/ref_stubs.cpp ref/foldseek_db.cpp ref/cpu_lolalign.cpp ref/lol_tables.cpp)
    if(EXISTS ${FOLDSEEK_DIR}/src/commons/LDDT.cpp)  # newer Foldseek: LoLAlign uses LDDTCalculator
        target_sources(lolref PRIVATE ${FOLDSEEK_DIR}/src/commons/LDDT.cpp)
    endif()
    target_include_directories(lolref PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/ref
        ${MM}/src/commons ${MM}/src/alignment ${MM}/src/prefiltering ${MM}/src/util
        ${MM}/lib/simd ${MM}/lib ${MM}/lib/simde ${MM}/lib/alp ${MM}/lib/xxhash
        ${MM}/lib/zstd/lib ${MM}/lib/ksw2
        ${FOLDSEEK_DIR}/src/commons ${FOLDSEEK_DIR}/src/strucclustutils ${FOLDSEEK_DIR}/src
        ${FOLDSEEK_DIR}/lib ${FOLDSEEK_DIR}/lib/tmalign)
    # Production Foldseek x86 builds use AVX2 (simd.h derives the AVX2 macro from __AVX2__).
    # g++ contracts a*b+c into FMAs for C++ by default (-ffp-contract=fast, also with -std=c++1y);
    # the GPU port mirrors the resulting operation order (docs/NOTES.md, "float parity").
    # On ARM (Apple silicon) simd.h uses NEON through SIMDe; the CPU results are then not
    # bit-identical to the x86 reference.
    target_compile_options(lolref PUBLIC ${LOLCUDA_SIMD_FLAGS} -w)
    target_compile_options(lolref PRIVATE -ffp-contract=fast)
    target_compile_options(lolref PRIVATE -O3)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_compile_definitions(lolref PUBLIC OPENMP=1)
        target_link_libraries(lolref PUBLIC OpenMP::OpenMP_CXX)
    elseif(NOT APPLE)
        message(FATAL_ERROR "OpenMP is required for the CPU reference")
    endif()

    add_executable(lolref_run tools/lolref.cpp)
    target_link_libraries(lolref_run PRIVATE lolref)

    # CPU LoL-align with the scaled-mantissa forward-backward (ref/fwbw_scaled.h) in FwBwAligner, and
    # its benchmark. cmake/scaled_fwbw.cmake patches Fwbw.cpp of the reference revision (like the trace
    # hooks), so these targets follow LOLCUDA_INSTRUMENT_REF.
    if(LOLCUDA_INSTRUMENT_REF)
        set(FWBW_SCALED ${CMAKE_CURRENT_BINARY_DIR}/ref_gen/Fwbw_scaled.cpp)
        add_custom_command(
            OUTPUT ${FWBW_SCALED}
            COMMAND ${CMAKE_COMMAND} -DIN=${FWBW_TRIMMED} -DOUT=${FWBW_SCALED} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scaled_fwbw.cmake
            DEPENDS ${FWBW_TRIMMED} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scaled_fwbw.cmake
            COMMENT "Fwbw.cpp with the scaled forward-backward")
        get_target_property(LOLREF_SOURCES lolref SOURCES)
        list(REMOVE_ITEM LOLREF_SOURCES ${FWBW_TRIMMED})
        add_library(lolref_scaled STATIC ${FWBW_SCALED} ${LOLREF_SOURCES})
        get_target_property(LOLREF_INC lolref INCLUDE_DIRECTORIES)
        target_include_directories(lolref_scaled PUBLIC ${LOLREF_INC})
        target_compile_options(lolref_scaled PUBLIC ${LOLCUDA_SIMD_FLAGS} -w)
        target_compile_options(lolref_scaled PRIVATE -ffp-contract=fast -O3)
        if(OpenMP_CXX_FOUND)
            target_compile_definitions(lolref_scaled PUBLIC OPENMP=1)
            target_link_libraries(lolref_scaled PUBLIC OpenMP::OpenMP_CXX)
        endif()
        add_executable(lolref_scaled_run tools/lolref.cpp)
        target_link_libraries(lolref_scaled_run PRIVATE lolref_scaled)

        add_executable(bench_cpu_scaled bench/bench_cpu_scaled.cpp tests/score_gen.cpp)
        target_include_directories(bench_cpu_scaled PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(bench_cpu_scaled PRIVATE -O3)
        target_link_libraries(bench_cpu_scaled PRIVATE lolref)
    endif()

    if(LOLCUDA_BUILD_METAL)
        add_executable(lolmetal_run tools/lolmetal.cpp)
        target_link_libraries(lolmetal_run PRIVATE lolmetal lolref)
    endif()

    enable_testing()
    if(LOLCUDA_BUILD_CUDA)
        add_executable(lolgpu_run tools/lolgpu.cpp)
        target_link_libraries(lolgpu_run PRIVATE lolcuda lolref)

        add_executable(bench_variants bench/bench_variants.cpp tests/score_gen.cpp)
        target_include_directories(bench_variants PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(bench_variants PRIVATE lolcuda)

        # tests/cpu_ref.h uses FwBwAligner internals of the reference revision (LOLCUDA_INSTRUMENT_REF)
        if(LOLCUDA_INSTRUMENT_REF)
            add_executable(test_fwbw tests/test_fwbw.cpp tests/score_gen.cpp)
            target_link_libraries(test_fwbw PRIVATE lolcuda lolref)

            add_executable(bench_fwbw bench/bench_fwbw.cpp tests/score_gen.cpp)
            target_include_directories(bench_fwbw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
            target_link_libraries(bench_fwbw PRIVATE lolcuda lolref)

            add_executable(test_fwbw_exact_gpu tests/test_fwbw_exact_gpu.cpp tests/score_gen.cpp)
            target_link_libraries(test_fwbw_exact_gpu PRIVATE lolcuda lolref)

            add_test(NAME fwbw_parity COMMAND test_fwbw)
            add_test(NAME fwbw_exact_gpu COMMAND test_fwbw_exact_gpu)
        endif()
    endif()

    if(LOLCUDA_INSTRUMENT_REF)  # FwBwAligner internals of the reference revision
        add_executable(test_fwbw_exact tests/test_fwbw_exact.cpp tests/score_gen.cpp)
        target_include_directories(test_fwbw_exact PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(test_fwbw_exact PRIVATE lolref)
        # the emulation spells out every fused / unfused operation itself
        target_compile_options(test_fwbw_exact PRIVATE -ffp-contract=off)
        add_test(NAME fwbw_cpuexact COMMAND test_fwbw_exact)
    endif()

    add_executable(test_glibc_mathf tests/test_glibc_mathf.cpp)
    target_include_directories(test_glibc_mathf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_glibc_mathf PRIVATE -ffp-contract=off)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_glibc_mathf PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME glibc_mathf COMMAND test_glibc_mathf)
endif()
