add_executable(ValidateRenderTest ValidateRenderTest.cpp)

set_target_properties(ValidateRenderTest PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
rts_configure_static_analysis(ValidateRenderTest)

target_include_directories(ValidateRenderTest PRIVATE ${OpenCV_INCLUDE_DIRS})

target_compile_definitions(ValidateRenderTest PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS NOMINMAX>
)

target_link_libraries(ValidateRenderTest PRIVATE ${OpenCV_LIBS})

set(RTS_TEST_OUTPUT_DIR "${CMAKE_BINARY_DIR}/test_outputs")
set(RTS_TEST_METRICS_FILE "${RTS_TEST_OUTPUT_DIR}/performance_metrics.csv")
set(RTS_TEST_WIDTH "1920" CACHE STRING "Target render width in pixels for CTest render tests")
set(RTS_TEST_HEIGHT "1080" CACHE STRING "Target render height in pixels for CTest render tests")
set(RTS_PERF_BUDGET_SCALE "1.0" CACHE STRING "Multiplier applied to per-technique frame-time budgets (0 disables perf failure)")

function(rts_add_render_test test_name target technique output_filename frames max_frame_ms labels)
    add_test(
        NAME ${test_name}
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:${target}>
            "${RTS_TEST_SCENE}"
            "${RTS_TEST_OUTPUT_DIR}/${output_filename}"
            --technique "${technique}"
            --frames "${frames}"
            --width "${RTS_TEST_WIDTH}"
            --height "${RTS_TEST_HEIGHT}"
            --offscreen
            --max-frame-ms "${max_frame_ms}"
            --perf-scale "${RTS_PERF_BUDGET_SCALE}"
            --test-name "${test_name}"
            --metrics-file "${RTS_TEST_METRICS_FILE}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(${test_name} PROPERTIES
        TIMEOUT 120
        LABELS "${labels}"
    )
endfunction()

# ShadowMapping (13 hard shadow mapping techniques; EDTSM requires CUDA)
if(TARGET RealTimeShadows)
    rts_add_render_test(ShadowMapping_TraditionalSM       RealTimeShadows TraditionalSM       shadow_mapping_traditional.png           5 500 "ShadowMapping;HardShadow")
    rts_add_render_test(ShadowMapping_BilinearPCF         RealTimeShadows BilinearPCF         shadow_mapping_bilinear_pcf.png          5 500 "ShadowMapping;HardShadow;PCF")
    rts_add_render_test(ShadowMapping_TricubicPCF         RealTimeShadows TricubicPCF         shadow_mapping_tricubic_pcf.png          5 500 "ShadowMapping;HardShadow;PCF")
    rts_add_render_test(ShadowMapping_VSM                 RealTimeShadows VSM                 shadow_mapping_vsm.png                   5 500 "ShadowMapping;HardShadow;VSM")
    rts_add_render_test(ShadowMapping_ESM                 RealTimeShadows ESM                 shadow_mapping_esm.png                   5 500 "ShadowMapping;HardShadow;ESM")
    rts_add_render_test(ShadowMapping_EVSM                RealTimeShadows EVSM                shadow_mapping_evsm.png                  5 500 "ShadowMapping;HardShadow;VSM;ESM")
    rts_add_render_test(ShadowMapping_MSM                 RealTimeShadows MSM                 shadow_mapping_msm.png                   5 500 "ShadowMapping;HardShadow;MSM")
    rts_add_render_test(ShadowMapping_ConservativeSMSR    RealTimeShadows ConservativeSMSR    shadow_mapping_conservative_smsr.png     5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_NonConservativeSMSR RealTimeShadows NonConservativeSMSR shadow_mapping_non_conservative_smsr.png 5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_RSMSS               RealTimeShadows RSMSS               shadow_mapping_rsmss.png                 5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_RPCFPlusSMSR        RealTimeShadows RPCFPlusSMSR        shadow_mapping_rpcf_plus_smsr.png        5 500 "ShadowMapping;HardShadow;RBSM;PCF")
    rts_add_render_test(ShadowMapping_RPCFPlusRSMSS       RealTimeShadows RPCFPlusRSMSS       shadow_mapping_rpcf_plus_rsmss.png       5 500 "ShadowMapping;HardShadow;RBSM;PCF")
    if(RTS_HAS_CUDA)
        rts_add_render_test(ShadowMapping_EDTSM           RealTimeShadows EDTSM               shadow_mapping_edtsm.png                 5 500 "ShadowMapping;HardShadow;RBSM;EDTSM")
    endif()

    # ShadowVolumes (1 ground-truth stencil shadow volume technique)
    rts_add_render_test(ShadowVolumes_HardShadow RealTimeShadows HardShadow shadow_volumes_hard.png 5 500 "ShadowVolumes;HardShadow")

    # SoftShadowMapping (15 soft shadow mapping techniques; EDTSSM and SSEDTSSM require CUDA)
    # Plausible soft shadows
    rts_add_render_test(SoftShadowMapping_PCSS   RealTimeShadows PCSS   soft_shadow_mapping_pcss.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_SAVSM  RealTimeShadows SAVSM  soft_shadow_mapping_savsm.png  5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_VSSM   RealTimeShadows VSSM   soft_shadow_mapping_vssm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_ESSM   RealTimeShadows ESSM   soft_shadow_mapping_essm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_MSSM   RealTimeShadows MSSM   soft_shadow_mapping_mssm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_RBSSM  RealTimeShadows RBSSM  soft_shadow_mapping_rbssm.png  5 750 "SoftShadowMapping;PlausibleSoftShadow")
    if(RTS_HAS_CUDA)
        rts_add_render_test(SoftShadowMapping_EDTSSM RealTimeShadows EDTSSM soft_shadow_mapping_edtssm.png 5 750 "SoftShadowMapping;PlausibleSoftShadow")
    endif()

    # Screen-space soft shadows
    rts_add_render_test(SoftShadowMapping_SSPCSS   RealTimeShadows SSPCSS   soft_shadow_mapping_sspcss.png   5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSABSS   RealTimeShadows SSABSS   soft_shadow_mapping_ssabss.png   5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSSM     RealTimeShadows SSSM     soft_shadow_mapping_sssm.png     5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSRBSSM  RealTimeShadows SSRBSSM  soft_shadow_mapping_ssrbssm.png  5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    if(RTS_HAS_CUDA)
        rts_add_render_test(SoftShadowMapping_SSEDTSSM RealTimeShadows SSEDTSSM soft_shadow_mapping_ssedtssm.png 5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    endif()

    # Accurate soft shadows
    rts_add_render_test(SoftShadowMapping_MonteCarlo         RealTimeShadows MonteCarlo         soft_shadow_mapping_monte_carlo.png         2 10000 "SoftShadowMapping;AccurateSoftShadow")
    rts_add_render_test(SoftShadowMapping_AdaptiveSampling   RealTimeShadows AdaptiveSampling   soft_shadow_mapping_adaptive_sampling.png   2 10000 "SoftShadowMapping;AccurateSoftShadow")
    rts_add_render_test(SoftShadowMapping_RBAdaptiveSampling RealTimeShadows RBAdaptiveSampling soft_shadow_mapping_rb_adaptive_sampling.png 2 10000 "SoftShadowMapping;AccurateSoftShadow")
endif()
