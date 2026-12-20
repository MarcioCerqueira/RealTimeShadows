add_executable(ValidateRenderTest ValidateRenderTest.cpp)

set_target_properties(ValidateRenderTest PROPERTIES
    CXX_STANDARD 17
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

# ShadowMapping (13 hard shadow mapping techniques)
if(TARGET ShadowMapping)
    rts_add_render_test(ShadowMapping_TraditionalSM       ShadowMapping TraditionalSM       shadow_mapping_traditional.png           5 500 "ShadowMapping;HardShadow")
    rts_add_render_test(ShadowMapping_BilinearPCF         ShadowMapping BilinearPCF         shadow_mapping_bilinear_pcf.png          5 500 "ShadowMapping;HardShadow;PCF")
    rts_add_render_test(ShadowMapping_TricubicPCF         ShadowMapping TricubicPCF         shadow_mapping_tricubic_pcf.png          5 500 "ShadowMapping;HardShadow;PCF")
    rts_add_render_test(ShadowMapping_VSM                 ShadowMapping VSM                 shadow_mapping_vsm.png                   5 500 "ShadowMapping;HardShadow;VSM")
    rts_add_render_test(ShadowMapping_ESM                 ShadowMapping ESM                 shadow_mapping_esm.png                   5 500 "ShadowMapping;HardShadow;ESM")
    rts_add_render_test(ShadowMapping_EVSM                ShadowMapping EVSM                shadow_mapping_evsm.png                  5 500 "ShadowMapping;HardShadow;VSM;ESM")
    rts_add_render_test(ShadowMapping_MSM                 ShadowMapping MSM                 shadow_mapping_msm.png                   5 500 "ShadowMapping;HardShadow;MSM")
    rts_add_render_test(ShadowMapping_ConservativeSMSR    ShadowMapping ConservativeSMSR    shadow_mapping_conservative_smsr.png     5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_NonConservativeSMSR ShadowMapping NonConservativeSMSR shadow_mapping_non_conservative_smsr.png 5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_RSMSS               ShadowMapping RSMSS               shadow_mapping_rsmss.png                 5 500 "ShadowMapping;HardShadow;RBSM")
    rts_add_render_test(ShadowMapping_RPCFPlusSMSR        ShadowMapping RPCFPlusSMSR        shadow_mapping_rpcf_plus_smsr.png        5 500 "ShadowMapping;HardShadow;RBSM;PCF")
    rts_add_render_test(ShadowMapping_RPCFPlusRSMSS       ShadowMapping RPCFPlusRSMSS       shadow_mapping_rpcf_plus_rsmss.png       5 500 "ShadowMapping;HardShadow;RBSM;PCF")
    rts_add_render_test(ShadowMapping_EDTSM               ShadowMapping EDTSM               shadow_mapping_edtsm.png                 5 500 "ShadowMapping;HardShadow;RBSM;EDTSM")
endif()

# ShadowVolumes (1 ground-truth stencil shadow volume technique)
if(TARGET ShadowVolumes)
    rts_add_render_test(ShadowVolumes_HardShadow ShadowVolumes HardShadow shadow_volumes_hard.png 5 500 "ShadowVolumes;HardShadow")
endif()

# SoftShadowMapping (15 soft shadow mapping techniques)
if(TARGET SoftShadowMapping)
    # Plausible soft shadows
    rts_add_render_test(SoftShadowMapping_PCSS   SoftShadowMapping PCSS   soft_shadow_mapping_pcss.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_SAVSM  SoftShadowMapping SAVSM  soft_shadow_mapping_savsm.png  5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_VSSM   SoftShadowMapping VSSM   soft_shadow_mapping_vssm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_ESSM   SoftShadowMapping ESSM   soft_shadow_mapping_essm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_MSSM   SoftShadowMapping MSSM   soft_shadow_mapping_mssm.png   5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_RBSSM  SoftShadowMapping RBSSM  soft_shadow_mapping_rbssm.png  5 750 "SoftShadowMapping;PlausibleSoftShadow")
    rts_add_render_test(SoftShadowMapping_EDTSSM SoftShadowMapping EDTSSM soft_shadow_mapping_edtssm.png 5 750 "SoftShadowMapping;PlausibleSoftShadow")

    # Screen-space soft shadows
    rts_add_render_test(SoftShadowMapping_SSPCSS   SoftShadowMapping SSPCSS   soft_shadow_mapping_sspcss.png   5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSABSS   SoftShadowMapping SSABSS   soft_shadow_mapping_ssabss.png   5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSSM     SoftShadowMapping SSSM     soft_shadow_mapping_sssm.png     5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSRBSSM  SoftShadowMapping SSRBSSM  soft_shadow_mapping_ssrbssm.png  5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")
    rts_add_render_test(SoftShadowMapping_SSEDTSSM SoftShadowMapping SSEDTSSM soft_shadow_mapping_ssedtssm.png 5 750 "SoftShadowMapping;ScreenSpaceSoftShadow")

    # Accurate soft shadows
    rts_add_render_test(SoftShadowMapping_MonteCarlo         SoftShadowMapping MonteCarlo         soft_shadow_mapping_monte_carlo.png         2 10000 "SoftShadowMapping;AccurateSoftShadow")
    rts_add_render_test(SoftShadowMapping_AdaptiveSampling   SoftShadowMapping AdaptiveSampling   soft_shadow_mapping_adaptive_sampling.png   2 10000 "SoftShadowMapping;AccurateSoftShadow")
    rts_add_render_test(SoftShadowMapping_RBAdaptiveSampling SoftShadowMapping RBAdaptiveSampling soft_shadow_mapping_rb_adaptive_sampling.png 2 10000 "SoftShadowMapping;AccurateSoftShadow")
endif()
