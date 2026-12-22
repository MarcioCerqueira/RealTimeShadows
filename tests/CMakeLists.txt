add_executable(ValidateRenderTest ValidateRenderTest.cpp ReportGenerator.cpp)

set_target_properties(ValidateRenderTest PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
rts_configure_static_analysis(ValidateRenderTest)

target_include_directories(ValidateRenderTest SYSTEM PRIVATE "${STB_INCLUDE_DIRS}")

target_compile_definitions(ValidateRenderTest PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS NOMINMAX>
)

set(RTS_TEST_OUTPUT_DIR "${CMAKE_BINARY_DIR}/test_outputs")
set(RTS_TEST_METRICS_FILE "${RTS_TEST_OUTPUT_DIR}/performance_metrics.csv")
set(RTS_TEST_WIDTH "1920" CACHE STRING "Target render width in pixels for CTest render tests")
set(RTS_TEST_HEIGHT "1080" CACHE STRING "Target render height in pixels for CTest render tests")
set(RTS_PERF_BUDGET_SCALE "1.0" CACHE STRING "Multiplier applied to per-technique frame-time budgets (0 disables perf failure)")

add_custom_target(test-report
    COMMAND $<TARGET_FILE:ValidateRenderTest>
        --generate-report
        "${RTS_TEST_METRICS_FILE}"
        "${RTS_TEST_OUTPUT_DIR}/report.html"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Generating HTML shadow evaluation report at ${RTS_TEST_OUTPUT_DIR}/report.html"
    VERBATIM
)

if(RTS_TEST_SCENE)
    set(RTS_ACTIVE_TEST_SCENES "${RTS_TEST_SCENE}")
else()
    set(RTS_ACTIVE_TEST_SCENES "${RTS_TEST_SCENES}")
endif()

function(rts_add_render_test scene_config scene_stem scene_dir test_suffix target technique output_filename frames max_frame_ms category labels)
    set(full_test_name "${scene_stem}_${test_suffix}")
    add_test(
        NAME ${full_test_name}
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:${target}>
            "${scene_config}"
            "${scene_dir}/${output_filename}"
            --technique "${technique}"
            --category "${category}"
            --frames "${frames}"
            --width "${RTS_TEST_WIDTH}"
            --height "${RTS_TEST_HEIGHT}"
            --offscreen
            --max-frame-ms "${max_frame_ms}"
            --perf-scale "${RTS_PERF_BUDGET_SCALE}"
            --test-name "${full_test_name}"
            --metrics-file "${RTS_TEST_METRICS_FILE}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(${full_test_name} PROPERTIES
        TIMEOUT 120
        LABELS "${scene_stem};${labels}"
    )
endfunction()

function(rts_add_binary_hard_shadow_test scene_config scene_stem scene_dir ref_image ref_fixture test_suffix target technique output_filename frames max_frame_ms labels min_psnr min_ssim)
    set(full_test_name "${scene_stem}_${test_suffix}")
    set(extra_args "")
    if(RTS_HAS_OPTIX)
        set(extra_args
            --reference "${ref_image}"
            --min-psnr "${min_psnr}"
            --min-ssim "${min_ssim}"
        )
    endif()
    add_test(
        NAME ${full_test_name}
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:${target}>
            "${scene_config}"
            "${scene_dir}/${output_filename}"
            --technique "${technique}"
            --category "HardShadow"
            --frames "${frames}"
            --width "${RTS_TEST_WIDTH}"
            --height "${RTS_TEST_HEIGHT}"
            --offscreen
            --max-frame-ms "${max_frame_ms}"
            --perf-scale "${RTS_PERF_BUDGET_SCALE}"
            ${extra_args}
            --test-name "${full_test_name}"
            --metrics-file "${RTS_TEST_METRICS_FILE}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(${full_test_name} PROPERTIES
        TIMEOUT 120
        LABELS "${scene_stem};${labels}"
    )
    if(RTS_HAS_OPTIX)
        set_tests_properties(${full_test_name} PROPERTIES
            FIXTURES_REQUIRED "${ref_fixture}"
        )
    endif()
endfunction()

if(TARGET RealTimeShadows)
    foreach(scene_config IN LISTS RTS_ACTIVE_TEST_SCENES)
        get_filename_component(scene_stem "${scene_config}" NAME_WE)
        string(TOLOWER "${scene_stem}" scene_slug)
        set(scene_dir "${RTS_TEST_OUTPUT_DIR}/${scene_slug}")
        set(ref_image "${scene_dir}/ray_tracing_hard.png")
        set(ref_fixture "RayTracingReference_${scene_stem}")

        # 1. Binary Hard Shadows (compared against OptiX ray-tracing reference)
        if(RTS_HAS_OPTIX)
            rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" RayTracing_HardShadow RealTimeShadows RayTracing ray_tracing_hard.png 5 500 "HardShadow" "RayTracing;HardShadow")
            set_tests_properties("${scene_stem}_RayTracing_HardShadow" PROPERTIES FIXTURES_SETUP "${ref_fixture}")
        endif()

        rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${scene_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_TraditionalSM       RealTimeShadows TraditionalSM       shadow_mapping_traditional.png           5 500 "ShadowMapping;HardShadow"      22.0 0.93)
        rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${scene_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_ConservativeSMSR    RealTimeShadows ConservativeSMSR    shadow_mapping_conservative_smsr.png     5 500 "ShadowMapping;HardShadow;RBSM" 22.0 0.93)
        rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${scene_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_NonConservativeSMSR RealTimeShadows NonConservativeSMSR shadow_mapping_non_conservative_smsr.png 5 500 "ShadowMapping;HardShadow;RBSM" 22.0 0.93)
        rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${scene_dir}" "${ref_image}" "${ref_fixture}" ShadowVolumes_HardShadow          RealTimeShadows ShadowVolumes       shadow_volumes_hard.png                  5 500 "ShadowVolumes;HardShadow"      32.0 0.98)

        # 2. Filtered Hard Shadows (non-binary; excluded from ray-tracing reference comparison)
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_BilinearPCF   RealTimeShadows BilinearPCF   shadow_mapping_bilinear_pcf.png    5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;PCF")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_TricubicPCF   RealTimeShadows TricubicPCF   shadow_mapping_tricubic_pcf.png    5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;PCF")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_VSM           RealTimeShadows VSM           shadow_mapping_vsm.png             5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;VSM")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_ESM           RealTimeShadows ESM           shadow_mapping_esm.png             5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;ESM")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_EVSM          RealTimeShadows EVSM          shadow_mapping_evsm.png            5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;VSM;ESM")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_MSM           RealTimeShadows MSM           shadow_mapping_msm.png             5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;MSM")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_RSMSS         RealTimeShadows RSMSS         shadow_mapping_rsmss.png           5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_RPCFPlusSMSR  RealTimeShadows RPCFPlusSMSR  shadow_mapping_rpcf_plus_smsr.png  5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;PCF")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_RPCFPlusRSMSS RealTimeShadows RPCFPlusRSMSS shadow_mapping_rpcf_plus_rsmss.png 5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;PCF")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" ShadowMapping_EDTSM         RealTimeShadows EDTSM         shadow_mapping_edtsm.png           5 500 "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;EDTSM")

        # 3. Soft Shadow Mapping (15 unchanged baseline techniques)
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_PCSS               RealTimeShadows PCSS               soft_shadow_mapping_pcss.png                 5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SAVSM              RealTimeShadows SAVSM              soft_shadow_mapping_savsm.png                5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_VSSM               RealTimeShadows VSSM               soft_shadow_mapping_vssm.png                 5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_ESSM               RealTimeShadows ESSM               soft_shadow_mapping_essm.png                 5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_MSSM               RealTimeShadows MSSM               soft_shadow_mapping_mssm.png                 5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_RBSSM              RealTimeShadows RBSSM              soft_shadow_mapping_rbssm.png                5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_EDTSSM             RealTimeShadows EDTSSM             soft_shadow_mapping_edtssm.png               5 750   "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SSPCSS             RealTimeShadows SSPCSS             soft_shadow_mapping_sspcss.png               5 750   "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SSABSS             RealTimeShadows SSABSS             soft_shadow_mapping_ssabss.png               5 750   "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SSSM               RealTimeShadows SSSM               soft_shadow_mapping_sssm.png                 5 750   "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SSRBSSM            RealTimeShadows SSRBSSM            soft_shadow_mapping_ssrbssm.png              5 750   "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_SSEDTSSM           RealTimeShadows SSEDTSSM           soft_shadow_mapping_ssedtssm.png             5 750   "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_MonteCarlo         RealTimeShadows MonteCarlo         soft_shadow_mapping_monte_carlo.png          2 10000 "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_AdaptiveSampling   RealTimeShadows AdaptiveSampling   soft_shadow_mapping_adaptive_sampling.png    2 10000 "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
        rts_add_render_test("${scene_config}" "${scene_stem}" "${scene_dir}" SoftShadowMapping_RBAdaptiveSampling RealTimeShadows RBAdaptiveSampling soft_shadow_mapping_rb_adaptive_sampling.png 2 10000 "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
    endforeach()
endif()
