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
set(RTS_TEST_RESOLUTION "" CACHE STRING "Optional single WxH resolution override for CTest render tests (e.g. 1920x1080)")
set(RTS_TEST_RESOLUTIONS "1280x720;1920x1080;3840x2160" CACHE STRING "Semicolon-separated list of WxH resolutions for CTest render tests")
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
elseif(RTS_TEST_SCENES)
    set(RTS_ACTIVE_TEST_SCENES "${RTS_TEST_SCENES}")
else()
    set(RTS_ACTIVE_TEST_SCENES "${RTS_DEFAULT_TEST_SCENES}")
endif()

if(RTS_TEST_RESOLUTION)
    set(RTS_ACTIVE_TEST_RESOLUTIONS "${RTS_TEST_RESOLUTION}")
else()
    set(RTS_ACTIVE_TEST_RESOLUTIONS "${RTS_TEST_RESOLUTIONS}")
endif()

function(rts_add_render_test scene_config scene_stem res_width res_height res_tag res_label res_dir test_suffix target technique output_filename warmup_frames frames max_frame_ms timeout_sec category labels)
    set(full_test_name "${scene_stem}_${res_tag}_${test_suffix}")
    add_test(
        NAME ${full_test_name}
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:${target}>
            "${scene_config}"
            "${res_dir}/${output_filename}"
            --technique "${technique}"
            --category "${category}"
            --warmup "${warmup_frames}"
            --frames "${frames}"
            --width "${res_width}"
            --height "${res_height}"
            --offscreen
            --max-frame-ms "${max_frame_ms}"
            --perf-scale "${RTS_PERF_BUDGET_SCALE}"
            --test-name "${full_test_name}"
            --metrics-file "${RTS_TEST_METRICS_FILE}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(${full_test_name} PROPERTIES
        TIMEOUT ${timeout_sec}
        LABELS "${scene_stem};${res_tag};${res_label};${technique};${labels}"
    )
endfunction()

function(rts_add_binary_hard_shadow_test scene_config scene_stem res_width res_height res_tag res_label res_dir ref_image ref_fixture test_suffix target technique output_filename warmup_frames frames max_frame_ms timeout_sec labels min_psnr min_ssim)
    set(full_test_name "${scene_stem}_${res_tag}_${test_suffix}")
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
            "${res_dir}/${output_filename}"
            --technique "${technique}"
            --category "HardShadow"
            --warmup "${warmup_frames}"
            --frames "${frames}"
            --width "${res_width}"
            --height "${res_height}"
            --offscreen
            --max-frame-ms "${max_frame_ms}"
            --perf-scale "${RTS_PERF_BUDGET_SCALE}"
            ${extra_args}
            --test-name "${full_test_name}"
            --metrics-file "${RTS_TEST_METRICS_FILE}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(${full_test_name} PROPERTIES
        TIMEOUT ${timeout_sec}
        LABELS "${scene_stem};${res_tag};${res_label};${technique};${labels}"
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

        # Per-scene ShadowVolumes reference thresholds (open/non-manifold scenes differ inherently from RT)
        set(sv_min_psnr "32.0")
        set(sv_min_ssim "0.98")
        if(scene_stem STREQUAL "QuadBot")
            set(sv_min_psnr "28.0")
            set(sv_min_ssim "0.96")
        elseif(scene_stem STREQUAL "SanDiego")
            set(sv_min_psnr "26.0")
            set(sv_min_ssim "0.95")
        elseif(scene_stem STREQUAL "Sponza")
            set(sv_min_psnr "20.0")
            set(sv_min_ssim "0.93")
        elseif(scene_stem STREQUAL "TreeWithLeaves")
            set(sv_min_psnr "16.0")
            set(sv_min_ssim "0.85")
        elseif(scene_stem STREQUAL "Dragon")
            set(sv_min_psnr "10.0")
            set(sv_min_ssim "0.55")
        endif()

        foreach(res_spec IN LISTS RTS_ACTIVE_TEST_RESOLUTIONS)
            string(REGEX MATCH "^([0-9]+)x([0-9]+)$" _res_match "${res_spec}")
            if(NOT _res_match)
                message(FATAL_ERROR "Invalid resolution '${res_spec}' in RTS_TEST_RESOLUTIONS (expected WxH, e.g. 1920x1080)")
            endif()
            set(res_width "${CMAKE_MATCH_1}")
            set(res_height "${CMAKE_MATCH_2}")
            set(res_tag "${res_width}x${res_height}")
            if(res_tag STREQUAL "1280x720")
                set(res_label "HD")
            elseif(res_tag STREQUAL "1920x1080")
                set(res_label "FullHD")
            elseif(res_tag STREQUAL "3840x2160")
                set(res_label "4K")
            else()
                set(res_label "${res_tag}")
            endif()

            if(res_width GREATER_EQUAL 3840)
                set(hard_budget 1000)
                set(soft_budget 1500)
                set(accurate_budget 40000)
                set(std_timeout 120)
                set(accurate_timeout 240)
                set(rb_adaptive_frames 3)
            else()
                set(hard_budget 500)
                set(soft_budget 750)
                set(accurate_budget 10000)
                set(std_timeout 120)
                set(accurate_timeout 120)
                set(rb_adaptive_frames 5)
            endif()

            set(res_dir "${RTS_TEST_OUTPUT_DIR}/${scene_slug}/${res_tag}")
            set(ref_image "${res_dir}/ray_tracing_hard.png")
            set(ref_fixture "RayTracingReference_${scene_stem}_${res_tag}")

            # 1. Binary Hard Shadows (compared against OptiX ray-tracing reference)
            if(RTS_HAS_OPTIX)
                rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" RayTracing_HardShadow RealTimeShadows RayTracing ray_tracing_hard.png 5 20 ${hard_budget} ${std_timeout} "HardShadow" "RayTracing;HardShadow")
                set_tests_properties("${scene_stem}_${res_tag}_RayTracing_HardShadow" PROPERTIES FIXTURES_SETUP "${ref_fixture}")
                rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" HybridRayTracing_HardShadow RealTimeShadows HybridRayTracing hybrid_ray_tracing_hard.png 5 20 ${hard_budget} ${std_timeout} "HybridRayTracing;HardShadow" 35.0 0.98)
                rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" LeakTracing_HardShadow RealTimeShadows LeakTracing leak_tracing_hard.png 5 20 ${hard_budget} ${std_timeout} "LeakTracing;HardShadow" 35.0 0.98)
            endif()

            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_TraditionalSM       RealTimeShadows TraditionalSM       shadow_mapping_traditional.png           5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow"      20.0 0.90)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_NonConservativeSMSR  RealTimeShadows NonConservativeSMSR  shadow_mapping_non_conservative_smsr.png  5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow;RBSM" 20.0 0.90)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_ShadowSilhouetteMaps RealTimeShadows ShadowSilhouetteMaps shadow_mapping_shadow_silhouette_maps.png 5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow;SSM"  20.0 0.90)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_AliasFreeShadowMaps RealTimeShadows AliasFreeShadowMaps shadow_mapping_alias_free_shadow_maps.png 5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow;AFSM" 35.0 0.98)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_RGSM RealTimeShadows RGSM shadow_mapping_rgsm.png 5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow;RGSM" 28.0 0.96)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowMapping_SPSM RealTimeShadows SPSM shadow_mapping_spsm.png 5 20 ${hard_budget} ${std_timeout} "ShadowMapping;HardShadow;SPSM" 28.0 0.96)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowVolumes_HardShadow          RealTimeShadows ShadowVolumes       shadow_volumes_hard.png                  5 20 ${hard_budget} ${std_timeout} "ShadowVolumes;HardShadow"      ${sv_min_psnr} ${sv_min_ssim})
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowVolumes_CCShadowVolumes     RealTimeShadows CCShadowVolumes     shadow_volumes_cc.png                    5 20 ${hard_budget} ${std_timeout} "ShadowVolumes;HardShadow"      ${sv_min_psnr} ${sv_min_ssim})
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowVolumes_PerTriangleHSV      RealTimeShadows PerTriangleHSV      shadow_volumes_per_triangle_hsv.png      5 20 ${hard_budget} ${std_timeout} "ShadowVolumes;HardShadow;PTHSV" 35.0 0.98)
            rts_add_binary_hard_shadow_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" "${ref_image}" "${ref_fixture}" ShadowVolumes_ZPPlus              RealTimeShadows ZPPlus              shadow_volumes_zp_plus.png               5 20 ${hard_budget} ${std_timeout} "ShadowVolumes;HardShadow;ZPPlus" ${sv_min_psnr} ${sv_min_ssim})

            # 2. Filtered Hard Shadows (non-binary; excluded from ray-tracing reference comparison)
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_BilinearPCF   RealTimeShadows BilinearPCF   shadow_mapping_bilinear_pcf.png    5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;PCF")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_TricubicPCF   RealTimeShadows TricubicPCF   shadow_mapping_tricubic_pcf.png    5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;PCF")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_VSM           RealTimeShadows VSM           shadow_mapping_vsm.png             5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;VSM")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_ESM           RealTimeShadows ESM           shadow_mapping_esm.png             5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;ESM")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_EVSM          RealTimeShadows EVSM          shadow_mapping_evsm.png            5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;VSM;ESM")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_MSM           RealTimeShadows MSM           shadow_mapping_msm.png             5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;MSM")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_RSMSS         RealTimeShadows RSMSS         shadow_mapping_rsmss.png           5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_RPCFPlusSMSR  RealTimeShadows RPCFPlusSMSR  shadow_mapping_rpcf_plus_smsr.png  5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;PCF")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_RPCFPlusRSMSS RealTimeShadows RPCFPlusRSMSS shadow_mapping_rpcf_plus_rsmss.png 5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;PCF")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" ShadowMapping_EDTSM         RealTimeShadows EDTSM         shadow_mapping_edtsm.png           5 15 ${hard_budget} ${std_timeout} "FilteredHardShadow" "ShadowMapping;FilteredHardShadow;RBSM;EDTSM")

            # 3. Soft Shadow Mapping (15 unchanged baseline techniques)
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_PCSS               RealTimeShadows PCSS               soft_shadow_mapping_pcss.png                 5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SAVSM              RealTimeShadows SAVSM              soft_shadow_mapping_savsm.png                5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_VSSM               RealTimeShadows VSSM               soft_shadow_mapping_vssm.png                 5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_ESSM               RealTimeShadows ESSM               soft_shadow_mapping_essm.png                 5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_MSSM               RealTimeShadows MSSM               soft_shadow_mapping_mssm.png                 5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_RBSSM              RealTimeShadows RBSSM              soft_shadow_mapping_rbssm.png                5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_EDTSSM             RealTimeShadows EDTSSM             soft_shadow_mapping_edtssm.png               5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;PlausibleSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SSPCSS             RealTimeShadows SSPCSS             soft_shadow_mapping_sspcss.png               5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SSABSS             RealTimeShadows SSABSS             soft_shadow_mapping_ssabss.png               5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SSSM               RealTimeShadows SSSM               soft_shadow_mapping_sssm.png                 5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SSRBSSM            RealTimeShadows SSRBSSM            soft_shadow_mapping_ssrbssm.png              5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_SSEDTSSM           RealTimeShadows SSEDTSSM           soft_shadow_mapping_ssedtssm.png             5 15 ${soft_budget}     ${std_timeout}      "SoftShadow" "SoftShadowMapping;ScreenSpaceSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_MonteCarlo         RealTimeShadows MonteCarlo         soft_shadow_mapping_monte_carlo.png          3 5  ${accurate_budget} ${accurate_timeout} "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_AdaptiveSampling   RealTimeShadows AdaptiveSampling   soft_shadow_mapping_adaptive_sampling.png    3 5  ${accurate_budget} ${accurate_timeout} "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
            rts_add_render_test("${scene_config}" "${scene_stem}" "${res_width}" "${res_height}" "${res_tag}" "${res_label}" "${res_dir}" SoftShadowMapping_RBAdaptiveSampling RealTimeShadows RBAdaptiveSampling soft_shadow_mapping_rb_adaptive_sampling.png 2 ${rb_adaptive_frames} ${accurate_budget} ${accurate_timeout} "SoftShadow" "SoftShadowMapping;AccurateSoftShadow")
        endforeach()
    endforeach()
endif()
