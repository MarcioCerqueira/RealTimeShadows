add_executable(ValidateRenderTest ValidateRenderTest.cpp)

set_target_properties(ValidateRenderTest PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_include_directories(ValidateRenderTest PRIVATE ${OpenCV_INCLUDE_DIRS})

target_compile_definitions(ValidateRenderTest PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
)

target_link_libraries(ValidateRenderTest PRIVATE ${OpenCV_LIBS})

set(RTS_TEST_OUTPUT_DIR "${CMAKE_BINARY_DIR}/test_outputs")

if(TARGET ShadowMapping)
    add_test(
        NAME ShadowMapping_TraditionalSM
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:ShadowMapping>
            "${RTS_TEST_SCENE}"
            "${RTS_TEST_OUTPUT_DIR}/shadow_mapping_traditional.png"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(ShadowMapping_TraditionalSM PROPERTIES TIMEOUT 120)
endif()

if(TARGET ShadowVolumes)
    add_test(
        NAME ShadowVolumes_HardShadow
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:ShadowVolumes>
            "${RTS_TEST_SCENE}"
            "${RTS_TEST_OUTPUT_DIR}/shadow_volumes_hard.png"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(ShadowVolumes_HardShadow PROPERTIES TIMEOUT 120)
endif()

if(TARGET SoftShadowMapping)
    add_test(
        NAME SoftShadowMapping_PCSS
        COMMAND $<TARGET_FILE:ValidateRenderTest>
            $<TARGET_FILE:SoftShadowMapping>
            "${RTS_TEST_SCENE}"
            "${RTS_TEST_OUTPUT_DIR}/soft_shadow_mapping_pcss.png"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(SoftShadowMapping_PCSS PROPERTIES TIMEOUT 120)
endif()
