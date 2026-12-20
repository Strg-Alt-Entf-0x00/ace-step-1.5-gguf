add_test(
    NAME acestep_release_e2e
    COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File
        "${CMAKE_CURRENT_SOURCE_DIR}/run_release_e2e.ps1"
        -Example "$<TARGET_FILE:acestep_generate_example>"
        -ModelDirectory "${PROJECT_SOURCE_DIR}/.models"
        -ReferenceAudio "${ACESTEP_E2E_REFERENCE_AUDIO}"
        -OutputDirectory "${ACESTEP_E2E_OUTPUT_DIRECTORY}"
        -LmModelName "${ACESTEP_E2E_LM_MODEL}"
        -DitModelName "${ACESTEP_E2E_DIT_MODEL}"
)
