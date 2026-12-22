add_subdirectory(unit)

if(ACESTEP_BUILD_E2E_TESTS)
    add_subdirectory(integration)
    add_subdirectory(e2e)
endif()
