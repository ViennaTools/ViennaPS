project(voxelPMCTrench LANGUAGES CXX)

add_executable(${PROJECT_NAME} "${PROJECT_NAME}.cpp")
target_link_libraries(${PROJECT_NAME} PRIVATE ViennaPS)
# the mechanism files of the surfaceChemistry example, read by the level set too
target_compile_definitions(${PROJECT_NAME}
                           PRIVATE VIENNAPS_MECHANISM_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../surfaceChemistry/reactions")

add_dependencies(ViennaPS_Examples ${PROJECT_NAME})
