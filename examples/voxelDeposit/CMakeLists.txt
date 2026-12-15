project(voxelDeposit LANGUAGES CXX)

add_executable(${PROJECT_NAME} "${PROJECT_NAME}.cpp")
target_link_libraries(${PROJECT_NAME} PRIVATE ViennaPS)
target_compile_definitions(${PROJECT_NAME}
                           PRIVATE VIENNAPS_MECHANISM_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../surfaceChemistry/reactions")

add_dependencies(ViennaPS_Examples ${PROJECT_NAME})

# the same driver in 3D (VD_DIM=3): a trench along y over PMC_YEXT nm with
# mirrored sides, the cell set alone unless LS_ONLY is set, for the slab 4
# cells deep at 0.271 nm
add_executable(voxelDepositTrench3D "${PROJECT_NAME}.cpp")
target_link_libraries(voxelDepositTrench3D PRIVATE ViennaPS)
target_compile_definitions(voxelDepositTrench3D
                           PRIVATE VIENNAPS_MECHANISM_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../surfaceChemistry/reactions"
                                   VD_DIM=3)
