cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(ProstateNeedleSim)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "")
set(EXTENSION_CATEGORY "Simulation")
set(EXTENSION_CONTRIBUTORS "ProstateNeedleSim authors")
set(EXTENSION_DESCRIPTION "Physics-based simulation of transperineal prostate needle insertion with deformable pelvic anatomy (material point method) and a flexible bevel-tip needle. Uses kernels from SlicerTissue (Steve Pieper).")
set(EXTENSION_ICONURL "")
set(EXTENSION_SCREENSHOTURLS "")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
add_subdirectory(ProstateNeedleSim)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
