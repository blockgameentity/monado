# Copyright 2019-2024, Collabora, Ltd.
# Copyright 2025-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: BSL-1.0

##
# Util library
#

add_library(
	comp_util STATIC
	comp_base.h
	comp_base.c
	comp_high_level_render.c
	comp_high_level_render.h
	comp_high_level_scratch.c
	comp_high_level_scratch.h
	comp_layer_accum.h
	comp_layer_accum.c
	comp_render.h
	comp_render_cs.c
	comp_render_gfx.c
	comp_render_helpers.h
	comp_scratch.c
	comp_scratch.h
	comp_semaphore.h
	comp_semaphore.c
	comp_smoothing.c
	comp_smoothing.h
	comp_swapchain.h
	comp_swapchain.c
	comp_sync.h
	comp_sync.c
	comp_vulkan.h
	comp_vulkan.c
	)
target_link_libraries(
	comp_util
	PUBLIC xrt-interfaces comp_includes
	PRIVATE
		aux_util
		aux_os
		aux_vk
		aux_render
		aux_shaders
		aux_allocation
	)

# Headless test of motion smoothing, only built when asked for by name.
if(XRT_HAVE_VULKAN)
	add_executable(
		smoothing_flow_test EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/tests/smoothing_flow_test.c
		)
	target_link_libraries(
		smoothing_flow_test
		PRIVATE
			comp_util
			aux_render
			aux_shaders
			aux_vk
			aux_math
			aux_util
			aux_os
			xrt-interfaces
			m
		)
	target_include_directories(
		smoothing_flow_test PRIVATE ${CMAKE_SOURCE_DIR}/src/xrt/auxiliary
		${CMAKE_SOURCE_DIR}/src/xrt/compositor
		)
endif()
