// Copyright 2026, Monado authors.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Motion smoothing: optical flow between the last two app frames.
 * @ingroup comp_util
 */

#include "xrt/xrt_config_build.h"

#include "math/m_api.h"
#include "os/os_threading.h"
#include "util/u_debug.h"
#include "util/u_logging.h"
#include "util/u_misc.h"
#include "util/u_thread_priority.h"
#include "vk/vk_mini_helpers.h"
#include "render/render_interface.h"
#include "render_shaders_interface.h"

#include "comp_smoothing.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef VK_NV_optical_flow

DEBUG_GET_ONCE_FLOAT_OPTION(smoothing_flow_unit, "XRT_SMOOTHING_FLOW_UNIT", 1.0f / 32.0f)
DEBUG_GET_ONCE_BOOL_OPTION(smoothing_debug_stats, "XRT_SMOOTHING_DEBUG_STATS", false)
DEBUG_GET_ONCE_NUM_OPTION(smoothing_perf, "XRT_SMOOTHING_PERF", 1)
DEBUG_GET_ONCE_FLOAT_OPTION(smoothing_fb_error, "XRT_SMOOTHING_FB_ERROR", 1.5f)
DEBUG_GET_ONCE_FLOAT_OPTION(smoothing_max_pixels, "XRT_SMOOTHING_MAX_PIXELS", 160.0f)

//! Flow results that are not written to while the compositor may still read the last two it was given.
#define SLOTS 4
#define GRID 4

#define LUMA_FORMAT VK_FORMAT_R8_UNORM
#define OUT_FORMAT VK_FORMAT_R16G16B16A16_SFLOAT

struct push_constants
{
	float warp[16];
	float pre[4];
	float post[4];
	float tap[4];
};

struct image
{
	VkImage image;
	VkDeviceMemory memory;
	VkImageView view;
	//! Same image as raw integers, for reading in shaders, only the flow images have it.
	VkImageView int_view;
};

struct view_resources
{
	struct image luma[2];
	struct image ref;
	struct image fwd, bwd;
	struct image out[SLOTS];

	VkOpticalFlowSessionNV session;

	VkDescriptorSet ds_prep;
	VkDescriptorSet ds_warp[2]; //!< Indexed by the luma that is warped.
	VkDescriptorSet ds_resolve;
};

//! What the frame before the one in flight looked like, the thing to flow against.
struct history
{
	bool valid;
	uint32_t luma_index; //!< Which luma image holds it.
	int64_t key;
	int64_t time_ns;
	struct xrt_pose pose[COMP_SMOOTHING_MAX_VIEWS];
	struct xrt_fov fov[COMP_SMOOTHING_MAX_VIEWS];
};

struct comp_smoothing
{
	struct vk_bundle *vk;

	uint32_t reduction;
	uint32_t view_count;
	VkExtent2D luma_extent;
	VkExtent2D flow_extent;

	struct view_resources v[COMP_SMOOTHING_MAX_VIEWS];

	VkSampler linear, nearest;
	VkDescriptorSetLayout ds_layout;
	VkPipelineLayout layout;
	VkPipeline prep_pipe, warp_pipe, resolve_pipe;
	VkDescriptorPool pool;

	// One command pool per queue family and thread that records.
	VkCommandPool pool_a, pool_b, pool_c;
	VkCommandBuffer cmd_a, cmd_b, cmd_c;
	VkFence fence_a, fence_b, fence_c;
	VkSemaphore sem_a, sem_b;
	VkQueryPool qp_main, qp_of, qp_resolve;
	uint32_t resolve_ts_bits;
	float timestamp_period;

	//! Read back the left eye result to log what the flow looks like.
	bool debug_stats;
	VkBuffer dbg_buf;
	VkDeviceMemory dbg_mem;
	uint16_t *dbg_ptr;

	//! The image a push is made of, the thing the next push flows against.
	struct history hist;

	//! Worker thread and the one job it works on.
	struct os_thread_helper thread;
	struct
	{
		bool pending;
		bool busy;
		bool has_prev;
		uint32_t cur_luma;
		int64_t key;
		int64_t time_ns;
		int64_t prev_time_ns;
	} job;

	//! Results.
	struct
	{
		struct os_mutex lock;
		bool valid;
		uint32_t slot;
		int64_t key;
		int64_t time_ns;
		int64_t prev_time_ns;
		struct xrt_pose pose[COMP_SMOOTHING_MAX_VIEWS];
		struct xrt_fov fov[COMP_SMOOTHING_MAX_VIEWS];
		uint32_t recent[2]; //!< Slots given out last by get.
		uint32_t last_given;
		struct comp_smoothing_stats stats;
	} res;
};


/*
 *
 * Small helpers.
 *
 */

static inline struct vk_bundle_queue *
resolve_queue(const struct vk_bundle *vk)
{
	return vk->smoothing_queue != NULL ? vk->smoothing_queue : vk->main_queue;
}

static VkResult
create_image(struct comp_smoothing *cs,
             VkFormat format,
             VkExtent2D extent,
             VkImageUsageFlags usage,
             uint32_t of_usage,
             const uint32_t *raw_families,
             uint32_t raw_family_count,
             bool mutable_int,
             const char *name,
             struct image *out)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	uint32_t families[3];
	uint32_t family_count = 0;
	for (uint32_t i = 0; i < raw_family_count; i++) {
		bool dup = false;
		for (uint32_t j = 0; j < family_count; j++) {
			if (families[j] == raw_families[i]) {
				dup = true;
				break;
			}
		}
		if (!dup) {
			families[family_count++] = raw_families[i];
		}
	}
	const bool concurrent = family_count > 1;

	VkOpticalFlowImageFormatInfoNV of_info = {
	    .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV,
	    .usage = of_usage,
	};

	VkImageCreateInfo info = {
	    .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	    .pNext = of_usage != 0 ? &of_info : NULL,
	    .flags = mutable_int ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0,
	    .imageType = VK_IMAGE_TYPE_2D,
	    .format = format,
	    .extent = {extent.width, extent.height, 1},
	    .mipLevels = 1,
	    .arrayLayers = 1,
	    .samples = VK_SAMPLE_COUNT_1_BIT,
	    .tiling = VK_IMAGE_TILING_OPTIMAL,
	    .usage = usage,
	    .sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
	    .queueFamilyIndexCount = concurrent ? family_count : 0,
	    .pQueueFamilyIndices = concurrent ? families : NULL,
	    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	ret = vk->vkCreateImage(vk->device, &info, NULL, &out->image);
	VK_CHK_AND_RET(ret, "vkCreateImage");

	VkMemoryRequirements reqs;
	vk->vkGetImageMemoryRequirements(vk->device, out->image, &reqs);
	ret = vk_alloc_and_bind_image_memory(vk, out->image, &reqs, NULL, name, &out->memory);
	VK_CHK_AND_RET(ret, "vk_alloc_and_bind_image_memory");

	VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	ret = vk_create_view(vk, out->image, VK_IMAGE_VIEW_TYPE_2D, format, range, &out->view);
	VK_CHK_AND_RET(ret, "vk_create_view");

	if (mutable_int) {
		ret = vk_create_view_usage(vk, out->image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16_SINT,
		                           VK_IMAGE_USAGE_SAMPLED_BIT, range, &out->int_view);
		VK_CHK_AND_RET(ret, "vk_create_view_usage");
	}

	return VK_SUCCESS;
}

static void
destroy_image(struct vk_bundle *vk, struct image *i)
{
	D(ImageView, i->int_view);
	D(ImageView, i->view);
	D(Image, i->image);
	DF(Memory, i->memory);
}

static float
half_to_float(uint16_t h)
{
	const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
	float f = e == 0 ? ldexpf((float)m, -24) : (e == 31 ? INFINITY : ldexpf((float)(m + 1024), (int)e - 25));
	return s ? -f : f;
}

static inline uint64_t
ts_delta_ns(const struct comp_smoothing *cs, uint64_t a, uint64_t b, uint32_t valid_bits)
{
	if (valid_bits < 64) {
		uint64_t mask = (1ull << valid_bits) - 1;
		a &= mask;
		b &= mask;
		if (b < a) {
			b += mask + 1;
		}
	}
	return (uint64_t)((double)(b - a) * (double)cs->timestamp_period);
}


/*
 *
 * Setup.
 *
 */

static VkResult
create_pipelines(struct comp_smoothing *cs, const struct render_shaders *shaders)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	VkSamplerCreateInfo nearest = {
	    .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
	    .magFilter = VK_FILTER_NEAREST,
	    .minFilter = VK_FILTER_NEAREST,
	    .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
	    .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	    .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	    .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	ret = vk->vkCreateSampler(vk->device, &nearest, NULL, &cs->nearest);
	VK_CHK_AND_RET(ret, "vkCreateSampler");

	ret = vk_create_sampler(vk, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &cs->linear);
	VK_CHK_AND_RET(ret, "vk_create_sampler");

	VkDescriptorSetLayoutBinding bindings[3] = {
	    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	    {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
	};
	VkDescriptorSetLayoutCreateInfo dsl_info = {
	    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
	    .bindingCount = 3,
	    .pBindings = bindings,
	};
	ret = vk->vkCreateDescriptorSetLayout(vk->device, &dsl_info, NULL, &cs->ds_layout);
	VK_CHK_AND_RET(ret, "vkCreateDescriptorSetLayout");

	VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(struct push_constants)};
	VkPipelineLayoutCreateInfo pl_info = {
	    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
	    .setLayoutCount = 1,
	    .pSetLayouts = &cs->ds_layout,
	    .pushConstantRangeCount = 1,
	    .pPushConstantRanges = &pcr,
	};
	ret = vk->vkCreatePipelineLayout(vk->device, &pl_info, NULL, &cs->layout);
	VK_CHK_AND_RET(ret, "vkCreatePipelineLayout");

	// prep and warp are the same shader.
	VkBool32 from_luma[2] = {VK_FALSE, VK_TRUE};
	VkSpecializationMapEntry from_luma_map = {0, 0, sizeof(VkBool32)};
	VkSpecializationInfo si_prep = {1, &from_luma_map, sizeof(VkBool32), &from_luma[0]};
	VkSpecializationInfo si_warp = {1, &from_luma_map, sizeof(VkBool32), &from_luma[1]};

	ret = vk_create_compute_pipeline(vk, VK_NULL_HANDLE, shaders->smooth_prep_comp, cs->layout, &si_prep,
	                                 &cs->prep_pipe);
	VK_CHK_AND_RET(ret, "vk_create_compute_pipeline");
	ret = vk_create_compute_pipeline(vk, VK_NULL_HANDLE, shaders->smooth_prep_comp, cs->layout, &si_warp,
	                                 &cs->warp_pipe);
	VK_CHK_AND_RET(ret, "vk_create_compute_pipeline");

	struct
	{
		float unit;
		int32_t grid;
		float max_pixels;
		float fb_error;
	} rv = {
	    debug_get_float_option_smoothing_flow_unit(),
	    GRID,
	    debug_get_float_option_smoothing_max_pixels(),
	    debug_get_float_option_smoothing_fb_error(),
	};
	VkSpecializationMapEntry rv_map[4] = {
	    {0, offsetof(__typeof__(rv), unit), sizeof(float)},
	    {1, offsetof(__typeof__(rv), grid), sizeof(int32_t)},
	    {2, offsetof(__typeof__(rv), max_pixels), sizeof(float)},
	    {3, offsetof(__typeof__(rv), fb_error), sizeof(float)},
	};
	VkSpecializationInfo si_resolve = {4, rv_map, sizeof(rv), &rv};
	ret = vk_create_compute_pipeline(vk, VK_NULL_HANDLE, shaders->smooth_resolve_comp, cs->layout, &si_resolve,
	                                 &cs->resolve_pipe);
	VK_CHK_AND_RET(ret, "vk_create_compute_pipeline");

	VkDescriptorPoolSize sizes[2] = {
	    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * 4 * COMP_SMOOTHING_MAX_VIEWS},
	    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 * COMP_SMOOTHING_MAX_VIEWS},
	};
	VkDescriptorPoolCreateInfo dp_info = {
	    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
	    .maxSets = 4 * COMP_SMOOTHING_MAX_VIEWS,
	    .poolSizeCount = 2,
	    .pPoolSizes = sizes,
	};
	ret = vk->vkCreateDescriptorPool(vk->device, &dp_info, NULL, &cs->pool);
	VK_CHK_AND_RET(ret, "vkCreateDescriptorPool");

	return VK_SUCCESS;
}

static void
write_ds(struct comp_smoothing *cs,
         VkDescriptorSet ds,
         VkSampler sampler0,
         VkImageView view0,
         VkImageLayout layout0,
         VkSampler sampler1,
         VkImageView view1,
         VkImageView storage)
{
	struct vk_bundle *vk = cs->vk;

	VkDescriptorImageInfo i0 = {sampler0, view0, layout0};
	VkDescriptorImageInfo i1 = {sampler1, view1, VK_IMAGE_LAYOUT_GENERAL};
	VkDescriptorImageInfo i2 = {VK_NULL_HANDLE, storage, VK_IMAGE_LAYOUT_GENERAL};
	VkWriteDescriptorSet w[3] = {
	    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i0,
	     NULL, NULL},
	    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &i1,
	     NULL, NULL},
	    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i2, NULL,
	     NULL},
	};

	uint32_t count = 0;
	VkWriteDescriptorSet writes[3];
	if (view0 != VK_NULL_HANDLE) {
		writes[count++] = w[0];
	}
	if (view1 != VK_NULL_HANDLE) {
		writes[count++] = w[1];
	}
	if (storage != VK_NULL_HANDLE) {
		writes[count++] = w[2];
	}
	vk->vkUpdateDescriptorSets(vk->device, count, writes, 0, NULL);
}

static VkResult
create_session(struct comp_smoothing *cs, struct view_resources *v)
{
	struct vk_bundle *vk = cs->vk;

	VkOpticalFlowSessionCreateInfoNV info = {
	    .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_INFO_NV,
	    .width = cs->luma_extent.width,
	    .height = cs->luma_extent.height,
	    .imageFormat = LUMA_FORMAT,
	    .flowVectorFormat = VK_FORMAT_R16G16_S10_5_NV,
	    .costFormat = VK_FORMAT_UNDEFINED,
	    .outputGridSize = VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV,
	    .hintGridSize = 0,
	    .performanceLevel = (VkOpticalFlowPerformanceLevelNV)debug_get_num_option_smoothing_perf(),
	    .flags = VK_OPTICAL_FLOW_SESSION_CREATE_BOTH_DIRECTIONS_BIT_NV,
	};

	VkResult ret = vk->vkCreateOpticalFlowSessionNV(vk->device, &info, NULL, &v->session);
	VK_CHK_AND_RET(ret, "vkCreateOpticalFlowSessionNV");
	return VK_SUCCESS;
}

static VkResult
transition_images_to_general(struct vk_bundle *vk,
                             struct vk_bundle_queue *q,
                             VkCommandPool pool,
                             VkCommandBuffer cmd,
                             struct image *const *imgs,
                             uint32_t n)
{
	VkResult ret;

	vk->vkResetCommandPool(vk->device, pool, 0);
	VkCommandBufferBeginInfo bi = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	ret = vk->vkBeginCommandBuffer(cmd, &bi);
	VK_CHK_AND_RET(ret, "vkBeginCommandBuffer");

	VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	for (uint32_t i = 0; i < n; i++) {
		VkImageMemoryBarrier b = {
		    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		    .srcAccessMask = 0,
		    .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .image = imgs[i]->image,
		    .subresourceRange = range,
		};
		vk->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		                         0, 0, NULL, 0, NULL, 1, &b);
	}

	vk->vkEndCommandBuffer(cmd);

	VkSubmitInfo si = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	    .commandBufferCount = 1,
	    .pCommandBuffers = &cmd,
	};
	vk_queue_lock(q);
	ret = vk->vkQueueSubmit(q->queue, 1, &si, VK_NULL_HANDLE);
	if (ret == VK_SUCCESS) {
		ret = vk->vkQueueWaitIdle(q->queue);
	}
	vk_queue_unlock(q);
	VK_CHK_AND_RET(ret, "init submit");

	vk->vkResetCommandPool(vk->device, pool, 0);
	return VK_SUCCESS;
}

static VkResult
init_image_layouts(struct comp_smoothing *cs)
{
	struct vk_bundle *vk = cs->vk;
	struct image *main_imgs[64];
	struct image *flow_imgs[16];
	uint32_t n_main = 0, n_flow = 0;

	for (uint32_t i = 0; i < cs->view_count; i++) {
		struct view_resources *v = &cs->v[i];
		main_imgs[n_main++] = &v->luma[0];
		main_imgs[n_main++] = &v->luma[1];
		main_imgs[n_main++] = &v->ref;
		for (uint32_t s = 0; s < SLOTS; s++) {
			main_imgs[n_main++] = &v->out[s];
		}
		flow_imgs[n_flow++] = &v->fwd;
		flow_imgs[n_flow++] = &v->bwd;
	}

	VkResult ret = transition_images_to_general(vk, vk->main_queue, cs->pool_a, cs->cmd_a, main_imgs, n_main);
	VK_CHK_AND_RET(ret, "init main images");

	ret = transition_images_to_general(vk, resolve_queue(vk), cs->pool_c, cs->cmd_c, flow_imgs, n_flow);
	VK_CHK_AND_RET(ret, "init flow images");
	return VK_SUCCESS;
}

static VkResult
size_and_create_images(struct comp_smoothing *cs, VkExtent2D extent, uint32_t view_count)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	uint32_t w = extent.width / cs->reduction;
	uint32_t h = extent.height / cs->reduction;
	w = MAX(w / GRID * GRID, 32u);
	h = MAX(h / GRID * GRID, 32u);

	cs->luma_extent = (VkExtent2D){w, h};
	cs->flow_extent = (VkExtent2D){w / GRID, h / GRID};
	cs->view_count = view_count;

	const VkImageUsageFlags luma_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const VkImageUsageFlags flow_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	const VkImageUsageFlags out_usage =
	    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

	struct vk_bundle_queue *rq = resolve_queue(vk);
	const uint32_t luma_families[2] = {vk->main_queue->family_index, vk->optical_flow_queue->family_index};
	const uint32_t flow_families[2] = {rq->family_index, vk->optical_flow_queue->family_index};
	const uint32_t out_families[2] = {vk->main_queue->family_index, rq->family_index};

	for (uint32_t i = 0; i < cs->view_count; i++) {
		struct view_resources *v = &cs->v[i];
		const uint32_t in = VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV;

		ret = create_image(cs, LUMA_FORMAT, cs->luma_extent, luma_usage, in, luma_families, 2, false,
		                   "smooth luma0", &v->luma[0]);
		VK_CHK_AND_RET(ret, "create luma0");
		ret = create_image(cs, LUMA_FORMAT, cs->luma_extent, luma_usage, in, luma_families, 2, false,
		                   "smooth luma1", &v->luma[1]);
		VK_CHK_AND_RET(ret, "create luma1");
		ret = create_image(cs, LUMA_FORMAT, cs->luma_extent, luma_usage, in, luma_families, 2, false,
		                   "smooth ref", &v->ref);
		VK_CHK_AND_RET(ret, "create ref");

		const uint32_t out = VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV;
		ret = create_image(cs, VK_FORMAT_R16G16_S10_5_NV, cs->flow_extent, flow_usage, out, flow_families, 2,
		                   true, "smooth fwd", &v->fwd);
		VK_CHK_AND_RET(ret, "create fwd");
		ret = create_image(cs, VK_FORMAT_R16G16_S10_5_NV, cs->flow_extent, flow_usage, out, flow_families, 2,
		                   true, "smooth bwd", &v->bwd);
		VK_CHK_AND_RET(ret, "create bwd");

		for (uint32_t s = 0; s < SLOTS; s++) {
			ret = create_image(cs, OUT_FORMAT, cs->flow_extent, out_usage, 0, out_families, 2, false,
			                   "smooth out", &v->out[s]);
			VK_CHK_AND_RET(ret, "create out");
		}

		ret = create_session(cs, v);
		if (ret != VK_SUCCESS) {
			return ret;
		}

		VkDescriptorSetLayout layouts[4] = {cs->ds_layout, cs->ds_layout, cs->ds_layout, cs->ds_layout};
		VkDescriptorSet sets[4];
		VkDescriptorSetAllocateInfo ai = {
		    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		    .descriptorPool = cs->pool,
		    .descriptorSetCount = 4,
		    .pSetLayouts = layouts,
		};
		ret = vk->vkAllocateDescriptorSets(vk->device, &ai, sets);
		VK_CHK_AND_RET(ret, "vkAllocateDescriptorSets");
		v->ds_prep = sets[0];
		v->ds_warp[0] = sets[1];
		v->ds_warp[1] = sets[2];
		v->ds_resolve = sets[3];

		// Which image gets warped is picked by the set, so new one gets written into ref.
		write_ds(cs, v->ds_warp[0], cs->linear, v->luma[0].view, VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE,
		         VK_NULL_HANDLE, v->ref.view);
		write_ds(cs, v->ds_warp[1], cs->linear, v->luma[1].view, VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE,
		         VK_NULL_HANDLE, v->ref.view);
		write_ds(cs, v->ds_resolve, cs->nearest, v->fwd.int_view, VK_IMAGE_LAYOUT_GENERAL, cs->nearest,
		         v->bwd.int_view, VK_NULL_HANDLE);
	}

	ret = init_image_layouts(cs);
	if (ret != VK_SUCCESS) {
		return ret;
	}

	if (cs->debug_stats) {
		size_t size = (size_t)cs->flow_extent.width * cs->flow_extent.height * 8;
		if (!vk_buffer_init(vk, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		                    &cs->dbg_buf, &cs->dbg_mem) ||
		    vk->vkMapMemory(vk->device, cs->dbg_mem, 0, VK_WHOLE_SIZE, 0, (void **)&cs->dbg_ptr) !=
		        VK_SUCCESS) {
			cs->debug_stats = false;
		}
	}

	VK_INFO(vk, "Motion smoothing: luma %ux%u, flow %ux%u, %u view(s)", cs->luma_extent.width,
	        cs->luma_extent.height, cs->flow_extent.width, cs->flow_extent.height, cs->view_count);
	return VK_SUCCESS;
}


/*
 *
 * The worker, stage 2 and 3.
 *
 */

static VkResult
record_and_submit_flow(struct comp_smoothing *cs, uint32_t cur_luma)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	for (uint32_t i = 0; i < cs->view_count; i++) {
		struct view_resources *v = &cs->v[i];
		VkOpticalFlowSessionNV s = v->session;
		VkImageLayout l = VK_IMAGE_LAYOUT_GENERAL;
		ret = vk->vkBindOpticalFlowSessionImageNV(vk->device, s, VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV,
		                                          v->luma[cur_luma].view, l);
		VK_CHK_AND_RET(ret, "bind input");
		ret = vk->vkBindOpticalFlowSessionImageNV(
		    vk->device, s, VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV, v->ref.view, l);
		VK_CHK_AND_RET(ret, "bind reference");
		ret = vk->vkBindOpticalFlowSessionImageNV(
		    vk->device, s, VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV, v->fwd.view, l);
		VK_CHK_AND_RET(ret, "bind flow");
		ret = vk->vkBindOpticalFlowSessionImageNV(
		    vk->device, s, VK_OPTICAL_FLOW_SESSION_BINDING_POINT_BACKWARD_FLOW_VECTOR_NV, v->bwd.view, l);
		VK_CHK_AND_RET(ret, "bind backward flow");
	}

	vk->vkResetCommandPool(vk->device, cs->pool_b, 0);
	VkCommandBufferBeginInfo bi = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vk->vkBeginCommandBuffer(cs->cmd_b, &bi);
	vk->vkCmdWriteTimestamp(cs->cmd_b, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, cs->qp_of, 0);
	for (uint32_t i = 0; i < cs->view_count; i++) {
		VkOpticalFlowExecuteInfoNV ei = {
		    .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_EXECUTE_INFO_NV,
		    .flags = 0,
		    .regionCount = 0,
		};
		vk->vkCmdOpticalFlowExecuteNV(cs->cmd_b, cs->v[i].session, &ei);
	}
	vk->vkCmdWriteTimestamp(cs->cmd_b, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, cs->qp_of, 1);
	vk->vkEndCommandBuffer(cs->cmd_b);

	VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkSubmitInfo si = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	    .waitSemaphoreCount = 1,
	    .pWaitSemaphores = &cs->sem_a,
	    .pWaitDstStageMask = &wait_stage,
	    .commandBufferCount = 1,
	    .pCommandBuffers = &cs->cmd_b,
	    .signalSemaphoreCount = 1,
	    .pSignalSemaphores = &cs->sem_b,
	};
	vk->vkResetFences(vk->device, 1, &cs->fence_b);
	vk_queue_lock(vk->optical_flow_queue);
	ret = vk->vkQueueSubmit(vk->optical_flow_queue->queue, 1, &si, cs->fence_b);
	vk_queue_unlock(vk->optical_flow_queue);
	VK_CHK_AND_RET(ret, "submit flow");

	// Not ahead of the flow, a semaphore wait on the main queue would hold up the compositor.
	ret = vk->vkWaitForFences(vk->device, 1, &cs->fence_b, VK_TRUE, UINT64_MAX);
	VK_CHK_AND_RET(ret, "wait flow");
	return VK_SUCCESS;
}

static void
set_out_layout(struct comp_smoothing *cs,
               VkImage image,
               VkImageLayout from,
               VkImageLayout to,
               VkPipelineStageFlags src_stage,
               VkPipelineStageFlags dst_stage,
               VkAccessFlags src_access,
               VkAccessFlags dst_access)
{
	VkImageMemoryBarrier b = {
	    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
	    .srcAccessMask = src_access,
	    .dstAccessMask = dst_access,
	    .oldLayout = from,
	    .newLayout = to,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image = image,
	    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	cs->vk->vkCmdPipelineBarrier(cs->cmd_c, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkResult
record_and_submit_resolve(struct comp_smoothing *cs, uint32_t slot)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	vk->vkResetCommandPool(vk->device, cs->pool_c, 0);
	VkCommandBufferBeginInfo bi = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vk->vkBeginCommandBuffer(cs->cmd_c, &bi);
	vk->vkCmdResetQueryPool(cs->cmd_c, cs->qp_resolve, 0, 2);
	vk->vkCmdWriteTimestamp(cs->cmd_c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, cs->qp_resolve, 0);
	vk->vkCmdBindPipeline(cs->cmd_c, VK_PIPELINE_BIND_POINT_COMPUTE, cs->resolve_pipe);
	for (uint32_t i = 0; i < cs->view_count; i++) {
		struct view_resources *v = &cs->v[i];
		set_out_layout(cs, v->out[slot].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
		               VK_ACCESS_SHADER_WRITE_BIT);
		// Result goes into this slot's image.
		write_ds(cs, v->ds_resolve, cs->nearest, v->fwd.int_view, VK_IMAGE_LAYOUT_GENERAL, cs->nearest,
		         v->bwd.int_view, v->out[slot].view);
		vk->vkCmdBindDescriptorSets(cs->cmd_c, VK_PIPELINE_BIND_POINT_COMPUTE, cs->layout, 0, 1, &v->ds_resolve,
		                            0, NULL);
		vk->vkCmdDispatch(cs->cmd_c, (cs->flow_extent.width + 7) / 8, (cs->flow_extent.height + 7) / 8, 1);
		// The compositor reads it as an ordinary texture.
		set_out_layout(cs, v->out[slot].image, VK_IMAGE_LAYOUT_GENERAL,
		               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		               VK_ACCESS_SHADER_READ_BIT);
	}
	vk->vkCmdWriteTimestamp(cs->cmd_c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, cs->qp_resolve, 1);

	if (cs->debug_stats) {
		VkImage img = cs->v[0].out[slot].image;
		set_out_layout(cs, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
		               VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferImageCopy region = {
		    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		    .imageExtent = {cs->flow_extent.width, cs->flow_extent.height, 1},
		};
		vk->vkCmdCopyImageToBuffer(cs->cmd_c, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cs->dbg_buf, 1,
		                           &region);
		set_out_layout(cs, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
	}

	vk->vkEndCommandBuffer(cs->cmd_c);

	VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkSubmitInfo si = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	    .waitSemaphoreCount = 1,
	    .pWaitSemaphores = &cs->sem_b, // Already signalled, see above.
	    .pWaitDstStageMask = &wait_stage,
	    .commandBufferCount = 1,
	    .pCommandBuffers = &cs->cmd_c,
	};
	struct vk_bundle_queue *rq = resolve_queue(vk);
	vk->vkResetFences(vk->device, 1, &cs->fence_c);
	vk_queue_lock(rq);
	ret = vk->vkQueueSubmit(rq->queue, 1, &si, cs->fence_c);
	vk_queue_unlock(rq);
	VK_CHK_AND_RET(ret, "submit resolve");

	ret = vk->vkWaitForFences(vk->device, 1, &cs->fence_c, VK_TRUE, UINT64_MAX);
	VK_CHK_AND_RET(ret, "wait resolve");
	return VK_SUCCESS;
}

static void
read_debug_stats(struct comp_smoothing *cs, struct comp_smoothing_stats *stats)
{
	const uint32_t n = cs->flow_extent.width * cs->flow_extent.height;
	const float lw = (float)cs->luma_extent.width, lh = (float)cs->luma_extent.height;
	double sum = 0;
	uint32_t conf = 0;
	float max = 0;
	for (uint32_t i = 0; i < n; i++) {
		const uint16_t *t = &cs->dbg_ptr[i * 4];
		float x = half_to_float(t[0]) * lw, y = half_to_float(t[1]) * lh;
		float len = sqrtf(x * x + y * y);
		if (len < 0.25f) {
			continue; // Still, or not trusted.
		}
		sum += len;
		max = len > max ? len : max;
		conf++;
	}
	stats->mean_flow_px = conf ? (float)(sum / conf) : 0.0f;
	stats->max_flow_px = max;
	stats->confident = (float)conf / (float)n;
}

static void
read_timestamps(struct comp_smoothing *cs, bool with_flow, struct comp_smoothing_stats *stats)
{
	struct vk_bundle *vk = cs->vk;
	uint64_t main_ts[2] = {0};
	uint64_t of[2] = {0};
	uint64_t res_ts[2] = {0};
	const uint32_t bits = vk->features.timestamp_valid_bits;

	vk->vkGetQueryPoolResults(vk->device, cs->qp_main, 0, 2, sizeof(main_ts), main_ts, sizeof(uint64_t),
	                          VK_QUERY_RESULT_64_BIT);
	stats->prep_ns = ts_delta_ns(cs, main_ts[0], main_ts[1], bits);
	if (with_flow) {
		vk->vkGetQueryPoolResults(vk->device, cs->qp_of, 0, 2, sizeof(of), of, sizeof(uint64_t),
		                          VK_QUERY_RESULT_64_BIT);
		vk->vkGetQueryPoolResults(vk->device, cs->qp_resolve, 0, 2, sizeof(res_ts), res_ts, sizeof(uint64_t),
		                          VK_QUERY_RESULT_64_BIT);
		stats->flow_ns = ts_delta_ns(cs, of[0], of[1], 64);
		stats->resolve_ns = ts_delta_ns(cs, res_ts[0], res_ts[1], cs->resolve_ts_bits);
	}
}

static void *
worker_run(void *ptr)
{
	struct comp_smoothing *cs = (struct comp_smoothing *)ptr;
	struct vk_bundle *vk = cs->vk;

	// Mostly waits for the GPU, but has to be done before the next refresh.
	u_try_to_set_realtime_priority_on_thread(U_LOGGING_INFO, "Motion Smoothing");

	os_thread_helper_lock(&cs->thread);
	while (os_thread_helper_is_running_locked(&cs->thread)) {
		if (!cs->job.pending) {
			os_thread_helper_wait_locked(&cs->thread);
			continue;
		}
		cs->job.pending = false;
		bool has_prev = cs->job.has_prev;
		uint32_t cur_luma = cs->job.cur_luma;
		int64_t key = cs->job.key;
		int64_t time_ns = cs->job.time_ns;
		int64_t prev_time_ns = cs->job.prev_time_ns;
		os_thread_helper_unlock(&cs->thread);

		bool ok = vk->vkWaitForFences(vk->device, 1, &cs->fence_a, VK_TRUE, UINT64_MAX) == VK_SUCCESS;

		struct comp_smoothing_stats stats = {0};
		uint32_t slot = 0;
		if (ok && has_prev) {
			ok = record_and_submit_flow(cs, cur_luma) == VK_SUCCESS;

			if (ok) {
				os_mutex_lock(&cs->res.lock);
				// Not the one that is up, and not the ones the compositor got last.
				for (slot = 0; slot < SLOTS; slot++) {
					bool used = (cs->res.valid && slot == cs->res.slot) ||
					            slot == cs->res.recent[0] || slot == cs->res.recent[1];
					if (!used) {
						break;
					}
				}
				os_mutex_unlock(&cs->res.lock);
				assert(slot < SLOTS);
				ok = record_and_submit_resolve(cs, slot) == VK_SUCCESS;
			}
		}
		if (ok) {
			read_timestamps(cs, has_prev, &stats);
			if (has_prev && cs->debug_stats) {
				read_debug_stats(cs, &stats);
			}
		}

		os_mutex_lock(&cs->res.lock);
		if (ok) {
			cs->res.stats.prep_ns = stats.prep_ns;
			if (has_prev) {
				cs->res.stats.flow_ns = stats.flow_ns;
				cs->res.stats.resolve_ns = stats.resolve_ns;
				cs->res.stats.mean_flow_px = stats.mean_flow_px;
				cs->res.stats.max_flow_px = stats.max_flow_px;
				cs->res.stats.confident = stats.confident;
				cs->res.valid = true;
				cs->res.slot = slot;
				cs->res.key = key;
				cs->res.time_ns = time_ns;
				cs->res.prev_time_ns = prev_time_ns;
				// Nothing is pushed while the job is busy, so this is still that frame.
				for (uint32_t i = 0; i < cs->view_count; i++) {
					cs->res.pose[i] = cs->hist.pose[i];
					cs->res.fov[i] = cs->hist.fov[i];
				}
			}
			cs->res.stats.frames_done++;
		}
		os_mutex_unlock(&cs->res.lock);

		os_thread_helper_lock(&cs->thread);
		cs->job.busy = false;
		// Wake comp_smoothing_wait_idle.
		os_thread_helper_signal_locked(&cs->thread);
	}
	os_thread_helper_unlock(&cs->thread);

	return NULL;
}


/*
 *
 * Exported.
 *
 */

bool
comp_smoothing_supported(struct vk_bundle *vk)
{
#ifdef VK_NV_optical_flow
	if (!vk->has_NV_optical_flow || !vk->features.optical_flow || vk->optical_flow_queue == NULL) {
		VK_INFO(vk, "Motion smoothing is off: VK_NV_optical_flow or its queue is not available.");
		return false;
	}
	if (vk->features.timestamp_valid_bits == 0) {
		VK_INFO(vk, "Motion smoothing is off: no timestamps on the main queue.");
		return false;
	}
	return true;
#else
	VK_INFO(vk, "Motion smoothing is off: built without VK_NV_optical_flow.");
	return false;
#endif
}

struct comp_smoothing *
comp_smoothing_create(struct vk_bundle *vk,
                      const struct render_shaders *shaders,
                      uint32_t reduction,
                      VkExtent2D extent,
                      uint32_t view_count)
{
	if (view_count == 0 || view_count > COMP_SMOOTHING_MAX_VIEWS || !comp_smoothing_supported(vk)) {
		return NULL;
	}

	struct comp_smoothing *cs = U_TYPED_CALLOC(struct comp_smoothing);
	cs->vk = vk;
	cs->reduction = reduction > 0 ? reduction : 4;
	cs->debug_stats = debug_get_bool_option_smoothing_debug_stats();
	cs->res.recent[0] = cs->res.recent[1] = cs->res.last_given = SLOTS; // None.

	VkPhysicalDeviceProperties props;
	vk->vkGetPhysicalDeviceProperties(vk->physical_device, &props);
	cs->timestamp_period = props.limits.timestampPeriod;

	struct vk_bundle_queue *rq = resolve_queue(vk);
	cs->resolve_ts_bits = vk->features.timestamp_valid_bits;
	{
		VkQueueFamilyProperties *qprops = NULL;
		uint32_t qcount = 0;
		vk_get_physical_device_queue_family_properties(vk, vk->physical_device, &qcount, &qprops);
		if (qprops != NULL && rq->family_index < qcount) {
			cs->resolve_ts_bits = qprops[rq->family_index].timestampValidBits;
		}
		free(qprops);
	}

	VkResult ret = create_pipelines(cs, shaders);
	if (ret != VK_SUCCESS) {
		goto err;
	}

	VkCommandPoolCreateInfo cp = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	    .queueFamilyIndex = vk->main_queue->family_index,
	};
	ret = vk->vkCreateCommandPool(vk->device, &cp, NULL, &cs->pool_a);
	VK_CHK_WITH_GOTO(ret, "vkCreateCommandPool", err);
	cp.queueFamilyIndex = rq->family_index;
	ret = vk->vkCreateCommandPool(vk->device, &cp, NULL, &cs->pool_c);
	VK_CHK_WITH_GOTO(ret, "vkCreateCommandPool", err);
	cp.queueFamilyIndex = vk->optical_flow_queue->family_index;
	ret = vk->vkCreateCommandPool(vk->device, &cp, NULL, &cs->pool_b);
	VK_CHK_WITH_GOTO(ret, "vkCreateCommandPool", err);

	VkCommandBufferAllocateInfo ai = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	    .commandBufferCount = 1,
	};
	ai.commandPool = cs->pool_a;
	ret = vk->vkAllocateCommandBuffers(vk->device, &ai, &cs->cmd_a);
	VK_CHK_WITH_GOTO(ret, "vkAllocateCommandBuffers", err);
	ai.commandPool = cs->pool_b;
	ret = vk->vkAllocateCommandBuffers(vk->device, &ai, &cs->cmd_b);
	VK_CHK_WITH_GOTO(ret, "vkAllocateCommandBuffers", err);
	ai.commandPool = cs->pool_c;
	ret = vk->vkAllocateCommandBuffers(vk->device, &ai, &cs->cmd_c);
	VK_CHK_WITH_GOTO(ret, "vkAllocateCommandBuffers", err);

	VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	fi.flags = VK_FENCE_CREATE_SIGNALED_BIT; // The first wait must not block.
	ret = vk->vkCreateFence(vk->device, &fi, NULL, &cs->fence_a);
	VK_CHK_WITH_GOTO(ret, "vkCreateFence", err);
	ret = vk->vkCreateFence(vk->device, &fi, NULL, &cs->fence_b);
	VK_CHK_WITH_GOTO(ret, "vkCreateFence", err);
	ret = vk->vkCreateFence(vk->device, &fi, NULL, &cs->fence_c);
	VK_CHK_WITH_GOTO(ret, "vkCreateFence", err);

	VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	ret = vk->vkCreateSemaphore(vk->device, &semi, NULL, &cs->sem_a);
	VK_CHK_WITH_GOTO(ret, "vkCreateSemaphore", err);
	ret = vk->vkCreateSemaphore(vk->device, &semi, NULL, &cs->sem_b);
	VK_CHK_WITH_GOTO(ret, "vkCreateSemaphore", err);

	VkQueryPoolCreateInfo qi = {
	    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
	    .queryType = VK_QUERY_TYPE_TIMESTAMP,
	    .queryCount = 2,
	};
	ret = vk->vkCreateQueryPool(vk->device, &qi, NULL, &cs->qp_main);
	VK_CHK_WITH_GOTO(ret, "vkCreateQueryPool", err);
	ret = vk->vkCreateQueryPool(vk->device, &qi, NULL, &cs->qp_of);
	VK_CHK_WITH_GOTO(ret, "vkCreateQueryPool", err);
	ret = vk->vkCreateQueryPool(vk->device, &qi, NULL, &cs->qp_resolve);
	VK_CHK_WITH_GOTO(ret, "vkCreateQueryPool", err);

	ret = size_and_create_images(cs, extent, view_count);
	if (ret != VK_SUCCESS) {
		goto err;
	}

	os_mutex_init(&cs->res.lock);
	os_thread_helper_init(&cs->thread);
	os_thread_helper_start(&cs->thread, worker_run, cs);

	VK_INFO(vk, "Motion smoothing is on (reduction %u, resolve on %s queue).", cs->reduction,
	        vk->smoothing_queue != NULL ? "async compute" : "main");
	return cs;

err:
	comp_smoothing_destroy(&cs);
	return NULL;
}

void
comp_smoothing_destroy(struct comp_smoothing **cs_ptr)
{
	struct comp_smoothing *cs = *cs_ptr;
	if (cs == NULL) {
		return;
	}
	struct vk_bundle *vk = cs->vk;

	if (cs->thread.initialized) {
		os_thread_helper_stop_and_wait(&cs->thread);
		os_thread_helper_destroy(&cs->thread);
		os_mutex_destroy(&cs->res.lock);
	}

	vk_device_wait_idle_locked(vk);

	for (uint32_t i = 0; i < COMP_SMOOTHING_MAX_VIEWS; i++) {
		struct view_resources *v = &cs->v[i];
		if (v->session != VK_NULL_HANDLE) {
			vk->vkDestroyOpticalFlowSessionNV(vk->device, v->session, NULL);
		}
		destroy_image(vk, &v->luma[0]);
		destroy_image(vk, &v->luma[1]);
		destroy_image(vk, &v->ref);
		destroy_image(vk, &v->fwd);
		destroy_image(vk, &v->bwd);
		for (uint32_t s = 0; s < SLOTS; s++) {
			destroy_image(vk, &v->out[s]);
		}
	}

	if (cs->dbg_ptr != NULL) {
		vk->vkUnmapMemory(vk->device, cs->dbg_mem);
	}
	D(Buffer, cs->dbg_buf);
	DF(Memory, cs->dbg_mem);
	D(QueryPool, cs->qp_main);
	D(QueryPool, cs->qp_of);
	D(QueryPool, cs->qp_resolve);
	D(Semaphore, cs->sem_a);
	D(Semaphore, cs->sem_b);
	D(Fence, cs->fence_a);
	D(Fence, cs->fence_b);
	D(Fence, cs->fence_c);
	D(CommandPool, cs->pool_a);
	D(CommandPool, cs->pool_b);
	D(CommandPool, cs->pool_c);
	D(DescriptorPool, cs->pool);
	D(Pipeline, cs->prep_pipe);
	D(Pipeline, cs->warp_pipe);
	D(Pipeline, cs->resolve_pipe);
	D(PipelineLayout, cs->layout);
	D(DescriptorSetLayout, cs->ds_layout);
	D(Sampler, cs->linear);
	D(Sampler, cs->nearest);

	free(cs);
	*cs_ptr = NULL;
}

bool
comp_smoothing_push(struct comp_smoothing *cs, const struct comp_smoothing_frame *f)
{
	struct vk_bundle *vk = cs->vk;
	VkResult ret;

	if (f->view_count == 0 || f->view_count > COMP_SMOOTHING_MAX_VIEWS) {
		return false;
	}

	// The worker is the only thing that holds on to our resources, check it is done with them.
	os_thread_helper_lock(&cs->thread);
	bool busy = cs->job.busy || cs->job.pending;
	os_thread_helper_unlock(&cs->thread);
	if (busy) {
		os_mutex_lock(&cs->res.lock);
		cs->res.stats.frames_dropped++;
		os_mutex_unlock(&cs->res.lock);
		return false;
	}

	if (f->view_count != cs->view_count) {
		return false;
	}

	const int64_t gap_ns = f->time_ns - cs->hist.time_ns;
	const bool has_prev = cs->hist.valid && gap_ns > 0 && gap_ns <= COMP_SMOOTHING_MAX_INTERVAL_NS;
	const uint32_t cur_luma = cs->hist.valid ? 1 - cs->hist.luma_index : 0;

	vk->vkResetCommandPool(vk->device, cs->pool_a, 0);
	VkCommandBufferBeginInfo bi = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vk->vkBeginCommandBuffer(cs->cmd_a, &bi);
	vk->vkCmdResetQueryPool(cs->cmd_a, cs->qp_main, 0, 2);
	vk->vkCmdResetQueryPool(cs->cmd_a, cs->qp_of, 0, 2);
	vk->vkCmdWriteTimestamp(cs->cmd_a, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, cs->qp_main, 0);

	const uint32_t gx = (cs->luma_extent.width + 7) / 8;
	const uint32_t gy = (cs->luma_extent.height + 7) / 8;

	vk->vkCmdBindPipeline(cs->cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, cs->prep_pipe);
	for (uint32_t i = 0; i < f->view_count; i++) {
		struct view_resources *v = &cs->v[i];
		const struct comp_smoothing_view *in = &f->views[i];

		write_ds(cs, v->ds_prep, cs->linear, in->color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		         VK_NULL_HANDLE, VK_NULL_HANDLE, v->luma[cur_luma].view);

		struct push_constants pc = {0};
		pc.post[0] = in->post.x;
		pc.post[1] = in->post.y;
		pc.post[2] = in->post.w;
		pc.post[3] = in->post.h;
		pc.tap[0] = fabsf(in->post.w) / (4.0f * (float)cs->luma_extent.width);
		pc.tap[1] = fabsf(in->post.h) / (4.0f * (float)cs->luma_extent.height);

		vk->vkCmdBindDescriptorSets(cs->cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, cs->layout, 0, 1, &v->ds_prep, 0,
		                            NULL);
		vk->vkCmdPushConstants(cs->cmd_a, cs->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vk->vkCmdDispatch(cs->cmd_a, gx, gy, 1);
	}

	if (has_prev) {
		vk->vkCmdBindPipeline(cs->cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, cs->warp_pipe);
		for (uint32_t i = 0; i < f->view_count; i++) {
			struct view_resources *v = &cs->v[i];
			const struct comp_smoothing_view *in = &f->views[i];

			// Older frame to the pose of this one, the fov of this one is what it is shown in.
			struct push_constants pc = {0};
			struct xrt_matrix_4x4 warp;
			struct xrt_normalized_rect pre;
			render_calc_time_warp_matrix(&cs->hist.pose[i], &cs->hist.fov[i], &in->pose, &warp);
			render_calc_uv_to_tangent_lengths_rect(&in->fov, &pre);
			memcpy(pc.warp, warp.v, sizeof(pc.warp));
			pc.pre[0] = pre.x;
			pc.pre[1] = pre.y;
			pc.pre[2] = pre.w;
			pc.pre[3] = pre.h;

			vk->vkCmdBindDescriptorSets(cs->cmd_a, VK_PIPELINE_BIND_POINT_COMPUTE, cs->layout, 0, 1,
			                            &v->ds_warp[cs->hist.luma_index], 0, NULL);
			vk->vkCmdPushConstants(cs->cmd_a, cs->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
			vk->vkCmdDispatch(cs->cmd_a, gx, gy, 1);
		}
	}

	vk->vkCmdWriteTimestamp(cs->cmd_a, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, cs->qp_main, 1);
	vk->vkEndCommandBuffer(cs->cmd_a);

	VkSubmitInfo si = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	    .commandBufferCount = 1,
	    .pCommandBuffers = &cs->cmd_a,
	    .signalSemaphoreCount = has_prev ? 1 : 0,
	    .pSignalSemaphores = &cs->sem_a,
	};
	vk->vkResetFences(vk->device, 1, &cs->fence_a);
	vk_queue_lock(vk->main_queue);
	ret = vk->vkQueueSubmit(vk->main_queue->queue, 1, &si, cs->fence_a);
	vk_queue_unlock(vk->main_queue);
	if (ret != VK_SUCCESS) {
		VK_ERROR(vk, "vkQueueSubmit: %s", vk_str_result(ret));
		return false;
	}

	// Hand over.
	const int64_t prev_time_ns = cs->hist.time_ns;
	cs->hist.valid = true;
	cs->hist.luma_index = cur_luma;
	cs->hist.key = f->key;
	cs->hist.time_ns = f->time_ns;
	for (uint32_t i = 0; i < f->view_count; i++) {
		cs->hist.pose[i] = f->views[i].pose;
		cs->hist.fov[i] = f->views[i].fov;
	}

	os_thread_helper_lock(&cs->thread);
	cs->job.pending = true;
	cs->job.busy = true;
	cs->job.has_prev = has_prev;
	cs->job.cur_luma = cur_luma;
	cs->job.key = f->key;
	cs->job.time_ns = f->time_ns;
	cs->job.prev_time_ns = prev_time_ns;
	os_thread_helper_signal_locked(&cs->thread);
	os_thread_helper_unlock(&cs->thread);

	return true;
}

bool
comp_smoothing_get(struct comp_smoothing *cs, struct comp_smoothing_flow *out_flow)
{
	bool ret = false;

	os_mutex_lock(&cs->res.lock);
	if (cs->res.valid) {
		for (uint32_t i = 0; i < cs->view_count; i++) {
			out_flow->views[i] = cs->v[i].out[cs->res.slot].view;
			out_flow->poses[i] = cs->res.pose[i];
			out_flow->fovs[i] = cs->res.fov[i];
		}
		out_flow->slot = cs->res.slot;
		out_flow->key = cs->res.key;
		out_flow->time_ns = cs->res.time_ns;
		out_flow->prev_time_ns = cs->res.prev_time_ns;

		if (cs->res.slot != cs->res.last_given) {
			cs->res.recent[1] = cs->res.recent[0];
			cs->res.recent[0] = cs->res.slot;
			cs->res.last_given = cs->res.slot;
		}
		ret = true;
	}
	os_mutex_unlock(&cs->res.lock);

	return ret;
}

bool
comp_smoothing_source_done(struct comp_smoothing *cs)
{
	return cs->vk->vkGetFenceStatus(cs->vk->device, cs->fence_a) != VK_NOT_READY;
}

void
comp_smoothing_wait_idle(struct comp_smoothing *cs)
{
	os_thread_helper_lock(&cs->thread);
	while (cs->job.busy || cs->job.pending) {
		os_thread_helper_wait_locked(&cs->thread);
	}
	os_thread_helper_unlock(&cs->thread);
}

void
comp_smoothing_get_stats(struct comp_smoothing *cs, struct comp_smoothing_stats *out_stats)
{
	os_mutex_lock(&cs->res.lock);
	*out_stats = cs->res.stats;
	os_mutex_unlock(&cs->res.lock);
}

VkExtent2D
comp_smoothing_get_flow_extent(struct comp_smoothing *cs)
{
	return cs->flow_extent;
}

VkImage
comp_smoothing_get_flow_image(struct comp_smoothing *cs, uint32_t view_index, uint32_t slot)
{
	return cs->v[view_index].out[slot].image;
}

VkImage
comp_smoothing_get_raw_flow_image(struct comp_smoothing *cs, uint32_t view_index, bool backward)
{
	return backward ? cs->v[view_index].bwd.image : cs->v[view_index].fwd.image;
}

#else // VK_NV_optical_flow

// Vulkan headers without the extension: nothing to do, the compositor logs it and goes on without.

bool
comp_smoothing_supported(struct vk_bundle *vk)
{
	VK_INFO(vk, "Motion smoothing is off: built without VK_NV_optical_flow.");
	return false;
}

struct comp_smoothing *
comp_smoothing_create(struct vk_bundle *vk,
                      const struct render_shaders *shaders,
                      uint32_t reduction,
                      VkExtent2D extent,
                      uint32_t view_count)
{
	comp_smoothing_supported(vk);
	return NULL;
}

void
comp_smoothing_destroy(struct comp_smoothing **cs_ptr)
{}

bool
comp_smoothing_push(struct comp_smoothing *cs, const struct comp_smoothing_frame *frame)
{
	return false;
}

bool
comp_smoothing_get(struct comp_smoothing *cs, struct comp_smoothing_flow *out_flow)
{
	return false;
}

bool
comp_smoothing_source_done(struct comp_smoothing *cs)
{
	return true;
}

void
comp_smoothing_wait_idle(struct comp_smoothing *cs)
{}

void
comp_smoothing_get_stats(struct comp_smoothing *cs, struct comp_smoothing_stats *out_stats)
{
	U_ZERO(out_stats);
}

VkExtent2D
comp_smoothing_get_flow_extent(struct comp_smoothing *cs)
{
	return (VkExtent2D){0, 0};
}

VkImage
comp_smoothing_get_flow_image(struct comp_smoothing *cs, uint32_t view_index, uint32_t slot)
{
	return VK_NULL_HANDLE;
}

VkImage
comp_smoothing_get_raw_flow_image(struct comp_smoothing *cs, uint32_t view_index, bool backward)
{
	return VK_NULL_HANDLE;
}

#endif // VK_NV_optical_flow
