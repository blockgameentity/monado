// Copyright 2026, Monado authors.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Headless test of motion smoothing against a scene with known motion.
 *
 * Renders (on the CPU) two frames of a world with a distant noise sphere and
 * a plane that slides sideways, seen by a head that turns, runs them through
 * @ref comp_smoothing and compares what comes out with the known truth:
 *
 *  - the flow, in luma pixels, on the moving plane
 *  - the picture the compositor would show half a frame later, with and
 *    without the flow, against that picture rendered directly
 *
 * Also prints the GPU time of each stage on app sized images, and checks the
 * logic that decides when to run at all.
 *
 * With "run DIR" it instead runs the frames listed in DIR/list through
 * comp_smoothing and writes the flow of each next to it, for
 * tests/smoothing_scenes.py which has the larger set of scenes.
 *
 * Build: cmake --build bld --target smoothing_flow_test
 * Run: smoothing_flow_test [eye size in pixels, default 1600]
 *      smoothing_flow_test run DIR
 *      smoothing_flow_test timing WIDTH HEIGHT
 */

#include "xrt/xrt_config_have.h"
#include "xrt/xrt_config_vulkan.h"
#include "xrt/xrt_vulkan_includes.h"

#include "math/m_api.h"
#include "util/u_extension_list.h"
#include "util/u_logging.h"
#include "vk/vk_helpers.h"
#include "vk/vk_mini_helpers.h"
#include "util/comp_vulkan.h"
#include "util/comp_smoothing.h"
#include "render/render_interface.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>


/*
 *
 * Scene.
 *
 */

#define PLANE_Z (-2.0f)
#define PLANE_RADIUS 0.9f

static const struct xrt_fov k_fov = {-0.85f, 0.85f, 0.85f, -0.85f};

static float
hash2(int x, int y)
{
	uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
	h = (h ^ (h >> 13)) * 1274126177u;
	h = h ^ (h >> 16);
	return (float)(h & 0xffffff) / (float)0xffffff;
}

static float
vnoise(float x, float y)
{
	int ix = (int)floorf(x), iy = (int)floorf(y);
	float fx = x - (float)ix, fy = y - (float)iy;
	fx = fx * fx * (3 - 2 * fx);
	fy = fy * fy * (3 - 2 * fy);
	float a = hash2(ix, iy), b = hash2(ix + 1, iy), c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
	return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

static float
fbm(float x, float y, float seed)
{
	return 0.55f * vnoise(x + seed, y) + 0.3f * vnoise(2 * x + seed, 2 * y + 7) +
	       0.15f * vnoise(4 * x, 4 * y + seed);
}

struct scene
{
	float speed;    //!< m/s, plane along x.
	float yaw_rate; //!< Radians per second.
};

static struct xrt_quat
pose_at(const struct scene *sc, float t)
{
	struct xrt_vec3 up = {0, 1, 0};
	struct xrt_quat q;
	math_quat_from_angle_vector(sc->yaw_rate * t, &up, &q);
	return q;
}

//! The plane, nullable. out is plane space texture coords.
static bool
hit_plane(const struct scene *sc, struct xrt_vec3 w, float t, struct xrt_vec2 *out)
{
	if (w.z > -0.05f) {
		return false;
	}
	float s = PLANE_Z / w.z;
	float hx = w.x * s, hy = w.y * s;
	float cx = hx - sc->speed * t;
	if (cx * cx + hy * hy > PLANE_RADIUS * PLANE_RADIUS) {
		return false;
	}
	out->x = cx;
	out->y = hy;
	return true;
}

static void
shade(const struct scene *sc, struct xrt_vec3 w, float t, uint8_t out[4])
{
	float r, g, b;
	struct xrt_vec2 c;
	if (hit_plane(sc, w, t, &c)) {
		float k = 24.0f; // About 1.4 degrees a cell at 2 m.
		r = 0.15f + 0.8f * fbm(c.x * k, c.y * k, 0);
		g = 0.15f + 0.8f * fbm(c.x * k, c.y * k, 31);
		b = 0.15f + 0.8f * fbm(c.x * k, c.y * k, 77);
	} else {
		float az = atan2f(w.x, -w.z) * 57.2958f,
		      el = asinf(w.y / sqrtf(w.x * w.x + w.y * w.y + w.z * w.z)) * 57.2958f;
		float k = 0.9f; // About a cell a degree.
		r = 0.05f + 0.6f * fbm(az * k, el * k, 5);
		g = 0.05f + 0.6f * fbm(az * k, el * k, 41);
		b = 0.05f + 0.6f * fbm(az * k, el * k, 99);
	}
	out[0] = (uint8_t)(fminf(r, 1.f) * 255.f);
	out[1] = (uint8_t)(fminf(g, 1.f) * 255.f);
	out[2] = (uint8_t)(fminf(b, 1.f) * 255.f);
	out[3] = 255;
}

//! View ray in eye space for a uv, the way layer.comp turns uv into one.
static struct xrt_vec3
eye_dir(const struct xrt_normalized_rect *pre, float u, float v)
{
	float tx = pre->x + u * pre->w;
	float ty = -(pre->y + v * pre->h);
	struct xrt_vec3 d = {tx, ty, -1.0f};
	return d;
}

static void
render_eye(const struct scene *sc, float t, uint32_t n, uint8_t *rgba)
{
	struct xrt_normalized_rect pre;
	render_calc_uv_to_tangent_lengths_rect(&k_fov, &pre);
	struct xrt_quat q = pose_at(sc, t);

	for (uint32_t y = 0; y < n; y++) {
		for (uint32_t x = 0; x < n; x++) {
			struct xrt_vec3 d = eye_dir(&pre, ((float)x + 0.5f) / (float)n, ((float)y + 0.5f) / (float)n);
			struct xrt_vec3 w;
			math_quat_rotate_vec3(&q, &d, &w);
			shade(sc, w, t, &rgba[(y * n + x) * 4]);
		}
	}
}

//! Where the world point (at time t) shows in an eye with the pose of time tp, in uv.
static struct xrt_vec2
project(const struct scene *sc, struct xrt_vec3 world, float tp)
{
	struct xrt_quat q = pose_at(sc, tp), qi;
	math_quat_invert(&q, &qi);
	struct xrt_vec3 e;
	math_quat_rotate_vec3(&qi, &world, &e);
	struct xrt_normalized_rect pre;
	render_calc_uv_to_tangent_lengths_rect(&k_fov, &pre);
	float tx = e.x / -e.z, ty = -(e.y / -e.z);
	struct xrt_vec2 uv = {(tx - pre.x) / pre.w, (ty - pre.y) / pre.h};
	return uv;
}


/*
 *
 * Sampling on the CPU, same maths as the shaders.
 *
 */

static float
luma_of(const uint8_t *p)
{
	float l = 0.299f * p[0] / 255.f + 0.587f * p[1] / 255.f + 0.114f * p[2] / 255.f;
	return sqrtf(fminf(fmaxf(l, 0.f), 1.f));
}

static float
sample_luma(const uint8_t *img, uint32_t n, float u, float v)
{
	float x = u * (float)n - 0.5f, y = v * (float)n - 0.5f;
	int ix = (int)floorf(x), iy = (int)floorf(y);
	float fx = x - (float)ix, fy = y - (float)iy;
	float s[4];
	for (int i = 0; i < 4; i++) {
		int cx = ix + (i & 1), cy = iy + (i >> 1);
		cx = cx < 0 ? 0 : (cx >= (int)n ? (int)n - 1 : cx);
		cy = cy < 0 ? 0 : (cy >= (int)n ? (int)n - 1 : cy);
		s[i] = luma_of(&img[((uint32_t)cy * n + (uint32_t)cx) * 4]);
	}
	return (s[0] + (s[1] - s[0]) * fx) + ((s[2] + (s[3] - s[2]) * fx) - (s[0] + (s[1] - s[0]) * fx)) * fy;
}

static struct xrt_vec2
warp_uv(const struct xrt_matrix_4x4 *m, const struct xrt_normalized_rect *pre, float u, float v)
{
	float vx = pre->x + u * pre->w, vy = -(pre->y + v * pre->h), vz = -1.f, vw = 1.f;
	const float *a = m->v;
	float rx = a[0] * vx + a[4] * vy + a[8] * vz + a[12] * vw;
	float ry = a[1] * vx + a[5] * vy + a[9] * vz + a[13] * vw;
	float rw = a[3] * vx + a[7] * vy + a[11] * vz + a[15] * vw;
	float iw = 1.f / fmaxf(rw, 0.00001f);
	struct xrt_vec2 o = {rx * iw * 0.5f + 0.5f, ry * iw * 0.5f + 0.5f};
	return o;
}

static float
half_to_float(uint16_t h)
{
	uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
	float f;
	if (e == 0) {
		f = ldexpf((float)m, -24);
	} else if (e == 31) {
		f = INFINITY;
	} else {
		f = ldexpf((float)(m + 1024), (int)e - 25);
	}
	return s ? -f : f;
}


/*
 *
 * Vulkan side.
 *
 */

struct ctx
{
	struct vk_bundle vk;
	struct render_shaders shaders;
};

struct gpu_image
{
	VkImage image;
	VkDeviceMemory mem;
	VkImageView view;
};

static void
submit_wait(struct ctx *c, VkCommandBuffer cmd)
{
	struct vk_bundle *vk = &c->vk;
	VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
	vk_queue_lock(vk->main_queue);
	vk->vkQueueSubmit(vk->main_queue->queue, 1, &si, VK_NULL_HANDLE);
	vk->vkQueueWaitIdle(vk->main_queue->queue);
	vk_queue_unlock(vk->main_queue);
}

static VkCommandBuffer
begin_cmd(struct ctx *c, VkCommandPool *out_pool)
{
	struct vk_bundle *vk = &c->vk;
	VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                              .queueFamilyIndex = vk->main_queue->family_index};
	vk->vkCreateCommandPool(vk->device, &cp, NULL, out_pool);
	VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                  .commandPool = *out_pool,
	                                  .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                  .commandBufferCount = 1};
	VkCommandBuffer cmd;
	vk->vkAllocateCommandBuffers(vk->device, &ai, &cmd);
	VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                               .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	vk->vkBeginCommandBuffer(cmd, &bi);
	return cmd;
}

static void
end_cmd(struct ctx *c, VkCommandBuffer cmd, VkCommandPool pool)
{
	struct vk_bundle *vk = &c->vk;
	vk->vkEndCommandBuffer(cmd);
	submit_wait(c, cmd);
	vk->vkDestroyCommandPool(vk->device, pool, NULL);
}

static void
barrier(struct ctx *c, VkCommandBuffer cmd, VkImage img, VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier b = {
	    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
	    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
	    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
	    .oldLayout = from,
	    .newLayout = to,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image = img,
	    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	c->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
	                           NULL, 0, NULL, 1, &b);
}

//! An app like image, sampled, filled from rgba (or left undefined content if NULL).
static void
make_app_image(struct ctx *c, uint32_t w, uint32_t h, const uint8_t *rgba, struct gpu_image *out)
{
	struct vk_bundle *vk = &c->vk;
	VkExtent2D ext = {w, h};
	VkResult ret = vk_create_image_simple(vk, ext, VK_FORMAT_R8G8B8A8_UNORM,
	                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &out->mem,
	                                      &out->image);
	if (ret != VK_SUCCESS) {
		fprintf(stderr, "image\n");
		exit(2);
	}
	VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	vk_create_view(vk, out->image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, range, &out->view);

	size_t size = (size_t)w * h * 4;
	VkBuffer buf;
	VkDeviceMemory mem;
	vk_buffer_init(vk, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buf, &mem);
	void *p;
	vk->vkMapMemory(vk->device, mem, 0, VK_WHOLE_SIZE, 0, &p);
	if (rgba) {
		memcpy(p, rgba, size);
	} else {
		for (size_t i = 0; i < size; i++) {
			((uint8_t *)p)[i] = (uint8_t)(rand() & 0xff);
		}
	}
	vk->vkUnmapMemory(vk->device, mem);

	VkCommandPool pool;
	VkCommandBuffer cmd = begin_cmd(c, &pool);
	barrier(c, cmd, out->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
	vk->vkCmdCopyBufferToImage(cmd, buf, out->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	barrier(c, cmd, out->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	end_cmd(c, cmd, pool);

	vk->vkDestroyBuffer(vk->device, buf, NULL);
	vk->vkFreeMemory(vk->device, mem, NULL);
}

static void
destroy_app_image(struct ctx *c, struct gpu_image *i)
{
	c->vk.vkDestroyImageView(c->vk.device, i->view, NULL);
	c->vk.vkDestroyImage(c->vk.device, i->image, NULL);
	c->vk.vkFreeMemory(c->vk.device, i->mem, NULL);
}

//! Reads the RGBA16F flow image into floats, 4 per texel.
static float *
read_flow(struct ctx *c, VkImage img, VkExtent2D ext)
{
	struct vk_bundle *vk = &c->vk;
	size_t size = (size_t)ext.width * ext.height * 8;
	VkBuffer buf;
	VkDeviceMemory mem;
	vk_buffer_init(vk, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buf, &mem);

	VkCommandPool pool;
	VkCommandBuffer cmd = begin_cmd(c, &pool);
	VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
	                            .imageExtent = {ext.width, ext.height, 1}};
	barrier(c, cmd, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	vk->vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
	barrier(c, cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	end_cmd(c, cmd, pool);

	void *p;
	vk->vkMapMemory(vk->device, mem, 0, VK_WHOLE_SIZE, 0, &p);
	float *out = malloc((size_t)ext.width * ext.height * 4 * sizeof(float));
	for (size_t i = 0; i < (size_t)ext.width * ext.height * 4; i++) {
		out[i] = half_to_float(((uint16_t *)p)[i]);
	}
	vk->vkUnmapMemory(vk->device, mem);
	vk->vkDestroyBuffer(vk->device, buf, NULL);
	vk->vkFreeMemory(vk->device, mem, NULL);
	return out;
}

static bool
init_vulkan(struct ctx *c)
{
	static const char *instance_exts[] = {
	    VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME,
	    VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
	    VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME,
	    VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
	};
	static const char *required_device_exts[] = {
	    VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,      VK_KHR_EXTERNAL_FENCE_EXTENSION_NAME,
	    VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,           VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
	    VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
	};
	static const char *optional_device_exts[] = {
	    VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,     VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
	    VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
	    VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME,      VK_NV_OPTICAL_FLOW_EXTENSION_NAME,
	};

	struct u_extension_list *ri = u_extension_list_create_from_array(instance_exts, ARRAY_SIZE(instance_exts));
	struct u_extension_list *oi = u_extension_list_create();
	struct u_extension_list *rd =
	    u_extension_list_create_from_array(required_device_exts, ARRAY_SIZE(required_device_exts));
	struct u_extension_list *od =
	    u_extension_list_create_from_array(optional_device_exts, ARRAY_SIZE(optional_device_exts));

	struct comp_vulkan_arguments args = {
	    .required_instance_version = VK_MAKE_VERSION(1, 0, 0),
	    .get_instance_proc_address = vkGetInstanceProcAddr,
	    .required_instance_extensions = ri,
	    .optional_instance_extensions = oi,
	    .required_device_extensions = rd,
	    .optional_device_extensions = od,
	    .log_level = U_LOGGING_INFO,
	    .only_compute_queue = false,
	    .timeline_semaphore = true,
	    .selected_gpu_index = -1,
	    .client_gpu_index = -1,
	};
	struct comp_vulkan_results res = {0};
	U_ZERO(&c->vk);
	bool ok = comp_vulkan_init_bundle(&c->vk, &args, &res);
	u_extension_list_destroy(&ri);
	u_extension_list_destroy(&oi);
	u_extension_list_destroy(&rd);
	u_extension_list_destroy(&od);
	if (!ok) {
		return false;
	}
	return render_shaders_load(&c->shaders, &c->vk);
}


/*
 *
 * The checks.
 *
 */

static int
cmp_float(const void *a, const void *b)
{
	float x = *(const float *)a, y = *(const float *)b;
	return (x > y) - (x < y);
}

static double
now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

struct result
{
	float epe_mean, epe_median, epe_p90; //!< Flow end point error, luma pixels, on the plane.
	float conf_on_plane;                 //!< Share of plane pixels with confidence over a half.
	float true_mean;                     //!< Mean size of the true flow there, luma pixels.
	float mae_warp, mae_extrap;          //!< Picture error, 0 to 1, over the middle.
	float mae_warp_plane, mae_extrap_plane;
};

static bool
run_scenario(
    struct ctx *c, struct comp_smoothing *cs, const struct scene *sc, uint32_t n, bool compensate, struct result *r)
{
	const float dt = 1.0f / 45.0f;  // App frame interval.
	const float t0 = 0.0f, t1 = dt; // Old and new frame.
	const float k = 0.5f;           // Half an app frame later, a refresh at 90 Hz.
	const float t2 = t1 + k * dt;

	uint8_t *old_px = malloc((size_t)n * n * 4);
	uint8_t *new_px = malloc((size_t)n * n * 4);
	uint8_t *truth_px = malloc((size_t)n * n * 4);
	render_eye(sc, t0, n, old_px);
	render_eye(sc, t1, n, new_px);
	render_eye(sc, t2, n, truth_px);

	struct gpu_image gi_old, gi_new;
	make_app_image(c, n, n, old_px, &gi_old);
	make_app_image(c, n, n, new_px, &gi_new);

	struct comp_smoothing_frame f = {.view_count = 1};
	f.views[0].post = (struct xrt_normalized_rect){0, 0, 1, 1};
	f.views[0].fov = k_fov;

	// Old.
	f.key = 1000 + (int64_t)(sc->speed * 100) + (compensate ? 1 : 0);
	f.time_ns = (int64_t)(t0 * 1e9);
	f.views[0].color = gi_old.view;
	// Without compensation the older frame claims the head pose of the newer one, so the head turn stays in the
	// flow.
	f.views[0].pose.orientation = pose_at(sc, compensate ? t0 : t1);
	comp_smoothing_push(cs, &f);
	comp_smoothing_wait_idle(cs);

	// New.
	f.key += 1;
	f.time_ns = (int64_t)(t1 * 1e9);
	f.views[0].color = gi_new.view;
	f.views[0].pose.orientation = pose_at(sc, t1);
	comp_smoothing_push(cs, &f);
	comp_smoothing_wait_idle(cs);

	struct comp_smoothing_flow flow;
	if (!comp_smoothing_get(cs, f.key, &flow)) {
		fprintf(stderr, "no flow result\n");
		return false;
	}

	VkExtent2D fe = comp_smoothing_get_flow_extent(cs);
	float *fl = read_flow(c, comp_smoothing_get_flow_image(cs, 0, flow.slot), fe);
	const float luma_w = (float)(fe.width * 4), luma_h = (float)(fe.height * 4);
	if (getenv("SMOOTHING_DUMP")) {
		uint32_t nan = 0;
		for (size_t i = 0; i < (size_t)fe.width * fe.height * 4; i++) {
			nan += !isfinite(fl[i]);
		}
		printf("  dump: %u non-finite of %zu\n", nan, (size_t)fe.width * fe.height * 4);
		{
			struct vk_bundle *vk = &c->vk;
			size_t size = (size_t)fe.width * fe.height * 4;
			VkBuffer buf;
			VkDeviceMemory mem;
			vk_buffer_init(vk, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buf,
			               &mem);
			VkCommandPool pool;
			VkCommandBuffer cmd = begin_cmd(c, &pool);
			VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			                            .imageExtent = {fe.width, fe.height, 1}};
			vk->vkCmdCopyImageToBuffer(cmd, comp_smoothing_get_raw_flow_image(cs, 0, false),
			                           VK_IMAGE_LAYOUT_GENERAL, buf, 1, &region);
			end_cmd(c, cmd, pool);
			int16_t *p;
			vk->vkMapMemory(vk->device, mem, 0, VK_WHOLE_SIZE, 0, (void **)&p);
			for (uint32_t x = fe.width / 2 - 4; x < fe.width / 2 + 4; x++) {
				size_t o = ((size_t)(fe.height / 2) * fe.width + x) * 2;
				printf("  raw (%u): %d %d  (/32: %g %g)\n", x, p[o], p[o + 1], p[o] / 32.0,
				       p[o + 1] / 32.0);
			}
			vk->vkUnmapMemory(vk->device, mem);
			vk->vkDestroyBuffer(vk->device, buf, NULL);
			vk->vkFreeMemory(vk->device, mem, NULL);
		}
		for (uint32_t x = fe.width / 2 - 4; x < fe.width / 2 + 4; x++) {
			size_t o = ((size_t)(fe.height / 2) * fe.width + x) * 4;
			printf("  (%u,%u): %g %g conf %g err %g\n", x, fe.height / 2, fl[o], fl[o + 1], fl[o + 2],
			       fl[o + 3]);
		}
	}

// Bilinear flow lookup, uv in the newer frame.
#define FLOW_AT(U, V, OUT)                                                                                             \
	do {                                                                                                           \
		float fx = (U) * (float)fe.width - 0.5f, fy = (V) * (float)fe.height - 0.5f;                           \
		int ix = (int)floorf(fx), iy = (int)floorf(fy);                                                        \
		float ax = fx - (float)ix, ay = fy - (float)iy;                                                        \
		for (int ch = 0; ch < 3; ch++) {                                                                       \
			float s[4];                                                                                    \
			for (int i = 0; i < 4; i++) {                                                                  \
				int cx = ix + (i & 1), cy = iy + (i >> 1);                                             \
				cx = cx < 0 ? 0 : (cx >= (int)fe.width ? (int)fe.width - 1 : cx);                      \
				cy = cy < 0 ? 0 : (cy >= (int)fe.height ? (int)fe.height - 1 : cy);                    \
				s[i] = fl[((size_t)cy * fe.width + (size_t)cx) * 4 + (size_t)ch];                      \
			}                                                                                              \
			(OUT)[ch] = (s[0] + (s[1] - s[0]) * ax) +                                                      \
			            ((s[2] + (s[3] - s[2]) * ax) - (s[0] + (s[1] - s[0]) * ax)) * ay;                  \
		}                                                                                                      \
	} while (0)

	struct xrt_normalized_rect pre;
	render_calc_uv_to_tangent_lengths_rect(&k_fov, &pre);

	// Flow error on the plane, away from its edge, sampled on a grid.
	uint32_t count = 0, conf_count = 0;
	float *errs = malloc(sizeof(float) * (size_t)fe.width * fe.height);
	double true_sum = 0;
	struct xrt_quat q1 = pose_at(sc, t1);
	for (uint32_t y = 2; y + 2 < fe.height; y++) {
		for (uint32_t x = 2; x + 2 < fe.width; x++) {
			float u = ((float)x + 0.5f) / (float)fe.width, v = ((float)y + 0.5f) / (float)fe.height;
			struct xrt_vec3 d = eye_dir(&pre, u, v), w;
			math_quat_rotate_vec3(&q1, &d, &w);
			struct xrt_vec2 c2;
			if (!hit_plane(sc, w, t1, &c2) || c2.x * c2.x + c2.y * c2.y > 0.75f * 0.75f) {
				continue; // Edge of the plane, the flow is a mix there.
			}
			// The same material point at the time of the older frame, seen from the newer head pose.
			struct xrt_vec3 p0 = {c2.x + sc->speed * t0, c2.y, PLANE_Z};
			struct xrt_vec2 uv_old = project(sc, p0, t1);
			float gx = (uv_old.x - u) * luma_w, gy = (uv_old.y - v) * luma_h; // True flow, luma pixels.
			float g[3];
			FLOW_AT(u, v, g);
			float ex = g[0] * luma_w - gx, ey = g[1] * luma_h - gy;
			errs[count++] = sqrtf(ex * ex + ey * ey);
			true_sum += sqrt((double)(gx * gx + gy * gy));
			if (g[2] > 0.5f) {
				conf_count++;
			}
		}
	}
	if (count > 0) {
		qsort(errs, count, sizeof(float), cmp_float);
		double s = 0;
		for (uint32_t i = 0; i < count; i++) {
			s += errs[i];
		}
		r->epe_mean = (float)(s / count);
		r->epe_median = errs[count / 2];
		r->epe_p90 = errs[(uint32_t)((float)count * 0.9f)];
		r->conf_on_plane = (float)conf_count / (float)count;
		r->true_mean = (float)(true_sum / count);
	}
	free(errs);

	// The picture half an app frame later, timewarp only and with the flow.
	struct xrt_pose p_new = {.orientation = pose_at(sc, t1)}, p_disp = {.orientation = pose_at(sc, t2)};
	struct xrt_matrix_4x4 m;
	render_calc_time_warp_matrix(&p_new, &k_fov, &p_disp, &m);
	double sw = 0, se = 0, swp = 0, sep = 0;
	uint32_t cnt = 0, cntp = 0;
	const uint32_t margin = n / 8;
	for (uint32_t y = margin; y < n - margin; y++) {
		for (uint32_t x = margin; x < n - margin; x++) {
			float u = ((float)x + 0.5f) / (float)n, v = ((float)y + 0.5f) / (float)n;
			struct xrt_vec2 s = warp_uv(&m, &pre, u, v);
			float g[3] = {0, 0, 0};
			FLOW_AT(s.x, s.y, g);
			// The scale k is what comp_render_cs passes to layer.comp.
			float lw = sample_luma(new_px, n, s.x, s.y);
			float le = sample_luma(new_px, n, s.x + k * g[0] * g[2], s.y + k * g[1] * g[2]);
			float lt = luma_of(&truth_px[((size_t)y * n + x) * 4]);
			sw += fabsf(lw - lt);
			se += fabsf(le - lt);
			cnt++;

			struct xrt_vec3 d = eye_dir(&pre, u, v), w;
			struct xrt_quat q2 = pose_at(sc, t2);
			math_quat_rotate_vec3(&q2, &d, &w);
			struct xrt_vec2 c2;
			if (hit_plane(sc, w, t2, &c2)) {
				swp += fabsf(lw - lt);
				sep += fabsf(le - lt);
				cntp++;
			}
		}
	}
	r->mae_warp = (float)(sw / cnt);
	r->mae_extrap = (float)(se / cnt);
	r->mae_warp_plane = cntp ? (float)(swp / cntp) : 0;
	r->mae_extrap_plane = cntp ? (float)(sep / cntp) : 0;

	free(fl);
	destroy_app_image(c, &gi_old);
	destroy_app_image(c, &gi_new);
	free(old_px);
	free(new_px);
	free(truth_px);
	return true;
}

static void
timing(struct ctx *c, uint32_t w, uint32_t h, uint32_t reduction)
{
	// App sized images with noise, two eyes, new content every time so nothing is cached.
	struct comp_smoothing *cs = comp_smoothing_create(&c->vk, &c->shaders, reduction, (VkExtent2D){w, h}, 2);
	if (cs == NULL) {
		return;
	}
	struct gpu_image img[2];
	make_app_image(c, w, h, NULL, &img[0]);
	make_app_image(c, w, h, NULL, &img[1]);

	struct comp_smoothing_frame f = {.view_count = 2};
	for (int i = 0; i < 2; i++) {
		f.views[i].post = (struct xrt_normalized_rect){0, 0, 1, 1};
		f.views[i].fov = k_fov;
	}

	const int frames = 100;
	double push_ms = 0, push_max = 0;
	double prep = 0, flow = 0, resolve = 0;
	int done = 0;
	for (int i = 0; i < frames; i++) {
		f.key = i + 1;
		f.time_ns = (int64_t)i * 22222222;
		for (int e = 0; e < 2; e++) {
			f.views[e].color = img[i & 1].view;
			f.views[e].pose.orientation = (struct xrt_quat){0, 0, 0, 1};
		}
		double a = now_ms();
		comp_smoothing_push(cs, &f);
		double b = now_ms() - a;
		comp_smoothing_wait_idle(cs);
		if (i >= 10) { // Skip warm up.
			struct comp_smoothing_stats st;
			comp_smoothing_get_stats(cs, &st);
			push_ms += b;
			push_max = b > push_max ? b : push_max;
			prep += (double)st.prep_ns;
			flow += (double)st.flow_ns;
			resolve += (double)st.resolve_ns;
			done++;
		}
	}
	printf("timing  %ux%u per eye, 2 eyes, luma reduction %u:\n", w, h, reduction);
	printf("  push() on compositor thread: mean %.3f ms, max %.3f ms\n", push_ms / done, push_max);
	printf("  GPU main queue  prep+warp : %.3f ms\n", prep / done * 1e-6);
	printf("  GPU flow queue  optical flow, both directions: %.3f ms\n", flow / done * 1e-6);
	printf("  GPU main queue  resolve   : %.3f ms\n", resolve / done * 1e-6);

	destroy_app_image(c, &img[0]);
	destroy_app_image(c, &img[1]);
	comp_smoothing_destroy(&cs);
}

/*!
 * DIR/list: "size W H REDUCTION", then per line either "reset" or
 * "NAME TIME_NS YAW_RAD" with NAME.rgba holding the frame. Writes NAME.flow,
 * float RGBA per flow texel, for every frame there is a flow for.
 */
static int
run_dir(struct ctx *c, const char *dir)
{
	char path[1024], name[256];
	snprintf(path, sizeof(path), "%s/list", dir);
	FILE *list = fopen(path, "r");
	uint32_t w, h, reduction;
	if (list == NULL || fscanf(list, "size %u %u %u\n", &w, &h, &reduction) != 3) {
		fprintf(stderr, "bad list %s\n", path);
		return 2;
	}

	struct comp_smoothing *cs = comp_smoothing_create(&c->vk, &c->shaders, reduction, (VkExtent2D){w, h}, 1);
	if (cs == NULL) {
		return 3;
	}
	VkExtent2D fe = comp_smoothing_get_flow_extent(cs);
	uint8_t *px = malloc((size_t)w * h * 4);
	int64_t key = 0;
	char line[512];
	while (fgets(line, sizeof(line), list) != NULL) {
		long long time_ns;
		float yaw;
		if (strncmp(line, "reset", 5) == 0) {
			comp_smoothing_reset(cs);
			continue;
		}
		if (sscanf(line, "%255s %lld %f", name, &time_ns, &yaw) != 3) {
			continue;
		}
		snprintf(path, sizeof(path), "%s/%s.rgba", dir, name);
		FILE *f = fopen(path, "rb");
		if (f == NULL || fread(px, 4, (size_t)w * h, f) != (size_t)w * h) {
			fprintf(stderr, "bad frame %s\n", path);
			return 2;
		}
		fclose(f);

		struct gpu_image gi;
		make_app_image(c, w, h, px, &gi);
		struct comp_smoothing_frame fr = {.key = ++key, .time_ns = time_ns, .view_count = 1};
		struct xrt_vec3 up = {0, 1, 0};
		fr.views[0].color = gi.view;
		fr.views[0].post = (struct xrt_normalized_rect){0, 0, 1, 1};
		fr.views[0].fov = k_fov;
		math_quat_from_angle_vector(yaw, &up, &fr.views[0].pose.orientation);
		comp_smoothing_push(cs, &fr);
		comp_smoothing_wait_idle(cs);

		struct comp_smoothing_flow flow;
		if (comp_smoothing_get(cs, key, &flow)) {
			float *fl = read_flow(c, comp_smoothing_get_flow_image(cs, 0, flow.slot), fe);
			snprintf(path, sizeof(path), "%s/%s.flow", dir, name);
			f = fopen(path, "wb");
			fwrite(fl, 4 * sizeof(float), (size_t)fe.width * fe.height, f);
			fclose(f);
			free(fl);
		}
		destroy_app_image(c, &gi);
	}
	printf("flow %u %u\n", fe.width, fe.height);
	fclose(list);
	free(px);
	comp_smoothing_destroy(&cs);
	return 0;
}

//! Refreshes in a pattern of N(ew) and R(epeat), returns how many were engaged.
static uint32_t
gate_run(struct comp_smoothing_gate *g, int64_t *key, const char *pattern, uint32_t times)
{
	uint32_t engaged = 0;
	for (uint32_t i = 0; i < times; i++) {
		for (const char *p = pattern; *p != '\0'; p++) {
			*key += *p == 'N' ? 1 : 0;
			engaged += comp_smoothing_gate_tick(g, *key) ? 1 : 0;
		}
	}
	return engaged;
}

static int
check_gate(void)
{
	int fails = 0;
	struct comp_smoothing_gate g;
	int64_t key = 1;

#define CHECK(C)                                                                                                       \
	do {                                                                                                           \
		if (!(C)) {                                                                                            \
			printf("FAIL gate: %s\n", #C);                                                                 \
			fails++;                                                                                       \
		}                                                                                                      \
	} while (0)

	comp_smoothing_gate_init(&g);
	CHECK(gate_run(&g, &key, "N", 1000) == 0);                  // Full rate.
	CHECK(gate_run(&g, &key, "RNNNNNNNNNNNNNNNNNNNNNNN", 20) == 0); // Lone misses.
	CHECK(gate_run(&g, &key, "RRRRRRRRRR", 1) == 0);            // One long hitch.
	CHECK(gate_run(&g, &key, "N", 100) == 0);
	CHECK(gate_run(&g, &key, "NR", 2) == 1);                    // Half rate: on at the second miss.
	CHECK(gate_run(&g, &key, "NR", 100) == 200);                // Stays on.
	CHECK(gate_run(&g, &key, "NNNNNNNNNR", 20) == 200);         // As does 90% of frames on time.
	CHECK(gate_run(&g, &key, "N", COMP_SMOOTHING_RELEASE_QUIET - 1) == COMP_SMOOTHING_RELEASE_QUIET - 1);
	CHECK(gate_run(&g, &key, "N", 500) == 0);                   // Released.
	CHECK(gate_run(&g, &key, "R", 1) == 0);                     // The first miss again does nothing.

#undef CHECK
	printf("gate: %s\n", fails ? "FAILED" : "ok");
	return fails;
}

int
main(int argc, char **argv)
{
	const bool run = argc > 2 && strcmp(argv[1], "run") == 0;
	const bool only_timing = argc > 3 && strcmp(argv[1], "timing") == 0;
	uint32_t n = argc > 1 && !run && !only_timing ? (uint32_t)atoi(argv[1]) : 1600;

	struct ctx c = {0};
	if (!init_vulkan(&c)) {
		fprintf(stderr, "Vulkan init failed\n");
		return 2;
	}
	if (run) {
		return run_dir(&c, argv[2]);
	}
	if (only_timing) {
		uint32_t w = (uint32_t)atoi(argv[2]), h = (uint32_t)atoi(argv[3]);
		for (uint32_t r = 4; r <= 8; r += 2) {
			timing(&c, w, h, r);
		}
		return 0;
	}
	struct comp_smoothing *cs = comp_smoothing_create(&c.vk, &c.shaders, 4, (VkExtent2D){n, n}, 1);
	if (cs == NULL) {
		fprintf(stderr, "motion smoothing not supported here\n");
		return 3;
	}

	struct
	{
		const char *name;
		struct scene sc;
		bool expect_good;
		bool compensate;
	} scenarios[] = {
	    {"still scene", {0.0f, 0.0f}, true, true},
	    {"plane 0.3 m/s", {0.3f, 0.0f}, true, true},
	    {"plane 1.5 m/s", {1.5f, 0.0f}, true, true},
	    {"plane 4 m/s", {4.0f, 0.0f}, false, true},
	    {"head turn 60 deg/s only", {0.0f, 1.0472f}, true, true},
	    {"plane 1.5 m/s, head 60 deg/s", {1.5f, 1.0472f}, true, true},
	    {"plane 1.5 m/s, head 150 deg/s", {1.5f, 2.618f}, true, true},
	    {"head turn 60 deg/s, NO comp", {0.0f, 1.0472f}, false, false},
	    {"plane 1.5, head 60, NO comp", {1.5f, 1.0472f}, false, false},
	};

	printf("scene %ux%u px per eye, fov %.0f deg, plane at %.1f m, app 45 Hz, shown 90 Hz (k = 0.5)\n", n, n,
	       (k_fov.angle_right - k_fov.angle_left) * 57.2958f, -PLANE_Z);
	printf("flow error in luma pixels (1/4 of the app image), picture error as mean abs luma difference\n\n");
	printf("%-32s %6s %6s %6s %6s %6s | %8s %8s | %8s %8s\n", "scenario", "true", "epe", "med", "p90", "conf",
	       "warp", "extrap", "warp-pl", "extr-pl");

	int fails = check_gate();
	for (size_t i = 0; i < ARRAY_SIZE(scenarios); i++) {
		struct result r = {0};
		if (!run_scenario(&c, cs, &scenarios[i].sc, n, scenarios[i].compensate, &r)) {
			return 4;
		}
		printf("%-32s %6.2f %6.2f %6.2f %6.2f %5.0f%% | %8.4f %8.4f | %8.4f %8.4f\n", scenarios[i].name,
		       r.true_mean, r.epe_mean, r.epe_median, r.epe_p90, r.conf_on_plane * 100.f, r.mae_warp,
		       r.mae_extrap, r.mae_warp_plane, r.mae_extrap_plane);
		if (scenarios[i].expect_good && scenarios[i].sc.speed > 0 && !(r.mae_extrap_plane < r.mae_warp_plane)) {
			printf("  FAIL: extrapolation did not beat timewarp on the plane\n");
			fails++;
		}
		if (!scenarios[i].compensate) {
			// Shows why the head turn has to be taken out first: here it is not and the result gets worse.
			printf(
			    "  (head turn left in the flow on purpose, extrapolation is %.0fx worse than timewarp)\n",
			    r.mae_extrap / fmaxf(r.mae_warp, 1e-6f));
			if (!(r.mae_extrap > r.mae_warp)) {
				printf("  FAIL: expected this to be worse\n");
				fails++;
			}
			continue;
		}
		if (scenarios[i].sc.speed == 0 && r.mae_extrap > r.mae_warp * 1.05f + 0.0005f) {
			printf("  FAIL: extrapolation made a still scene worse\n");
			fails++;
		}
	}

	comp_smoothing_destroy(&cs);
	printf("\n");
	timing(&c, 2048, 2048, 4);
	timing(&c, 2048, 2048, 2);

	printf("\n%s\n", fails ? "FAILED" : "PASSED");
	return fails ? 1 : 0;
}
