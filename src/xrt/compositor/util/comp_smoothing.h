// Copyright 2026, Monado authors.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Motion smoothing: optical flow between the last two app frames.
 * @ingroup comp_util
 *
 * When the app delivers fewer frames than the display refreshes, the
 * compositor shows the last frame again, re-projected to the newest head
 * pose. Everything that moves in the scene by itself then stands still for
 * that refresh and moves twice as far the next. This module measures how the
 * picture moved between the app's last two frames, so that the layer shader
 * can push the moving parts a bit further, extrapolating, never
 * interpolating, so no latency is added.
 *
 * Nothing of this runs while the app keeps up, see @ref comp_smoothing_gate.
 *
 * Per app frame, per eye:
 *   1. (compositor thread, after it submitted its own frame) shrink the app
 *      image to a luma image and re-project the luma of the previous frame
 *      to the head pose of this one, so head turning is not in the flow.
 *   2. (optical flow queue) flow in both directions between the two.
 *   3. (main queue) keep what the two pictures support and write what
 *      layer.comp reads, see smooth_resolve.comp.
 * The compositor never waits for any of it. If a result is not ready it
 * shows the normal re-projected frame.
 */

#pragma once

#include "xrt/xrt_compiler.h"
#include "xrt/xrt_defines.h"
#include "vk/vk_helpers.h"

#ifdef __cplusplus
extern "C" {
#endif

struct render_shaders;
struct comp_smoothing;

#define COMP_SMOOTHING_MAX_VIEWS 2

//! App frames further apart than this are not compared, nor extrapolated.
#define COMP_SMOOTHING_MAX_INTERVAL_NS (80 * 1000 * 1000)

//! What comp_smoothing_push needs to know about one eye of the app frame.
struct comp_smoothing_view
{
	//! 2D view of the app's colour image, must stay valid until comp_smoothing_source_done.
	VkImageView color;
	//! The sub image rect after the y flip, like ubo post_transforms in layer.comp.
	struct xrt_normalized_rect post;
	//! Pose and fov the app rendered this eye with.
	struct xrt_pose pose;
	struct xrt_fov fov;
};

//! One app frame.
struct comp_smoothing_frame
{
	//! Identifies the frame, the same for all its layers, e.g. xrt_layer_data::timestamp.
	int64_t key;
	//! The time the app said it will be displayed.
	int64_t time_ns;
	uint32_t view_count;
	struct comp_smoothing_view views[COMP_SMOOTHING_MAX_VIEWS];
};

//! What layer.comp needs to extrapolate a frame.
struct comp_smoothing_flow
{
	//! Flow image per eye, RGBA16F, xy flow in uv already scaled by the confidence in z,
	//! in shader read only layout.
	VkImageView views[COMP_SMOOTHING_MAX_VIEWS];
	//! Which of the result slots this is, for comp_smoothing_get_flow_image.
	uint32_t slot;
	//! Time of the frame this is the flow of, and of the one before it.
	int64_t time_ns;
	int64_t prev_time_ns;
};

//! GPU time of the stages for the last finished frame, in nanoseconds, and counters.
struct comp_smoothing_stats
{
	uint64_t prep_ns;
	uint64_t flow_ns;
	uint64_t resolve_ns;
	uint64_t frames_done;
	uint64_t frames_dropped; //!< Pushed while the worker was still busy.

	//! Only with XRT_SMOOTHING_DEBUG_STATS=1: look at the flow of the left eye of the last frame.
	float mean_flow_px; //!< Mean length in luma pixels of flow with confidence over a half.
	float max_flow_px;
	float confident; //!< Share of the flow texels with confidence over a half.
};

/*!
 * Decides when the work is worth it: only an app that misses refreshes again and
 * again gets extrapolated, at full rate nothing is computed. One miss on its
 * own does not engage it: in two game recordings lone misses were at most 2% of
 * the repeated refreshes, and covering them would need flow for every frame.
 */
struct comp_smoothing_gate
{
	int64_t last_key;
	bool repeating;
	bool engaged;
	//! Refreshes since the last miss started, saturates.
	uint32_t since_miss;
	//! Refreshes in a row that showed a new frame.
	uint32_t quiet;
};

//! A second miss this many refreshes (0.2 s at 90 Hz) after the first engages.
#define COMP_SMOOTHING_ENGAGE_WINDOW 18
//! Refreshes in a row without a miss that release it again, 1 s at 90 Hz.
#define COMP_SMOOTHING_RELEASE_QUIET 90

void
comp_smoothing_gate_init(struct comp_smoothing_gate *gate);

/*!
 * Call once per refresh with the key of the app frame about to be shown,
 * returns whether to be engaged.
 */
bool
comp_smoothing_gate_tick(struct comp_smoothing_gate *gate, int64_t key);

/*!
 * Is everything there to do this on @p vk: the extension, its feature and
 * queue, and timestamps. Logs one line if not.
 */
bool
comp_smoothing_supported(struct vk_bundle *vk);

/*!
 * Creates the machinery and all images, so that nothing slow happens later.
 *
 * @param reduction How many times smaller than the app image the flow is
 *                  computed, 4 is a good start.
 * @param extent The size of an eye that @p reduction applies to.
 * @return NULL if not possible, a line has been logged.
 */
struct comp_smoothing *
comp_smoothing_create(struct vk_bundle *vk,
                      const struct render_shaders *shaders,
                      uint32_t reduction,
                      VkExtent2D extent,
                      uint32_t view_count);

void
comp_smoothing_destroy(struct comp_smoothing **cs_ptr);

/*!
 * Once per refresh from the compositor thread, with the key of the app frame
 * about to be shown. Returns false while there is nothing to do, then neither
 * push nor get need to be called and the history is dropped.
 */
bool
comp_smoothing_tick(struct comp_smoothing *cs, int64_t key);

/*!
 * Forget the previous frame, the next push starts over.
 */
void
comp_smoothing_reset(struct comp_smoothing *cs);

/*!
 * Call from the compositor thread, after its own work for this frame has
 * been submitted. Records and submits the first stage, hands the rest to a
 * thread. Cheap. Returns false if the frame was skipped because the previous
 * one is still being worked on.
 */
bool
comp_smoothing_push(struct comp_smoothing *cs, const struct comp_smoothing_frame *frame);

/*!
 * Get the newest finished flow if it is the one of @p key.
 *
 * The images stay valid until the second call to comp_smoothing_get after
 * this one that came back with a different slot, that is there are always
 * enough slots to not be written to while the compositor's GPU work reads
 * the last two.
 */
bool
comp_smoothing_get(struct comp_smoothing *cs, int64_t key, struct comp_smoothing_flow *out_flow);

/*!
 * Has the GPU finished reading the images of the last push? Does not block.
 */
bool
comp_smoothing_source_done(struct comp_smoothing *cs);

/*!
 * Block until all pushed frames are finished, for tests.
 */
void
comp_smoothing_wait_idle(struct comp_smoothing *cs);

void
comp_smoothing_get_stats(struct comp_smoothing *cs, struct comp_smoothing_stats *out_stats);

//! Size of the flow images, for tests.
VkExtent2D
comp_smoothing_get_flow_extent(struct comp_smoothing *cs);

//! The image behind a view returned by comp_smoothing_get, for tests that read it back.
VkImage
comp_smoothing_get_flow_image(struct comp_smoothing *cs, uint32_t view_index, uint32_t slot);

//! The raw flow of the optical flow engine (R16G16_S10_5), forward or backward, for tests.
VkImage
comp_smoothing_get_raw_flow_image(struct comp_smoothing *cs, uint32_t view_index, bool backward);

#ifdef __cplusplus
}
#endif
