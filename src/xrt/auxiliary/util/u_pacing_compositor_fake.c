// Copyright 2020-2024, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  For generating a fake timing.
 * @author Jakob Bornecrantz <jakob@collabora.com>
 * @ingroup aux_util
 */

#include "os/os_time.h"

#include "math/m_api.h"

#include "util/u_var.h"
#include "util/u_time.h"
#include "util/u_misc.h"
#include "util/u_debug.h"
#include "util/u_pacing.h"
#include "util/u_metrics.h"
#include "util/u_logging.h"
#include "util/u_live_stats.h"
#include "util/u_trace_marker.h"

#include <stdio.h>
#include <assert.h>
#include <math.h>

DEBUG_GET_ONCE_LOG_OPTION(log_level_fake, "U_PACING_COMPOSITOR_FAKE_LOG", U_LOGGING_INFO)

#define UPC_LOG_T(...) U_LOG_IFL_T(debug_get_log_option_log_level_fake(), __VA_ARGS__)
#define UPC_LOG_D(...) U_LOG_IFL_D(debug_get_log_option_log_level_fake(), __VA_ARGS__)
#define UPC_LOG_I(...) U_LOG_IFL_I(debug_get_log_option_log_level_fake(), __VA_ARGS__)
#define UPC_LOG_W(...) U_LOG_IFL_W(debug_get_log_option_log_level_fake(), __VA_ARGS__)
#define UPC_LOG_E(...) U_LOG_IFL_E(debug_get_log_option_log_level_fake(), __VA_ARGS__)


/*
 *
 * Structs and defines.
 *
 */

DEBUG_GET_ONCE_FLOAT_OPTION(present_to_display_offset_ms, "U_PACING_COMP_PRESENT_TO_DISPLAY_OFFSET_MS", 4.0f)
DEBUG_GET_ONCE_FLOAT_OPTION(min_comp_time_ms, "U_PACING_COMP_MIN_TIME_MS", 3.0f)
DEBUG_GET_ONCE_FLOAT_OPTION(comp_time_fraction_percent, "U_PACING_COMP_TIME_FRACTION_PERCENT", 20.0f)
DEBUG_GET_ONCE_BOOL_OPTION(live_stats, "U_PACING_LIVE_STATS", false)

// We keep track of this number of frames.
#define FRAME_COUNT 8

//! Frames of "planned wake up to GPU done" times the adaptive compositor time is based on (~2.8 s at 90 Hz).
#define NEED_COUNT 256

//! The compositor time covers all but this many of the last @ref NEED_COUNT frames.
#define NEED_SKIPPED 2

//! Extra time on top of what recent frames needed, for the GPU end to scanout gap and jitter.
#define COMP_TIME_MARGIN_NS (300 * U_TIME_1US_IN_NS)

//! The compositor time moves this fraction (1/N) towards a lower target each frame.
#define COMP_TIME_SHRINK_DIVISOR 32

/*!
 * The most the compositor time grows to. A game's draw can hold up even a
 * realtime queue: at half a period 4 to 5% of the frames of long VRChat sessions
 * on an RTX 4090 missed their vblank, most by half a millisecond. In the same
 * sessions 0.2% needed more than this.
 */
#define COMP_TIME_CAP_PERCENT 70

//! Print a one line summary this often, in frames.
#define SUMMARY_FRAME_COUNT 2048

//! This many vblank events in a row have to disagree with the estimate to replace it.
#define VBLANK_RELOCK_COUNT (10)

//! Events this many frames apart are used to measure the display's exact period.
#define VBLANK_LEARN_MIN_PERIODS (90)

//! The exact period is at most this fraction of the nominal one off, 100ppm.
#define VBLANK_LEARN_LIMIT_DIV (10000)

//! A frame's GPU work that starts this long after the wake up was held up by something.
#define QUEUED_MIN_WAIT_NS (U_TIME_1MS_IN_NS)

//! Work that was held up until this close to a vblank waited for the display to release an image.
#define QUEUED_VBLANK_DISTANCE_NS (750 * U_TIME_1US_IN_NS)

//! This many frames in a row waiting for an image means that the queue to the display is full.
#define QUEUED_COUNT (4)

//! Frames that were already on their way when the queue got emptied.
#define DRAIN_IN_FLIGHT_COUNT (8)

//! Frames between two attempts to empty the queue, grows from the first to the second if it does not help.
#define DRAIN_INTERVAL_MIN (32)
#define DRAIN_INTERVAL_MAX (8192)

/*
 * Internal helper for keeping track of frame data.
 */
struct frame
{
	//! An arbitrary id that identifies this frame. Set in `pc_predict`.
	int64_t frame_id;

	//! When should the compositor wake up. Set in `pc_predict`.
	int64_t predicted_wake_up_time_ns;

	//! When should the compositor present the frame.
	int64_t predicted_present_time_ns;

	//! When should the frame be displayed.
	int64_t predicted_display_time_ns;

	//! The period that the pacer used for this frame.
	int64_t predicted_display_period_ns;

	//! When this frame was last used for a prediction. Set in `pc_predict`.
	int64_t when_predict_ns;

	/*!
	 * When the compositor woke up after its equivalent of wait_frame.
	 * Set in `pc_mark_point` with `U_TIMING_POINT_WAKE_UP`.
	 */
	int64_t when_woke_ns;

	/*!
	 * When the compositor began rendering a frame. Set in `pc_mark_point`
	 * with `U_TIMING_POINT_BEGIN`.
	 */
	int64_t when_began_ns;

	/*!
	 * When the compositor began submitting the work to the GPU, after
	 * it completed building the command buffers. Set in `pc_mark_point`
	 * with `U_TIMING_POINT_SUBMIT_BEGIN`.
	 */
	int64_t when_submit_began_ns;

	/*!
	 * When the compositor completed submitting the work to the GPU. Set in
	 * `pc_mark_point` with `U_TIMING_POINT_SUBMIT_END`.
	 */
	int64_t when_submit_end_ns;
};

/*!
 * A very simple pacer that tries it best to pace a compositor. Used when the
 * compositor can't get any good or limited feedback from the presentation
 * engine about timing.
 */
struct fake_timing
{
	struct u_pacing_compositor base;

	/*!
	 * The periodicity of the display.
	 */
	int64_t frame_period_ns;

	/*!
	 * When the last frame was presented, not displayed.
	 */
	int64_t last_present_time_ns;

	/*!
	 * The present time we use in Monado is when the pixels of the active area
	 * start scanning out. However, that's not always when photons are emitted,
	 * this applies an offset so we predict when the photons are emitted to the
	 * user.
	 */
	struct u_var_draggable_f32 present_to_display_offset_ms;

	/*!
	 * The time the compositor gets from waking up to the present time, adapts
	 * between comp_time_floor_ns and comp_time_cap_ns. This sets when the app
	 * has to be done and how old the head pose is.
	 */
	int64_t comp_time_ns;

	//! Lowest compositor time, from the environment.
	int64_t comp_time_floor_ns;

	//! Highest compositor time, about half a frame.
	int64_t comp_time_cap_ns;

	//! Recent planned wake up to GPU end times, a ring.
	int64_t need_ns[NEED_COUNT];

	//! How many of need_ns are filled in.
	uint32_t need_filled;

	//! Next need_ns slot.
	uint32_t need_next;

	//! Frames seen and frames whose GPU work ended after their present time, since the last summary.
	uint32_t summary_frames, summary_late;

	//! The present time last handed out, no two frames may aim for the same one.
	int64_t last_predicted_present_time_ns;

	//! Vblank events in a row that did not fit @ref last_present_time_ns.
	uint32_t vblank_outlier_count;

	//! The period of the display's mode, @ref frame_period_ns is what its events measure.
	int64_t nominal_period_ns;

	//! Has any vblank event been received?
	bool vblank_locked;

	//! Frames in a row that had to wait for the display to release an image.
	uint32_t queued_count;

	//! Frames in a row that did not.
	uint32_t unqueued_count;

	//! Leave out one refresh at the next prediction.
	bool drain_queue;

	//! Frames since the queue was last emptied, and how many to wait before doing it again.
	uint32_t drain_since, drain_interval;

	//! Times the queue was emptied since the last summary.
	uint32_t summary_drained;

	//! This won't run out, trust me.
	int64_t frame_id_generator;

	//! Frames we keep track off.
	struct frame frames[FRAME_COUNT];

	//! Live stats we keep track off.
	struct u_live_stats_ns cpu, draw, submit, gpu, gpu_delay, total_frame;
};


/*
 *
 * Helper functions.
 *
 */

static inline struct fake_timing *
fake_timing(struct u_pacing_compositor *upc)
{
	return (struct fake_timing *)upc;
}

static struct frame *
get_frame_or_null(struct fake_timing *ft, int64_t frame_id)
{
	uint64_t index = (uint64_t)frame_id % FRAME_COUNT;
	struct frame *f = &ft->frames[index];

	if (f->frame_id == frame_id) {
		return f;
	}
	// Just drop it, doesn't happen during normal operation.
	return NULL;
}

static struct frame *
get_new_frame(struct fake_timing *ft)
{
	int64_t frame_id = ++ft->frame_id_generator;

	uint64_t index = (uint64_t)frame_id % FRAME_COUNT;
	struct frame *f = &ft->frames[index];

	// We don't care if it has been fully finished.
	U_ZERO(f);
	f->frame_id = frame_id;

	return f;
}

static int64_t
predict_next_frame_present_time(struct fake_timing *ft, int64_t now_ns)
{
	int64_t time_needed_ns = ft->comp_time_ns;
	int64_t period_ns = ft->frame_period_ns;
	int64_t predicted_present_time_ns = ft->last_present_time_ns + period_ns;

	// Jump straight to the first slot at/after the deadline: stepping by one period was
	// O(uptime) where last_present_time_ns never advances (no vblank feedback, e.g. Android).
	int64_t deadline_ns = now_ns + time_needed_ns;
	if (deadline_ns > predicted_present_time_ns) {
		int64_t behind_ns = deadline_ns - predicted_present_time_ns;
		int64_t steps = (behind_ns + period_ns - 1) / period_ns;
		predicted_present_time_ns += steps * period_ns;
	}

	// A quick frame is done before the vblank it was made for, aiming for that one again would put
	// two frames in one refresh. The half period tolerates changes in phase.
	if (ft->vblank_locked && predicted_present_time_ns < ft->last_predicted_present_time_ns + period_ns / 2 &&
	    predicted_present_time_ns > ft->last_predicted_present_time_ns - period_ns / 2) {
		predicted_present_time_ns += period_ns;
	}

	// The queued image is shown in the refresh that is left out, so nothing is repeated.
	if (ft->drain_queue) {
		predicted_present_time_ns += period_ns;
		ft->drain_queue = false;
	}
	ft->last_predicted_present_time_ns = predicted_present_time_ns;

	return predicted_present_time_ns;
}

static int64_t
calc_display_time(struct fake_timing *ft, int64_t present_time_ns)
{
	double offset_ms = ft->present_to_display_offset_ms.val;
	int64_t offset_ns = time_ms_f_to_ns(offset_ms);
	return present_time_ns + offset_ns;
}

/*!
 * With a FIFO swapchain a single frame that misses its vblank leaves the queue
 * to the display full for good: the frame after it only gets an image at the
 * vblank it was made for, so it is late as well, and so on. All frames are then
 * shown one refresh later than predicted and waking up earlier does not help.
 * Leaving out one refresh empties the queue again.
 *
 * Returns true if the timing of this frame says nothing about the time needed.
 */
static bool
check_queue(struct fake_timing *ft, struct frame *f, int64_t gpu_start_ns)
{
	if (!ft->vblank_locked || f->when_woke_ns <= 0) {
		return false;
	}

	int64_t period_ns = ft->frame_period_ns;
	int64_t ready_ns =
	    f->when_woke_ns > f->predicted_wake_up_time_ns ? f->when_woke_ns : f->predicted_wake_up_time_ns;
	int64_t phase_ns = (gpu_start_ns - ft->last_present_time_ns) % period_ns;
	if (phase_ns < 0) {
		phase_ns += period_ns;
	}
	int64_t distance_ns = phase_ns < period_ns - phase_ns ? phase_ns : period_ns - phase_ns;
	bool queued = gpu_start_ns - ready_ns > QUEUED_MIN_WAIT_NS && distance_ns < QUEUED_VBLANK_DISTANCE_NS;

	if (ft->drain_since < UINT32_MAX) {
		ft->drain_since++;
	}

	if (!queued) {
		ft->queued_count = 0;
		if (++ft->unqueued_count >= DRAIN_INTERVAL_MIN) {
			ft->drain_interval = DRAIN_INTERVAL_MIN; // It worked.
		}
		return false;
	}
	ft->unqueued_count = 0;
	ft->queued_count++;

	if (ft->drain_since <= DRAIN_IN_FLIGHT_COUNT) {
		ft->queued_count = 0;
		return true;
	}

	// It did not help last time: something else ends at the vblank, like the app's GPU work.
	if (ft->drain_since < ft->drain_interval) {
		return false;
	}

	if (ft->queued_count >= QUEUED_COUNT) {
		ft->drain_queue = true;
		ft->drain_since = 0;
		ft->queued_count = 0;
		ft->summary_drained++;
		if (ft->drain_interval < DRAIN_INTERVAL_MAX) {
			ft->drain_interval *= 4;
		}
	}

	return true;
}

/*!
 * Adapts the compositor time to the time recent frames needed from the planned
 * wake up to GPU end, so that waking late on a busy CPU counts too: a frame
 * that did not fit grows it at once, a lower target is followed slowly.
 */
static void
adapt_comp_time(struct fake_timing *ft, struct frame *f, int64_t gpu_end_ns)
{
	if (f->when_woke_ns <= 0 || gpu_end_ns <= f->predicted_wake_up_time_ns) {
		return;
	}

	int64_t need_ns = gpu_end_ns - f->predicted_wake_up_time_ns;
	ft->need_ns[ft->need_next] = need_ns;
	ft->need_next = (ft->need_next + 1) % NEED_COUNT;
	if (ft->need_filled < NEED_COUNT) {
		ft->need_filled++;
	}

	// The largest NEED_SKIPPED + 1 values of the window, the last one is what we cover.
	int64_t top[NEED_SKIPPED + 1] = {0};
	for (uint32_t i = 0; i < ft->need_filled; i++) {
		int64_t v = ft->need_ns[i];
		for (int j = 0; j <= NEED_SKIPPED; j++) {
			if (v > top[j]) {
				int64_t t = top[j];
				top[j] = v;
				v = t;
			}
		}
	}
	// Until the window has enough frames the largest one counts.
	int64_t covered_ns = ft->need_filled > NEED_SKIPPED ? top[NEED_SKIPPED] : top[0];
	int64_t target_ns = covered_ns + COMP_TIME_MARGIN_NS;

	int64_t wanted_ns = ft->comp_time_ns;
	if (need_ns + COMP_TIME_MARGIN_NS > wanted_ns) {
		wanted_ns = need_ns + COMP_TIME_MARGIN_NS; // Grow at once.
	} else if (target_ns < wanted_ns) {
		wanted_ns -= (wanted_ns - target_ns) / COMP_TIME_SHRINK_DIVISOR;
	}
	if (wanted_ns < ft->comp_time_floor_ns) {
		wanted_ns = ft->comp_time_floor_ns;
	}
	if (wanted_ns > ft->comp_time_cap_ns) {
		wanted_ns = ft->comp_time_cap_ns;
	}
	ft->comp_time_ns = wanted_ns;

	ft->summary_frames++;
	if (f->predicted_present_time_ns > 0 && gpu_end_ns > f->predicted_present_time_ns) {
		ft->summary_late++;
	}
	if (ft->summary_frames >= SUMMARY_FRAME_COUNT) {
		UPC_LOG_I(
		    "Compositor time %.2fms (floor %.2f, cap %.2f), %u of %u frames ended after their present time, "
		    "emptied the queue %u times",
		    time_ns_to_ms_f(ft->comp_time_ns), time_ns_to_ms_f(ft->comp_time_floor_ns),
		    time_ns_to_ms_f(ft->comp_time_cap_ns), ft->summary_late, ft->summary_frames, ft->summary_drained);
		ft->summary_drained = 0;
		ft->summary_frames = 0;
		ft->summary_late = 0;
	}
}

static int64_t
get_percent_of_time(int64_t time_ns, double fraction_percent)
{
	double fraction = fraction_percent / 100.0;
	return time_s_to_ns(time_ns_to_s(time_ns) * fraction);
}

static void
print_and_reset(struct fake_timing *ft)
{
	struct u_pp_sink_stack_only sink;
	u_pp_delegate_t dg = u_pp_sink_stack_only_init(&sink);

	u_pp(dg, "Compositor frame timing:\n");
	u_ls_ns_print_header(dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->cpu, dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->draw, dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->submit, dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->gpu, dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->gpu_delay, dg);
	u_pp(dg, "\n");
	u_ls_ns_print_and_reset(&ft->total_frame, dg);

	UPC_LOG_I("%s", sink.buffer);
}

static void
calc_frame_stats(struct fake_timing *ft, struct frame *f)
{
	if (!debug_get_bool_option_live_stats()) {
		return;
	}

	int64_t cpu_ns = f->when_began_ns - f->when_woke_ns;
	int64_t draw_ns = f->when_submit_began_ns - f->when_began_ns;
	int64_t submit_ns = f->when_submit_end_ns - f->when_submit_began_ns;

	bool full = false;
	full |= u_ls_ns_add(&ft->cpu, cpu_ns);
	full |= u_ls_ns_add(&ft->draw, draw_ns);
	full |= u_ls_ns_add(&ft->submit, submit_ns);

	if (full) {
		print_and_reset(ft);
	}
}

static void
calc_gpu_stats(struct fake_timing *ft, struct frame *f, int64_t gpu_start_ns, int64_t gpu_end_ns)
{
	if (!debug_get_bool_option_live_stats()) {
		return;
	}

	int64_t then_ns = f->when_submit_began_ns;
	int64_t delay_ns = gpu_start_ns > then_ns ? gpu_start_ns - then_ns : 0;
	int64_t gpu_ns = gpu_end_ns - gpu_start_ns;
	int64_t frame_ns = gpu_end_ns - f->when_woke_ns;

	bool full = false;
	full |= u_ls_ns_add(&ft->gpu, gpu_ns);
	full |= u_ls_ns_add(&ft->gpu_delay, delay_ns);
	full |= u_ls_ns_add(&ft->total_frame, frame_ns);

	if (full) {
		print_and_reset(ft);
	}
}


/*
 *
 * Member functions.
 *
 */

static void
pc_allocate_frame(struct u_pacing_compositor *upc, int64_t *out_frame_id)
{
	struct fake_timing *ft = fake_timing(upc);

	struct frame *f = get_new_frame(ft);

	*out_frame_id = f->frame_id;
}

static void
pc_predict_frame(struct u_pacing_compositor *upc,
                 int64_t frame_id,
                 int64_t now_ns,
                 int64_t *out_wake_up_time_ns,
                 int64_t *out_desired_present_time_ns,
                 int64_t *out_present_slop_ns,
                 int64_t *out_predicted_display_time_ns,
                 int64_t *out_predicted_display_period_ns,
                 int64_t *out_min_display_period_ns)
{
	struct fake_timing *ft = fake_timing(upc);

	struct frame *f = get_frame_or_null(ft, frame_id);
	assert(f != NULL);

	int64_t desired_present_time_ns = predict_next_frame_present_time(ft, now_ns);
	int64_t predicted_display_time_ns = calc_display_time(ft, desired_present_time_ns);

	int64_t wake_up_time_ns = desired_present_time_ns - ft->comp_time_ns;
	int64_t present_slop_ns = U_TIME_HALF_MS_IN_NS;
	int64_t predicted_display_period_ns = ft->frame_period_ns;
	int64_t min_display_period_ns = ft->frame_period_ns;

	// Set the frame info.
	f->predicted_wake_up_time_ns = wake_up_time_ns;
	f->predicted_present_time_ns = desired_present_time_ns;
	f->predicted_display_time_ns = predicted_display_time_ns;
	f->predicted_display_period_ns = predicted_display_period_ns;

	*out_wake_up_time_ns = wake_up_time_ns;
	*out_desired_present_time_ns = desired_present_time_ns;
	*out_present_slop_ns = present_slop_ns;
	*out_predicted_display_time_ns = predicted_display_time_ns;
	*out_predicted_display_period_ns = predicted_display_period_ns;
	*out_min_display_period_ns = min_display_period_ns;

	if (!u_metrics_is_active()) {
		return;
	}

	struct u_metrics_system_frame umsf = {
	    .frame_id = frame_id,
	    .predicted_display_time_ns = predicted_display_time_ns,
	    .predicted_display_period_ns = predicted_display_period_ns,
	    .desired_present_time_ns = desired_present_time_ns,
	    .wake_up_time_ns = wake_up_time_ns,
	    .present_slop_ns = present_slop_ns,
	};

	u_metrics_write_system_frame(&umsf);
}

static void
pc_mark_point(struct u_pacing_compositor *upc, enum u_timing_point point, int64_t frame_id, int64_t when_ns)
{
	struct fake_timing *ft = fake_timing(upc);
	struct frame *f = get_frame_or_null(ft, frame_id);

	// Just drop info if no frame found.
	if (f == NULL) {
		return;
	}

	// To help validate calling code.
	switch (point) {
	case U_TIMING_POINT_WAKE_UP: f->when_woke_ns = when_ns; break;
	case U_TIMING_POINT_BEGIN: f->when_began_ns = when_ns; break;
	case U_TIMING_POINT_SUBMIT_BEGIN: f->when_submit_began_ns = when_ns; break;
	case U_TIMING_POINT_SUBMIT_END:
		f->when_submit_end_ns = when_ns;
		calc_frame_stats(ft, f);
		break;
	default: assert(false);
	}
}

static void
pc_info(struct u_pacing_compositor *upc,
        int64_t frame_id,
        int64_t desired_present_time_ns,
        int64_t actual_present_time_ns,
        int64_t earliest_present_time_ns,
        int64_t present_margin_ns,
        int64_t when_ns)
{
	/*
	 * The compositor might call this function because it selected the
	 * fake timing code even tho displaying timing is available.
	 */
}

static void
pc_info_gpu(
    struct u_pacing_compositor *upc, int64_t frame_id, int64_t gpu_start_ns, int64_t gpu_end_ns, int64_t when_ns)
{
	struct fake_timing *ft = fake_timing(upc);

	struct frame *f = get_frame_or_null(ft, frame_id);
	if (f != NULL) {
		calc_gpu_stats(ft, f, gpu_start_ns, gpu_end_ns);
		if (!check_queue(ft, f, gpu_start_ns)) {
			adapt_comp_time(ft, f, gpu_end_ns);
		}
	}

	if (u_metrics_is_active()) {
		struct u_metrics_system_gpu_info umgi = {
		    .frame_id = frame_id,
		    .gpu_start_ns = gpu_start_ns,
		    .gpu_end_ns = gpu_end_ns,
		    .when_ns = when_ns,
		};

		u_metrics_write_system_gpu_info(&umgi);
	}

#ifdef U_TRACE_PERCETTO // Uses Percetto specific things.
	if (U_TRACE_CATEGORY_IS_ENABLED(timing)) {
#define TE_BEG(TRACK, TIME, NAME) U_TRACE_EVENT_BEGIN_ON_TRACK_DATA(timing, TRACK, TIME, NAME, PERCETTO_I(frame_id))
#define TE_END(TRACK, TIME) U_TRACE_EVENT_END_ON_TRACK(timing, TRACK, TIME)

		TE_BEG(pc_gpu, gpu_start_ns, "gpu");
		TE_END(pc_gpu, gpu_end_ns);

#undef TE_BEG
#undef TE_END
	}
#endif

#ifdef U_TRACE_TRACY
	int64_t diff_ns = gpu_end_ns - gpu_start_ns;
	TracyCPlot("Compositor GPU(ms)", time_ns_to_ms_f(diff_ns));
#endif
}

/*!
 * A display's clock is some millionths off its mode's period, which adds up when
 * there have been no events for a while. The error after such a pause tells by how much.
 */
static void
learn_period(struct fake_timing *ft, int64_t periods, int64_t error_ns)
{
	if (periods < VBLANK_LEARN_MIN_PERIODS) {
		return;
	}

	// As above, late events are most likely just late.
	int64_t change_ns = error_ns / periods / (error_ns < 0 ? 1 : 4);
	int64_t limit_ns = ft->nominal_period_ns / VBLANK_LEARN_LIMIT_DIV;

	ft->frame_period_ns = CLAMP(ft->frame_period_ns + change_ns, //
	                            ft->nominal_period_ns - limit_ns, ft->nominal_period_ns + limit_ns);
}

static void
pc_update_vblank_from_display_control(struct u_pacing_compositor *upc, int64_t last_vblank_ns)
{
	struct fake_timing *ft = fake_timing(upc);
	const int64_t period_ns = ft->frame_period_ns;

	if (!ft->vblank_locked) {
		ft->last_present_time_ns = last_vblank_ns;
		ft->vblank_locked = true;
		return;
	}

	// Where the current estimate has the vblank closest to this event, events can be skipped.
	int64_t since_ns = last_vblank_ns - ft->last_present_time_ns;
	int64_t periods = (since_ns + (since_ns >= 0 ? period_ns / 2 : -period_ns / 2)) / period_ns;
	int64_t expected_ns = ft->last_present_time_ns + periods * period_ns;
	int64_t error_ns = last_vblank_ns - expected_ns;

	/*
	 * The display's clock is steady, but the time of an event is when our
	 * thread got to run, which on a busy system is late by up to milliseconds.
	 * It is never early, so trust early events much more than late ones.
	 */
	if (error_ns > U_TIME_HALF_MS_IN_NS || error_ns < -U_TIME_HALF_MS_IN_NS) {
		// Only believe a big change if it stays, like after a mode set.
		if (++ft->vblank_outlier_count >= VBLANK_RELOCK_COUNT) {
			ft->last_present_time_ns = last_vblank_ns;
			ft->vblank_outlier_count = 0;
			return;
		}
		error_ns = error_ns < 0 ? error_ns / 4 : 0;
	} else {
		ft->vblank_outlier_count = 0;
		learn_period(ft, periods, error_ns);
		error_ns = error_ns < 0 ? error_ns / 4 : error_ns / 32;
	}

	ft->last_present_time_ns = expected_ns + error_ns;
}

static void
pc_update_present_offset(struct u_pacing_compositor *upc, int64_t frame_id, int64_t present_to_display_offset_ns)
{
	struct fake_timing *ft = fake_timing(upc);

	// not associating with frame IDs right now.
	(void)frame_id;

	double offset_ms = time_ns_to_ms_f(present_to_display_offset_ns);

	ft->present_to_display_offset_ms.val = offset_ms;
}

static void
pc_destroy(struct u_pacing_compositor *upc)
{
	struct fake_timing *ft = fake_timing(upc);

	u_var_remove_root(ft);

	free(ft);
}


/*
 *
 * 'Exported' functions.
 *
 */

xrt_result_t
u_pc_fake_create(int64_t estimated_frame_period_ns, int64_t now_ns, struct u_pacing_compositor **out_upc)
{
	struct fake_timing *ft = U_TYPED_CALLOC(struct fake_timing);
	ft->base.allocate_frame = pc_allocate_frame;
	ft->base.predict_frame = pc_predict_frame;
	ft->base.mark_point = pc_mark_point;
	ft->base.info = pc_info;
	ft->base.info_gpu = pc_info_gpu;
	ft->base.update_vblank_from_display_control = pc_update_vblank_from_display_control;
	ft->base.update_present_offset = pc_update_present_offset;
	ft->base.destroy = pc_destroy;
	ft->frame_period_ns = estimated_frame_period_ns;
	ft->nominal_period_ns = estimated_frame_period_ns;

	snprintf(ft->cpu.name, ARRAY_SIZE(ft->cpu.name), "cpu");
	snprintf(ft->draw.name, ARRAY_SIZE(ft->draw.name), "draw");
	snprintf(ft->submit.name, ARRAY_SIZE(ft->submit.name), "submit");
	snprintf(ft->gpu.name, ARRAY_SIZE(ft->gpu.name), "gpu");
	snprintf(ft->gpu_delay.name, ARRAY_SIZE(ft->gpu_delay.name), "gpu_delay");
	snprintf(ft->total_frame.name, ARRAY_SIZE(ft->total_frame.name), "total_frame");

	// An arbitrary guess, that happens to be based on Index.
	float present_to_display_offset_ms = debug_get_float_option_present_to_display_offset_ms();

	// Present to display offset, aka vblank to pixel turning into photons.
	ft->present_to_display_offset_ms = (struct u_var_draggable_f32){
	    .val = present_to_display_offset_ms,
	    .min = 1.0, // A lot of things assumes this is not negative.
	    .step = 0.1,
	    .max = +40.0,
	};

	// Set comp_time_ms to a percentage of the frame time.
	float comp_time_fraction_percent = fabsf(debug_get_float_option_comp_time_fraction_percent());
	ft->comp_time_ns = get_percent_of_time(estimated_frame_period_ns, comp_time_fraction_percent);

	// Or at least a certain amount of time.
	double min_comp_time_ms_f = debug_get_float_option_min_comp_time_ms();
	int64_t min_comp_time_ns = time_ms_f_to_ns(min_comp_time_ms_f);

	if (ft->comp_time_ns < min_comp_time_ns) {
		ft->comp_time_ns = min_comp_time_ns;
	}

	// The adaptive compositor time starts at the floor and never goes above its share of a frame.
	ft->comp_time_floor_ns = ft->comp_time_ns;
	ft->comp_time_cap_ns = estimated_frame_period_ns * COMP_TIME_CAP_PERCENT / 100;
	if (ft->comp_time_cap_ns < ft->comp_time_floor_ns) {
		ft->comp_time_cap_ns = ft->comp_time_floor_ns;
	}

	ft->drain_since = UINT32_MAX;
	ft->drain_interval = DRAIN_INTERVAL_MIN;

	// Make the next present time be in the future.
	ft->last_present_time_ns = now_ns + U_TIME_1MS_IN_NS * 50;

	// U variable tracking.
	u_var_add_root(ft, "Compositor timing info", true);
	u_var_add_draggable_f32(ft, &ft->present_to_display_offset_ms, "Present to display offset(ms)");
	u_var_add_ro_i64(ft, &ft->frame_period_ns, "Frame period(ns)");
	u_var_add_ro_i64(ft, &ft->comp_time_ns, "Compositor time(ns)");
	u_var_add_ro_i64(ft, &ft->last_present_time_ns, "Last present time(ns)");

	// Return value.
	*out_upc = &ft->base;

	UPC_LOG_I(
	    "Created pacer (non-feedback version aka \"fake\")"
	    "\n\testimated_frame_period: %fms"
	    "\n\tpercentage: %f%%"
	    "\n\tmin_comp_time: %fms"
	    "\n\tcomp_time: %fms",
	    time_ns_to_ms_f(estimated_frame_period_ns), comp_time_fraction_percent, min_comp_time_ms_f,
	    time_ns_to_ms_f(ft->comp_time_ns));

	return XRT_SUCCESS;
}
