// Copyright 2026, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Simulates an app and the multi compositor to check the app pacer.
 *
 * The slot logic (scheduled/delivered, dropping) copies comp_multi_compositor.c.
 */

#include <util/u_pacing.h>
#include <util/u_time.h>

#include "catch_amalgamated.hpp"

#include <cstdlib>
#include <cstdio>
#include <functional>
#include <queue>
#include <random>
#include <vector>
#include <algorithm>

namespace {

constexpr int64_t MS = 1000000;
constexpr int64_t PERIOD = 11111111; // 90 Hz
constexpr int64_t COMP_EXTRA = 7 * MS; // Compositor wake up to display: compositor time and present offset.

struct Event
{
	int64_t when;
	uint64_t seq;
	std::function<void()> fn;
	bool
	operator<(const Event &o) const
	{
		return when != o.when ? when > o.when : seq > o.seq;
	}
};

struct Slot
{
	bool active = false;
	int64_t frame_id = -1;
	int64_t display_ns = 0;
};

struct Result
{
	int frames = 0;             //!< Frames the app delivered.
	int shown0 = 0, shown1 = 0; //!< Frames shown never, once.
	int shown2plus = 0;         //!< Frames shown more than once.
	int comp_frames = 0;
	int comp_new = 0;          //!< Compositor frames that got a frame the app finished since the last one.
	int comp_missing = 0;      //!< Compositor frames with no frame to show at all.
	double mean_latency_ms = 0; //!< Wake up to predicted display time.
	double mean_slack_ms = 0;   //!< GPU done to compositor wake up (negative is late).
	double mean_sleep_ms = 0;   //!< Time the app sleeps in wait_frame.
	int late = 0;               //!< Frames that were done after the compositor woke for their slot.
	std::vector<int64_t> steps; //!< Spacing of predicted display times.
};

//! Work of one frame: cpu until begin, draw until delivered, gpu until done.
struct Work
{
	int64_t cpu, draw, gpu;
};

using WorkFn = std::function<Work(int frame)>;

Result
simulate(WorkFn work_fn, int app_frames, int64_t app_extra_cost = 0)
{
	struct u_pacing_app_factory *upaf = nullptr;
	struct u_pacing_app *upa = nullptr;
	REQUIRE(u_pa_factory_create(&upaf) == XRT_SUCCESS);
	REQUIRE(upaf->create(upaf, &upa) == XRT_SUCCESS);

	std::priority_queue<Event> q;
	uint64_t seq = 0;
	auto at = [&](int64_t t, std::function<void()> fn) { q.push({t, seq++, std::move(fn)}); };

	const int64_t t0 = 1000000 * MS;
	int64_t now = t0;

	Slot progress, scheduled, delivered;
	int64_t slot_next_frame_display = 0;
	std::vector<int> shown;
	Result r;

	// Compositor loop.
	int64_t comp_display = t0 + 30 * MS;
	int comp_k = 0;
	std::function<void()> comp_wake = [&]() {
		int64_t d = comp_display;
		u_pa_info(upa, d, PERIOD, d - now);
		slot_next_frame_display = d;
		r.comp_frames++;
		if (scheduled.active && (d > scheduled.display_ns - U_TIME_HALF_MS_IN_NS)) {
			delivered = scheduled;
			scheduled = Slot();
			r.comp_new++;
		}
		if (delivered.active) {
			if (delivered.frame_id >= (int64_t)shown.size()) {
				shown.resize(delivered.frame_id + 1, 0);
			}
			shown[delivered.frame_id]++;
		} else {
			r.comp_missing++;
		}
		comp_k++;
		comp_display += PERIOD;
		at(comp_display - COMP_EXTRA, comp_wake);
	};
	at(comp_display - COMP_EXTRA, comp_wake);

	// App loop.
	int frame_index = 0;
	int64_t gpu_free = 0;
	std::function<void()> app_wait_frame;

	// wait_for_scheduled_free of the wait thread, polling every ms like the real one.
	std::function<void(int64_t, int64_t)> try_schedule = [&](int64_t id, int64_t disp) {
		if (scheduled.active) {
			bool replace = std::abs(disp - slot_next_frame_display) <= U_TIME_HALF_MS_IN_NS ||
			               scheduled.display_ns < now;
			if (!replace) {
				at(now + MS, [&, id, disp]() { try_schedule(id, disp); });
				return;
			}
		}
		scheduled = {true, id, disp};
	};

	app_wait_frame = [&]() {
		if (frame_index >= app_frames) {
			return;
		}
		int64_t id, wake, disp, period;
		u_pa_predict(upa, now, &id, &wake, &disp, &period);
		r.steps.push_back(disp);
		Work w = work_fn(frame_index++);
		int64_t wake_at = std::max(wake, now);
		r.mean_sleep_ms += (double)(wake_at - now) / MS;
		at(wake_at, [&, id, disp, w]() {
			u_pa_mark_point(upa, id, U_TIMING_POINT_WAKE_UP, now);
			int64_t woke = now;
			at(now + w.cpu, [&, id, disp, w, woke]() {
				u_pa_mark_point(upa, id, U_TIMING_POINT_BEGIN, now);
				at(now + w.draw + app_extra_cost, [&, id, disp, w, woke]() {
					u_pa_mark_delivered(upa, id, now, disp);
					int64_t gpu_start = std::max(now, gpu_free);
					int64_t gpu_done = gpu_start + w.gpu;
					gpu_free = gpu_done;
					r.frames++;
					r.mean_latency_ms += (double)(disp - woke) / MS;
					at(now, app_wait_frame);
					at(gpu_done, [&, id, disp]() {
						u_pa_mark_gpu_done(upa, id, now);
						r.mean_slack_ms += (double)(disp - COMP_EXTRA - now) / MS;
						if (now > disp - COMP_EXTRA + U_TIME_HALF_MS_IN_NS) {
							r.late++;
						}
						try_schedule(id, disp);
					});
				});
			});
		});
	};
	at(now, app_wait_frame);

	while (!q.empty()) {
		Event e = q.top();
		q.pop();
		now = e.when;
		e.fn();
		if (frame_index >= app_frames && q.size() <= 2 && r.frames >= app_frames) {
			break;
		}
	}

	// Frame ids are 1.. in order.
	for (int64_t id = 1; id <= r.frames; id++) {
		int c = id < (int64_t)shown.size() ? shown[id] : 0;
		if (c == 0) {
			r.shown0++;
		} else if (c == 1) {
			r.shown1++;
		} else {
			r.shown2plus++;
		}
	}
	r.mean_latency_ms /= std::max(1, r.frames);
	r.mean_slack_ms /= std::max(1, r.frames);
	r.mean_sleep_ms /= std::max(1, r.frames);

	u_pa_destroy(&upa);
	upaf->destroy(upaf);
	return r;
}

//! Steps between predicted display times that are not one period, after the first frames.
int
irregular_steps(const Result &r)
{
	int n = 0;
	for (size_t i = 21; i < r.steps.size(); i++) {
		int64_t d = r.steps[i] - r.steps[i - 1];
		n += (d > PERIOD + MS || d < PERIOD - MS);
	}
	return n;
}

void
print(const char *name, const Result &r)
{
	printf("%-28s frames %5d  shown 0x:%4.1f%% 1x:%5.1f%% 2+x:%4.1f%%  comp frames without new frame %4.1f%%  "
	       "late %4.1f%%  latency %5.2fms slack %5.2fms sleep %5.2fms  display steps not one period: %d\n",
	       name, r.frames, 100.0 * r.shown0 / r.frames, 100.0 * r.shown1 / r.frames,
	       100.0 * r.shown2plus / r.frames, 100.0 * (r.comp_frames - r.comp_new) / r.comp_frames,
	       100.0 * r.late / r.frames, r.mean_latency_ms, r.mean_slack_ms, r.mean_sleep_ms, irregular_steps(r));
}

} // namespace

TEST_CASE("app pacer simulation")
{
	setenv("U_PACING_APP_USE_MIN_FRAME_PERIOD", "1", 1);

	std::mt19937 rng(42);
	auto split = [](int64_t total) { return Work{total / 5, total * 3 / 10, total / 2}; };

	SECTION("steady 6 ms")
	{
		Result r = simulate([&](int) { return split(6 * MS); }, 3000);
		print("steady 6ms", r);
		CHECK(r.shown0 <= 1); // The first frame can be dropped while the pacer learns.
		CHECK(r.shown2plus <= 1);
		CHECK(irregular_steps(r) == 0);
		// Wakes up as late as it can: a light app does not wake early.
		CHECK(r.mean_latency_ms < 16.0);
	}
	SECTION("uniform 11-20 ms")
	{
		std::uniform_int_distribution<int64_t> d(11 * MS, 20 * MS);
		Result r = simulate([&](int) { return split(d(rng)); }, 3000);
		print("uniform 11-20ms", r);
		CHECK(r.shown0 + r.shown2plus < r.frames / 100);
		CHECK(irregular_steps(r) < r.frames / 100);
	}
	SECTION("steady 14 ms")
	{
		Result r = simulate([&](int) { return split(14 * MS); }, 3000);
		print("steady 14ms", r);
		CHECK(r.shown0 <= 1); // The first frame can be dropped while the pacer learns.
		CHECK(r.shown2plus <= 1);
		CHECK(irregular_steps(r) == 0);
	}
	SECTION("light with spikes (WayVR like)")
	{
		std::uniform_int_distribution<int64_t> d(3 * MS, 6 * MS);
		std::uniform_real_distribution<double> p(0, 1);
		Result r = simulate(
		    [&](int) { return split(p(rng) < 0.03 ? 14 * MS : d(rng)); }, 3000);
		print("light + 3% spikes", r);
		// A spike is late for its slot, nothing can be done for those, but they must not spread.
		CHECK(r.shown0 <= r.frames * 4 / 100);
		CHECK(r.shown2plus <= r.frames * 4 / 100);
	}
	SECTION("light with jittery cpu (WayVR like)")
	{
		std::uniform_int_distribution<int64_t> d(2 * MS, 9 * MS);
		Result r = simulate([&](int) { return split(d(rng)); }, 3000);
		print("light 2-9ms", r);
		CHECK(r.shown0 + r.shown2plus < r.frames / 100);
	}
}
