// Copyright 2026, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Simulates an app and the multi compositor to check the app pacer.
 *
 * The slot logic (scheduled/delivered, dropping) and the client's wait thread
 * copy comp_multi_compositor.c: delivering a frame blocks the app until the
 * previous one is scheduled, and that wait counts as GPU time of the frame.
 */

#include <util/u_pacing.h>
#include <util/u_time.h>

#include "catch_amalgamated.hpp"

#include <cstdlib>
#include <cstdio>
#include <functional>
#include <queue>
#include <functional>
#include <random>
#include <vector>
#include <algorithm>

namespace {

constexpr int64_t MS = 1000000;
constexpr int64_t PERIOD = 11111111; // 90 Hz
// Compositor wake up to display: compositor time and present offset. 16.4 ms is what the Index has.
int64_t COMP_EXTRA = 7 * MS;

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
	std::vector<double> ahead_ms; //!< How far ahead of its prediction each display time was.
	int held[5] = {0};            //!< New images that stayed up 1, 2, 3, 4+ refreshes.

	double
	shown_fps() const
	{
		int images = held[1] + held[2] + held[3] + held[4];
		int refreshes = held[1] + 2 * held[2] + 3 * held[3] + 4 * held[4];
		return 90.0 * images / std::max(1, refreshes);
	}
};

//! Work of one frame: cpu until begin, draw until delivered, gpu until done.
struct Work
{
	int64_t cpu, draw, gpu;
	//! After delivering, before asking for the next frame. Game logic in Unity.
	int64_t after = 0;
};

using WorkFn = std::function<Work(int frame)>;

Result
simulate(WorkFn work_fn, int app_frames, bool pipelined = false)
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
	std::vector<int64_t> first_shown; // Compositor frame a frame appeared in.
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
			if (shown[delivered.frame_id] == 0) {
				first_shown.push_back(r.comp_frames);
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

	// The client's wait thread: busy until its frame is in the scheduled slot.
	bool waiter_busy = false;
	std::function<void()> blocked_app;

	// A pipelined app waits for the next frame once it has begun one, the frames
	// are then drawn one after the other on a second thread.
	std::queue<std::function<void()>> to_draw;
	bool drawing = false;
	std::function<void()> draw_next = [&]() {
		if (drawing || to_draw.empty()) {
			return;
		}
		drawing = true;
		auto fn = std::move(to_draw.front());
		to_draw.pop();
		fn();
	};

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
		waiter_busy = false;
		if (blocked_app) {
			auto fn = std::move(blocked_app);
			blocked_app = nullptr;
			fn();
		}
	};

	app_wait_frame = [&]() {
		if (frame_index >= app_frames) {
			return;
		}
		int64_t id, wake, disp, period;
		u_pa_predict(upa, now, &id, &wake, &disp, &period);
		r.steps.push_back(disp);
		r.ahead_ms.push_back((double)(disp - now) / MS);
		Work w = work_fn(frame_index++);
		int64_t wake_at = std::max(wake, now);
		r.mean_sleep_ms += (double)(wake_at - now) / MS;
		at(wake_at, [&, id, disp, w]() {
			u_pa_mark_point(upa, id, U_TIMING_POINT_WAKE_UP, now);
			int64_t woke = now;
			at(now + w.cpu, [&, id, disp, w, woke]() {
				u_pa_mark_point(upa, id, U_TIMING_POINT_BEGIN, now);
				auto draw = [&, id, disp, w, woke]() {
				at(now + w.draw, [&, id, disp, w, woke]() {
					u_pa_mark_delivered(upa, id, now, disp);
					// The GPU work is submitted now, whether we block or not.
					int64_t gpu_complete = std::max(now, gpu_free) + w.gpu;
					gpu_free = gpu_complete;
					r.frames++;
					r.mean_latency_ms += (double)(disp - woke) / MS;
					auto commit = [&, id, disp, gpu_complete, w]() {
						waiter_busy = true;
						at(std::max(now, gpu_complete), [&, id, disp]() {
							u_pa_mark_gpu_done(upa, id, now);
							r.mean_slack_ms += (double)(disp - COMP_EXTRA - now) / MS;
							if (now > disp - COMP_EXTRA + U_TIME_HALF_MS_IN_NS) {
								r.late++;
							}
							try_schedule(id, disp);
						});
						drawing = false;
						if (pipelined) {
							draw_next();
						} else {
							at(now + w.after, app_wait_frame);
						}
					};
					if (waiter_busy) {
						blocked_app = commit;
					} else {
						commit();
					}
				});
				};
				to_draw.push(draw);
				draw_next();
				if (pipelined) {
					at(now, app_wait_frame);
				}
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

	// How long each new image stayed up, after the start.
	for (size_t i = first_shown.size() / 10 + 1; i < first_shown.size(); i++) {
		r.held[std::min<int64_t>(first_shown[i] - first_shown[i - 1], 4)]++;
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

double
max_ahead_ms(const Result &r, size_t from)
{
	double m = 0;
	for (size_t i = from; i < r.ahead_ms.size(); i++) {
		m = std::max(m, r.ahead_ms[i]);
	}
	return m;
}

void
print_after(const char *name, const Result &r, size_t from)
{
	double sum = 0;
	for (size_t i = from; i < r.ahead_ms.size(); i++) {
		sum += r.ahead_ms[i];
	}
	printf("%-28s display ahead of wait_frame: mean %.1fms max %.1fms\n", name, sum / (r.ahead_ms.size() - from),
	       max_ahead_ms(r, from));
}

} // namespace

TEST_CASE("app pacer simulation")
{
	setenv("U_PACING_APP_USE_MIN_FRAME_PERIOD", "1", 0);

	std::mt19937 rng(42);
	auto split = [](int64_t total) { return Work{total / 5, total * 3 / 10, total / 2}; };

	SECTION("steady 6 ms")
	{
		Result r = simulate([&](int) { return split(6 * MS); }, 3000);
		print("steady 6ms", r);
		CHECK(r.shown0 <= 2); // The first frames can be dropped while the pacer learns.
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
		CHECK(r.shown0 <= 2); // The first frames can be dropped while the pacer learns.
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
	SECTION("loading stalls")
	{
		// A world load: some frames take very long, then all is normal again.
		std::uniform_int_distribution<int64_t> d(6 * MS, 9 * MS);
		Result r = simulate([&](int i) { return split(i >= 1000 && i < 1008 ? 500 * MS : d(rng)); }, 3000);
		print("8 stalls of 500ms", r);
		print_after("  after the stalls", r, 1008);
		// The app pacer must not keep predicting far into the future.
		CHECK(max_ahead_ms(r, 1016) < 60.0);
	}
	SECTION("a slow frame every tenth")
	{
		std::uniform_int_distribution<int64_t> d(7 * MS, 9 * MS);
		Result r = simulate([&](int i) { return split(i % 10 == 0 ? 40 * MS : d(rng)); }, 3000);
		print("every 10th 40ms", r);
		print_after("  steady state", r, 100);
		// Not covered: the other frames don't pay for them.
		CHECK(max_ahead_ms(r, 100) < 45.0);
	}
	SECTION("the app gets slower for good")
	{
		std::uniform_int_distribution<int64_t> d(7 * MS, 9 * MS);
		Result r = simulate([&](int i) { return split(d(rng) + (i < 1000 ? 0 : 20 * MS)); }, 3000);
		print("8ms, then 28ms", r);
		// 2.5 periods a frame: shown two or three times, but none lost or late.
		CHECK(r.shown0 < r.frames / 100);
		CHECK(r.late < r.frames / 50);
	}
	SECTION("light with jittery cpu (WayVR like)")
	{
		std::uniform_int_distribution<int64_t> d(2 * MS, 9 * MS);
		Result r = simulate([&](int) { return split(d(rng)); }, 3000);
		print("light 2-9ms", r);
		CHECK(r.shown0 + r.shown2plus < r.frames / 100);
	}
}

TEST_CASE("app pacer throughput")
{
	setenv("U_PACING_APP_USE_MIN_FRAME_PERIOD", "1", 0);
	COMP_EXTRA = 16400000;
	std::mt19937 rng(7);
	for (double ms : {8.0, 10.5, 11.0, 11.4, 12.0, 14.0, 18.0}) {
		for (double sd : {0.3, 1.5}) {
			std::normal_distribution<double> d(ms, sd);
			// Like vrbench: the CPU work is between begin and end, the GPU runs beside the next frame.
			Result r = simulate(
			    [&](int) { return Work{MS / 100, (int64_t)(std::max(1.0, d(rng)) * MS), 5 * MS}; }, 6000);
			// What a loop that never sleeps beyond need would reach, less some for jitter.
			CHECK(r.shown_fps() > 0.88 * std::min(90.0, 1000.0 / ms));
			CHECK(r.shown0 < r.frames / 100);
			int n = r.held[1] + r.held[2] + r.held[3] + r.held[4];
			printf("cpu %4.1f+-%.1f: %5.1f new fps, on screen 1x %5.1f%% 2x %5.1f%% 3+x %4.1f%%, "
			       "rendered but never shown %4.1f%%, wake to display %5.1f ms\n",
			       ms, sd, r.shown_fps(), 100.0 * r.held[1] / n, 100.0 * r.held[2] / n,
			       100.0 * (r.held[3] + r.held[4]) / n, 100.0 * r.shown0 / r.frames, r.mean_latency_ms);
		}
	}
	// Like VRChat: half of the loop is game logic after the frame was delivered,
	// so the frame's own work is well below a period even if the loop is not.
	for (double ms : {8.0, 10.5, 11.4, 12.0, 13.0, 15.0, 18.0, 21.0}) {
		for (double sd : {0.3, 1.5}) {
			std::normal_distribution<double> d(ms, sd);
			Result r = simulate(
			    [&](int) {
				    int64_t loop = (int64_t)(std::max(1.0, d(rng)) * MS);
				    return Work{MS / 100, loop * 4 / 10, 5 * MS, loop * 6 / 10};
			    },
			    6000);
			int n = r.held[1] + r.held[2] + r.held[3] + r.held[4];
			printf("logic after, loop %4.1f+-%.1f: %5.1f new fps, on screen 1x %5.1f%% 2x %5.1f%% 3+x %4.1f%%, "
			       "never shown %4.1f%%, late %4.1f%%, wake to display %5.1f ms\n",
			       ms, sd, r.shown_fps(), 100.0 * r.held[1] / n, 100.0 * r.held[2] / n,
			       100.0 * (r.held[3] + r.held[4]) / n, 100.0 * r.shown0 / r.frames, 100.0 * r.late / r.frames,
			       r.mean_latency_ms);
			CHECK(r.shown_fps() > 0.88 * std::min(90.0, 1000.0 / ms));
			CHECK(r.shown0 < r.frames / 100);
		}
	}
	// A hitch must not leave a fast app rushed, that only adds latency.
	{
		Result r = simulate(
		    [&](int i) {
			    return Work{MS / 100, 3 * MS, 5 * MS, i >= 1000 && i < 1010 ? 60 * MS : 5 * MS};
		    },
		    6000);
		printf("logic after, 8 ms with a hitch: %5.1f new fps, wake to display %5.1f ms\n", r.shown_fps(),
		       r.mean_latency_ms);
		CHECK(r.shown_fps() > 89.0);
		CHECK(r.mean_latency_ms < 32.0);
	}
	// A recording, for comparing by hand: lines of cpu draw gpu after, in ns.
	if (const char *path = getenv("PACING_REPLAY")) {
		std::vector<Work> w;
		FILE *f = fopen(path, "r");
		REQUIRE(f != nullptr);
		long long a, b, c, e;
		while (fscanf(f, "%lld %lld %lld %lld", &a, &b, &c, &e) == 4) {
			w.push_back({a, b, c, e});
		}
		fclose(f);
		Result r = simulate([&](int i) { return w[i]; }, (int)w.size());
		int n = r.held[1] + r.held[2] + r.held[3] + r.held[4];
		printf("REPLAY %s: %d frames, %5.1f new fps, on screen 1x %5.1f%% 2x %5.1f%% 3+x %4.1f%%, never shown "
		       "%4.1f%%, late %4.1f%%, wake to display %5.1f ms, slept %4.1f ms\n",
		       path, r.frames, r.shown_fps(), 100.0 * r.held[1] / n, 100.0 * r.held[2] / n,
		       100.0 * (r.held[3] + r.held[4]) / n, 100.0 * r.shown0 / r.frames, 100.0 * r.late / r.frames,
		       r.mean_latency_ms, r.mean_sleep_ms);
	}
	// Two stages of less than a period each, overlapped: keeps up, must not be rushed.
	for (double ms : {6.0, 8.0, 10.0}) {
		std::normal_distribution<double> d(ms, 0.3);
		Result r = simulate(
		    [&](int) {
			    return Work{(int64_t)(d(rng) * MS), (int64_t)(d(rng) * MS), 3 * MS};
		    },
		    6000, true);
		int n = r.held[1] + r.held[2] + r.held[3] + r.held[4];
		printf("cpu pipelined 2x%4.1f: %5.1f new fps, on screen 1x %5.1f%%, never shown %4.1f%%, wake to display "
		       "%5.1f ms\n",
		       ms, r.shown_fps(), 100.0 * r.held[1] / n, 100.0 * r.shown0 / r.frames, r.mean_latency_ms);
		CHECK(r.shown_fps() > 89.0);
		CHECK(r.mean_latency_ms < 60.0);
	}

	COMP_EXTRA = 7 * MS;
}
