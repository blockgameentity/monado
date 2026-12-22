"""vr-report: readable summary of a Monado XRT_METRICS_FILE recording.

Streams the file in chunks (constant memory, safe on hours-long or still-growing
files) and keeps histograms with 10 us bins instead of every sample.
Usage: vr-report FILE... [--from S] [--to S] [--top N] [--min-frames N]
Times are seconds since the first record in the file.
"""
import argparse
import heapq
import sys

BIN = 1e-2          # ms per histogram bin
NBINS = 100000      # covers up to 1000 ms; larger values land in the last bin
MS = 1e-6


class Hist:
    def __init__(self):
        self.h = {}
        self.n = 0
        self.sum = 0.0
        self.max = float("-inf")
        self.min = float("inf")

    def add(self, x):
        self.n += 1
        self.sum += x
        if x > self.max:
            self.max = x
        if x < self.min:
            self.min = x
        b = int(x // BIN)
        b = max(-NBINS, min(NBINS, b))
        self.h[b] = self.h.get(b, 0) + 1

    def pct(self, p):
        target = p * self.n
        acc = 0
        for b in sorted(self.h):
            acc += self.h[b]
            if acc >= target:
                return min(max((b + 0.5) * BIN, self.min), self.max)
        return self.max

    def line(self, name, unit="ms"):
        if not self.n:
            return "  %-34s no data" % name
        return "  %-34s mean %7.2f  p50 %7.2f  p95 %7.2f  p99 %7.2f  max %8.2f %s" % (
            name, self.sum / self.n, self.pct(.5), self.pct(.95), self.pct(.99), self.max, unit)


def read_varint(b, i):
    r = 0
    s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        if c < 128:
            return r, i
        s += 7


def parse_fields(b, i, end):
    d = {}
    while i < end:
        k = b[i]
        i += 1
        if k >= 128:
            k &= 127
            s = 7
            while True:
                c = b[i]
                i += 1
                k |= (c & 127) << s
                if c < 128:
                    break
                s += 7
        w = k & 7
        t = k >> 3
        if w == 0:
            v = b[i]
            i += 1
            if v >= 128:
                v &= 127
                s = 7
                while True:
                    c = b[i]
                    i += 1
                    v |= (c & 127) << s
                    if c < 128:
                        break
                    s += 7
            d[t] = v
        elif w == 2:
            n, i = read_varint(b, i)
            i += n
        elif w == 1:
            i += 8
        elif w == 5:
            i += 4
        else:
            raise ValueError("bad wire type")
    return d


def records(f, chunk=1 << 20):
    """Yield (record type, fields); a partly written last record is dropped."""
    buf = b""
    while True:
        data = f.read(chunk)
        if not data:
            return
        buf += data
        pos = 0
        n = len(buf)
        while pos < n:
            try:
                ln, j = read_varint(buf, pos)
            except IndexError:
                break
            if j + ln > n:
                break
            # one oneof field: key, length, submessage
            k, m = read_varint(buf, j)
            sl, m = read_varint(buf, m)
            yield k >> 3, parse_fields(buf, m, m + sl)
            pos = j + ln
        buf = buf[pos:]
        pos = 0


class Session:
    def __init__(self, sid):
        self.sid = sid
        self.frames = 0
        self.discarded = 0
        self.prev_deliv = None
        self.prev_disp = None
        self.first_t = None
        self.last_t = 0
        self.period = []
        self.h = {k: Hist() for k in (
            "wake_begin", "app", "gpu_tail", "total", "deliv_done_vs_disp", "app_int", "disp_int")}
        self.pending = {}      # frame id -> times shown, until old enough to count
        self.shown = {}        # times shown -> frames
        self.stutters = []     # heap of (gap ms, t, refreshes lost)
        self.missed_disp = 0

    def retire(self, keep):
        while len(self.pending) > keep:
            fid = next(iter(self.pending))
            n = self.pending.pop(fid)
            self.shown[n] = self.shown.get(n, 0) + 1


def main():
    ap = argparse.ArgumentParser(description="Summarise a Monado metrics recording (XRT_METRICS_FILE).")
    ap.add_argument("file", nargs="+", help="recording; give FILE.old first when the cap rotated it")
    ap.add_argument("--from", dest="t_from", type=float, default=2.0, help="ignore the first S seconds (default 2)")
    ap.add_argument("--to", dest="t_to", type=float, default=float("inf"), help="stop after S seconds")
    ap.add_argument("--top", type=int, default=10, help="worst stutters to list (default 10)")
    ap.add_argument("--min-frames", type=int, default=50, help="hide sessions with fewer frames (default 50)")
    a = ap.parse_args()

    t0 = None
    sessions = {}
    sysf = {}                       # compositor frame id -> (desired present, wake)
    c_period = Hist()
    c_gpu = Hist()
    c_start = Hist()
    c_slack = Hist()
    c_int = Hist()
    c_frames = c_late = 0
    c_prev = None
    c_stut = []
    n_rec = 0
    t_last = 0.0
    gpu = {}                        # compositor frame id -> (start, end) waiting for its frame
    last_per = 0

    def rel(ns):
        return (ns - t0) * 1e-9

    def all_records():
        for path in a.file:
            with open(path, "rb") as f:
                yield from records(f)

    for tag, d in all_records():
        n_rec += 1
        if tag == 2:                                    # session frame
            if d.get(14):
                s = sessions.setdefault(d.get(1, 0), Session(d.get(1, 0)))
                s.discarded += 1
                continue
            woke = d.get(10, 0)
            if not woke:
                continue
            if t0 is None:
                t0 = woke
            t = rel(woke)
            if t < a.t_from:
                continue
            if t > a.t_to:
                break
            t_last = max(t_last, t)
            sid = d.get(1, 0)
            s = sessions.get(sid)
            if s is None:
                s = sessions[sid] = Session(sid)
            begin, deliv, done, disp = d.get(11, 0), d.get(12, 0), d.get(13, 0), d.get(6, 0)
            per = d.get(7, 0)
            last_per = per or last_per
            s.frames += 1
            if s.first_t is None:
                s.first_t = t
            s.last_t = t
            if per and len(s.period) < 1001:
                s.period.append(per)
            if begin:
                s.h["wake_begin"].add((begin - woke) * MS)
            if begin and deliv:
                s.h["app"].add((deliv - begin) * MS)
            if deliv and done:
                s.h["gpu_tail"].add((done - deliv) * MS)
            if done:
                s.h["total"].add((done - woke) * MS)
                if disp:
                    s.h["deliv_done_vs_disp"].add((done - disp) * MS)
            if deliv:
                if s.prev_deliv:
                    s.h["app_int"].add((deliv - s.prev_deliv) * MS)
                s.prev_deliv = deliv
            if disp:
                if s.prev_disp:
                    gap = (disp - s.prev_disp) * MS
                    s.h["disp_int"].add(gap)
                    if per and gap > 1.5 * per * MS:
                        s.missed_disp += 1
                        item = (gap, t, int(round(gap / (per * MS))) - 1)
                        if len(s.stutters) < a.top:
                            heapq.heappush(s.stutters, item)
                        elif item > s.stutters[0]:
                            heapq.heapreplace(s.stutters, item)
                s.prev_disp = disp
            s.pending[d.get(2, 0)] = 0
            s.retire(256)
        elif tag == 3:                                  # app frame used by compositor
            s = sessions.get(d.get(1, 0))
            if s is not None:
                fid = d.get(2, 0)
                if fid in s.pending:
                    s.pending[fid] += 1
        elif tag in (4, 5, 6):
            # A compositor frame is two records, in either order: the frame itself
            # (4 from the "fake" pacer, 6 from the display-timing one) and its GPU work (5).
            fid = d.get(1, 0)
            if tag == 5:
                gpu[fid] = (d.get(2, 0), d.get(3, 0))
            elif tag == 4:
                sysf[fid] = (d.get(4, 0), d.get(5, 0), d.get(3, 0))
            else:
                sysf[fid] = (d.get(11, 0), d.get(7, 0), 0)
            for q in (sysf, gpu):
                if len(q) > 600:
                    del q[next(iter(q))]
            if fid not in sysf or fid not in gpu:
                continue
            desired, wake, per = sysf.pop(fid)
            gstart, gend = gpu.pop(fid)
            per = per or last_per
            if not gend or not desired:
                continue
            if t0 is None:
                t0 = wake or desired
            t = rel(desired)
            if t < a.t_from or t > a.t_to:
                continue
            t_last = max(t_last, t)
            c_frames += 1
            if per:
                c_period.add(per * MS)
            c_gpu.add((gend - gstart) * MS)
            if wake:
                c_start.add((gstart - wake) * MS)
            c_slack.add((desired - gend) * MS)
            if gend > desired:
                c_late += 1
            if c_prev:
                gap = (desired - c_prev) * MS
                c_int.add(gap)
                if per and gap > 1.5 * per * MS:
                    item = (gap, t, int(round(gap / (per * MS))) - 1)
                    if len(c_stut) < a.top:
                        heapq.heappush(c_stut, item)
                    elif item > c_stut[0]:
                        heapq.heapreplace(c_stut, item)
            c_prev = desired

    print("vr-report %s: %d records, %.1f s analysed (first %.0f s skipped)" % (" + ".join(a.file), n_rec, t_last, a.t_from))
    print()
    print("Compositor")
    if c_frames:
        hz = 1e3 / c_period.pct(.5) if c_period.n else 0
        print("  refresh rate %.1f Hz (predicted period p50 %.3f ms), %d compositor frames" % (hz, c_period.pct(.5), c_frames))
        print("  late compositor frames (GPU done after present target): %d = %.2f%%" % (c_late, 100.0 * c_late / c_frames))
        print(c_slack.line("GPU done before target (-late)"))
        print(c_gpu.line("compositor GPU work"))
        print(c_start.line("wake -> GPU start"))
        print(c_int.line("target interval"))
    else:
        print("  no compositor GPU records")
    shown_any = False
    for s in sorted(sessions.values(), key=lambda x: -x.frames):
        if s.frames < a.min_frames:
            continue
        shown_any = True
        s.retire(1)
        dur = (s.last_t - s.first_t) or 1e-9
        per = sorted(s.period)[len(s.period) // 2] * MS if s.period else 0
        print()
        print("App session %d: %d frames in %.1f s = %.1f fps (display period %.2f ms), %d discarded" % (
            s.sid, s.frames, dur, s.frames / dur, per, s.discarded))
        print("  frames that missed their display slot (gap > 1.5 periods): %d = %.2f%%" % (
            s.missed_disp, 100.0 * s.missed_disp / max(1, s.frames)))
        print(s.h["app_int"].line("app frame interval (delivered)"))
        print(s.h["disp_int"].line("display time interval"))
        print(s.h["wake_begin"].line("wake -> xrBeginFrame"))
        print(s.h["app"].line("app CPU+draw: Begin -> EndFrame"))
        print(s.h["gpu_tail"].line("GPU tail: EndFrame -> GPU done"))
        print(s.h["total"].line("wake -> GPU done"))
        print(s.h["deliv_done_vs_disp"].line("GPU done vs display (-early)"))
        tot = sum(s.shown.values())
        if tot:
            print("  refreshes each app frame was shown: " + "  ".join(
                "%dx: %d (%.1f%%)" % (k, v, 100.0 * v / tot) for k, v in sorted(s.shown.items())))
        if s.stutters:
            print("  worst stutters (display gap, at time since start, refreshes lost):")
            for gap, t, lost in sorted(s.stutters, reverse=True):
                print("    %8.2f ms at t=%9.2f s (%d:%02d:%02d)  %d refresh(es) lost" % (
                    gap, t, int(t) // 3600, int(t) // 60 % 60, int(t) % 60, lost))
    if not shown_any:
        print()
        print("No app session with %d or more frames." % a.min_frames)
    if c_stut:
        print()
        print("Worst compositor gaps (target interval, time, refreshes lost):")
        for gap, t, lost in sorted(c_stut, reverse=True):
            print("    %8.2f ms at t=%9.2f s (%d:%02d:%02d)  %d lost" % (
                gap, t, int(t) // 3600, int(t) // 60 % 60, int(t) % 60, lost))


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
