"""BREKEM STUDIO - camera for the Record tab: film every take, then cut a simple video.

While a take records, ffmpeg films the camera (DirectShow) to take_NN.video.mkv next to the
take. When the mic can be opened by DirectShow too, the video carries the mic's sound: after
the take, that sound is lined up with what the recorder got from the same mic (cross
correlation), so picture and voice match to the frame. Otherwise the clocks of both are used
(about 1-3 frames). take_NN.video.json says where the beat's second 0 sits in the video.
A second camera films at the same time to take_NN.video2.mkv, synced the same way.

make_video(): the song + the filmed takes -> VIDEO.mp4 (1920x1080, 30 fps). It shows the take
that is singing at each moment (the vocal activity of each take), switches between takes that
sing the same part every few seconds, keeps the last shot where nobody sings, and goes black
where no take was filmed. With two cameras it also cuts between the two angles. Always the same simple cut: editing it further is up to you.
"""
import os
import re
import sys
import json
import glob
import time
import shutil
import tempfile
import threading
import subprocess

import numpy as np
import soundfile as sf

import brekem_env as E

FPS = 30
OUT_W, OUT_H = 1920, 1080
SYNC_SR = 8000            # rate the two copies of the mic sound are compared at
MIN_SING_S = 0.30         # vocal shorter than this is not "singing" (a breath, a click)
MERGE_GAP_S = 0.80        # pauses shorter than this inside a line stay one shot
MIN_SHOT_S = 0.60         # no shot shorter than this (no flash cuts)
SWITCH_S = 6.0            # several takes sing the same part: change take this often
ANGLE_S = 4.0             # two cameras: change angle this often inside a shot
CAM_DELAY_S = 0.08        # a webcam frame reaches the PC this long after it was seen (sync by clock)
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _run(args, timeout=None):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=_NOWIN)


# ---------------------------------------------------------------- files next to a take
def video_path(take, k=0):
    """the video of camera k (0 = first, 1 = second) for this take."""
    return take[:-4] + (".video.mkv" if k == 0 else f".video{k + 1}.mkv")


def meta_path(take):
    return take[:-4] + ".video.json"


def take_meta(take):
    """the video info of this take, or of the take it came from (take_03_clean -> take_03)."""
    for m in [meta_path(take)] + sorted(glob.glob(os.path.join(
            os.path.dirname(take), (_take_no(take) or "\0") + "*.video.json"))):
        try:
            with open(m, encoding="utf-8") as f:
                d = json.load(f)
            angles = []
            for a in d.get("angles") or [d]:              # 3.7 single camera: the file is the angle
                v = os.path.join(os.path.dirname(m), a["video"])
                if os.path.exists(v):
                    angles.append(dict(a, video_path=v))
            if angles:
                d["angles"] = angles
                d["video_path"] = angles[0]["video_path"]
                d["take"] = m[:-len(".video.json")] + ".wav"
                return d
        except Exception:
            continue
    return None


def _take_no(path):
    m = re.match(r"(take_\d+)", os.path.basename(path))
    return m.group(1) if m else None


def filmed_takes(folder):
    """every take in this beat's takes folder that has a video (oldest first)."""
    out = []
    for m in sorted(glob.glob(os.path.join(folder, "take_*.video.json"))):
        t = m[:-len(".video.json")] + ".wav"
        if os.path.exists(t) and take_meta(t):
            out.append(t)
    return out


def _sidecars(take):
    return [meta_path(take)] + [video_path(take, k) for k in range(4)]


def move_sidecars(old_take, new_take):
    for a, b in zip(_sidecars(old_take), _sidecars(new_take)):
        if os.path.exists(a):
            os.rename(a, b)
    m = meta_path(new_take)
    if os.path.exists(m):
        with open(m, encoding="utf-8") as fh:
            d = json.load(fh)
        for k, a in enumerate(d.get("angles") or []):
            a["video"] = os.path.basename(video_path(new_take, k))
        if "video" in d:
            d["video"] = os.path.basename(video_path(new_take))
        with open(m, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)


def delete_sidecars(take):
    for f in _sidecars(take):
        try:
            os.remove(f)
        except OSError:
            pass


# ---------------------------------------------------------------- devices (DirectShow)
def parse_dshow(text):
    """ffmpeg -list_devices output -> ([camera names], [audio input names]).
    Handles both layouts: '"name" (video)' (ffmpeg 5+) and the older section headers."""
    vids, auds, section = [], [], None
    for line in text.splitlines():
        if "DirectShow video devices" in line:
            section = "video"
            continue
        if "DirectShow audio devices" in line:
            section = "audio"
            continue
        if "Alternative name" in line:
            continue
        m = re.search(r'\]\s*"([^"]+)"\s*(?:\((video|audio|none)\))?', line)
        if not m:
            continue
        kind = m.group(2) or section
        lst = vids if kind == "video" else auds if kind == "audio" else None
        if lst is not None and m.group(1) not in lst:
            lst.append(m.group(1))
    return vids, auds


def dshow_devices():
    if os.name != "nt":
        return [], []
    try:
        r = _run([E.FFMPEG, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], timeout=20)
    except Exception:
        return [], []
    return parse_dshow(r.stderr)


def cameras():
    return dshow_devices()[0]


def match_mic(mic_name, audio_names):
    """the DirectShow name of the mic the recorder uses (WASAPI names it the same, MME cuts it at
    31 characters), or None."""
    if not mic_name:
        return None
    n = mic_name.strip().lower()
    for a in audio_names:
        if a.strip().lower() == n:
            return a
    for a in audio_names:
        b = a.strip().lower()
        if len(min(b, n, key=len)) >= 12 and (b.startswith(n) or n.startswith(b)):
            return a
    inner = re.search(r"\((.+?)\)", n)
    if inner:
        hits = [a for a in audio_names if inner.group(1) in a.lower()]
        if len(hits) == 1:
            return hits[0]
    return None


# ---------------------------------------------------------------- recording
class Camera:
    """films `cam` (and the mic's sound, for sync) to `out` while a take records."""

    def __init__(self, cam, out, mic=None, log=print):
        self.cam, self.out, self.mic, self.log = cam, out, mic, log
        self.proc = None
        self.lines = []
        self.wall_start = None     # wall clock (time.time()) of the video's second 0
        self.has_audio = False
        self.live = threading.Event()

    def _cmd(self, size, audio):
        src = f"video={self.cam}" + (f":audio={self.mic}" if audio else "")   # dshow takes names as they are
        cmd = [E.FFMPEG, "-hide_banner", "-y", "-f", "dshow", "-rtbufsize", "512M"]
        if not audio:
            # no sound to sync by: stamp frames with the wall clock, compared with the recorder's.
            # With sound, DirectShow's own clock keeps picture and sound together (wall-clock
            # stamps would put the sound a whole audio buffer late).
            cmd += ["-use_wallclock_as_timestamps", "1"]
        if size:
            cmd += ["-video_size", "1280x720", "-framerate", "30"]
        cmd += ["-i", src, "-map", "0:v:0"]
        if audio:
            cmd += ["-map", "0:a:0", "-c:a", "pcm_s16le"]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-stats_period", "0.25", self.out]
        return cmd

    def _reader(self, p):
        for line in iter(p.stderr.readline, ""):
            line = line.rstrip()
            self.lines.append(line)
            if self.wall_start is None:
                m = re.search(r"start:\s*([0-9]+\.[0-9]+)", line)
                if m and float(m.group(1)) > 1e9:      # a wall-clock timestamp, not 0.000
                    self.wall_start = float(m.group(1))
            if re.search(r"frame=\s*[1-9]", line):
                self.live.set()

    def _try(self, size, audio, wait_s):
        self.lines, self.wall_start = [], None
        self.live.clear()
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        p = subprocess.Popen(self._cmd(size, audio), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             creationflags=_NOWIN)
        threading.Thread(target=self._reader, args=(p,), daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self.live.is_set():
                self.proc, self.has_audio = p, audio
                return True
            if p.poll() is not None:
                break
            time.sleep(0.05)
        try:
            p.kill()
        except Exception:
            pass
        p.wait()
        return False

    def start(self, wait_s=10.0):
        """start filming; returns once frames are coming in. Raises if the camera won't open."""
        tries = [(True, True), (False, True)] if self.mic else []
        tries += [(True, False), (False, False)]
        for size, audio in tries:
            if self._try(size, audio, wait_s):
                if self.mic and not audio:
                    self.log("  camera: the mic's sound could not be filmed too - sync by clock")
                return
        tail = " | ".join(l for l in self.lines[-4:] if l)
        raise RuntimeError(f"the camera did not start ({tail[-300:]}). Close other apps using the camera "
                           "and check Windows Settings > Privacy > Camera > Let desktop apps access your camera.")

    def stop(self):
        """stop filming; returns the video path (or None if nothing was filmed)."""
        p, self.proc = self.proc, None
        if p is None:
            return None
        try:
            p.stdin.write("q")
            p.stdin.flush()
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        ok = os.path.exists(self.out) and os.path.getsize(self.out) > 1024
        return self.out if ok else None


# ---------------------------------------------------------------- sync
def _decode_mono(path, sr):
    tmp = os.path.join(tempfile.mkdtemp(prefix="brekem_cam_"), "a.wav")
    try:
        r = _run([E.FFMPEG, "-v", "error", "-y", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
                  "-c:a", "pcm_f32le", tmp], timeout=600)
        if r.returncode != 0 or not os.path.exists(tmp):
            return None
        x, _ = sf.read(tmp, dtype="float32")
        return x
    finally:
        shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)


def find_lag(ref, x, sr, near=None, span_s=4.0):
    """where x starts inside ref, in seconds: ref[sr * lag + j] ~ x[j]. Searches lag in
    near +- span_s (or anywhere). -> (lag s, peak over the typical correlation, normalized
    correlation at the peak 0..1: two copies of one mic give ~1 even on a held note, where the
    first number stays low because a steady note looks alike one period later)."""
    from scipy.signal import correlate, butter, sosfiltfilt
    sos = butter(4, [150.0, min(3400.0, sr * 0.45)], btype="band", fs=sr, output="sos")
    ref = sosfiltfilt(sos, np.asarray(ref, np.float64))
    x = sosfiltfilt(sos, np.asarray(x, np.float64))
    x = x[: int(60 * sr)]                                  # a minute is plenty
    if len(x) < sr or len(ref) < sr:
        return None, 0.0, 0.0
    c = correlate(ref, x, mode="full", method="fft")
    lags = (np.arange(len(c)) - (len(x) - 1)) / sr
    if near is not None:
        ok = np.abs(lags - near) <= span_s
        if not ok.any():
            return None, 0.0, 0.0
        c, lags = c[ok], lags[ok]
    a = np.abs(c)
    k = int(np.argmax(a))
    conf = float(a[k] / (np.median(a) + 1e-12))
    i0 = int(round(lags[k] * sr))
    seg = ref[max(0, i0): max(0, i0) + len(x)]
    xs = x[max(0, -i0): max(0, -i0) + len(seg)]
    ncc = float(c[k] / (np.sqrt(np.sum(seg * seg) * np.sum(xs * xs)) + 1e-12)) if len(seg) else 0.0
    return float(lags[k]), conf, ncc


def sync_take(cam, raw, sr, raw_wall):
    """-> (video second of raw sample 0, how). by sound when the video carries the mic, else clock."""
    est = (raw_wall - cam.wall_start + CAM_DELAY_S) if (raw_wall and cam.wall_start) else None
    if cam.has_audio:
        va = _decode_mono(cam.out, SYNC_SR)
        if va is not None:
            from scipy.signal import resample_poly
            g = np.gcd(int(sr), SYNC_SR)
            r8 = resample_poly(np.asarray(raw, np.float64), SYNC_SR // g, int(sr) // g)
            lag, conf, ncc = find_lag(va, r8, SYNC_SR, near=est, span_s=4.0 if est is not None else 1e9)
            if lag is not None and (abs(ncc) >= 0.4 or conf >= 8.0):
                return lag, "sound"
    if est is None:
        return 0.0, "none"
    return est, "clock"


def angle(video, offset_s, how, cam_name, duration=None):
    """one camera's video of a take. offset_s: the video second where the beat's second 0 is
    (beat second T -> video second T + offset_s)."""
    return {"video": os.path.basename(video), "offset_s": round(float(offset_s), 4), "sync": how,
            "camera": cam_name, "video_s": duration if duration is not None else probe_duration(video)}


def save_meta(take, angles):
    """angles: [angle(...)] - the first camera first. The first one is also kept at the top
    level, so a take filmed with one camera reads the same as in 3.7."""
    d = dict(angles[0], angles=angles)
    with open(meta_path(take), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return d


def probe_duration(path):
    try:
        r = _run([E.FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                 timeout=60)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


# ---------------------------------------------------------------- where each take sings
def _cleantake():
    if E.ENGINE not in sys.path:
        sys.path.insert(0, E.ENGINE)
    import cleantake
    return cleantake


def singing(take):
    """[(start s, end s)] on the beat's timeline where someone sings in this take."""
    x, sr = sf.read(take, dtype="float32", always_2d=True)
    m = x.mean(axis=1)
    _db, hop, v, _rec = _cleantake()._voice_frames(m, sr)
    on = v > 0.5
    dt = hop / sr
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            runs.append([i * dt, j * dt])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < MERGE_GAP_S:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= MIN_SING_S]


# ---------------------------------------------------------------- the cut
def plan(song_s, takes, step=1.0 / FPS):
    """takes: [{"sing": [(a, b)], "cover": (c0, c1)}] in recording order.
    -> [(start s, end s, index into takes or None)] covering 0..song_s, cut on frames."""
    n = int(round(song_s / step))
    t = (np.arange(n) + 0.5) * step
    covers = [(t >= k["cover"][0]) & (t < k["cover"][1]) for k in takes]
    sings = []
    for k, cv in zip(takes, covers):
        s = np.zeros(n, bool)
        for a, b in k["sing"]:
            s |= (t >= a) & (t < b)
        sings.append(s & cv)
    lab = np.full(n, -1, int)
    cur, since = -1, 0
    for i in range(n):
        singers = [k for k in range(len(takes)) if sings[k][i]]
        if singers:
            if cur not in singers:
                cur = singers[-1]                     # the newest take that sings here
                since = i
            elif len(singers) > 1 and (i - since) * step >= SWITCH_S:
                cur = singers[(singers.index(cur) + 1) % len(singers)]
                since = i
        elif cur < 0 or not covers[cur][i]:
            here = [k for k in range(len(takes)) if covers[k][i]]
            nxt = -1 if not here else here[-1]
            if nxt != cur:
                cur, since = nxt, i
        lab[i] = cur
    segs = []
    for i in range(n):
        if segs and segs[-1][2] == lab[i]:
            segs[-1][1] = i + 1
        else:
            segs.append([i, i + 1, lab[i]])
    min_f = int(round(MIN_SHOT_S / step))
    k = 0
    while len(segs) > 1 and k < len(segs):          # fold flash shots into a neighbour
        a, b, w = segs[k]
        if b - a < min_f:
            if k > 0:
                segs[k - 1][1] = b
            else:
                segs[k + 1][0] = a
            segs.pop(k)
            if 0 < k < len(segs) and segs[k - 1][2] == segs[k][2]:
                segs[k - 1][1] = segs[k][1]
                segs.pop(k)
            k = max(0, k - 1)
        else:
            k += 1
    return [(a * step, b * step, None if w < 0 else int(w)) for a, b, w in segs]


def angles_cut(segs, takes, step=1.0 / FPS):
    """[(a, b, take)] -> [(a, b, take, angle)]: a take filmed by two cameras changes angle every
    ANGLE_S inside its shot, and each new shot starts on the other camera than the last one.
    takes[k]["angles"]: [(c0, c1)] where each camera's video exists."""
    out, nxt = [], 0
    for a, b, w in segs:
        if w is None:
            out.append((a, b, None, 0))
            continue
        cov = takes[w]["angles"]
        fa, fb = int(round(a / step)), int(round(b / step))
        piece = max(1, int(round(ANGLE_S / step)))
        cuts = list(range(fa, fb, piece)) + [fb]
        if len(cuts) > 2 and cuts[-1] - cuts[-2] < int(round(MIN_SHOT_S * 2 / step)):
            cuts.pop(-2)                                 # no short tail shot
        k = nxt % len(cov)
        for x, y in zip(cuts[:-1], cuts[1:]):
            t0, t1 = x * step, y * step
            ok = [j for j in range(len(cov)) if cov[j][0] <= t0 + 1e-6 and t1 <= cov[j][1] + 1e-6]
            j = k if k in ok else (ok[0] if ok else 0)
            if out and out[-1][2] == w and out[-1][3] == j:
                out[-1] = (out[-1][0], t1, w, j)
            else:
                out.append((t0, t1, w, j))
            k = (j + 1) % len(cov)
        nxt = out[-1][3] + 1
    return out


def _lag_to_beat(song, beat, sr=2000):
    """a master can come out a few ms off the beat's timeline: measure it on the first 40 s."""
    try:
        a = _decode_mono(song, sr)
        b = _decode_mono(beat, sr)
        if a is None or b is None:
            return 0.0
        lag, conf, ncc = find_lag(a[: 50 * sr], b[: 40 * sr], sr, near=0.0, span_s=0.5)
        return lag if (lag is not None and (conf >= 6.0 or ncc >= 0.3) and abs(lag) > 0.02) else 0.0
    except Exception:
        return 0.0


def quick_mix(beat, takes, out, beat_gain=0.8):
    """beat + the vocal takes, for a video before the song is mixed and mastered."""
    sr = sf.info(takes[0]).samplerate
    import brekem_rec as R
    x = R.load_audio(beat, sr) * beat_gain
    for t in takes:
        v, vsr = sf.read(t, dtype="float32", always_2d=True)
        if vsr != sr:
            continue
        v = v.mean(axis=1)
        n = min(len(x), len(v))
        x[:n] += v[:n, None]
    pk = float(np.max(np.abs(x))) or 1.0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sf.write(out, x * min(1.0, 0.98 / pk), sr, subtype="PCM_24")
    return out


def make_video(song, takes, out, beat=None, log=print):
    """song audio + filmed takes (beat timeline) -> out .mp4. Returns out, or None."""
    E.apply_env()
    infos, seen = [], set()
    for t in takes:
        m = take_meta(t)
        if not m or m["video_path"] in seen:    # take_03 and take_03_clean: one filming
            continue
        seen.add(m["video_path"])
        cams = []
        for a in m["angles"]:
            dur = a.get("video_s") or probe_duration(a["video_path"])
            if dur:
                off = float(a["offset_s"])
                cams.append({"video": a["video_path"], "off": off, "cover": (max(0.0, -off), dur - off),
                             "sync": a.get("sync", "?")})
        if not cams:
            continue
        sing = singing(t)
        infos.append({"take": t, "cams": cams, "sing": sing,
                      "cover": (min(c["cover"][0] for c in cams), max(c["cover"][1] for c in cams))})
        log(f"  {os.path.basename(t)}: sings {sum(b - a for a, b in sing):.0f} s, "
            + ", ".join(f"camera {i + 1} synced by {c['sync']}" for i, c in enumerate(cams)))
    if not infos:
        log("!! no filmed take - turn on 'Film the takes' and record")
        return None
    song_s = probe_duration(song)
    if not song_s:
        log(f"!! could not read {song}")
        return None
    shift = _lag_to_beat(song, beat) if beat else 0.0
    if shift:
        log(f"  the song sits {shift * 1000:+.0f} ms from the beat - the picture follows it")
    segs = plan(song_s, [{"sing": [(a + shift, b + shift) for a, b in k["sing"]],
                          "cover": (k["cover"][0] + shift, k["cover"][1] + shift)} for k in infos])
    segs = angles_cut(segs, [{"angles": [(c["cover"][0] + shift, c["cover"][1] + shift) for c in k["cams"]]}
                             for k in infos])
    log(f"  {len(segs)} shots over {song_s:.0f} s")
    work = tempfile.mkdtemp(prefix="brekem_video_", dir=E.WORK if os.path.isdir(E.WORK) else None)
    vf = (f"fps={FPS},scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,"
          f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
          f"tpad=stop_mode=clone:stop_duration=10")
    enc = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
           "-r", str(FPS), "-video_track_timescale", "15360"]
    try:
        parts = []
        for i, (a, b, w, j) in enumerate(segs):
            nfr = int(round((b - a) * FPS))
            p = os.path.join(work, f"s{i:04d}.mp4")
            if w is None:
                cmd = [E.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                       f"color=c=black:s={OUT_W}x{OUT_H}:r={FPS}"]
            else:
                cam = infos[w]["cams"][j]
                src = max(0.0, a - shift + cam["off"])
                cmd = [E.FFMPEG, "-v", "error", "-y", "-ss", f"{src:.4f}", "-i", cam["video"], "-vf", vf]
            r = _run(cmd + ["-frames:v", str(nfr)] + enc + [p], timeout=1800)
            if r.returncode != 0 or not os.path.exists(p):
                log(f"!! shot {i + 1} failed: {r.stderr[-300:]}")
                return None
            parts.append(p)
            if (i + 1) % 10 == 0 or i + 1 == len(segs):
                log(f"  video: {i + 1}/{len(segs)} shots")
        lst = os.path.join(work, "list.txt")
        with open(lst, "w", encoding="utf-8") as f:
            for p in parts:
                f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        r = _run([E.FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", song,
                  "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                  "-shortest", "-movflags", "+faststart", out], timeout=1800)
        if r.returncode != 0 or not os.path.exists(out):
            log(f"!! joining the video failed: {r.stderr[-300:]}")
            return None
        with open(os.path.splitext(out)[0] + " - shots.txt", "w", encoding="utf-8") as f:
            for a, b, w, j in segs:
                who = "black" if w is None else os.path.basename(infos[w]["take"]) + (
                    f"  camera {j + 1}" if len(infos[w]["cams"]) > 1 else "")
                f.write(f"{int(a // 60)}:{a % 60:05.2f} - {int(b // 60)}:{b % 60:05.2f}  {who}\n")
        log(f"=> video: {out}")
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def video_takes_for(take, folder):
    """the filmed takes to cut a video from, for the take that was mixed: that take's own video
    when it has one (the lips match the voice in the song), else every filmed take."""
    if take and take_meta(take) and not take.endswith("_comb.wav"):
        return [take_meta(take)["take"]]
    return filmed_takes(folder)
