"""House master: masters a finished mix as a whole (no stem separation, so no AI artifacts).
The reference is the artist's own sound: the median spectral curve of their catalogue
(house curve), so nothing is copied from anybody else's songs.

Usage:
  house.py curve "<folder>" "<curve.npz>"                    build the house curve from a catalogue
  house.py one "<song>" "<outdir>" "<curve.npz>" [--lufs -9]  master one song

Chain (every step is decided by measuring the song, nothing blind):
  0. fake stereo: side = the mid shifted 1-30 ms at the same level (an over-driven widener:
     comb filter in each ear, hollow sound) -> stereo rebuilt from the clean mid
  1. DC + subsonic (< 25 Hz)
  2. lows to mono under 120 Hz, only when the song has sub in the sides
  3. linear-phase EQ toward the house curve: 1-octave smooth, 60 %, max +-3 dB
  4. de-esser on 5-9 kHz, only when that band is over the house curve or its peaks cut
  5. glue: gentle 1.5:1 RMS compressor (~1 dB), skipped when the song is already squashed
  6. loudness: soft clip + 4x oversampled look-ahead limiter, ceiling -1 dBTP; when reaching
     the target would squash the song (peak-to-loudness < 7.5 dB) the target backs off up to 1.5 LU
Writes "<name> - MASTER.wav" (24-bit, TPDF dither) and "<name> - report.json".
"""
import os, sys, json, numpy as np, soundfile as sf, scipy.signal as sig, pyloudnorm as pyln
from scipy.ndimage import minimum_filter1d

NFFT = 8192
FMIN, FMAX = 30.0, 16000.0


# ---------- measurements ----------
def spectrum_oct(x, sr, frac=3):
    """long-term spectrum of the mid, 1/frac octave, dB relative to its own mean."""
    m = x.mean(1)
    f, p = sig.welch(m, sr, nperseg=NFFT)
    cent = FMIN * 2 ** (np.arange(0, np.log2(FMAX / FMIN) * frac + 1) / frac)
    out = []
    for fc in cent:
        k = (f >= fc * 2 ** (-0.5 / frac)) & (f < fc * 2 ** (0.5 / frac))
        out.append(10 * np.log10(np.mean(p[k]) + 1e-20) if k.any() else np.nan)
    out = np.array(out)
    out = np.where(np.isnan(out), np.nanmean(out), out)
    return cent, out - np.mean(out)


def lufs(x, sr):
    return pyln.Meter(sr).integrated_loudness(x)


def true_peak(x):
    up = sig.resample_poly(x, 4, 1, axis=0)
    return 20 * np.log10(np.max(np.abs(up)) + 1e-12)


def load(path):
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    return x[:, :2], sr


# ---------- building blocks ----------
def fir_linear(cent, gains_db, sr, ntaps=8191):
    """linear-phase FIR with the given response (points per 1/3 octave), interpolated in log-f."""
    nf = ntaps // 2 + 1
    f = np.linspace(0, sr / 2, nf)
    lf = np.log2(np.clip(f, cent[0], cent[-1]))
    g = np.interp(lf, np.log2(cent), gains_db)
    return sig.firwin2(ntaps, f, 10 ** (g / 20), fs=sr, window="hann")


def apply_fir(x, h):
    d = (len(h) - 1) // 2
    y = sig.fftconvolve(x, h[:, None], mode="full", axes=0)
    return y[d:d + len(x)]


def fake_stereo(x, sr):
    """(shift in samples, correlation) when the side is a 1-30 ms shifted copy of the mid at
    nearly the same level, else (0, 0)."""
    M = (x[:, 0] + x[:, 1]) / 2; S = (x[:, 0] - x[:, 1]) / 2
    if np.std(S) < np.std(M) * 10 ** (-6 / 20):
        return 0, 0.0
    a0 = len(x) // 3; n = min(30 * sr, len(x) // 3)
    a = M[a0:a0 + n]; b = S[a0:a0 + n]
    c = sig.correlate(a, b, mode="full", method="fft")
    lags = np.arange(-n + 1, n)
    k = (np.abs(lags) >= int(0.001 * sr)) & (np.abs(lags) <= int(0.030 * sr))
    j = np.argmax(np.abs(c[k])); lag = int(lags[k][j])
    r = float(c[k][j] / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12))
    return (lag, r) if abs(r) > 0.8 else (0, 0.0)


def rebuild_stereo(x, sr, side_db=-9.0):
    """clean mid + a little of the side, only above 300 Hz (no comb on the bass or the vocal body)."""
    M = (x[:, 0] + x[:, 1]) / 2; S = (x[:, 0] - x[:, 1]) / 2
    S = sig.sosfiltfilt(sig.butter(2, 300 / (sr / 2), btype="high", output="sos"), S) * 10 ** (side_db / 20)
    return np.stack([M + S, M - S], 1)


def mono_lows(x, sr, fc=120.0):
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    side = sig.sosfiltfilt(sig.butter(2, fc / (sr / 2), btype="high", output="sos"), side)  # zero phase
    return np.stack([mid + side, mid - side], 1)


def _env(s, a, r):
    out = np.empty_like(s); v = 0.0
    for i in range(len(s)):
        c = a if s[i] > v else r
        v = c * v + (1 - c) * s[i]
        out[i] = v
    return out


def _release(g, r):
    out = np.empty_like(g); v = 1.0
    for i in range(len(g)):
        v = g[i] if g[i] < v else r * v + (1 - r) * g[i]
        out[i] = v
    return out


try:
    from numba import njit
    _env = njit(cache=True)(_env)
    _release = njit(cache=True)(_release)
except Exception:
    pass


def env(s, sr, att_ms, rel_ms):
    a = np.exp(-1 / (att_ms * 1e-3 * sr)); r = np.exp(-1 / (rel_ms * 1e-3 * sr))
    return _env(np.ascontiguousarray(s, dtype=np.float64), a, r)


def de_ess(x, sr, excess_db, lo=5000.0, hi=9000.0):
    """dynamic gain on the 5-9 kHz band only (linear-phase split, sums back exactly).
    More excess over the house curve = more reduction, max 5 dB, only on the hits."""
    h = sig.firwin(2047, [lo, hi], pass_zero=False, fs=sr, window="blackman")
    band = apply_fir(x, h)
    rest = x - band
    lvl_db = 20 * np.log10(env(np.abs(band).max(1), sr, 0.5, 60.0) + 1e-9)
    thr = np.percentile(lvl_db[lvl_db > lvl_db.max() - 40], 85)
    gr = np.minimum(np.clip(lvl_db - thr, 0, None) * (1 - 1 / 3.0), min(5.0, 1.5 + excess_db * 1.5))
    a = np.exp(-1 / (0.002 * sr))
    gr = sig.lfilter([1 - a], [1, -a], gr)
    act = gr > 0.1
    return rest + band * (10 ** (-gr / 20))[:, None], float(gr[act].mean()) if act.any() else 0.0


def glue(x, sr, ratio=1.5, target_gr=1.2):
    """gentle RMS compressor (30 ms attack, 250 ms release) tuned to ~1 dB average reduction."""
    det = sig.sosfilt(sig.butter(1, 100 / (sr / 2), btype="high", output="sos"), x.mean(1))
    lvl_db = 20 * np.log10(np.sqrt(env(det ** 2, sr, 30.0, 250.0) + 1e-12))
    act = lvl_db > lvl_db.max() - 30
    thr = np.percentile(lvl_db[act], 50)
    for _ in range(12):
        gr = np.clip(lvl_db - thr, 0, None) * (1 - 1 / ratio)
        m = gr[act].mean()
        if abs(m - target_gr) < 0.15: break
        thr += (m - target_gr) / (1 - 1 / ratio)
    return x * (10 ** (-gr / 20))[:, None], float(m)


def soft_clip(x, ceil=0.97, knee_db=1.5):
    """untouched under the knee; above it a tanh curve up to the ceiling."""
    k = ceil * 10 ** (-knee_db / 20)
    a = np.abs(x); over = a > k
    y = x.copy()
    y[over] = np.sign(x[over]) * (k + (ceil - k) * np.tanh((a[over] - k) / (ceil - k)))
    return y


def limiter(x, sr, ceil_db=-1.0, look_ms=1.5, rel_ms=80.0):
    """look-ahead limiter; peaks measured 4x oversampled (true peak)."""
    ceil = 10 ** (ceil_db / 20)
    up = sig.resample_poly(x, 4, 1, axis=0)
    pk = np.abs(up).max(1)[:len(x) * 4].reshape(-1, 4).max(1)
    pk = np.pad(pk, (0, len(x) - len(pk)), mode="edge")
    need = np.minimum(1.0, ceil / (pk + 1e-12))
    la = max(1, int(look_ms * 1e-3 * sr))
    hold = minimum_filter1d(need, size=2 * la + 1)
    g = _release(hold, np.exp(-1 / (rel_ms * 1e-3 * sr)))
    win = np.hanning(2 * la + 1); win /= win.sum()
    g = np.minimum(np.convolve(g, win, mode="same"), hold)   # smooth, never above what is needed
    return x * g[:, None]


def to_loudness(x, sr, target, ceil_db=-1.0, plr_min=7.5):
    """soft clip + limiter to 'target' LUFS. If peak-to-loudness would fall under plr_min,
    back the target off (up to 1.5 LU): a bit quieter beats squashed."""
    for tgt in (target, target - 0.5, target - 1.0, target - 1.5):
        y = x * 10 ** ((tgt - lufs(x, sr)) / 20)
        for _ in range(4):
            z = limiter(soft_clip(y, ceil=10 ** (-0.6 / 20)), sr, ceil_db)
            L = lufs(z, sr)
            if abs(L - tgt) <= 0.2: break
            y = y * 10 ** ((tgt - L) / 20)
        z = z * min(1.0, 10 ** ((ceil_db - 0.05 - true_peak(z)) / 20))   # final true-peak safety
        L, tp = lufs(z, sr), true_peak(z)
        if tp - L >= plr_min:
            break
    return z, L, tp, tgt


def dither24(x):
    q = 1 / (2 ** 23)
    return x + (np.random.rand(*x.shape) - np.random.rand(*x.shape)) * q


# ---------- house curve ----------
def build_curve(folder, out):
    curves, names = [], []
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith((".wav", ".flac", ".aif", ".aiff")): continue
        x, sr = load(os.path.join(folder, fn))
        if fake_stereo(x, sr)[0]:
            x = rebuild_stereo(x, sr)
        c, s = spectrum_oct(x, sr)
        curves.append(s); names.append(fn); print("curve <-", fn, flush=True)
    if not curves:
        sys.exit("no WAV/FLAC/AIFF songs in " + folder)
    C = np.array(curves); med = np.median(C, 0)
    dist = np.sqrt(np.mean((C - med) ** 2, 1))
    np.savez(out, cent=c, house=med, curves=C, names=np.array(names), dist=dist)
    print("closest to the house sound:", flush=True)
    for n, d in sorted(zip(names, dist), key=lambda t: t[1])[:5]:
        print(f"  {d:4.2f} dB  {n}", flush=True)


# ---------- one song ----------
def master_one(path, outdir, curve, target=-9.0):
    os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0].replace(".wav", "").strip(" .")
    x, sr = load(path)
    D = np.load(curve)
    cent, house = D["cent"], D["house"]
    rep = {"song": name, "sr": sr, "before": dict(lufs=round(lufs(x, sr), 2), tp=round(true_peak(x), 2))}

    lag, r = fake_stereo(x, sr)
    if lag:
        x = rebuild_stereo(x, sr)
        rep["stereo_rebuilt"] = dict(shift_ms=round(lag / sr * 1000, 1), corr=round(r, 2))

    x = sig.sosfiltfilt(sig.butter(2, 25 / (sr / 2), btype="high", output="sos"), x, axis=0)
    x = x - x.mean(0)

    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    lp = sig.butter(4, 120 / (sr / 2), output="sos")
    ss = 20 * np.log10((np.std(sig.sosfilt(lp, side)) + 1e-12) / (np.std(sig.sosfilt(lp, mid)) + 1e-12))
    rep["sub_side_db"] = round(ss, 1)
    if ss > -18:
        x = mono_lows(x, sr); rep["mono_lows"] = True

    _, s = spectrum_oct(x, sr)
    ds = np.convolve(np.pad(house - s, 1, mode="edge"), np.ones(3) / 3, mode="valid") * 0.6
    ds -= np.average(ds, weights=(cent > 200) & (cent < 4000))   # no level change in the mids
    ds = np.clip(ds, -3.0, 3.0)                                  # caps go last
    ds[cent > 14000] = np.minimum(ds[cent > 14000], 1.5)         # don't invent air (lifts noise)
    ds[cent < 40] = np.minimum(ds[cent < 40], 1.0)               # don't inflate the subsonic
    rep["eq_db"] = {f"{int(c)}": round(float(g), 1) for c, g in zip(cent, ds) if abs(g) >= 0.5}
    x = apply_fir(x, fir_linear(cent, ds, sr))

    _, s2 = spectrum_oct(x, sr)
    k59 = (cent >= 5000) & (cent <= 9000)
    excess = float(np.mean(s2[k59] - house[k59]))
    b = apply_fir(x.mean(1, keepdims=True), sig.firwin(2047, [5000, 9000], pass_zero=False, fs=sr))[:, 0]
    crest = 20 * np.log10(np.percentile(np.abs(b), 99.9) / (np.std(b) + 1e-12))
    rep["sibilance_excess_db"] = round(excess, 1); rep["sibilance_crest_db"] = round(crest, 1)
    if excess > 0.5 or crest > 20.0:          # crest 15-19 dB is normal music; over 20, cutting S's
        x, gr = de_ess(x, sr, max(excess, 0.0) + max(crest - 20.0, 0.0) * 0.5)
        rep["de_ess_gr_db"] = round(gr, 1)

    plr0 = true_peak(x) - lufs(x, sr)
    rep["plr_before"] = round(plr0, 1)
    if plr0 > 10.0:
        x, gr = glue(x, sr)
        rep["glue_gr_db"] = round(gr, 1)

    z, L, tp, tgt = to_loudness(x, sr, target)
    _, s3 = spectrum_oct(z, sr)
    rep["after"] = dict(lufs=round(L, 2), tp=round(tp, 2), plr=round(tp - L, 1), target=tgt)
    rep["house_dist_before"] = round(float(np.sqrt(np.mean((s - house) ** 2))), 2)
    rep["house_dist_after"] = round(float(np.sqrt(np.mean((s3 - house) ** 2))), 2)

    out = os.path.join(outdir, f"{name} - MASTER.wav")
    sf.write(out, np.clip(dither24(z), -1, 1).astype(np.float32), sr, subtype="PCM_24")
    with open(os.path.join(outdir, f"{name} - report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    print("DONE house", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "curve":
        build_curve(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == "one":
        tgt = float(sys.argv[sys.argv.index("--lufs") + 1]) if "--lufs" in sys.argv else -9.0
        master_one(sys.argv[2], sys.argv[3], sys.argv[4], tgt)
    else:
        sys.exit(__doc__)
