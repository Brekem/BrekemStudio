"""BREKEM STUDIO - headless orchestrator.
Drives the proven engine scripts (prep, track_v2, noref, daw_song, stemmix, clean):
adaptive per-track parameter search + optional polish pass + consolidation to
MASTER / INSTRUMENTAL / ACAPELLA / APPLE DIGITAL MASTER + FLAC + MP3-320 + the
6-axis verdict against the user's own reference songs (or a no-reference master
when no references are set).

CLI:
  brekem_cli.py master   "<audio>"   "<outdir>" [--fast] [--sep MODEL] [--shifts N] [STYLE OPTS]
  brekem_cli.py batch    "<folder>"  "<outdir>" [--fast] [--sep MODEL] [--shifts N] [STYLE OPTS]
STYLE OPTS (every command): --styles cd,clarity,espacial,punch,warm,club,streaming,signature | all
  -> those master styles (+ COMPARE.html) in <outdir>/VARIANTS
  --no-dry-bass  keep the bass as separated (default: centred + dry)
  --no-guard     no band guard (default: every band stays inside the song's own range)
  --tune         natural pitch correction: each sung note moved to the key, vibrato kept
  --cpu          GPU edition: don't use the NVIDIA GPU (by default the AI separation and
                 vocal cleaning run on it when there is one)
  --exciter      harmonic exciter on the master: new overtones up top (air, sparkle) and
                 bass harmonics (the bass is heard on phones / earbuds)
  --beauty 0.5   beauty maximizer (0..1): harsh resonances pulled down only while they ring,
                 masked notes / harmonics lifted, the body between hits raised (see engine/beauty.py)
  --no-clean-voice  keep the vocal as recorded (default: only the voice - headphone leak, mains hum,
                 mouth clicks and the gaps between phrases removed, see engine/cleantake.py)
  brekem_cli.py stemmix  "<stemdir>" "<voxfile>" "<outdir>" [--vox -3.0]
  brekem_cli.py distribute "<audio|folder>" "<outdir>" [--lufs -9.5] [--no-split] [--clean] [--sep MODEL]
  brekem_cli.py styles "<audio|folder>" "<outdir>" --styles clarity,punch [--tune]   (only those, any audio)
  brekem_cli.py house "<folder>" "<outdir>" [--lufs -9] [--curve house_curve.npz]
                 whole-mix master toward the artist's own sound (engine/house.py), no separation
MODEL (stem separation): htdemucs_ft (default, 4 stems, best) | htdemucs_6s (6 stems) | htdemucs (fast)
"""
import os, re, sys, glob, shutil, argparse, threading
import brekem_env as E

AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".ogg", ".wma")
DELTA_RE = re.compile(
    r"vs MEAN refs:\s+low ([+-][\d.]+)\s+pres ([+-][\d.]+)\s+air ([+-][\d.]+)\s+I ([+-][\d.]+)\s+corr ([+-][\d.]+)")
OKN_RE = re.compile(r"(\d+)/6 axes")
AX_LBL = {"low": "low  +-1.5 dB", "pres": "pres +-1.5 dB", "air": "air  +-1.5 dB", "stereo": "stereo in range"}
DELIV = ("MASTER", "INSTRUMENTAL", "ACAPELLA", "APPLE DIGITAL MASTER")
SEP_MODELS = ("htdemucs_ft", "htdemucs_6s", "htdemucs")
SEP_DEFAULT = "htdemucs_ft"
STYLE_IDS = ("cd", "clarity", "espacial", "punch", "warm", "club", "streaming", "signature")


def _opts(dry, guard, tune=False, exciter=False, beauty=0.0, cleanvox=True):
    """dry-bass / band-guard / natural-tuning / exciter / beauty (amount 0..1, 0 = off) / clean-voice switches, read by the engine scripts (env is inherited)."""
    os.environ["BREKEM_DRY_BASS"] = "1" if dry else "0"
    os.environ["BREKEM_GUARD"] = "1" if guard else "0"
    os.environ["BREKEM_TUNE"] = "1" if tune else "0"
    os.environ["BREKEM_EXCITER"] = "1" if exciter else "0"
    os.environ["BREKEM_CLEANVOX"] = "1" if cleanvox else "0"
    os.environ["BREKEM_BEAUTY"] = f"{max(0.0, min(1.0, float(beauty or 0))):.2f}"


_GPU_SAID = []


def _gpu(log):
    """find the NVIDIA GPU once (every engine inherits the choice) and say what runs where."""
    line = E.gpu_line()
    if not _GPU_SAID:
        _GPU_SAID.append(1); log(line)


def _style_list(styles):
    if styles is True:
        return list(STYLE_IDS)
    return [s for s in (styles or []) if s in STYLE_IDS]


def _safe_tag(path):
    b = os.path.splitext(os.path.basename(path))[0]
    b = re.sub(r"\s*master$", "", b, flags=re.I)
    b = re.sub(r"[^A-Za-z0-9 _.\-]", "", b).strip().replace(" ", "_")
    return (b or "track")[:60]


def _parse(out):
    okm = OKN_RE.search(out); dm = DELTA_RE.search(out)
    ok = int(okm.group(1)) if okm else -1
    verd = {}
    for ax, lbl in AX_LBL.items():
        m = re.search(r"\[(OK |XX )\] " + re.escape(lbl), out)
        verd[ax] = (m.group(1).strip() == "OK") if m else None
    d = {}
    if dm:
        d = dict(low=float(dm.group(1)), pres=float(dm.group(2)), air=float(dm.group(3)),
                 I=float(dm.group(4)), corr=float(dm.group(5)))
    return ok, d, verd


# how far the search may push each tone setting (dB): low shelf, air shelf, presence.
# NORMAL is the search as it always was. A song that hits an edge there and still misses
# that axis used to stop at 5/6 ("no new params"); only then the search goes on with WIDE
# edges (and extra attempts - cheap now that the heavy part is reused). So every song that
# reached 6/6 before follows exactly the same path and gets exactly the same master.
LIMITS_NORMAL = dict(low=(-6.0, 6.0), air=(-8.0, 2.0), pres=(-6.0, 3.0))
LIMITS_WIDE = dict(low=(-9.0, 9.0), air=(-14.0, 2.0), pres=(-9.0, 3.0))
EXTRA_ATTEMPTS = 6


def _next_params(sh, air, nar, pr, wd, d, verd, lim=LIMITS_NORMAL):
    if verd.get("low") is False and "low" in d:
        sh = max(lim["low"][0], min(lim["low"][1], sh - 1.9 * d["low"]))
    if verd.get("air") is False and "air" in d:
        air = max(lim["air"][0], min(lim["air"][1], air - 2.0 * d["air"]))
    if verd.get("pres") is False and "pres" in d:
        pr = max(lim["pres"][0], min(lim["pres"][1], pr - 1.7 * d["pres"]))
    if verd.get("stereo") is False:
        c = d.get("corr", 0.0)
        if c >= 0.025:
            wd = 1.16 if wd == 0.0 else min(1.5, wd + 0.08)
        else:
            nar = 0.78 if nar == 0.0 else min(0.86, nar + 0.03)
    return round(sh, 2), round(air, 2), round(nar, 2), round(pr, 2), round(wd, 2)


def _tonal(d):
    return sum(abs(d.get(k, 9)) for k in ("low", "pres", "air")) if d else 99.0


def _cleanup_keep():
    for d in glob.glob(os.path.join(E.WORK, "keep_*")):
        shutil.rmtree(d, ignore_errors=True)


def _snapshot(stage):
    snap = {}
    keep = os.path.join(E.WORK, "keep_" + os.path.basename(stage) + f"_{id(stage)}")
    os.makedirs(keep, exist_ok=True)
    for k in DELIV:
        s = os.path.join(stage, k + ".wav")
        if os.path.exists(s):
            d = os.path.join(keep, k + ".wav")
            shutil.copy2(s, d)
            snap[k] = d
    return snap


def _refine(par, d, lim=LIMITS_NORMAL):
    sh, air, nar, pr, wd = par
    picks = sorted((abs(d[a]), a) for a in ("low", "pres", "air") if a in d and abs(d[a]) >= 1.2)
    if not picks:
        return None
    ax = picks[-1][1]
    if ax == "low":
        sh = max(lim["low"][0], min(lim["low"][1], sh - 1.4 * d["low"]))
    elif ax == "air":
        air = max(lim["air"][0], min(lim["air"][1], air - 1.5 * d["air"]))
    else:
        pr = max(lim["pres"][0], min(lim["pres"][1], pr - 1.4 * d["pres"]))
    return round(sh, 2), round(air, 2), round(pr, 2)


def _prep(audio, tag, sep, shifts, log, env=None):
    """separate into all the stems the model gives (cached per song + model)."""
    return E.run_engine("prep.py", [os.path.abspath(audio), tag, sep or SEP_DEFAULT, str(max(1, int(shifts)))],
                        on_line=lambda s: log("  " + s), env=env)


def _variants(tag, outdir, log, styles=True):
    """the song in the picked master styles + COMPARE.html (see engine/variants.py)."""
    ids = _style_list(styles)
    if not ids:
        return None
    vd = os.path.join(os.path.abspath(outdir), "VARIANTS")
    log(f"--- master styles: {', '.join(ids)}")
    rc = E.run_engine("variants.py", [tag, vd, ",".join(ids)], on_line=lambda s: log("  " + s))
    if rc != 0:
        log("!! variants failed")
    return vd


def _encode_extras(folder, log):
    import subprocess
    ff = E.FFMPEG
    cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    ps = []        # all four encodes at once (one core each); each file gets its real name only
    for kind in ("MASTER", "APPLE DIGITAL MASTER"):        # once complete (_done_master trusts that)
        src = os.path.join(folder, kind + ".wav")
        if not os.path.exists(src):
            continue
        base = os.path.join(folder, kind)
        for ext, codec in ((".flac", ["-c:a", "flac", "-compression_level", "8", "-f", "flac"]),
                           (".mp3", ["-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3", "-f", "mp3"])):
            part = base + ext + ".part"
            ps.append((part, base + ext, subprocess.Popen([ff, "-v", "error", "-y", "-i", src] + codec + [part],
                                                          creationflags=cf)))
    for part, final, p in ps:
        if p.wait() == 0 and os.path.exists(part):
            os.replace(part, final)
        else:
            try: os.remove(part)
            except OSError: pass
    log("  + FLAC/MP3 (MASTER, APPLE DIGITAL MASTER)")


# ------------------------------------------------------------------ master (ref)
def _master_noref(audio, outdir, log, sep=None, shifts=1, variants=None):
    tag = _safe_tag(audio)
    log(f"=== {os.path.basename(audio)}  (no references -> self master)")
    rc = _prep(audio, tag, sep, shifts, log)
    if rc != 0:
        log("!! Separation failed."); return {"ok": -1, "reason": "prep-failed"}
    os.makedirs(outdir, exist_ok=True)
    stage = os.path.join(E.WORK, "nrstage_" + tag)
    shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage, exist_ok=True)
    out = []
    rc = E.run_engine("noref.py", [tag + " master.wav", stage, ""],
                      on_line=lambda s: (out.append(s), log("  " + s)))
    m = re.search(r"(\d+)/4 absolute targets met", "\n".join(out))
    score = int(m.group(1)) if m else -1
    for k in DELIV:
        s = os.path.join(stage, k + ".wav")
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(outdir, k + ".wav"))
    _encode_extras(outdir, log)
    shutil.rmtree(stage, ignore_errors=True)
    if variants:
        _variants(tag, outdir, log, variants)
    log(f"=> DONE {os.path.basename(audio)}  {score}/4 targets  -> {outdir}")
    return {"ok": score, "mode": "noref", "outdir": outdir}


def master_one(audio, outdir, care=True, log=print, sep=None, shifts=1, variants=None,
               dry=True, guard=True, tune=False, exciter=False, beauty=0.0, cleanvox=True, on_crash=None):
    """variants: list of style ids (or True = all) -> <outdir>/VARIANTS.
    on_crash: called before the one retry when the engine crashes (batch: wait for the
    next song's separation, so the retry has the memory to itself)."""
    E.apply_env()
    _gpu(log)
    _opts(dry, guard, tune, exciter, beauty, cleanvox)
    if not E.have_refs():
        return _master_noref(audio, outdir, log, sep, shifts, variants)
    tag = _safe_tag(audio)
    log(f"=== {os.path.basename(audio)}  (tag={tag})")
    rc = _prep(audio, tag, sep, shifts, log)
    if rc != 0:
        log("!! Separation failed."); return {"ok": -1, "reason": "prep-failed"}

    name = tag + " master.wav"
    os.makedirs(outdir, exist_ok=True)
    stage = os.path.join(E.WORK, "stage_" + tag)
    # what every attempt computes the same (vocal chain, beat, matchering...) is kept here by
    # attempt 1 and reused by the others - fresh for each song and each set of options
    cache = os.path.join(E.WORK, "tvcache_" + tag)
    shutil.rmtree(cache, ignore_errors=True)
    os.environ["BREKEM_TV_CACHE"] = cache
    try:
        return _master_attempts(audio, outdir, care, log, variants, tag, name, stage, on_crash)
    finally:
        os.environ.pop("BREKEM_TV_CACHE", None)
        shutil.rmtree(cache, ignore_errors=True)


def _master_attempts(audio, outdir, care, log, variants, tag, name, stage, on_crash=None):
    attempts = 6 if care else 3
    sh, air, nar, pr, wd = 1.5, 0.0, 0.0, 0.0, 0.0
    best = None
    crashes = 0
    seen = set()
    lim, i = LIMITS_NORMAL, 0

    def widen(why):
        nonlocal lim, attempts
        lim, attempts = LIMITS_WIDE, attempts + EXTRA_ATTEMPTS
        log(f"  {why} -> going on with a wider tone range (up to {attempts} attempts)")

    while i < attempts:
        i += 1
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage, exist_ok=True)
        out = []
        rc = E.run_engine("track_v2.py",
                          [name, stage, "", f"{sh:.2f}", f"{air:.2f}", f"{nar:.2f}", f"{pr:.2f}", f"{wd:.2f}"],
                          on_line=lambda s: (out.append(s), log("  " + s)))
        ok, d, verd = _parse("\n".join(out))
        have4 = all(os.path.exists(os.path.join(stage, k + ".wav")) for k in DELIV)
        if rc != 0 and not have4:
            # the engine crashed (out of memory, ...): that says nothing about the tone, so
            # don't search tones - free what we can and run the same settings once more
            crashes += 1
            if crashes > 1:
                log("  !! the engine failed twice on this song - stopping it here"); break
            log("  !! the engine stopped with an error (see above) - retrying the same settings once"
                + (" after the next song's separation finishes (frees memory)" if on_crash else ""))
            if on_crash:
                on_crash()
            i -= 1
            continue
        log(f"  attempt {i}: {ok}/6  tonal={_tonal(d):.1f}  params=({sh},{air},{nar},{pr},{wd})")
        if best is None or ok > best[0] or (ok == best[0] and _tonal(d) < _tonal(best[3])):
            best = (ok, (sh, air, nar, pr, wd), _snapshot(stage), d)
        if ok >= 6 and have4:
            break
        seen.add((sh, air, nar, pr, wd))
        nxt = _next_params(sh, air, nar, pr, wd, d, verd, lim)
        if nxt in seen and lim is LIMITS_NORMAL:
            widen("not 6/6 and stuck at the edge of the usual range")
            nxt = _next_params(sh, air, nar, pr, wd, d, verd, lim)
        if nxt in seen:
            log("  no new params -> stop"); break
        sh, air, nar, pr, wd = nxt
        if i == attempts and lim is LIMITS_NORMAL:
            widen("not 6/6 after the usual attempts")

    if best is None:                       # every run crashed: nothing to deliver for this song
        shutil.rmtree(stage, ignore_errors=True)
        log(f"=> FAILED {os.path.basename(audio)} - no master (see the error above); run it again "
            f"later - finished songs are skipped")
        return {"ok": -1, "reason": "engine-failed", "outdir": outdir}
    bok, bpar, bsnap, bd = best
    if care and bok >= 6 and _tonal(bd) >= 1.2:
        rp = _refine(bpar, bd, lim)
        if rp:
            sh2, air2, pr2 = rp
            shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage, exist_ok=True)
            out = []
            E.run_engine("track_v2.py",
                         [name, stage, "", f"{sh2:.2f}", f"{air2:.2f}", f"{bpar[2]:.2f}", f"{pr2:.2f}", f"{bpar[4]:.2f}"],
                         on_line=lambda s: (out.append(s), log("  " + s)))
            ok, d, _ = _parse("\n".join(out))
            have4 = all(os.path.exists(os.path.join(stage, k + ".wav")) for k in DELIV)
            if ok >= 6 and have4 and _tonal(d) < _tonal(bd):
                log("  polish accepted")
                best = (ok, (sh2, air2, bpar[2], pr2, bpar[4]), _snapshot(stage), d)

    bok, bpar, bsnap, bd = best
    for k in DELIV:
        s = bsnap.get(k)
        if s and os.path.exists(s):
            shutil.copy2(s, os.path.join(outdir, k + ".wav"))
    if not os.path.exists(os.path.join(outdir, "MASTER.wav")):
        log("!! ERROR: the reference master produced no MASTER.wav - see the engine error above")
    _encode_extras(outdir, log)
    shutil.rmtree(stage, ignore_errors=True)
    _cleanup_keep()
    if variants:
        _variants(tag, outdir, log, variants)
    log(f"=> DONE {os.path.basename(audio)}  {bok}/6  tonal {_tonal(bd):.1f}  -> {outdir}")
    return {"ok": bok, "tonal": _tonal(bd), "params": bpar, "outdir": outdir}


# ------------------------------------------------------------------ folders: resume + prefetch
def _song_dir(outroot, i, name):
    """the song's output folder: the one an earlier run made for it ("NN - name", whatever
    its number), else a new "NN - name"."""
    try:
        for d in sorted(os.listdir(outroot)):
            m = re.match(r"^\d+ - (.*)$", d)
            if m and m.group(1) == name and os.path.isdir(os.path.join(outroot, d)):
                return os.path.join(outroot, d)
    except OSError:
        pass
    return os.path.join(outroot, f"{i:02d} - {name}")


def _done_master(od, variants):
    """finished = both MP3s encoded (they only get their name once complete) + COMPARE.html,
    the styles' last file, when styles were asked. A song cut off half way is made again."""
    if not all(os.path.exists(os.path.join(od, k + ".mp3")) for k in ("MASTER", "APPLE DIGITAL MASTER")):
        return False
    return not _style_list(variants) or os.path.exists(os.path.join(od, "VARIANTS", "COMPARE.html"))


def _done_styles(od, variants, tune):
    need = (["VARIANTS/COMPARE.html"] if _style_list(variants) else []) + (["ACAPELLA TUNED.wav"] if tune else [])
    return all(os.path.exists(os.path.join(od, p)) for p in need)


def _folder_jobs(files, outroot, is_done, log):
    """[(file, its output folder)] still to make; songs already finished there are skipped
    (delete a song's folder to make it again)."""
    jobs, skip = [], []
    for i, f in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(f))[0]
        od = _song_dir(outroot, i, name)
        (skip if is_done(od) else jobs).append((f, od))
    for f, od in skip:
        log(f"  already done, skipped: {os.path.basename(od)}   (delete that folder to make it again)")
    if skip:
        log(f"  {len(skip)} already done, {len(jobs)} to go")
    return jobs


class _Prefetch:
    """separates the NEXT song's stems (Demucs, on the GPU) while this song is mastered on the
    CPU, so separation and mastering overlap instead of waiting for each other."""

    def __init__(self, sep, shifts, log):
        self.sep, self.shifts, self.log, self.th = sep, shifts, log, {}

    def start(self, audio):
        tag = _safe_tag(audio)
        if tag in self.th:
            return
        lg = lambda s: self.log(f"  [next: {tag}] " + s.strip())
        # GPU only: if the card is busy/full now, don't grind it on the CPU next to the master -
        # ready() separates it on the GPU once this song is done
        t = threading.Thread(target=lambda: _prep(audio, tag, self.sep, self.shifts, lg,
                                                  env={"BREKEM_SEP_GPU_ONLY": "1"}), daemon=True)
        t.start()
        self.th[tag] = t

    def settle(self):
        """wait for any separation running now (it stays cached for when its song comes)."""
        for t in list(self.th.values()):
            t.join()

    def ready(self, audio):
        """wait until this song's stems are cached (its own separation then is a cache hit)."""
        t = self.th.pop(_safe_tag(audio), None)
        if t:
            t.join()
        return _prep(audio, _safe_tag(audio), self.sep, self.shifts, lambda s: self.log("  " + s))


def batch(folder, outroot, care=True, log=print, sep=None, shifts=1, variants=None,
          dry=True, guard=True, tune=False, exciter=False, beauty=0.0, cleanvox=True):
    files = sorted({p for e in AUDIO_EXT for p in glob.glob(os.path.join(folder, "*" + e))})
    if not files:
        log("!! No audio in the folder."); return
    log(f"=== BATCH: {len(files)} songs ===")
    E.apply_env()
    _gpu(log)
    jobs = _folder_jobs(files, outroot, lambda od: _done_master(od, variants), log)
    pf = _Prefetch(sep, shifts, log)
    res = []
    for i, (f, od) in enumerate(jobs, 1):
        name = os.path.splitext(os.path.basename(f))[0]
        log(f"\n----- [{i}/{len(jobs)}] {name} -----")
        pf.ready(f)
        if i < len(jobs):
            pf.start(jobs[i][0])
        r = master_one(f, od, care=care, log=log, sep=sep, shifts=shifts, variants=variants,
                       dry=dry, guard=guard, tune=tune, exciter=exciter, beauty=beauty, cleanvox=cleanvox,
                       on_crash=pf.settle)
        res.append((name, r.get("ok", -1)))
    log("\n=== BATCH SUMMARY ===")
    for name, k in res:
        log(f"  {'FAILED' if k < 0 else f'{k}/6':6s}  {name}")
    failed = [name for name, k in res if k < 0]
    if failed:
        log(f"  {len(failed)} song(s) without a master: run the batch again on the same folders - "
            f"finished songs are skipped, only these are redone")


def _stem_styles(pm, voxfile, outdir, styles, log):
    """styles for the stems tab: stemmix.py's own groups become the stem cache."""
    if not _style_list(styles):
        return
    import numpy as np, soundfile as sf
    tag = "sm_" + _safe_tag(voxfile)
    sd = os.path.join(E.STEMS, tag)
    shutil.rmtree(sd, ignore_errors=True); os.makedirs(sd, exist_ok=True)
    vox, sr = sf.read(os.path.join(pm, "VOX_premix.wav"), dtype="float32", always_2d=True)
    sf.write(os.path.join(sd, "vocals.flac"), np.clip(vox, -1, 1), sr, subtype="PCM_24")
    sf.write(os.path.join(sd, "vocals_proc.wav"), vox, sr, subtype="FLOAT")   # already clean
    inst, _ = sf.read(os.path.join(pm, "INSTRUMENTAL_premix.wav"), dtype="float32", always_2d=True)
    sf.write(os.path.join(sd, "no_vocals.flac"), np.clip(inst, -1, 1), sr, subtype="PCM_24")
    for g in ("drums", "bass", "other"):
        p = os.path.join(pm, "groups", g + ".wav")
        if os.path.exists(p):
            a, _ = sf.read(p, dtype="float32", always_2d=True)
            sf.write(os.path.join(sd, g + ".flac"), np.clip(a, -1, 1), sr, subtype="PCM_24")
    _variants(tag, outdir, log, styles)


def stemmix(stemdir, voxfile, outdir, vox=-3.0, care=True, log=print, variants=None, dry=True, guard=True, tune=False, exciter=False, beauty=0.0, cleanvox=True):
    E.apply_env()
    _gpu(log)
    _opts(dry, guard, tune, exciter, beauty, cleanvox)
    os.makedirs(outdir, exist_ok=True)
    pm = os.path.join(E.WORK, "sm_" + _safe_tag(voxfile))
    os.makedirs(pm, exist_ok=True)
    log("=== MIX FROM STEMS ===")
    rc = E.run_engine("stemmix.py", [os.path.abspath(stemdir), os.path.abspath(voxfile), pm, f"{vox:.2f}"],
                      on_line=lambda s: log("  " + s))
    if rc != 0:
        log("!! stemmix failed."); return
    MIX = os.path.join(pm, "MIX_premix.wav")
    INST = os.path.join(pm, "INSTRUMENTAL_premix.wav")
    VOX = os.path.join(pm, "VOX_premix.wav")

    if not E.have_refs():
        log("  no references -> no-reference master of the mix")
        stage = os.path.join(E.WORK, "nds_stage")
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage, exist_ok=True)
        E.run_engine("noref_daw.py", [MIX, INST, VOX, stage], on_line=lambda s: log("  " + s))
        for k in DELIV:
            s = os.path.join(stage, k + ".wav")
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(outdir, k + ".wav"))
        _encode_extras(outdir, log)
        shutil.copy2(MIX, os.path.join(outdir, "mix premaster.wav"))
        shutil.rmtree(stage, ignore_errors=True)
        _stem_styles(pm, voxfile, outdir, variants, log)
        log(f"=> DONE mix (no-ref)  -> {outdir}")
        return

    sh, air, pr, corr_m, nar = 1.5, 0.0, 0.0, 0.80, 0.0
    best = None; seen = set()
    for i in range(1, (5 if care else 3) + 1):
        stage = os.path.join(E.WORK, f"dsstage_{i}")
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage, exist_ok=True)
        out = []
        E.run_engine("daw_song.py",
                     [MIX, INST, VOX, stage, f"{sh:.2f}", f"{air:.2f}", f"{pr:.2f}", f"{corr_m:.2f}", f"{nar:.2f}"],
                     on_line=lambda s: (out.append(s), log("  " + s)))
        ok, d, verd = _parse("\n".join(out))
        have4 = all(os.path.exists(os.path.join(stage, k + ".wav")) for k in DELIV)
        log(f"  attempt {i}: {ok}/6  tonal={_tonal(d):.1f}")
        if best is None or ok > best[0] or (ok == best[0] and _tonal(d) < _tonal(best[3])):
            best = (ok, (sh, air, pr, corr_m, nar), _snapshot(stage), d)
        if ok >= 6 and have4:
            break
        seen.add((sh, air, pr, corr_m, nar))
        sh, air, nar, pr, _wd = _next_params(sh, air, nar, pr, 0.0, d, verd)
        if (sh, air, pr, corr_m, nar) in seen:
            break
    bok, bpar, bsnap, bd = best
    for k in DELIV:
        s = bsnap.get(k)
        if s and os.path.exists(s):
            shutil.copy2(s, os.path.join(outdir, k + ".wav"))
    _encode_extras(outdir, log)
    shutil.copy2(MIX, os.path.join(outdir, "mix premaster.wav"))
    _cleanup_keep()
    _stem_styles(pm, voxfile, outdir, variants, log)
    log(f"=> DONE mix  {bok}/6  tonal {_tonal(bd):.1f}  -> {outdir}")


# ------------------------------------------------------------------ styles & tune only
def styles_only(path, outdir, variants=None, tune=False, dry=True, guard=True, sep=None, log=print, exciter=False, beauty=0.0, cleanvox=True):
    """Styles & Tune tab: any audio (file or folder) -> only the picked master styles
    and/or the tuned version (TUNED MIX + ACAPELLA TUNED). No MASTER/INSTRUMENTAL/APPLE."""
    E.apply_env()
    _gpu(log)
    _opts(dry, guard, tune, exciter, beauty, cleanvox)
    ids = _style_list(variants)
    if not ids and not tune:
        log("!! Mark at least one style or the pitch correction."); return
    if os.path.isdir(path):
        files = sorted({p for e in AUDIO_EXT for p in glob.glob(os.path.join(path, "*" + e))})
        if not files:
            log("!! No audio in the folder."); return
        jobs = _folder_jobs(files, outdir, lambda od: _done_styles(od, ids, tune), log)
    else:
        jobs = [(path, outdir)]
    pf = _Prefetch(sep, 1, log)
    for i, (f, od) in enumerate(jobs, 1):
        log(f"\n=== [{i}/{len(jobs)}] {os.path.basename(f)}  "
            f"({', '.join(ids) or 'no styles'}{' + pitch correction' if tune else ''})")
        tag = _safe_tag(f)
        rc = pf.ready(f)
        if i < len(jobs):
            pf.start(jobs[i][0])
        if rc != 0:
            log("!! Separation failed."); continue
        os.makedirs(od, exist_ok=True)
        if tune:
            E.run_engine("retune.py", [tag, os.path.abspath(od)], on_line=lambda s: log("  " + s))
        if ids:
            _variants(tag, od, log, ids)
        log(f"=> DONE -> {od}")


# ------------------------------------------------------------------ distribute
def _ebur(path):
    import subprocess
    r = subprocess.run([E.FFMPEG, "-hide_banner", "-nostats", "-i", path,
                        "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    s = r.stderr.split("Summary:")[-1]
    def g(k, u):
        m = re.search(k + r":\s*(-?[\d.]+)\s*" + u, s)
        return float(m.group(1)) if m else None
    return g("I", "LUFS"), g("LRA", "LU"), g("Peak", "dBFS")


# ffmpeg feature fallbacks, best first: alimiter delay compensation (ffmpeg >= 5.1) and the
# soxr resampler (not in every ffmpeg build). The first combination that works is kept.
_MODES = [(":latency=1", ":resampler=soxr:precision=28"), ("", ":resampler=soxr:precision=28"),
          (":latency=1", ""), ("", "")]
_MODE = [0]


def _limit(src, dst, gain_db, tp):
    """one static gain for the whole song -> 4x-oversampled lookahead limiter -> 48k
    limiter a hair under the target true-peak. No AGC anywhere."""
    import subprocess
    cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    while _MODE[0] < len(_MODES):
        lat, rs = _MODES[_MODE[0]]
        af = (f"volume={gain_db:.2f}dB,aresample=192000{rs},"
              f"alimiter=limit={10 ** ((tp - 0.5) / 20.0):.4f}:level=0:asc=1{lat},"
              f"aresample=48000{rs},"
              f"alimiter=limit={10 ** ((tp - 0.3) / 20.0):.4f}:level=0{lat}")
        r = subprocess.run([E.FFMPEG, "-v", "error", "-y", "-i", src, "-af", af,
                            "-ar", "48000", "-c:a", "pcm_s24le", dst], creationflags=cf)
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 44:
            return True
        _MODE[0] += 1
    _MODE[0] = len(_MODES) - 1
    return False


def _fade_tail(path, ms=15.0):
    """a song that stops on a non-zero sample clicks; fade the last few ms to zero."""
    try:
        import numpy as np, soundfile as sf
        y, s = sf.read(path, dtype="float64", always_2d=True)
        k = min(len(y), int(ms / 1000 * s))
        if k < 2 or np.max(np.abs(y[-k:])) < 1e-4:
            return
        y[-k:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k)))[:, None]
        sf.write(path, y, s, subtype="PCM_24")
    except Exception:
        pass


def _regulate(src, dst_dir, kind, target_lufs, tp, log):
    """static gain + true-peak limit -> <kind> {48k24,44k16}.wav + <kind>.mp3
    (ffmpeg's loudnorm was used here before: for loud targets it can never stay in
    'linear' mode, falls back to its dynamic AGC and pumps - the level goes down and
    up, worst on quiet endings. A single gain, re-measured, can't do that.)"""
    import subprocess
    cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    w48 = os.path.join(dst_dir, f"{kind} 48k24.wav")
    w44 = os.path.join(dst_dir, f"{kind} 44k16.wav")
    mp3 = os.path.join(dst_dir, f"{kind}.mp3")
    i0 = _ebur(src)[0]
    gain = target_lufs - (i0 if i0 is not None else -14.0)
    for _ in range(3):                      # the limiter eats some gain: re-aim from the source
        gain = max(-20.0, min(20.0, gain))
        if not _limit(src, w48, gain, tp):
            log(f"  !! {kind}: ffmpeg failed"); return None, None, None
        i1 = _ebur(w48)[0]
        if i1 is None or abs(i1 - target_lufs) <= 0.3:
            break
        gain += target_lufs - i1
    _fade_tail(w48)
    subprocess.run([E.FFMPEG, "-v", "error", "-y", "-i", w48,
                    "-af", f"aresample=44100{_MODES[_MODE[0]][1]}:dither_method=triangular_hp",
                    "-c:a", "pcm_s16le", w44], creationflags=cf)
    subprocess.run([E.FFMPEG, "-v", "error", "-y", "-i", w48,
                    "-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3", mp3],
                   creationflags=cf)
    i1, lra1, tp1 = _ebur(w48)
    log(f"  {kind:12} -> {i1:.1f} LUFS  TP {tp1:.1f} dBTP" if i1 is not None else f"  {kind}: done")
    return i1, lra1, tp1


def distribute(audio, outdir, target_lufs=-9.5, tp=-1.0, split=True, clean=False, log=print,
               sep=None, variants=None, dry=True, guard=True, tune=False, exciter=False, beauty=0.0, cleanvox=True):
    """Make a finished audio distribution-ready: one static gain to the target loudness
    + true-peak limit. Outputs MASTER (and, when split=True, INSTRUMENTAL + ACAPELLA via Demucs),
    each as WAV 48k/24 + WAV 44.1k/16 + MP3 320. clean=True runs an AI clean pass
    (denoise/dereverb + de-breath + de-plosive on the vocal) before regulating.
    No references, no tonal re-balancing. guard=True keeps each band's peaks inside the
    file's own range before the limiter; variants -> the picked master styles too."""
    E.apply_env()
    _gpu(log)
    _opts(dry, guard, tune, exciter, beauty, cleanvox)
    os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(audio))[0]
    i0, lra0, tp0 = _ebur(audio)
    log(f"=== {'AI CLEAN + ' if clean else ''}DISTRIBUTE: {name} ===")
    log(f"  input: {i0:.1f} LUFS  peak {tp0:.1f} dBFS  LRA {lra0:.1f}" if i0 is not None
        else "  input: not measurable")

    master_src = audio
    vc = ic = None
    tag = _safe_tag(audio)
    if tune and not clean and not _style_list(variants):
        log("  (pitch correction needs the vocal on its own: tick AI Clean or a master style)")
    if split or clean or _style_list(variants):
        log("  separating (Demucs)... this takes a few minutes")
        rc = _prep(audio, tag, sep, 1, log)
        vc = os.path.join(E.STEMS, tag, "vocals.flac")
        ic = os.path.join(E.STEMS, tag, "no_vocals.flac")
        if rc != 0 or not (os.path.exists(vc) and os.path.exists(ic)):
            log("  !! separation failed; MASTER only, no clean")
            vc = ic = None
        elif clean:
            log("  AI clean on the vocal...")
            E.run_engine("clean.py", [tag], on_line=lambda s: log("  " + s))
            mc = os.path.join(E.STEMS, tag, "mix_clean.wav")
            vcl = os.path.join(E.STEMS, tag, "vocals_clean.flac")
            if os.path.exists(mc):
                master_src = mc
            if os.path.exists(vcl):
                vc = vcl

    def _g(src, kind):
        if not guard and not ((exciter or beauty) and kind != "ACAPELLA"):
            return src
        dst = os.path.join(E.WORK, f"guard_{tag}_{kind}.wav")
        rc = E.run_engine("guard.py", [os.path.abspath(src), dst, kind], on_line=lambda s: log(f"  {kind}: " + s))
        return dst if rc == 0 and os.path.exists(dst) else src

    res = {"MASTER": _regulate(_g(master_src, "MASTER"), outdir, "MASTER", target_lufs, tp, log)}
    if split and vc and ic:
        res["INSTRUMENTAL"] = _regulate(_g(ic, "INSTRUMENTAL"), outdir, "INSTRUMENTAL", target_lufs, tp, log)
        res["ACAPELLA"] = _regulate(_g(vc, "ACAPELLA"), outdir, "ACAPELLA", target_lufs, tp, log)
    for k in ("MASTER", "INSTRUMENTAL", "ACAPELLA"):
        try: os.remove(os.path.join(E.WORK, f"guard_{tag}_{k}.wav"))
        except OSError: pass
    if vc and ic:
        _variants(tag, outdir, log, variants)

    with open(os.path.join(outdir, "_INFO.txt"), "w", encoding="utf-8") as f:
        f.write(f"{name}\ninput: {i0} LUFS / peak {tp0} dBFS / LRA {lra0}\n"
                f"target: {target_lufs} LUFS, true-peak <= {tp} dBTP\n"
                f"AI clean: {'yes' if clean else 'no'}   band guard: {'yes' if guard else 'no'}   "
                f"exciter: {'yes' if exciter else 'no'}   "
                f"beauty maximizer: {f'{beauty:.0%}' if beauty else 'no'}   "
                f"clean voice: {'yes' if cleanvox else 'no'}\n\n")
        for k, v in res.items():
            f.write(f"{k}: {v[0]} LUFS / TP {v[2]} dBTP / LRA {v[1]}\n")
        f.write("\nper track: WAV 48k/24, WAV 44.1k/16, MP3 320\n")
    log(f"=> DONE -> {outdir}")
    return {"in_lufs": i0, "outdir": outdir, "tracks": list(res)}


def distribute_batch(folder, outroot, target_lufs=-9.5, tp=-1.0, split=True, clean=False, log=print,
                     sep=None, variants=None, dry=True, guard=True, tune=False, exciter=False, beauty=0.0, cleanvox=True):
    files = sorted({p for e in AUDIO_EXT for p in glob.glob(os.path.join(folder, "*" + e))})
    if not files:
        log("!! No audio in the folder."); return
    log(f"=== {'AI CLEAN + ' if clean else ''}DISTRIBUTE BATCH: {len(files)} files ===")
    E.apply_env()
    _gpu(log)
    # _INFO.txt is the last file distribute() writes
    jobs = _folder_jobs(files, outroot, lambda od: os.path.exists(os.path.join(od, "_INFO.txt")), log)
    pf = _Prefetch(sep, 1, log) if (split or clean or _style_list(variants)) else None
    for i, (f, od) in enumerate(jobs, 1):
        name = os.path.splitext(os.path.basename(f))[0]
        log(f"\n--- [{i}/{len(jobs)}] {name} ---")
        if pf:
            pf.ready(f)
            if i < len(jobs):
                pf.start(jobs[i][0])
        distribute(f, od, target_lufs=target_lufs, tp=tp, split=split, clean=clean, log=log, sep=sep,
                   variants=variants, dry=dry, guard=guard, tune=tune, exciter=exciter, beauty=beauty, cleanvox=cleanvox)


# ------------------------------------------------------------------ house master
_HOUSE_PAGE = """<!doctype html><meta charset=utf-8><title>BREKEM STUDIO - House master</title>
<style>body{font:15px system-ui;background:#111;color:#ddd;max-width:900px;margin:30px auto}
.c{padding:10px 12px;border-bottom:1px solid #333}.n{font-weight:600;font-size:16px}.i{color:#999;font-size:13px;margin:3px 0 6px}
button{background:#222;color:#ddd;border:1px solid #444;padding:5px 12px;margin-right:6px;border-radius:4px;cursor:pointer}
button.on{background:#c8a24a;color:#111;border-color:#c8a24a}</style>
<h2>Original vs Master</h2><p>The original plays at the master's loudness: what sounds different is the sound, not the level.
Press play and switch: it stays on the same second.</p><div id=l></div>
<script>const D=__JS__;const a=new Audio();let cur=null,which=null;
function play(i,w){const d=D[i];const t=(cur===i)?a.currentTime:0;a.src=encodeURI(w=='o'?d.o:d.m);a.currentTime=t;a.play();cur=i;which=w;draw()}
function stop(){a.pause();cur=null;draw()}
function draw(){document.getElementById('l').innerHTML=D.map((d,i)=>`<div class=c><div class=n>${d.n}</div><div class=i>${d.i}</div>
<button class="${cur===i&&which=='o'?'on':''}" onclick="play(${i},'o')">Original</button>
<button class="${cur===i&&which=='m'?'on':''}" onclick="play(${i},'m')">Master</button>
<button onclick="stop()">Stop</button></div>`).join('')}draw();</script>"""


def house(folder, outdir, target_lufs=-9.0, curve=None, log=print):
    """House master: every song of a catalogue mastered as a whole mix (no separation) toward
    the artist's own sound (median curve of the catalogue, or a saved --curve). Writes
    <name> - MASTER.wav (24-bit), MP3/<name>.mp3, report json and COMPARE.html."""
    import json, subprocess
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".wav", ".flac", ".aif", ".aiff"))]
    if not files:
        log(f"!! no WAV/FLAC/AIFF in {folder}"); return
    for sub in ("", "MP3", "_compare"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    if not curve:
        curve = os.path.join(outdir, "house_curve.npz")
        if not os.path.exists(curve):
            log(f"House curve from {len(files)} songs ...")
            if E.run_engine("house.py", ["curve", folder, curve], on_line=log) != 0:
                log("!! house curve failed"); return
    ff = E.FFMPEG; cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    rows = []
    for i, fn in enumerate(files, 1):
        name = os.path.splitext(fn)[0].replace(".wav", "").strip(" .")
        wav = os.path.join(outdir, f"{name} - MASTER.wav")
        rpt = os.path.join(outdir, f"{name} - report.json")
        if not (os.path.exists(wav) and os.path.exists(rpt)):
            log(f"[{i}/{len(files)}] {name}")
            if E.run_engine("house.py", ["one", os.path.join(folder, fn), outdir, curve, "--lufs", target_lufs],
                            on_line=lambda m: m.startswith("{") or log("  " + m)) != 0:
                log(f"  !! {name} failed"); continue
        r = json.load(open(rpt, encoding="utf-8"))
        mp3 = os.path.join(outdir, "MP3", f"{name}.mp3")
        if not os.path.exists(mp3):
            subprocess.run([ff, "-v", "error", "-y", "-i", wav, "-c:a", "libmp3lame", "-b:a", "320k",
                            "-id3v2_version", "3", mp3], creationflags=cf)
        org = os.path.join(outdir, "_compare", f"{name} - original.mp3")
        if not os.path.exists(org):       # original at the master's loudness, peaks kept safe
            g = r["after"]["lufs"] - r["before"]["lufs"]
            subprocess.run([ff, "-v", "error", "-y", "-i", os.path.join(folder, fn), "-af",
                            f"volume={g:.2f}dB,alimiter=limit=0.89:level=false", "-c:a", "libmp3lame",
                            "-b:a", "320k", org], creationflags=cf)
        info = (f'{r["before"]["lufs"]:.1f} &rarr; {r["after"]["lufs"]:.1f} LUFS, true peak '
                f'{r["before"]["tp"]:+.1f} &rarr; {r["after"]["tp"]:+.1f} dBTP'
                + (" &middot; stereo rebuilt" if "stereo_rebuilt" in r else "")
                + (" &middot; mono lows" if r.get("mono_lows") else "")
                + (f' &middot; de-esser {r["de_ess_gr_db"]} dB' if "de_ess_gr_db" in r else ""))
        rows.append({"n": name, "o": f"_compare/{name} - original.mp3", "m": f"MP3/{name}.mp3", "i": info})
        log(f"  {r['after']['lufs']:.1f} LUFS  TP {r['after']['tp']:+.1f}  house {r['house_dist_before']:.1f} -> {r['house_dist_after']:.1f} dB")
    with open(os.path.join(outdir, "COMPARE.html"), "w", encoding="utf-8") as fh:
        fh.write(_HOUSE_PAGE.replace("__JS__", json.dumps(rows, ensure_ascii=False)))
    log(f"=> {len(rows)}/{len(files)} songs in {outdir}  (open COMPARE.html)")


def _video_cli(ns):
    import brekem_cam as V
    import brekem_rec as R
    E.apply_env()
    takes = ns.takes or V.filmed_takes(R.takes_dir(ns.beat))
    if not takes:
        sys.exit("no filmed takes")
    song = ns.audio
    if not song:
        song = os.path.splitext(ns.out)[0] + " premix.wav"
        V.quick_mix(ns.beat, takes, song)
    if not V.make_video(song, takes, ns.out, beat=ns.beat):
        sys.exit(1)


def _cli():
    ap = argparse.ArgumentParser(prog="brekem_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("master"); a.add_argument("audio"); a.add_argument("outdir"); a.add_argument("--fast", action="store_true")
    b = sub.add_parser("batch"); b.add_argument("folder"); b.add_argument("outdir"); b.add_argument("--fast", action="store_true")
    for p in (a, b):
        p.add_argument("--sep", choices=SEP_MODELS, default=SEP_DEFAULT)
        p.add_argument("--shifts", type=int, default=1)
    c = sub.add_parser("stemmix"); c.add_argument("stemdir"); c.add_argument("voxfile"); c.add_argument("outdir"); c.add_argument("--vox", type=float, default=-3.0)
    d = sub.add_parser("distribute"); d.add_argument("path"); d.add_argument("outdir")
    e = sub.add_parser("styles"); e.add_argument("path"); e.add_argument("outdir")
    e.add_argument("--sep", choices=SEP_MODELS, default=SEP_DEFAULT)
    for p in (a, b, c, d, e):
        p.add_argument("--styles", default="", help="comma list of " + ",".join(STYLE_IDS) + " or 'all'")
        p.add_argument("--no-dry-bass", action="store_true"); p.add_argument("--no-guard", action="store_true")
        p.add_argument("--tune", action="store_true", help="natural pitch correction of the vocal")
        p.add_argument("--exciter", action="store_true", help="harmonic exciter on the master")
        p.add_argument("--beauty", type=float, default=0.0, metavar="AMOUNT",
                       help="beauty maximizer 0..1 (e.g. 0.5): tame harsh, lift masked tones")
        p.add_argument("--no-clean-voice", action="store_true",
                       help="keep hum / mouth clicks / headphone leak / gaps in the vocal")
        p.add_argument("--cpu", action="store_true", help="don't use the NVIDIA GPU (GPU edition)")
    d.add_argument("--lufs", type=float, default=-9.5); d.add_argument("--tp", type=float, default=-1.0)
    d.add_argument("--no-split", action="store_true"); d.add_argument("--clean", action="store_true")
    d.add_argument("--sep", choices=SEP_MODELS, default=SEP_DEFAULT)
    h = sub.add_parser("house", help="master a catalogue toward its own sound (no separation)")
    h.add_argument("folder"); h.add_argument("outdir")
    h.add_argument("--lufs", type=float, default=-9.0)
    h.add_argument("--curve", default=None, help="saved house_curve.npz (default: built from the folder)")
    v = sub.add_parser("video", help="cut VIDEO.mp4 from the filmed takes of the Record tab")
    v.add_argument("beat"); v.add_argument("out", help="the .mp4 to write")
    v.add_argument("--audio", default=None, help="the song (e.g. MASTER.wav); default: beat + the takes")
    v.add_argument("--takes", nargs="*", default=None, help="filmed takes (default: every filmed take of the beat)")
    ns = ap.parse_args()
    if ns.cmd == "video":
        _video_cli(ns)
        return
    if ns.cmd == "house":
        house(ns.folder, ns.outdir, target_lufs=ns.lufs, curve=ns.curve)
        return
    if ns.cpu:
        os.environ["BREKEM_GPU"] = "0"
    st = True if ns.styles.strip().lower() == "all" else [x.strip() for x in ns.styles.split(",") if x.strip()]
    kw = dict(variants=st, dry=not ns.no_dry_bass, guard=not ns.no_guard, tune=ns.tune, exciter=ns.exciter, beauty=ns.beauty,
              cleanvox=not ns.no_clean_voice)
    if ns.cmd == "master":
        master_one(ns.audio, ns.outdir, care=not ns.fast, sep=ns.sep, shifts=ns.shifts, **kw)
    elif ns.cmd == "batch":
        batch(ns.folder, ns.outdir, care=not ns.fast, sep=ns.sep, shifts=ns.shifts, **kw)
    elif ns.cmd == "stemmix":
        stemmix(ns.stemdir, ns.voxfile, ns.outdir, vox=ns.vox, **kw)
    elif ns.cmd == "styles":
        styles_only(ns.path, ns.outdir, sep=ns.sep, **kw)
    elif ns.cmd == "distribute":
        sp = not ns.no_split
        fn = distribute_batch if os.path.isdir(ns.path) else distribute
        fn(ns.path, ns.outdir, target_lufs=ns.lufs, tp=ns.tp, split=sp, clean=ns.clean, sep=ns.sep, **kw)


if __name__ == "__main__":
    _cli()
