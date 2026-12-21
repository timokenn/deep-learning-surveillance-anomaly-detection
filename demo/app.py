"""Split-screen Gradio demo: baseline (System A) vs staged detector (System C).

Required path: upload a new .mp4. The app decodes it, cuts 16-frame clips, runs the frozen OpenCLIP
encoder and the trained temporal model, then post-processes the scores. Precomputed test videos are
an optional shortcut for fast demos.

* Left panel: video, baseline score and per-second label.
* Right panel: video, four-state timeline (Normal green, Early Suspicion amber, Uncertain Anomaly
  gray, Confirmed red) with text labels, and clickable Onset and Verdict markers that seek the video.
* Description card: class, score, closest matching description and closest normal alternative
  (CLIP text matches, not reasons for the decision).
* Sensitivity: presets tuned on validation. Changing it reruns only the state machine. The false
  alarm rate shown was measured on validation normal videos.

Usage (Colab):
    python -m demo.app --config <runs>/selected/config.yaml --share
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np

from evaluation.timeline import STATE_COLORS, per_second, state_color
from inference.systems import run_system
from models.staged_detector import TEXT_MATCH_NOTE, PromptBank, contrast, confirmed_windows
from utils.config import REPO_ROOT, add_config_args, config_from_args
from utils.constants import ANOMALY_CLASSES, SCORE_DISCLAIMER, STATE_SUSPICION, STATE_UNCERTAIN
from utils.io import read_json

CSS = """
.gradio-container {max-width: 1400px !important}
.panel {background:#14161a;border:1px solid #2a2d33;border-radius:10px;padding:12px;color:#e6e6e6}
.panel h3 {margin:0 0 8px 0;font-size:16px}
.panel video {width:100%;border-radius:6px;background:#000}
.now {font-size:15px;margin:6px 0;font-weight:600}
.legend span {display:inline-block;margin-right:12px;font-size:12px}
.legend i {display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:middle;border-radius:2px}
.markers button {background:#262a31;color:#fff;border:1px solid #444;border-radius:6px;padding:4px 10px;
                 margin:4px 6px 0 0;cursor:pointer;font-size:13px}
.markers button:hover {background:#333944}
.card {background:#1b1e24;border-left:4px solid #c62828;border-radius:8px;padding:12px;color:#e6e6e6}
.card .muted, .panel .muted {color:#9aa0a6;font-size:12px}
.chartwrap {display:flex;gap:6px;margin-top:6px}
.axis {display:flex;flex-direction:column;justify-content:space-between;font-size:11px;color:#9aa0a6;
       height:140px;text-align:right;min-width:34px}
.chartcol {flex:1;min-width:0}
.chart {width:100%;height:140px;background:#0e1013;border-radius:4px;display:block}
.strip {position:relative;height:24px;margin-top:4px;background:#0e1013;border-radius:4px;overflow:hidden}
.strip .seg {position:absolute;top:0;height:24px;line-height:24px;font-size:11px;color:#fff;padding-left:3px;
             overflow:hidden;white-space:nowrap;text-overflow:ellipsis;box-sizing:border-box;
             border-right:1px solid #0e1013}
.playhead-h {position:absolute;top:0;width:2px;height:24px;background:#fff;left:0}
.times {display:flex;justify-content:space-between;font-size:11px;color:#9aa0a6}
"""

# Delegated listeners: marker buttons seek their video; playback updates the playhead and the
# "now showing" label from the per-second data embedded in the panel.
HEAD = """
<script>
(function(){
  if (window.__ucfDemo) return; window.__ucfDemo = true;
  document.addEventListener('click', function(e){
    var b = e.target.closest('[data-seek]'); if(!b) return;
    var v = document.getElementById(b.getAttribute('data-video')); if(!v) return;
    v.currentTime = parseFloat(b.getAttribute('data-seek')); v.play();
  }, true);
  // Keep the left and right players in step (ids vL<key> / vR<key>).
  var syncing = false;
  function twin(v){ var id = v.id || ''; if(!/^v[LR]/.test(id)) return null;
    return document.getElementById((id[1]==='L' ? 'vR' : 'vL') + id.slice(2)); }
  ['play','pause','seeked'].forEach(function(ev){
    document.addEventListener(ev, function(e){
      var v = e.target, o = twin(v); if(!o || syncing) return; syncing = true;
      if (Math.abs(o.currentTime - v.currentTime) > 0.3) o.currentTime = v.currentTime;
      if (ev==='play' && o.paused) o.play(); if (ev==='pause' && !o.paused) o.pause();
      setTimeout(function(){ syncing = false; }, 50);
    }, true);
  });
  document.addEventListener('timeupdate', function(e){
    var v = e.target; if(!v.getAttribute || !v.getAttribute('data-panel')) return;
    var p = document.getElementById(v.getAttribute('data-panel')); if(!p) return;
    var data = JSON.parse(p.getAttribute('data-seconds') || '[]');
    var dur = parseFloat(p.getAttribute('data-duration')) || 1;
    var t = Math.floor(v.currentTime);
    var row = data[Math.min(t, data.length-1)] || {};
    var now = p.querySelector('.now');
    if(now) now.textContent = 't=' + t + 's  |  ' + (row.label || 'no clip finished yet') +
                                (row.score!=null ? '  |  score ' + row.score.toFixed(3) : '');
    p.querySelectorAll('.playhead').forEach(function(l){
      var x = (v.currentTime/dur*1000).toFixed(1); l.setAttribute('x1', x); l.setAttribute('x2', x);});
    p.querySelectorAll('.playhead-h').forEach(function(l){ l.style.left = (100*v.currentTime/dur) + '%'; });
  }, true);
})();
</script>
"""


# ----------------------------------------------------------------------------- rendering
def _strip(ts, labels, duration) -> str:
    """HTML state strip: one block per run of the same label, with the label as text."""
    pct = lambda t: 100.0 * t / max(duration, 1e-6)
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        t0, t1 = ts[i], (ts[j + 1] if j + 1 < len(ts) else duration)
        lab = html.escape(labels[i])
        out.append(f'<div class="seg" style="left:{pct(t0):.3f}%;width:{max(pct(t1) - pct(t0), 0.15):.3f}%;'
                   f'background:{state_color(labels[i])}" title="{lab}: {t0:.1f}-{t1:.1f}s">{lab}</div>')
        i = j + 1
    return f'<div class="strip">{"".join(out)}<div class="playhead-h"></div></div>'


def _svg_score(ts, score, labels, duration, threshold, gt=None, events=None) -> str:
    W, H = 1000, 160
    vals = np.concatenate([np.asarray(score, dtype=float), [threshold]])
    lo = max(0.0, float(vals.min()) - 0.05)
    hi = min(1.0, float(vals.max()) + 0.05)
    if hi - lo < 0.1:
        mid = (hi + lo) / 2
        lo, hi = max(0.0, mid - 0.05), min(1.0, mid + 0.05)
    xs = lambda t: W * t / max(duration, 1e-6)
    ys = lambda v: 8 + (1 - (v - lo) / (hi - lo)) * (H - 16)
    pts = []
    for i, (t, v) in enumerate(zip(ts, score)):
        t_next = ts[i + 1] if i + 1 < len(ts) else duration
        pts += [f"{xs(t):.1f},{ys(v):.1f}", f"{xs(t_next):.1f},{ys(v):.1f}"]
    gt_r = "".join(f'<rect x="{xs(a):.1f}" y="0" width="{xs(b) - xs(a):.1f}" height="{H}" fill="#ef9a9a" '
                   f'opacity="0.25"><title>annotated anomaly</title></rect>' for a, b in (gt or []))
    colors = {"onset": "#f9a825", "verdict": "#ff5252", "retracted": "#ce93d8"}
    ev = "".join(f'<line x1="{xs(e["ts"]):.1f}" x2="{xs(e["ts"]):.1f}" y1="0" y2="{H}" stroke="{colors[e["type"]]}" '
                 f'stroke-width="2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>'
                 for e in (events or []) if e["type"] in colors)
    svg = (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" class="chart">{gt_r}'
           f'<line x1="0" x2="{W}" y1="{ys(threshold):.1f}" y2="{ys(threshold):.1f}" stroke="#999" '
           f'stroke-dasharray="8 5" vector-effect="non-scaling-stroke"/>{ev}'
           f'<polyline fill="none" stroke="#64b5f6" stroke-width="2" vector-effect="non-scaling-stroke" '
           f'points="{" ".join(pts)}"/>'
           f'<line class="playhead" x1="0" x2="0" y1="0" y2="{H}" stroke="#fff" vector-effect="non-scaling-stroke"/></svg>')
    axis = (f'<div class="axis"><span>{hi:.2f}</span><span>score</span><span>{lo:.2f}</span></div>')
    times = f'<div class="times"><span>0 s</span><span>{duration:.0f} s</span></div>'
    return f'<div class="chartwrap">{axis}<div class="chartcol">{svg}{_strip(ts, labels, duration)}{times}</div></div>'


def _video_tag(url: str, vid_id: str, panel_id: str) -> str:
    return (f'<video id="{vid_id}" data-panel="{panel_id}" src="{html.escape(url)}" controls preload="metadata" '
            f'playsinline></video>')


def render_left(res: dict, url: str, key: str) -> str:
    a = res["A"]
    pid, vid = f"pL{key}", f"vL{key}"
    secs = per_second(a, res["duration"])
    lab_a = ["Anomaly: " + lab.split(": ", 1)[1] if lab.startswith("Confirmed") else lab for lab in a.labels]
    for row in secs:
        if (row.get("label") or "").startswith("Confirmed"):
            row["label"] = "Anomaly: " + row["label"].split(": ", 1)[1]
    return (f'<div class="panel" id="{pid}" data-duration="{res["duration"]}" data-seconds=\'{html.escape(json.dumps(secs))}\'>'
            f'<h3>Baseline (System A): raw score, per-second label</h3>{_video_tag(url, vid, pid)}'
            f'<div class="now">press play</div>'
            + _svg_score(a.ts, a.score, lab_a, res["duration"], res["thr_A"], res.get("gt"), None)
            + '<div class="legend"><span><i style="background:#2e7d32"></i>Normal</span>'
              '<span><i style="background:#c62828"></i>Anomaly (score ≥ threshold)</span>'
              '<span>dashed line: threshold</span></div>'
            f'<div class="muted">{SCORE_DISCLAIMER}</div></div>')


def render_right(res: dict, c, url: str, key: str, thr: float) -> str:
    pid, vid = f"pR{key}", f"vR{key}"
    secs = per_second(c, res["duration"])
    v = c.video
    btn = []
    if v.get("onset_ts") is not None:
        btn.append(f'<button data-seek="{v["onset_ts"]:.2f}" data-video="{vid}">Onset (first suspicion) '
                   f'{v["onset_ts"]:.1f}s</button>')
    if v.get("verdict_ts") is not None:
        btn.append(f'<button data-seek="{v["verdict_ts"]:.2f}" data-video="{vid}">Verdict (first confirmation) '
                   f'{v["verdict_ts"]:.1f}s</button>')
    if v.get("peak_ts") is not None:
        btn.append(f'<button data-seek="{v["peak_ts"]:.2f}" data-video="{vid}">Peak score {v["peak_ts"]:.1f}s</button>')
    for e in c.events:
        if e["type"] == "retracted":
            btn.append(f'<button data-seek="{e["ts"]:.2f}" data-video="{vid}">Retracted {html.escape(e["cls"])} '
                       f'{e["ts"]:.1f}s</button>')
    if not btn:
        btn.append('<span class="muted">No onset: the state stayed Normal.</span>')
    legend = "".join(f'<span><i style="background:{STATE_COLORS[k]}"></i>{k}</span>'
                     for k in ("Normal", STATE_SUSPICION, STATE_UNCERTAIN, "Confirmed"))
    return (f'<div class="panel" id="{pid}" data-duration="{res["duration"]}" data-seconds=\'{html.escape(json.dumps(secs))}\'>'
            f'<h3>Staged detector (System C): Suspicion, then Verdict</h3>{_video_tag(url, vid, pid)}'
            f'<div class="now">press play</div>'
            + _svg_score(c.ts, c.score, c.labels, res["duration"], thr, res.get("gt"), c.events)
            + f'<div class="legend">{legend}<span>dotted: onset / verdict / retraction</span></div>'
            f'<div class="markers">{"".join(btn)}</div>'
            f'<div class="muted">Blue line: EMA of the anomaly score. {SCORE_DISCLAIMER}</div></div>')


def render_card(c, cards: list[dict]) -> str:
    v = c.video
    final = v.get("final_verdict_class")
    if not cards or not final:
        reached = sorted(set(c.labels), key=c.labels.index)
        return (f'<div class="card" style="border-color:#9e9e9e"><b>No standing class verdict.</b><br>'
                f'States shown: {html.escape(", ".join(reached))}. Retractions: {v.get("n_retractions", 0)}.'
                f'<div class="muted">{SCORE_DISCLAIMER}</div></div>')
    card = [k for k in cards if k["class"] == final][-1]
    a, n = card["closest_anomaly"], card["closest_normal"]
    return (f'<div class="card"><b>Confirmed: {html.escape(final)}</b> '
            f'(window {card["start_ts"]:.1f} to {card["end_ts"]:.1f} s, mean model score {card["mean_score"]:.3f})<br><br>'
            f'<b>Closest matching description:</b> “{html.escape(a["text"])}” (similarity {a["similarity"]:.3f})<br>'
            f'<b>Closest normal alternative:</b> “{html.escape(n["text"])}” (similarity {n["similarity"]:.3f})<br>'
            f'<b>Similarity gap:</b> {card["similarity_gap"]:+.3f}<br>'
            f'<div class="muted">{TEXT_MATCH_NOTE} {SCORE_DISCLAIMER}</div></div>')


# ----------------------------------------------------------------------------- app state
def make_playable(src: str, dst: Path) -> None:
    """Browser-playable copy (H.264, yuv420p) for the HTML5 player. Analysis always uses the original
    file. Without ffmpeg the file is copied as is, which plays only if the browser supports its codec."""
    import subprocess

    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset",
                            "veryfast", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(dst)],
                           capture_output=True)
        if r.returncode == 0 and dst.exists():
            return
    shutil.copy2(src, dst)


class DemoBackend:
    def __init__(self, cfg: dict, encoder_factory=None):
        from models.baseline import load_checkpoint

        import torch

        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, ck = load_checkpoint(cfg["demo"]["checkpoint"], self.device)
        self.segment_clips = ck["segment_clips"]
        self.tuned = read_json(cfg["demo"]["tuned"])
        self.presets = self.tuned["presets_C"]
        self.cache = Path(cfg["demo"]["precomputed_dir"])
        self.cache.mkdir(parents=True, exist_ok=True)
        self.media = Path(tempfile.mkdtemp(prefix="ucf_demo_media_"))
        self._encoder, self._factory, self._bank = None, encoder_factory, None

    @property
    def encoder(self):
        if self._encoder is None:
            if self._factory:
                self._encoder = self._factory()
            else:
                from data.encoder import ClipEncoder

                ex = self.cfg["extraction"]
                self._encoder = ClipEncoder(ex["encoder"], ex["pretrained"], self.device, ex["precision"])
        return self._encoder

    @property
    def bank(self) -> PromptBank:
        if self._bank is None:
            prompts = REPO_ROOT / self.cfg["contrast"]["prompt_file"]
            cache = self.cache / f"prompt_bank_{self.cfg['extraction']['tag']}.npz"
            try:
                self._bank = PromptBank.from_cache(prompts, cache)
            except (FileNotFoundError, ValueError, KeyError):
                self._bank = PromptBank.build(prompts, self.encoder, cache, self.cfg["extraction"]["tag"])
        return self._bank

    def precomputed_choices(self) -> list[str]:
        try:
            from data.dataset import load_split

            recs = load_split(self.cfg, "test")
        except Exception:
            return []
        return [r.video_id for r in recs if isinstance(r.meta.get("local_path"), str) and Path(r.meta["local_path"]).exists()]

    def validate(self, path: str) -> tuple[bool, str, dict]:
        from data.video_features import probe_video

        p = Path(path)
        if p.suffix.lower() != ".mp4":
            return False, "Please upload an .mp4 file.", {}
        mb = p.stat().st_size / 2**20
        if mb > self.cfg["demo"]["max_upload_mb"]:
            return False, f"File is {mb:.0f} MB; the limit is {self.cfg['demo']['max_upload_mb']} MB.", {}
        info = probe_video(str(p))
        if not info.get("ok"):
            return False, "The file could not be opened as a video.", {}
        if info["fps"] > 0 and info["frame_count_header"] > 0:
            dur = info["frame_count_header"] / info["fps"]
            if dur > self.cfg["demo"]["max_duration_s"]:
                return False, f"Video is {dur:.0f} s; the limit is {self.cfg['demo']['max_duration_s']} s.", {}
        return True, "ok", info

    def process_upload(self, path: str) -> dict:
        from data.video_features import extract_video_features

        ex = self.cfg["extraction"]
        max_frames = int(self.cfg["demo"]["max_duration_s"] * 60)   # hard cap even if the header lies
        vf = extract_video_features(path, self.encoder, ex["clip_len"], ex["frames_per_clip"],
                                    ex["min_last_clip_frames"], ex["batch_frames"], max_frames=max_frames)
        return self._finish(vf.features, vf.clips.end_ts.to_numpy(), vf.info["duration_s"], path, None,
                            f"Uploaded video: {vf.info['num_clips']} clips, {vf.info['duration_s']:.1f} s, "
                            f"decode {vf.timing['decode_s']:.1f}s, encoder {vf.timing['encode_s']:.1f}s.")

    def process_precomputed(self, video_id: str) -> dict:
        from data.dataset import load_split

        r = next(x for x in load_split(self.cfg, "test") if x.video_id == video_id)
        return self._finish(r.features, r.clips.end_ts.to_numpy(), r.duration_s, r.meta["local_path"],
                            r.segments_s(), f"Precomputed test video {video_id} (true label: {r.crime_class}). "
                                            "Shaded red = annotated anomaly.")

    def _finish(self, feats, ts, duration, video_path, gt, msg) -> dict:
        from inference.predict import predict_features

        scores, probs = predict_features(self.model, feats, self.segment_clips, self.device)
        key = uuid.uuid4().hex[:8]
        media = self.media / f"{key}.mp4"
        make_playable(video_path, media)
        return {"key": key, "features": feats, "ts": ts, "scores": scores, "probs": probs, "duration": duration,
                "media": str(media), "gt": gt, "msg": msg}

    def c_params(self, preset: str) -> dict:
        p = self.presets[preset]
        return {**self.tuned["systems"]["C"], "suspicion_threshold": p["suspicion_threshold"],
                "confirm_offset": p.get("confirm_offset", self.tuned["systems"]["C"]["confirm_offset"])}

    def run_c(self, st: dict, preset: str):
        c = run_system("C", st["scores"], st["probs"], st["ts"], self.c_params(preset))
        cards = [{"start_ts": float(st["ts"][s]), "end_ts": float(st["ts"][e]), "class": ANOMALY_CLASSES[k],
                  "mean_score": float(np.mean(st["scores"][s:e + 1])),
                  **contrast(st["features"][s:e + 1], self.bank, ANOMALY_CLASSES[k])}
                 for s, e, k in confirmed_windows(c)]
        return c, cards

    def preset_note(self, preset: str) -> str:
        p = self.presets[preset]
        return (f"**Sensitivity `{preset}`**: suspicion threshold {p['suspicion_threshold']:.3f}. "
                f"False alarm rate measured on validation normal videos: **{p['val_false_alarms_per_hour']:.2f} "
                f"episodes/hour**; validation recall {p['val_recall']:.2f}. These are validation measurements, "
                "not guarantees on new footage.")


def build_app(cfg: dict, backend: DemoBackend | None = None):
    import gradio as gr

    be = backend or DemoBackend(cfg)
    presets = list(be.presets)
    default = "medium" if "medium" in presets else presets[0]

    def render_all(st, preset):
        res = {"A": run_system("A", st["scores"], st["probs"], st["ts"], be.tuned["systems"]["A"]),
               "duration": st["duration"], "gt": st["gt"], "thr_A": be.tuned["systems"]["A"]["threshold"]}
        url = f"/gradio_api/file={st['media']}"
        c, cards = be.run_c(st, preset)
        thr = be.c_params(preset)["suspicion_threshold"]
        return (render_left(res, url, st["key"]), render_right(res, c, url, st["key"], thr), render_card(c, cards),
                be.preset_note(preset))

    def on_upload(path, preset):
        if not path:
            raise gr.Error("No file received.")
        ok, msg, _ = be.validate(path)
        if not ok:
            raise gr.Error(msg)
        try:
            st = be.process_upload(path)
        except Exception as e:
            raise gr.Error(f"Processing failed: {e}")
        return (st, *render_all(st, preset), st["msg"])

    def on_precomputed(video_id, preset):
        if not video_id:
            raise gr.Error("Choose a test video.")
        st = be.process_precomputed(video_id)
        return (st, *render_all(st, preset), st["msg"])

    def on_preset(st, preset):
        if not st:
            return gr.update(), gr.update(), gr.update(), be.preset_note(preset)
        _, right, card, note = render_all(st, preset)
        return gr.update(), right, card, note

    theme = gr.themes.Base(primary_hue="red", neutral_hue="slate")
    with gr.Blocks(title="Staged video anomaly detection demo") as app:
        gr.Markdown("## Staged video anomaly detection: baseline vs Suspicion-then-Verdict\n"
                    f"Anomaly classes: {', '.join(ANOMALY_CLASSES)}. {SCORE_DISCLAIMER} "
                    "Research demo for COMP6826001; not for operational use.")
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.File(label=f"Upload .mp4 (max {cfg['demo']['max_upload_mb']} MB, "
                                       f"{cfg['demo']['max_duration_s']} s)", file_types=[".mp4"], type="filepath")
                run_btn = gr.Button("Analyse uploaded video", variant="primary")
            with gr.Column(scale=2):
                pre = gr.Dropdown(choices=be.precomputed_choices(), label="Or a precomputed test video (fast demo)")
                pre_btn = gr.Button("Load precomputed")
            with gr.Column(scale=2):
                preset = gr.Radio(presets, value=default, label="Sensitivity (presets set on validation data)")
                note = gr.Markdown(be.preset_note(default))
        status = gr.Markdown("")
        with gr.Row():
            left = gr.HTML('<div class="panel">Baseline panel: upload or choose a video.</div>')
            right = gr.HTML('<div class="panel">Staged detector panel.</div>')
        card = gr.HTML("")
        outs = [state, left, right, card, note, status]
        run_btn.click(on_upload, [upload, preset], outs)
        pre_btn.click(on_precomputed, [pre, preset], outs)
        preset.change(on_preset, [state, preset], [left, right, card, note])
    app._ucf_launch = {"theme": theme, "css": CSS, "head": HEAD, "allowed_paths": [str(be.media)],
                       "js": "() => { document.body.classList.add('dark'); }"}
    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--share", action="store_true", help="Public Gradio link (needed in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    app = build_app(cfg)
    app.queue().launch(share=args.share, server_port=args.port,
                       max_file_size=f"{cfg['demo']['max_upload_mb']}mb", **app._ucf_launch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
