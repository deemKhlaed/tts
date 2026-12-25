"""
Measure the deployed SILMA TTS endpoint from your own computer.

For every combination of diffusion steps x cfg strength and three tutor-style
sentences, it sends a job, waits for the result, saves the audio and records:
    gen_seconds    GPU time inside the worker (from the handler)
    wall_seconds   what your app would wait: queue + cold start + generation + network
    delay / exec   RunPod's own job timings, if the API returns them

Then it estimates GPU seconds and cost for one tutoring session.

Setup (your computer, not RunPod):
    pip install requests numpy soundfile matplotlib
    export RUNPOD_API_KEY=...        # Windows PowerShell: $env:RUNPOD_API_KEY="..."
    python test_endpoint.py --endpoint YOUR_ENDPOINT_ID --price-per-second 0.00031

--price-per-second: read the per-second price of the GPU your endpoint uses on its
RunPod page. Leave it out to skip the cost estimate.
"""

import argparse
import base64
import io
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import requests
import soundfile as sf

API = "https://api.runpod.ai/v2/{endpoint}/{op}"
FINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}

SENTENCES = {
    "short": "أحسنت يا بطل!",
    "medium": "ممتاز، الآن اكتب كلمة شمس في المربع.",
    "long": "حرف الشين من الحروف الشمسية، لذلك لا ننطق اللام عندما نكتب كلمة الشمس. هل أنت مستعد؟",
}
LIVE_LIMIT_S = 1.5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True, help="RunPod endpoint ID")
    p.add_argument("--steps", type=int, nargs="+", default=[16, 8])
    p.add_argument("--cfg", type=float, nargs="+", default=[2.0])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--price-per-second", type=float, default=None,
                   help="GPU price per second from the endpoint page (optional)")
    p.add_argument("--tutor-audio-minutes", type=float, default=5.0,
                   help="minutes of tutor speech in one session, for the session estimate")
    p.add_argument("--out", default="endpoint_test")
    args, _ = p.parse_known_args()
    return args


def run_job(session, endpoint, payload, timeout_s=600):
    t0 = time.perf_counter()
    r = session.post(API.format(endpoint=endpoint, op="run"), json={"input": payload}, timeout=30)
    r.raise_for_status()
    job_id = r.json()["id"]
    while True:
        s = session.get(API.format(endpoint=endpoint, op=f"status/{job_id}"), timeout=30)
        s.raise_for_status()
        body = s.json()
        if body.get("status") in FINAL:
            body["wall_seconds"] = time.perf_counter() - t0
            return body
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"job {job_id} still {body.get('status')} after {timeout_s} s")
        time.sleep(0.25)


def main():
    args = parse_args()
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("Set the RUNPOD_API_KEY environment variable first.")
    os.makedirs(args.out, exist_ok=True)

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    rows = []
    first = True
    for cfg in args.cfg:
        for steps in args.steps:
            for name, text in SENTENCES.items():
                for rep in range(args.repeats):
                    body = run_job(session, args.endpoint, {
                        "text": text, "nfe_step": steps, "cfg_strength": cfg,
                        "seed": 0, "split": False,
                    })
                    if body["status"] != "COMPLETED":
                        raise SystemExit(f"Job failed: {body}")
                    out = body.get("output")
                    items = out if isinstance(out, list) else [out]
                    errors = [i["error"] for i in items if isinstance(i, dict) and "error" in i]
                    if errors:
                        raise SystemExit(f"Worker error: {errors[0]}")

                    gen = sum(i["gen_seconds"] for i in items)
                    audio = sum(i["audio_seconds"] for i in items)
                    rows.append(dict(
                        cfg=cfg, steps=steps, sentence=name, rep=rep, cold=first,
                        gen_s=gen, audio_s=audio, rtf=gen / audio,
                        wall_s=body["wall_seconds"],
                        delay_ms=body.get("delayTime"), exec_ms=body.get("executionTime"),
                    ))
                    first = False
                    if rep == 0:
                        wav, sr = sf.read(io.BytesIO(base64.b64decode(items[0]["audio_base64"])))
                        sf.write(os.path.join(args.out, f"steps{steps}_cfg{cfg:g}_{name}.wav"), wav, sr)
                    r = rows[-1]
                    print(f"cfg={cfg:<3g} steps={steps:<2} {name:<6} rep={rep} "
                          f"audio={r['audio_s']:.2f}s gen={r['gen_s']:.2f}s RTF={r['rtf']:.3f} "
                          f"wall={r['wall_s']:.2f}s delay={r['delay_ms']} exec={r['exec_ms']}"
                          f"{'  (first request, may include cold start)' if r['cold'] else ''}")

    warm = [r for r in rows if not r["cold"]]

    print("\n" + "=" * 72)
    for cfg in args.cfg:
        for steps in args.steps:
            sel = [r for r in warm if r["cfg"] == cfg and r["steps"] == steps]
            rtf = np.mean([r["rtf"] for r in sel])
            long_gen = np.mean([r["gen_s"] for r in sel if r["sentence"] == "long"])
            long_wall = np.mean([r["wall_s"] for r in sel if r["sentence"] == "long"])
            gpu_s_session = rtf * args.tutor_audio_minutes * 60
            line = (f"cfg={cfg:<3g} steps={steps:<2} mean RTF={rtf:.3f} | long sentence: "
                    f"GPU {long_gen:.2f}s, your wait {long_wall:.2f}s | "
                    f"GPU per session ({args.tutor_audio_minutes:g} min speech) = {gpu_s_session:.0f}s")
            if args.price_per_second:
                line += f" = ${gpu_s_session * args.price_per_second:.4f} busy time"
            print(line)
    print("Busy time only: keep-warm idle time and cold starts are billed on top.")
    print(f"Listen to {args.out}/*.wav before choosing fewer steps.")
    print("=" * 72)

    # ------------------------------------------------------------------ plot
    order = list(SENTENCES)
    configs = [(c, s) for c in args.cfg for s in args.steps]
    width = 0.8 / len(configs)
    x = np.arange(len(order))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(configs)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, field, title in [(axes[0], "gen_s", "GPU generation time (inside worker)"),
                             (axes[1], "wall_s", "Your app's wait (queue + network + GPU)")]:
        for i, ((cfg, steps), color) in enumerate(zip(configs, colors)):
            vals = [np.mean([r[field] for r in warm if r["cfg"] == cfg and r["steps"] == steps
                             and r["sentence"] == n]) for n in order]
            ax.bar(x + (i - (len(configs) - 1) / 2) * width, vals, width, color=color,
                   label=f"{steps} steps, cfg {cfg:g}")
        audio = [np.mean([r["audio_s"] for r in warm if r["sentence"] == n]) for n in order]
        ax.scatter(x, audio, marker="_", s=900, color="black", zorder=5, label="audio length")
        ax.axhline(LIVE_LIMIT_S, color="crimson", ls="--", lw=1.5, label=f"live limit {LIVE_LIMIT_S}s")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}\n({len(SENTENCES[n])} chars)" for n in order])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("seconds (warm requests)")
    axes[1].legend(fontsize=9)
    fig.suptitle("SILMA TTS on RunPod Serverless", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "endpoint_latency.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
