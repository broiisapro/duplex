"""Question (b): livekit 1.1.21 AudioSource / AudioStream behaviour.

Local tests (no server needed):

  * ``AudioSource.capture_frame`` blocks once ``queue_size_ms`` of audio is
    queued, then paces at real time; measured for 100 / 1000 / 2500 ms queues.

Server tests (stack up at DUPLEX_PORT_BASE):

  * ``AudioStream`` frame sizes and resampling: a 48 kHz published tone is
    subscribed at 16 / 24 / 48 kHz with and without ``frame_size_ms=20``.
  * ``AudioSource.clear_queue``: queue 2 s, clear after 100 ms, measure on the
    receiver when the last loud frame arrives (drop latency).

Run from the repo root:

    uv run python spikes/livekit/audio_source_behavior.py
"""

from __future__ import annotations

import asyncio
import time

import livekit.rtc as rtc
import numpy as np
from common import (
    WS_URL,
    connect,
    make_frame,
    mint_token,
    result_line,
    tone_pcm,
)


async def measure_queue_blocking(queue_size_ms: int, seconds: float = 2.0) -> dict[str, object]:
    """Push a 2 s burst into a queue of ``queue_size_ms`` and time each capture."""
    source = rtc.AudioSource(48000, 1, queue_size_ms=queue_size_ms)
    pcm = tone_pcm(seconds, sample_rate=48000)
    frame_samples = 960  # 20 ms at 48 kHz
    frames = [pcm[i : i + frame_samples] for i in range(0, len(pcm), frame_samples)]
    call_times: list[float] = []
    queued: list[float] = []
    t0 = time.monotonic()
    for frame_pcm in frames:
        t_before = time.monotonic()
        await source.capture_frame(make_frame(frame_pcm, 48000))
        call_times.append(time.monotonic() - t_before)
        queued.append(source.queued_duration)
    elapsed = time.monotonic() - t0
    steady = call_times[5:]
    return {
        "queue_size_ms": queue_size_ms,
        "burst_s": seconds,
        "push_wall_s": round(elapsed, 3),
        "blocking_starts_after_s": round(seconds - elapsed, 3) if elapsed < seconds else 0.0,
        "max_single_capture_ms": round(1000 * max(call_times), 1),
        "p50_capture_after_fill_ms": round(1000 * float(np.median(steady)), 2),
        "max_queued_duration_s": round(max(queued), 3),
    }


async def measure_frame_shapes(seconds: float = 1.5) -> list[dict[str, object]]:
    """Publish 48 kHz, subscribe at several rates/frame sizes, report shapes."""
    room_name = f"spike-frames-{int(time.time())}"
    publisher = await connect(WS_URL, mint_token("spike-pub-shapes", room_name))
    receiver = await connect(WS_URL, mint_token("spike-recv-shapes", room_name))

    source = rtc.AudioSource(48000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("tone", source)
    options = rtc.TrackPublishOptions()
    options.source = rtc.TrackSource.SOURCE_MICROPHONE
    await publisher.local_participant.publish_track(track, options)

    configs = [
        ("16000/no_frame_size_ms", 16000, None),
        ("16000/frame_size_ms=20", 16000, 20),
        ("24000/no_frame_size_ms", 24000, None),
        ("24000/frame_size_ms=20", 24000, 20),
        ("48000/no_frame_size_ms", 48000, None),
    ]
    reports: dict[str, dict[str, object]] = {
        name: {"frames": [], "rms": []} for name, _, _ in configs
    }
    streams: list[rtc.AudioStream] = []
    tasks: list[asyncio.Task[None]] = []

    def on_subscribed(track_: rtc.Track, _pub: object, _part: object) -> None:
        if track_.kind != rtc.TrackKind.KIND_AUDIO:
            return
        for name, rate, frame_ms in configs:
            stream = rtc.AudioStream.from_track(
                track=track_, sample_rate=rate, num_channels=1, frame_size_ms=frame_ms, capacity=200
            )
            streams.append(stream)

            async def pump(s: rtc.AudioStream = stream, n: str = name) -> None:
                sum_sq = 0.0
                samples = 0
                async for event in s:
                    pcm = np.frombuffer(event.frame.data, dtype=np.int16)
                    sum_sq += float(np.sum(np.square(pcm.astype(np.float64))))
                    samples += pcm.size
                    reports[n]["frames"].append(event.frame.samples_per_channel)  # type: ignore[union-attr]
                    reports[n]["rms"] = [float(np.sqrt(sum_sq / samples))] if samples else []

            tasks.append(asyncio.create_task(pump()))

    receiver.on("track_subscribed", on_subscribed)
    await asyncio.sleep(1.0)

    pcm = tone_pcm(seconds, sample_rate=48000)
    frame_samples = 960
    deadline = time.monotonic()
    for i in range(0, len(pcm), frame_samples):
        await source.capture_frame(make_frame(pcm[i : i + frame_samples], 48000))
        deadline += frame_samples / 48000
        delay = deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
    await asyncio.sleep(1.0)

    results = []
    for name, rate, _frame_ms in configs:
        sizes = sorted({int(s) for s in reports[name]["frames"]})
        results.append(
            {
                "subscription": name,
                "frame_samples": sizes,
                "frame_ms": [round(1000 * s / rate, 2) for s in sizes],
                "frames": len(reports[name]["frames"]),
                "rms": round(reports[name]["rms"][0], 1) if reports[name]["rms"] else None,
            }
        )
    for stream in streams:
        await stream.aclose()
    for task in tasks:
        task.cancel()
    await receiver.disconnect()
    await publisher.disconnect()
    return results


async def measure_clear_queue(run_index: int) -> dict[str, object]:
    """Queue 2 s, clear after 100 ms, measure the receiver's silence onset."""
    room_name = f"spike-clear-{int(time.time())}-{run_index}"
    publisher = await connect(WS_URL, mint_token(f"spike-pub-clear-{run_index}", room_name))
    receiver = await connect(WS_URL, mint_token(f"spike-recv-clear-{run_index}", room_name))

    state: dict[str, object] = {"last_loud_mono": None, "loud_after_clear": 0, "frames": 0}
    stream_holder: list[rtc.AudioStream] = []
    tasks: list[asyncio.Task[None]] = []

    def on_subscribed(track_: rtc.Track, _pub: object, _part: object) -> None:
        if track_.kind != rtc.TrackKind.KIND_AUDIO:
            return
        stream = rtc.AudioStream.from_track(
            track=track_, sample_rate=16000, num_channels=1, capacity=200
        )
        stream_holder.append(stream)

        async def pump() -> None:
            async for event in stream:
                state["frames"] = int(state["frames"]) + 1
                pcm = np.frombuffer(event.frame.data, dtype=np.int16)
                if pcm.size and int(np.max(np.abs(pcm))) > 500:
                    state["last_loud_mono"] = time.monotonic()
                    if state.get("clear_mono") is not None:
                        state["loud_after_clear"] = int(state["loud_after_clear"]) + 1
                        state["late_after_clear_ms"] = round(
                            1000 * (time.monotonic() - float(state["clear_mono"])), 1
                        )

        tasks.append(asyncio.create_task(pump()))

    receiver.on("track_subscribed", on_subscribed)
    await asyncio.sleep(1.0)

    assert hasattr(rtc.AudioSource, "clear_queue"), "AudioSource has no clear_queue"
    source = rtc.AudioSource(48000, 1, queue_size_ms=2500)
    track = rtc.LocalAudioTrack.create_audio_track("tone", source)
    options = rtc.TrackPublishOptions()
    options.source = rtc.TrackSource.SOURCE_MICROPHONE
    await publisher.local_participant.publish_track(track, options)

    pcm = tone_pcm(2.0, sample_rate=48000)
    frame_samples = 960
    t_start = time.monotonic()
    for i in range(0, len(pcm), frame_samples):
        await source.capture_frame(make_frame(pcm[i : i + frame_samples], 48000))
    queued_at_clear = source.queued_duration
    await asyncio.sleep(0.1)
    state["clear_mono"] = time.monotonic()
    source.clear_queue()
    queued_after = source.queued_duration
    clear_delay_ms = round(1000 * (float(state["clear_mono"]) - t_start), 1)

    await asyncio.sleep(1.5)
    last_loud = state["last_loud_mono"]
    drop_latency_ms = (
        round(1000 * (float(last_loud) - float(state["clear_mono"])), 1)
        if last_loud is not None
        else None
    )
    for stream in stream_holder:
        await stream.aclose()
    for task in tasks:
        task.cancel()
    await receiver.disconnect()
    await publisher.disconnect()
    return {
        "queued_before_clear_s": round(queued_at_clear, 3),
        "queued_after_clear_s": round(queued_after, 3),
        "clear_at_ms_after_first_push": clear_delay_ms,
        "frames_received": state["frames"],
        "loud_frames_after_clear": state["loud_after_clear"],
        "drop_latency_ms": drop_latency_ms,
    }


async def main() -> None:
    blocking = [await measure_queue_blocking(q) for q in (100, 1000, 2500)]
    print("queue blocking:", blocking)

    frames = await measure_frame_shapes()
    for row in frames:
        print("frame shapes:", row)

    clears = [await measure_clear_queue(i) for i in range(3)]
    for clear in clears:
        print("clear_queue:", clear)
    latencies = [float(clear["drop_latency_ms"]) for clear in clears if clear["drop_latency_ms"]]
    summary = {
        "runs": clears,
        "drop_latency_ms_median": round(float(np.median(latencies)), 1) if latencies else None,
        "queued_after_clear_s": sorted({clear["queued_after_clear_s"] for clear in clears}),
    }

    result_line({"queue_blocking": blocking, "frame_shapes": frames, "clear_queue": summary})


if __name__ == "__main__":
    asyncio.run(main())
