"""Question (a)(1): does real audio flow Python SDK -> Python SDK through the
Docker LiveKit stack?

Participant A publishes a 997 Hz tone (48 kHz or 24 kHz mono) with
``rtc.AudioSource``; participant B subscribes with
``rtc.AudioStream(sample_rate=16000, num_channels=1)`` and measures received
RMS, dominant frequency, frame count and the selected ICE pair.

Run from the repo root (stack up: DUPLEX_PORT_BASE=12000 make infra-up):

    uv run python spikes/livekit/py_to_py_audio.py
    uv run python spikes/livekit/py_to_py_audio.py --publish-rate 24000
"""

from __future__ import annotations

import argparse
import asyncio
import time

import livekit.rtc as rtc
import numpy as np
from common import (
    PORT_BASE,
    WS_URL,
    connect,
    make_frame,
    mint_token,
    receive_until,
    result_line,
    selected_ice,
    tone_pcm,
)


async def publish_tone(
    room_name: str,
    publish_rate: int,
    seconds: float,
    done: asyncio.Event,
) -> None:
    room = await connect(WS_URL, mint_token("spike-publisher", room_name))
    source = rtc.AudioSource(publish_rate, 1)
    track = rtc.LocalAudioTrack.create_audio_track("tone", source)
    options = rtc.TrackPublishOptions()
    options.source = rtc.TrackSource.SOURCE_MICROPHONE
    await room.local_participant.publish_track(track, options)

    pcm = tone_pcm(seconds, sample_rate=publish_rate)
    frame_samples = publish_rate // 50  # 20 ms
    frames = [pcm[i : i + frame_samples] for i in range(0, len(pcm), frame_samples)]
    queued_durations: list[float] = []
    deadline = time.monotonic()
    t0 = time.monotonic()
    for frame_pcm in frames:
        await source.capture_frame(make_frame(frame_pcm, publish_rate))
        queued_durations.append(source.queued_duration)
        deadline += frame_samples / publish_rate
        delay = deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
    push_s = time.monotonic() - t0
    await source.wait_for_playout()
    print(
        f"publisher: pushed {len(frames)} x {frame_samples} samples in {push_s:.2f} s; "
        f"queued_duration max {max(queued_durations):.3f} s"
    )
    done.set()
    await room.disconnect()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-rate", type=int, default=48000, choices=[24000, 48000])
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    room_name = f"spike-py2py-{int(time.time())}"
    done = asyncio.Event()

    pub_task = asyncio.create_task(publish_tone(room_name, args.publish_rate, args.seconds, done))
    await asyncio.sleep(1.0)  # let the publisher join first

    receiver = await connect(WS_URL, mint_token("spike-receiver", room_name))
    received = await receive_until(receiver, timeout_s=args.seconds + 3.0, sample_rate=16000)

    ice = await selected_ice(receiver)
    await receiver.disconnect()
    await asyncio.wait_for(pub_task, timeout=30.0)

    report = received.report("py2py")
    report["publish_rate"] = args.publish_rate
    report["ice"] = [ice_report.__dict__ for ice_report in ice]
    expected_rms = 20 * np.log10(0.5 / np.sqrt(2))
    report["expected_rms_dbfs"] = round(float(expected_rms), 2)
    print(f"receiver: {report}")
    result_line(report)


if __name__ == "__main__":
    START = time.monotonic()
    print(f"stack: base {PORT_BASE} -> {WS_URL}")
    asyncio.run(main())
    print(f"total: {time.monotonic() - START:.1f} s")
