#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
from array import array
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    AudioSourceSpan,
    EndFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.utils.frame_queue import FrameQueue
from starlette.websockets import WebSocketState


def sender(rate=8000, chunk_frames=40):
    output = BaseOutputTransport.MediaSender(
        AsyncMock(),
        destination=None,
        sample_rate=rate,
        audio_chunk_size=2 * chunk_frames,
        params=TransportParams(audio_out_enabled=True),
    )
    output._audio_queue = FrameQueue()
    return output


def audio(source, count, *, pts=0, rate=8000):
    frame = TTSAudioRawFrame(b"\x01\x02" * count, rate, 1)
    frame.audio_source = source
    frame.audio_source_pts = pts
    return frame


def stop(source, *, clean):
    frame = TTSStoppedFrame()
    frame.audio_source = source
    frame.flush_audio = clean
    return frame


@pytest.mark.asyncio
async def test_mixed_packet_preserves_only_tagged_ranges_and_source_time():
    output = sender()
    a, b = object(), object()
    await output.handle_audio_frame(audio(a, 15, pts=10_000_000))
    await output.handle_audio_frame(audio(None, 5))
    await output.handle_audio_frame(audio(b, 61))
    assert output._audio_queue.get_nowait().audio_source_spans == (
        AudioSourceSpan(a, 10_000_000, 0, 15),
        AudioSourceSpan(b, 0, 20, 20),
    )
    assert output._audio_queue.get_nowait().audio_source_spans == (
        AudioSourceSpan(b, 2_500_000, 0, 40),
    )
    await output.finish_audio_source(stop(b, clean=True))
    tail = output._audio_queue.get_nowait()
    assert tail.audio_source_spans == (AudioSourceSpan(b, 7_500_000, 0, 1),)
    assert tail.audio == b"\x01\x02" + bytes(78)


@pytest.mark.asyncio
@pytest.mark.parametrize(("frames", "clean"), [(39, True), (39, False), (41, False)])
async def test_short_sources_and_failed_tails_do_not_enter_the_next_packet(frames, clean):
    output = sender()
    a, b = object(), object()
    await output.handle_audio_frame(audio(a, frames))
    if frames > 40:
        output._audio_queue.get_nowait()
    await output.finish_audio_source(stop(a, clean=clean))
    assert output._audio_queue.empty()
    await output.handle_audio_frame(audio(b, 40))
    assert output._audio_queue.get_nowait().audio_source_spans == (AudioSourceSpan(b, 0, 0, 40),)


@pytest.mark.asyncio
async def test_streaming_resampler_delay_and_clean_filter_tail():
    output = sender(rate=24000, chunk_frames=240)
    a, b = object(), object()
    await output.handle_audio_frame(audio(a, 480, rate=48000))
    assert output._audio_queue.empty()  # first 10ms still held in the streaming filter
    await output.handle_audio_frame(audio(b, 4800, rate=48000))
    await output.finish_audio_source(stop(b, clean=True))
    packets = []
    while not output._audio_queue.empty():
        packets.append(output._audio_queue.get_nowait())
    assert len(packets) == 11
    assert packets[0].audio_source_spans == (AudioSourceSpan(a, 0, 0, 240),)
    assert (
        sum(
            span.num_frames
            for packet in packets
            for span in packet.audio_source_spans
            if span.source is b
        )
        == 2400
    )
    assert packets[-1].audio_source_spans[-1].source_pts == 90_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize(("in_rate", "out_rate"), [(16000, 24000), (48000, 8000)])
async def test_resampled_source_covers_every_sample_across_fractional_boundaries(in_rate, out_rate):
    output = sender(rate=out_rate, chunk_frames=out_rate // 50)
    source = object()
    input_samples = 0
    for size in (208, 1012, 983, 205, 723, 981, 118, 1084, 407, 446):
        pts = round(input_samples * 1_000_000_000 / in_rate)
        await output.handle_audio_frame(audio(source, size, pts=pts, rate=in_rate))
        input_samples += size
    await output.finish_audio_source(stop(source, clean=True))

    written = 0
    while not output._audio_queue.empty():
        for span in output._audio_queue.get_nowait().audio_source_spans:
            assert span.source is source
            assert (span.source_pts * out_rate + 500_000_000) // 1_000_000_000 == written
            written += span.num_frames
    assert written == (input_samples * out_rate + in_rate // 2) // in_rate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frames", "rate", "ending"),
    [(480, 24000, "interrupt"), (1, 8000, "interrupt"), (1, 8000, "clean"), (2, 8000, "failed")],
)
async def test_ended_filter_audio_never_enters_the_next_source(frames, rate, ending):
    output = sender(rate=rate, chunk_frames=rate // 100)
    # Keep the actual output queue inspectable across the task restart.
    output._create_audio_task = Mock()
    output._create_clock_task = Mock()
    first, second = object(), object()
    loud = audio(first, frames, rate=48000)
    loud.audio = array("h", [20000] * loud.num_frames).tobytes()
    await output.handle_audio_frame(loud)
    assert output._audio_queue.empty()
    assert output._resampler.output_delay == pytest.approx(frames * rate / 48000)

    if ending == "interrupt":
        await output.handle_interruptions(InterruptionFrame())
    else:
        await output.finish_audio_source(stop(first, clean=ending == "clean"))
    quiet = audio(second, 4800, rate=48000)
    quiet.audio = bytes(len(quiet.audio))
    await output.handle_audio_frame(quiet)
    await output.finish_audio_source(stop(second, clean=True))

    samples = array("h")
    while not output._audio_queue.empty():
        packet = output._audio_queue.get_nowait()
        assert all(span.source is second for span in packet.audio_source_spans)
        samples.frombytes(packet.audio)
    assert len(samples) == rate // 10
    assert max(map(abs, samples)) <= 2  # 16-bit dither around digital silence


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_websocket_confirms_only_media_accepted_by_the_socket(accepted):
    ws = AsyncMock()
    ws.client_state = ws.application_state = WebSocketState.CONNECTED
    if not accepted:
        ws.send_bytes.side_effect = OSError("closed")
    serializer = AsyncMock(spec=FrameSerializer)
    serializer.serialize.return_value = b"audio"
    transport = FastAPIWebsocketTransport(ws, FastAPIWebsocketParams(serializer=serializer))
    output = transport.output()
    frame = audio(None, 40)
    source = object()
    expected = (AudioSourceSpan(source, 0, 0, 40),)
    frame.audio_source_spans = expected
    await output.write_audio_frame(frame)
    ws.send_bytes.assert_awaited_once_with(b"audio")
    assert frame.audio_source_spans == (expected if accepted else ())


@pytest.mark.asyncio
async def test_websocket_delivers_the_source_before_interruptible_playback_pacing():
    ws = AsyncMock()
    ws.client_state = ws.application_state = WebSocketState.CONNECTED
    serializer = AsyncMock(spec=FrameSerializer)
    serializer.serialize.return_value = b"media"
    transport = FastAPIWebsocketTransport(ws, FastAPIWebsocketParams(serializer=serializer))
    output = transport.output()
    output.push_frame = AsyncMock()
    output.broadcast_frame = AsyncMock()
    pacing = asyncio.Event()

    async def pace():
        pacing.set()
        await asyncio.Event().wait()

    output._write_audio_sleep = pace
    media = sender()
    media._transport = output
    source = object()
    await media.handle_audio_frame(audio(source, 40))
    task = asyncio.create_task(media._audio_task_handler())
    try:
        await asyncio.wait_for(pacing.wait(), 1)
        receipts = [
            call.args[0].audio_source_spans
            for call in output.push_frame.await_args_list
            if isinstance(call.args[0], OutputAudioRawFrame)
        ]
        assert receipts == [(AudioSourceSpan(source, 0, 0, 40),)]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True])
async def test_external_socket_owner_and_bounded_output_drain(close):
    ws = AsyncMock()
    ws.client_state = ws.application_state = WebSocketState.CONNECTED
    transport = FastAPIWebsocketTransport(
        ws, FastAPIWebsocketParams(close_on_stop=close, audio_out_drain_timeout=0.01)
    )
    await transport._client.setup(StartFrame())
    stalled = AsyncMock()

    async def wait_forever(_):
        await asyncio.Event().wait()

    stalled.stop.side_effect = wait_forever
    transport.output()._media_senders[None] = stalled
    await asyncio.wait_for(transport.output().stop(EndFrame()), 1)
    stalled.cancel.assert_awaited_once()
    assert transport._client.is_closing
    assert ws.close.await_count == int(close)
    assert not await transport._client.send("late")


@pytest.mark.asyncio
async def test_active_media_can_drain_for_longer_than_the_idle_timeout():
    ws = AsyncMock()
    ws.client_state = ws.application_state = WebSocketState.CONNECTED
    serializer = AsyncMock(spec=FrameSerializer)
    serializer.serialize.side_effect = lambda frame: (
        b"audio" if isinstance(frame, OutputAudioRawFrame) else None
    )
    transport = FastAPIWebsocketTransport(
        ws, FastAPIWebsocketParams(serializer=serializer, audio_out_drain_timeout=0.2)
    )
    output = transport.output()
    await transport._client.setup(StartFrame())
    media = AsyncMock()

    async def drain(_):
        for _ in range(5):
            await asyncio.sleep(0.06)
            await output.write_audio_frame(audio(None, 40))

    media.stop.side_effect = drain
    output._media_senders[None] = media
    await asyncio.wait_for(output.stop(EndFrame()), 2)
    assert ws.send_bytes.await_count == 5
    media.cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_daily_partial_write_confirms_only_accepted_samples():
    from pipecat.transports.daily.transport import DailyTransportClient

    client = Mock()
    client._get_event_loop.return_value = asyncio.get_running_loop()
    client._microphone_track.source.write_frames.side_effect = lambda audio, completion: completion(
        18
    )
    frame = audio(None, 40)
    a, b = object(), object()
    frame.audio_source_spans = (AudioSourceSpan(a, 0, 0, 15), AudioSourceSpan(b, 0, 15, 25))
    assert await DailyTransportClient.write_audio_frame(client, frame)
    assert frame.audio_source_spans == (AudioSourceSpan(a, 0, 0, 15), AudioSourceSpan(b, 0, 15, 3))
