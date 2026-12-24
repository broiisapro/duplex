import { describe, expect, it, vi } from "vitest";

import { SessionCapacityError } from "./api";
import type { ServerEvent } from "./gen/events";
import { connect, EVENTS_TOPIC, type RoomLike } from "./room";

const SESSION = {
  session_id: "s-1",
  room: "room-s-1",
  token: "token-abc",
  livekit_url: "ws://127.0.0.1:18880",
};

type Listener = (...args: unknown[]) => void;

class FakeRoom {
  readonly listeners = new Map<string, Set<Listener>>();
  readonly connect = vi.fn(async () => {});
  readonly disconnect = vi.fn(async () => {});
  readonly publishData = vi.fn<
    (data: Uint8Array, options?: { reliable?: boolean; topic?: string }) => Promise<void>
  >(async () => {});
  readonly microphone = { track: { mediaStreamTrack: { getSettings: () => ({ echoCancellation: true }) } } };
  readonly setMicrophoneEnabled = vi.fn(async () => this.microphone);
  readonly localParticipant = {
    publishData: this.publishData,
    setMicrophoneEnabled: this.setMicrophoneEnabled,
  };

  on(event: string, listener: Listener): this {
    const set = this.listeners.get(event) ?? new Set<Listener>();
    set.add(listener);
    this.listeners.set(event, set);
    return this;
  }

  off(event: string, listener: Listener): this {
    this.listeners.get(event)?.delete(listener);
    return this;
  }

  emit(event: string, ...args: unknown[]): void {
    for (const listener of this.listeners.get(event) ?? []) {
      listener(...args);
    }
  }

  listenerCount(event: string): number {
    return this.listeners.get(event)?.size ?? 0;
  }
}

function fakeTrack(): { kind: string; attach: ReturnType<typeof vi.fn>; detach: ReturnType<typeof vi.fn> } {
  return { kind: "audio", attach: vi.fn(), detach: vi.fn() };
}

function decodeJson(payload: Uint8Array | undefined): Record<string, unknown> {
  return JSON.parse(new TextDecoder().decode(payload ?? new Uint8Array())) as Record<string, unknown>;
}

function sessionFetch(calls: RequestInit[] = []): typeof fetch {
  return (async (_url: string, init: RequestInit) => {
    calls.push(init);
    return new Response(JSON.stringify(SESSION), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as unknown as typeof fetch;
}

function setup(): {
  room: FakeRoom;
  audioElement: HTMLAudioElement;
  events: ServerEvent[];
  disconnected: string[];
} {
  const room = new FakeRoom();
  const audioElement = {} as HTMLAudioElement;
  const events: ServerEvent[] = [];
  const disconnected: string[] = [];
  return { room, audioElement, events, disconnected };
}

async function connectFake(
  env: ReturnType<typeof setup>,
  fetchFn: typeof fetch = sessionFetch(),
): Promise<Awaited<ReturnType<typeof connect>>> {
  return connect({
    agentBase: "http://127.0.0.1:8080",
    audioElement: env.audioElement,
    onEvent: (event) => env.events.push(event),
    onDisconnected: (reason) => env.disconnected.push(reason),
    fetchFn,
    createRoom: () => env.room as unknown as RoomLike,
  });
}

describe("connect", () => {
  it("takes the session from getSession instead of an agent server", async () => {
    const env = setup();
    const fetchFn = vi.fn();
    const connection = await connect({
      getSession: async () => SESSION,
      audioElement: env.audioElement,
      onEvent: () => {},
      fetchFn: fetchFn as unknown as typeof fetch,
      createRoom: () => env.room as unknown as RoomLike,
    });

    expect(fetchFn).not.toHaveBeenCalled();
    expect(env.room.connect).toHaveBeenCalledWith(SESSION.livekit_url, SESSION.token);
    await connection.disconnect();
  });

  it("leaves the room when the join fails after connecting", async () => {
    const env = setup();
    env.room.setMicrophoneEnabled.mockImplementationOnce(async () => {
      throw new Error("no microphone");
    });
    await expect(connectFake(env)).rejects.toThrow("no microphone");
    expect(env.room.disconnect).toHaveBeenCalledTimes(1);

    env.room.publishData.mockImplementationOnce(async () => {
      throw new Error("no data channel");
    });
    await expect(connectFake(env)).rejects.toThrow("no data channel");
    expect(env.room.disconnect).toHaveBeenCalledTimes(2);
  });

  it("requests a session, joins, publishes the mic with AEC and sends client.hello", async () => {
    const env = setup();
    const connection = await connectFake(env);

    expect(env.room.connect).toHaveBeenCalledWith(SESSION.livekit_url, SESSION.token);
    expect(env.room.setMicrophoneEnabled).toHaveBeenCalledWith(true, {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    });

    expect(connection.session).toEqual(SESSION);
    expect(env.room.publishData).toHaveBeenCalledTimes(1);
    const first = env.room.publishData.mock.calls[0];
    expect(first?.[1]).toEqual({ reliable: true, topic: EVENTS_TOPIC });
    const hello = decodeJson(first?.[0]);
    expect(hello).toMatchObject({
      type: "client.hello",
      v: 1,
      seq: 1,
      session_id: "s-1",
      aec: true,
      headphones: null,
    });
    expect(typeof hello["ua"]).toBe("string");

    await connection.disconnect();
  });

  it("sends client.hello before the microphone resolves", async () => {
    const env = setup();
    let release: (publication: unknown) => void = () => {};
    const pending = new Promise((resolve) => {
      release = resolve;
    });
    env.room.localParticipant.setMicrophoneEnabled.mockImplementation(
      () => pending as Promise<never>,
    );

    const connecting = connectFake(env);
    // The hello goes out while the microphone promise is still pending.
    await vi.waitFor(() => expect(env.room.publishData).toHaveBeenCalledTimes(1));
    const hello = decodeJson(env.room.publishData.mock.calls[0]?.[0]);
    expect(hello).toMatchObject({ type: "client.hello", aec: true });

    release(env.room.microphone);
    await connecting;
    expect(env.room.setMicrophoneEnabled).toHaveBeenCalledTimes(1);
  });

  it("increments the sequence for every client event", async () => {    const env = setup();
    const connection = await connectFake(env);
    await connection.send({ type: "consent.update", recording: true });
    await connection.send({ type: "consent.update", recording: false });

    const seqs = env.room.publishData.mock.calls.map((call) => decodeJson(call[0])["seq"]);
    expect(seqs).toEqual([1, 2, 3]);
    const consent = decodeJson(env.room.publishData.mock.calls[1]?.[0]);
    expect(consent).toMatchObject({ type: "consent.update", recording: true, session_id: "s-1" });
    await connection.disconnect();
  });

  it("attaches the agent's audio track only", async () => {
    const env = setup();
    const connection = await connectFake(env);

    const agentTrack = fakeTrack();
    env.room.emit("trackSubscribed", agentTrack, {}, { identity: "agent-s-1" });
    expect(agentTrack.attach).toHaveBeenCalledWith(env.audioElement);

    const otherTrack = fakeTrack();
    env.room.emit("trackSubscribed", otherTrack, {}, { identity: "caller-2" });
    expect(otherTrack.attach).not.toHaveBeenCalled();

    await connection.disconnect();
    expect(agentTrack.detach).toHaveBeenCalledWith(env.audioElement);
  });

  it("dispatches validated events from the duplex.events topic only", async () => {
    const env = setup();
    const connection = await connectFake(env);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

    const partial = {
      type: "transcript.partial",
      v: 1,
      seq: 4,
      session_id: "s-1",
      text: "hello",
      turn_id: 0,
    };
    env.room.emit("dataReceived", new TextEncoder().encode(JSON.stringify(partial)), {}, {}, EVENTS_TOPIC);
    env.room.emit(
      "dataReceived",
      new TextEncoder().encode(JSON.stringify(partial)),
      {},
      {},
      "other.topic",
    );
    env.room.emit("dataReceived", new TextEncoder().encode("{broken"), {}, {}, EVENTS_TOPIC);

    expect(env.events).toHaveLength(1);
    expect(env.events[0]?.type).toBe("transcript.partial");
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
    await connection.disconnect();
  });

  it("reports a transport drop through onDisconnected", async () => {
    const env = setup();
    const connection = await connectFake(env);
    env.room.emit("disconnected", 2);
    expect(env.disconnected).toHaveLength(1);
    expect(typeof env.disconnected[0]).toBe("string");
    await connection.disconnect();
  });

  it("removes its listeners and is idempotent on disconnect", async () => {
    const env = setup();
    const connection = await connectFake(env);
    expect(env.room.listenerCount("trackSubscribed")).toBe(1);
    expect(env.room.listenerCount("dataReceived")).toBe(1);
    expect(env.room.listenerCount("disconnected")).toBe(1);

    await connection.disconnect();
    await connection.disconnect();
    expect(env.room.listenerCount("trackSubscribed")).toBe(0);
    expect(env.room.listenerCount("dataReceived")).toBe(0);
    expect(env.room.listenerCount("disconnected")).toBe(0);
    expect(env.room.disconnect).toHaveBeenCalledTimes(1);
  });

  it("does not create a room when the session request fails with capacity", async () => {
    const env = setup();
    const createRoom = vi.fn(() => env.room as unknown as RoomLike);
    const capacityFetch = (async () =>
      new Response(JSON.stringify({ error: "capacity" }), { status: 429 })) as unknown as typeof fetch;

    await expect(
      connect({
        agentBase: "http://127.0.0.1:8080",
        audioElement: env.audioElement,
        onEvent: () => {},
        fetchFn: capacityFetch,
        createRoom,
      }),
    ).rejects.toBeInstanceOf(SessionCapacityError);
    expect(createRoom).not.toHaveBeenCalled();
  });
});
