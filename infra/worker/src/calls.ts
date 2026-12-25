/**
 * Every public call is counted here, in one Durable Object.
 *
 * One object handles one request at a time between two `await`s, so checking the
 * limits and taking a place can't be split by a second request.
 *
 * A token's expiry only stops new joins and doesn't end a running call. While a
 * call may be running, an alarm therefore asks LiveKit every ten seconds which
 * rooms exist: it deletes a room after three minutes, and gives the place back
 * once the room is gone. One more alarm after midnight (UTC) deletes what is
 * left of the day.
 */

import { DurableObject } from "cloudflare:workers";

import type { Env } from "./env.ts";
import { deleteRoom, openRooms } from "./livekit.ts";

export const CALLS_PER_ADDRESS_PER_DAY = 3;
export const CALLS_AT_ONCE = 2;
export const TOKEN_TTL_S = 300;
export const CALL_MS = 180_000;
/** LiveKit's free plan stops at 5,000 for all projects together. */
export const MINUTES_PER_MONTH = 4_000;
/** The caller and the agent, for a call of full length. */
export const MINUTES_PER_CALL = (2 * CALL_MS) / 60_000;
const CHECK_MS = 10_000;

export type Refusal = "ip_daily" | "capacity" | "monthly";

type Row = {
  id: string;
  month: string;
  token_until: number;
  started: number | null;
  ended: number | null;
};

export const roomName = (id: string): string => `pub-${id}`;

/** An IPv6 user has a whole /64 to pick addresses from, so that is what counts. */
export function addressKey(address: string): string {
  if (!address.includes(":")) return address;
  const [head = "", tail] = address.toLowerCase().split("::");
  const groups = head ? head.split(":") : [];
  if (tail !== undefined) {
    const after = tail ? tail.split(":") : [];
    while (groups.length + after.length < 8) groups.push("0");
    groups.push(...after);
  }
  return groups
    .slice(0, 4)
    .map((group) => group.replace(/^0+(?=.)/, ""))
    .join(":");
}

export class Calls extends DurableObject<Env> {
  private readonly sql: SqlStorage;

  constructor(state: DurableObjectState, env: Env) {
    super(state, env);
    this.sql = state.storage.sql;
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS calls (
        id TEXT PRIMARY KEY, address TEXT NOT NULL, day TEXT NOT NULL, month TEXT NOT NULL,
        token_until INTEGER NOT NULL, started INTEGER, ended INTEGER
      );
      CREATE TABLE IF NOT EXISTS months (month TEXT PRIMARY KEY, minutes INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS salts (day TEXT PRIMARY KEY, salt TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS heartbeat (id INTEGER PRIMARY KEY CHECK (id = 1), at INTEGER);
    `);
  }

  /**
   * Take a place for a new call, or say which limit is in the way. Without an
   * address the call doesn't count towards anybody's day.
   */
  async reserve(address: string | null): Promise<{ id: string; now: number } | { refused: Refusal }> {
    const now = Date.now();
    const day = new Date(now + Number(this.env.DAY_SHIFT_MS ?? 0)).toISOString().slice(0, 10);
    const month = day.slice(0, 7);
    const hash = address === null ? "" : await this.hash(address, day);

    // No `await` from here until the place is taken.
    if (hash && this.count("address = ? AND day = ?", hash, day) >= CALLS_PER_ADDRESS_PER_DAY) {
      return { refused: "ip_daily" };
    }
    if (this.minutes(month) + MINUTES_PER_CALL > MINUTES_PER_MONTH) return { refused: "monthly" };
    if (this.count("ended IS NULL") >= CALLS_AT_ONCE) return { refused: "capacity" };
    const id = crypto.randomUUID().replaceAll("-", "").slice(0, 12);
    this.sql.exec(
      "INSERT INTO calls (id, address, day, month, token_until) VALUES (?, ?, ?, ?, ?)",
      id,
      hash,
      day,
      month,
      now + TOKEN_TTL_S * 1000,
    );
    this.addMinutes(month, MINUTES_PER_CALL);

    const alarm = await this.ctx.storage.getAlarm();
    if (alarm === null || alarm > now + CHECK_MS) {
      await this.ctx.storage.setAlarm(now + CHECK_MS);
    }
    return { id, now };
  }

  beat(): void {
    this.sql.exec("INSERT OR REPLACE INTO heartbeat (id, at) VALUES (1, ?)", Date.now());
  }

  /** The answering computer was switched off on purpose: offline from now on. */
  goodbye(): void {
    this.sql.exec("DELETE FROM heartbeat");
  }

  /**
   * The answering computer says that a call is over. The alarm alone can miss a
   * call that begins and ends between two looks, and would then keep its place
   * until the token expires.
   */
  hungUp(id: string): void {
    const [row] = this.sql
      .exec<Row>(
        "SELECT id, month, token_until, started, ended FROM calls WHERE id = ? AND ended IS NULL",
        id,
      )
      .toArray();
    const now = Date.now();
    if (row) this.end({ ...row, started: row.started ?? now - 1 }, now);
  }

  /** Seconds since the last heartbeat, or null if there never was one. */
  lastHeartbeat(): number | null {
    const [row] = this.sql.exec<{ at: number }>("SELECT at FROM heartbeat").toArray();
    return row ? Math.max(0, Math.floor((Date.now() - row.at) / 1000)) : null;
  }

  override async alarm(): Promise<void> {
    this.forgetEarlierDays();
    // A call that is over stays in the list while its token still opens the room.
    const rows = this.sql
      .exec<Row>(
        "SELECT id, month, token_until, started, ended FROM calls WHERE ended IS NULL OR token_until > ?",
        Date.now(),
      )
      .toArray();
    if (rows.length === 0) {
      const today = this.sql.exec("SELECT day FROM salts").toArray().length > 0;
      if (today) await this.ctx.storage.setAlarm(new Date(Date.now() + Number(this.env.DAY_SHIFT_MS ?? 0)).setUTCHours(24, 0, 1, 0) - Number(this.env.DAY_SHIFT_MS ?? 0));
      return;
    }

    let next = Date.now() + CHECK_MS;
    try {
      const rooms = await openRooms(
        this.env,
        rows.map((row) => roomName(row.id)),
      );
      for (const row of rows) {
        const cut = await this.check(row, rooms.get(roomName(row.id)));
        if (cut !== null) next = Math.min(next, cut);
      }
    } catch (error) {
      // Places stay taken until LiveKit answers again: too few calls, never too many.
      console.error("could not check the running calls:", error);
    }
    await this.ctx.storage.setAlarm(next);
  }

  /** Look after one call; returns when it has to be cut, if it is running. */
  private async check(row: Row, roomMade: number | undefined): Promise<number | null> {
    const now = Date.now();
    if (roomMade === undefined) {
      // The caller has left, or never came and can't any more.
      if (row.ended === null && (row.started !== null || now >= row.token_until)) {
        this.end(row, now);
      }
      return null;
    }
    if (row.ended !== null) {
      // Back with the old token after the call was over.
      await deleteRoom(this.env, roomName(row.id));
      this.addMinutes(row.month, 2);
      return null;
    }
    if (row.started === null) {
      row.started = Math.min(roomMade, now);
      this.sql.exec("UPDATE calls SET started = ? WHERE id = ?", row.started, row.id);
    }
    const cut = row.started + CALL_MS;
    if (now < cut) return cut;
    await deleteRoom(this.env, roomName(row.id));
    this.end(row, now);
    return null;
  }

  /** Free the place, and count what the call really used instead of the full length. */
  private end(row: Row, now: number): void {
    this.sql.exec("UPDATE calls SET ended = ? WHERE id = ?", now, row.id);
    const used = row.started === null ? 0 : 2 * Math.ceil((now - row.started) / 60_000);
    this.addMinutes(row.month, used - MINUTES_PER_CALL);
  }

  /** Delete the keys of the days before today, and their calls once they are over. */
  private forgetEarlierDays(): void {
    const now = Date.now();
    const day = new Date(now + Number(this.env.DAY_SHIFT_MS ?? 0)).toISOString().slice(0, 10);
    this.sql.exec("DELETE FROM salts WHERE day < ?", day);
    this.sql.exec(
      "DELETE FROM calls WHERE day < ? AND ended IS NOT NULL AND token_until < ?",
      day,
      now,
    );
  }

  /**
   * Addresses are never stored, only this hash. Its key changes every day and
   * is deleted after midnight. Cloudflare lets the account's owner put the
   * storage back to any point of the last 30 days, so only then is it gone for good.
   */
  private async hash(address: string, day: string): Promise<string> {
    this.forgetEarlierDays();
    this.sql.exec(
      "INSERT OR IGNORE INTO salts (day, salt) VALUES (?, ?)",
      day,
      crypto.randomUUID() + crypto.randomUUID(),
    );
    const { salt } = this.sql
      .exec<{ salt: string }>("SELECT salt FROM salts WHERE day = ?", day)
      .one();
    const text = new TextEncoder().encode(`${salt} ${addressKey(address)}`);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", text));
    return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  }

  private count(where: string, ...values: string[]): number {
    return this.sql
      .exec<{ n: number }>(`SELECT COUNT(*) AS n FROM calls WHERE ${where}`, ...values)
      .one().n;
  }

  private minutes(month: string): number {
    const [row] = this.sql
      .exec<{ minutes: number }>("SELECT minutes FROM months WHERE month = ?", month)
      .toArray();
    return row?.minutes ?? 0;
  }

  private addMinutes(month: string, minutes: number): void {
    this.sql.exec(
      `INSERT INTO months (month, minutes) VALUES (?1, ?2)
       ON CONFLICT (month) DO UPDATE SET minutes = minutes + ?2`,
      month,
      minutes,
    );
  }
}
