#!/bin/sh
# Put a screen recording and the sound of a recorded call together.
#
# Reads (from the environment; `make demo-video` passes them on):
#   SCREEN    the screen recording, for example ~/Desktop/Screen Recording ….mov
#   CALL      the call's folder, recordings/<call>, with mix.wav in it
#   SOUND_AT  the second in the screen recording at which the call starts
#   GIF_FROM  the second in the finished video at which the GIF starts (default 0)
#   OUT       where to write (default: the call's folder, which git ignores)
#
# Writes demo.mp4 (at most 10 MB, from the start of the call to the end of the
# screen recording) and demo.gif (6 seconds, silent, repeats forever).
# A screen recording has no sound of the call, and nothing in the two files says
# how they belong together, so SOUND_AT has no default.
#
# Exits with 2 when the input is wrong, and with 1 when ffmpeg fails.
set -eu

MAX_BYTES=10000000
GIF_SECONDS=6
AUDIO_BITS=96000

wrong() {
  echo "demo-video: $1" >&2
  exit 2
}

# A quoted ~ isn't expanded by the shell.
home() {
  # shellcheck disable=SC2088 # a literal ~ is meant here
  case "$1" in
    "~/"*) printf '%s\n' "$HOME/${1#"~/"}" ;;
    *) printf '%s\n' "$1" ;;
  esac
}

number() {
  printf '%s\n' "$1" | grep -Eq '^[0-9]+(\.[0-9]+)?$'
}

seconds_of() {
  ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$1"
}

bytes_of() {
  wc -c < "$1" | tr -d ' '
}

# calc <awk expression>: prints the result with three decimals.
calc() {
  awk "BEGIN { printf \"%.3f\", $1 }"
}

# holds <awk condition>
holds() {
  awk "BEGIN { exit !($1) }"
}

for tool in ffmpeg ffprobe; do
  command -v "$tool" >/dev/null 2>&1 || wrong "$tool not found - install it with: brew install ffmpeg"
done

SCREEN=$(home "${SCREEN:-}")
CALL=$(home "${CALL:-}")
CALL=${CALL%/}
OUT=$(home "${OUT:-$CALL}")
SOUND_AT=${SOUND_AT:-}
GIF_FROM=${GIF_FROM:-0}

[ -n "$SCREEN" ] || wrong "say which screen recording: SCREEN=<file>"
[ -f "$SCREEN" ] || wrong "no screen recording at $SCREEN"
[ -n "$CALL" ] || wrong "say which call: CALL=recordings/<call>"
[ -f "$CALL/mix.wav" ] || wrong "no $CALL/mix.wav - was the recording switch on during the call?"
number "$SOUND_AT" || wrong "SOUND_AT is the second in the screen recording at which the call starts, for example SOUND_AT=4.5"
number "$GIF_FROM" || wrong "GIF_FROM is a second in the finished video, for example GIF_FROM=12"

screen_s=$(seconds_of "$SCREEN")
number "$screen_s" || wrong "$SCREEN is not a video"
length=$(calc "$screen_s - $SOUND_AT")
holds "$length > 0" || wrong "SOUND_AT=$SOUND_AT is after the end of the screen recording ($screen_s s)"
holds "$GIF_FROM + $GIF_SECONDS <= $length + 0.05" ||
  wrong "GIF_FROM=$GIF_FROM leaves less than $GIF_SECONDS s of the $length s video"

mkdir -p "$OUT"
mp4="$OUT/demo.mp4"
gif="$OUT/demo.gif"
part_mp4="$OUT/demo.part.mp4"
part_gif="$OUT/demo.part.gif"
trap 'rm -f "$part_mp4" "$part_gif"' EXIT
trap 'exit 1' INT TERM

if holds "$(seconds_of "$CALL/mix.wav") > $length + 0.5"; then
  echo "demo-video: the call goes on after the screen recording ends; its end is cut off" >&2
fi

# Aim a little below the limit, and lower when a busy picture overshoots.
bits=$(awk "BEGIN { b = $MAX_BYTES * 8 * 0.94 / $length - $AUDIO_BITS; if (b > 2500000) b = 2500000; printf \"%d\", b }")
while :; do
  [ "$bits" -ge 100000 ] || wrong "$length s don't fit into 10 MB - use a shorter screen recording"
  ffmpeg -nostdin -v error -y -ss "$SOUND_AT" -i "$SCREEN" -i "$CALL/mix.wav" \
    -map 0:v:0 -map 1:a:0 -t "$length" \
    -vf "fps=30,scale='trunc(min(1280,iw)/2)*2':-2" -af apad \
    -c:v libx264 -preset medium -b:v "$bits" -maxrate "$bits" -bufsize "$((bits * 2))" \
    -pix_fmt yuv420p -c:a aac -b:a "$AUDIO_BITS" -ar 48000 -movflags +faststart "$part_mp4"
  [ "$(bytes_of "$part_mp4")" -gt "$MAX_BYTES" ] || break
  bits=$((bits * 85 / 100))
done

for width in 800 640 480 320; do
  ffmpeg -nostdin -v error -y -ss "$GIF_FROM" -t "$GIF_SECONDS" -i "$part_mp4" -an \
    -filter_complex "fps=10,scale='min($width,iw)':-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5" \
    -loop 0 "$part_gif"
  [ "$(bytes_of "$part_gif")" -gt "$MAX_BYTES" ] || break
done

mv "$part_mp4" "$mp4"
mv "$part_gif" "$gif"
echo "demo-video: $mp4 ($length s, $(calc "$(bytes_of "$mp4") / 1000000") MB)"
echo "demo-video: $gif ($GIF_SECONDS s, $(calc "$(bytes_of "$gif") / 1000000") MB)"
echo "demo-video: play the video once. Sound too early: raise SOUND_AT. Too late: lower it."
