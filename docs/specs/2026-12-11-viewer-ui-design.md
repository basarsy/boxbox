# Viewer UI improvements: design

Date: 2026-12-11. Status: approved 2026-12-11.

## Why

Watching real races in the phase 1 viewer showed that it is hard to read. The flag state is only on the
timeline band, you can't follow one driver, nothing explains the colours, and race control messages are
fetched but never shown. The goal is a viewer you can watch a race in without guessing what you're
looking at.

## Goals

1. **Flag status is always visible.** A small badge, never hidden, never scrolled away.
2. **Focus on a driver.** Pick a driver; they stand out on the circle and the map, the other cars stay
   visible but faded, and a driver card shows their situation. Selecting the same driver again, or
   pressing Esc, clears the focus. (Today the selection can't be cleared. That's a bug.)
3. **Race control messages** shown as a short feed that follows the playhead.
4. **A colour key** for ring sectors, DRS, pit lane, tyre rings and timeline bands.
5. **Better controls and timeline**: keyboard shortcuts, next/previous lap, lap ticks on the timeline.
6. **Tower extras**: places gained or lost since the start, and a clearer PIT/OUT marker.
7. **Fix the weather strip seams** (hairlines between per-reading blocks).

## Non-goals

- No new views (charts, telemetry traces, lap-time plots). Those come with phase 2/4.
- No new frontend libraries; stay with React + canvas as today.
- No mobile/responsive layout; a desktop window of at least 1100 px wide is assumed.
- No changes to ingest or build; only small additions to API responses.

## Anti-goals

- Focus mode must not hide other cars (the user wants the context of who the driver is racing).
- The status bar must not get so busy that the flag badge stops standing out.

## Approaches considered

- **A. Status bar across the top (chosen by the user).** One slim bar holds race picker, flag badge,
  lap counter, weather and playback speed; the circle keeps its space; driver card, tower and message
  feed stack in the right column. Most readable, simplest layout change.
- **B. Overlays inside the circle.** Flag badge and driver card in the empty centre of the ring. Compact,
  but text over the circle gets busy and there is no room for the message feed.

## Layout

```
[2024 R1 Bahrain ▾]  [● GREEN]  Lap 26/57   Air 24°  Track 31°  ☂ dry      [Legend]
┌──────────── circle (640) ─────────────┐  ┌ inset map (220) ┐
│                                       │  ├ driver card (only when focused) ┤
│                                       │  ├ timing tower ┤
└───────────────────────────────────────┘  ├ race control feed (last 5) ┤
[⏮ lap] [Play] [⏭ lap] 1x 2x 4x 8x 16x    t 2726.6 s
[timeline: status band + lap ticks + weather strip]
```

## Behaviour

### Flag badge (status bar)
- Shows the track status at the playhead, from `timeline.track_status` (codes: 1 GREEN, 2 YELLOW,
  4 SAFETY CAR, 5 RED FLAG, 6 VSC, 7 VSC ENDING).
- Green: small green dot + "GREEN". Any other status: the whole badge fills with the status colour
  (same colours as the timeline band) with dark text, so it stands out.
- Before the first status entry or after the last: show the nearest one.

### Focus mode
- Click a tower row, or a car on the circle or map (my call: clicking cars is cheap to add and natural),
  to focus. Click the focused driver again or press Esc to clear.
- **Circle:** focused car drawn about 1.5× larger, always labelled, drawn last (on top). All other cars at
  ~25% opacity. The cars directly ahead and behind (by tower position) at ~60% opacity, labelled with the
  gap ("+1.4" ahead / "−0.8" behind, from tower `interval_s`).
- **Map:** same fading; focused dot larger and drawn last.
- **Driver card:** code + team colour, position (and places gained/lost), gap to leader, gap to car
  ahead and behind, tyre compound + age, stops, status (RUN/PIT/OUT).
- Focus survives seeking and speed changes; it resets when you change race.

### Race control feed
- The latest 5 messages with `t <= playhead`, newest at the top, each with its lap (or race time if the
  lap isn't known). Flag messages tinted by flag colour.

### Legend
- A "Legend" toggle in the status bar opens a small panel listing: sector colours (straight, fast,
  medium, slow, traction), DRS arc, pit lane, tyre ring colours, timeline band colours and the weather strip.

### Controls and timeline
- Keys: Space play/pause; ←/→ seek ∓10 s; Shift+←/→ previous/next lap; 1–5 speed 1x–16x; Esc clear focus.
  Shortcuts are ignored while the race picker has focus.
- ⏮/⏭ buttons jump to the start of the previous/next lap (leader's lap starts).
- Lap ticks on the timeline every lap, a longer tick and a number every 10 laps.
- Weather strip drawn as one block per run of equal rain state (fixes the seams). Tooltip shows the
  rain state and time range; temperatures move to the status bar.

### Tower
- New column: places gained/lost vs grid (▲2 green, ▼3 red, blank for 0 or no grid).
- PIT and OUT shown as small badges instead of plain text.

## API additions (backend)

- `GET /timeline` gains `laps: [{lap, t}]`: the leader's lap start times, from the laps table. Used for
  lap ticks, ⏮/⏭ and the lap shown in the feed.
- `GET /tower` rows gain `grid: number | null` (already in the API's index as `ix.grid`).
- Both are additions; existing fields don't change.

## Constraints

- Existing tests (pytest, vitest) keep passing; new behaviour gets tests: pure helpers (status at t,
  feed slice, focus opacity, weather runs, gained/lost, lap navigation) in vitest; API additions in pytest.
- Canvas drawing stays in `RaceCircle` / `InsetMap`; they receive a `focus` prop rather than knowing app state.

## Left to the builder

- Exact sizes, spacing and colours beyond those stated.
- Component split for status bar, driver card, feed and legend.
- How the "leader's lap starts" are derived when the leader changes mid-race (use the race leader at each lap's
  completion, i.e. the minimum lap start per lap number across drivers).
