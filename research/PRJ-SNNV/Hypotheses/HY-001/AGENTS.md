# HY-001 Herdr Agent Instructions

This directory is a throwaway DE Hypothesis interaction prototype.

## Durable state

Read `HY-001.md`, `Handoff.md`, and any active `Review/RV-*.md` before
acting. Chat history and terminal scrollback are not canonical state.

## Runtime roles

- `de-hy-001-facilitator` is Codex CLI and owns the human Dialogue pane.
- `de-hy-001-worker` is Claude Code in Auto Mode and performs delegated work in the
  Worker pane.
- Dialogue Status displays human input and Human TODO and bridges completed
  Obsidian review back to the Facilitator. Worker Status displays delegated
  work context.

## Routing rule

Keep reversible, short, one-screen interaction in Herdr.

Create `Review/RV-*.md` and wait when work changes the Hypothesis definition,
pins a revision, compares several alternatives, or requires long Evidence.

## Human TODO

- The Facilitator maintains the task text and wikilinks under
  `HY-001.md#Human TODO`.
- Add only tasks that require human action.
- Link ordinary tasks to an exact heading in the Hypothesis or Handoff.
- When creating `Review/RV-*.md`, replace the no-review line between the
  `DE:HUMAN-TODO:REVIEW` markers with a checkbox linking to
  `Review/RV-*.md#Human decision`.
- The human owns checkbox completion and decision text.
- A Status checkbox link is a human action routed through Obsidian CLI; Agents
  do not toggle it.

## Ownership

- The human provides intent, corrections, and authorization.
- The Facilitator asks one question at a time and delegates work.
- The Facilitator delegates with `herdr agent prompt de-hy-001-worker ...` and reads
  the result with `herdr agent read de-hy-001-worker ...`.
- The Worker answers only in its own pane. It does not open a browser, search
  for another communication channel, or ask the human directly.
- Agents update `Handoff.md` before stopping or requesting complex review.
- The human never needs to write IDs, event logs, or structured Decision files.
