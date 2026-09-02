---
type: de-handoff
hypothesis: "[[HY-001]]"
status: ready
updated: 2026-09-02T12:40:42.640002+00:00
tags:
  - de/handoff
---

# HY-001 Handoff

## Current position

The prototype uses one Herdr named session `de`, with one two-tab workspace per
Hypothesis.

## Decisions already made

- The human normally interacts in the Herdr Dialogue pane.
- A Facilitator Codex delegates execution to a Claude Code Auto Mode Worker
  pane.
- Complex review moves to an Obsidian Review Packet.
- Obsidian artifacts, not terminal scrollback, recover conceptual state.
- Dialogue Status shows human input and Human TODO; Worker Status shows the
  next delegated action. Both share Obsidian navigation.

## Human input currently needed

Run the prototype and judge whether the transition from Herdr to Obsidian feels
natural.

## Next Agent action

Ask one short question in Dialogue. Escalate only a complex or high-impact
decision to `Review/`.
