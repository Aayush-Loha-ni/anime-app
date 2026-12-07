# Design audit & improvement plan — Anime Creator app

*Compiled 2026-12-07 from three parallel investigations: (1) best-in-class desktop/web app design systems (Linear, Raycast, Vercel Geist, Fluent 2, Material 3, Apple HIG — cited), (2) AI-video creator niche apps (ComfyUI, CapCut, Descript, Runway, VEED, Leonardo, AutoClip — cited), (3) a line-by-line audit of `anime_app/static/index.html` (1,715 lines, 100.6 KiB). Contrast ratios computed per WCAG sRGB luminance.*

## Overall score: 7.0 / 10 — strong skeleton, finishing gaps

Our architecture is already best-in-class in several areas agents benchmarked: true multi-view routing without unmounting, Inter variable + JetBrains Mono, tokenized dark/light themes with no-FOUC startup, Ctrl+K palette with focus return, race-guarded async fetches, presets + Expert settings split. The gaps are concentrated in **light-theme contrast breaks, unstyled input types, rebuild-churn UX, and missing niche patterns** (docked job history, settings search/nav, thumbnail library). All are fixable without a framework or redesign.

---

## Comparison by area

### 1. Layout & shell
| Best-in-class | Ours | Verdict |
|---|---|---|
| Sidebar 220–230px (Linear auditable extraction; 220–240 composite across sources), 28px rows, collapsible (Linear/Notion/macOS) | 240px sticky sidebar, 36px rows (`:41-52`) — width in range; **never collapses** | ✅ width · ⚠️ no collapse/resize |
| 4px spacing ramp, tokens (Fluent/Linear/Vercel) | No spacing tokens; literals mostly on a 4-scale, one-offs at 7/9/11px, 38 inline `style=` overrides | ⚠️ |
| Content fluid in-app; centered max-width only for reading text | Views capped 1180px except Create grid stretches full-bleed to 1699px (`:87,89-91`) — Create is visibly wider than every other view | ⚠️ inconsistent |
| Breakpoints: sidebar collapses around M3 expanded boundary (840px; Fluent large = 640–1023), detail stacks | 1150px: Render card jumps **above** the form; 900px: horizontal nav, queue summary stranded in top strip; 640px block changes almost nothing (base 24px main padding, fixed 144px thumbs, 250px settings labels all persist) | ❌ responsive is the weakest layout area |
| Borders for elevation, shadows only floating (Geist/Fluent) | 1px borders + surface ladder ✅; but whole-card border brightens on hover anywhere (`:116`) — noisy on the big form | ✅ mostly |

### 2. Typography
| Best-in-class | Ours | Verdict |
|---|---|---|
| One sans family; Inter is #1 named app font (Linear/Raycast/Notion/Figma) | Inter variable loaded ✅; body 14/1.5, headings −0.015em tracking ✅ | ✅ aligned |
| Working weights 400/500/600; tabular numerals for metrics | 400/550/600 used; tabular-nums globally on body ✅ | ✅ |
| Heading > label hierarchy (Fluent 14 body / 20 subtitle / 28 title) | **Inverted:** panel `h2` is 12px `--muted` while inner labels are 12.5px/600 `--dim` (`:117-119`); Settings group `<h3>` has no size rule → UA default ~16.4px bold (1.17em of 14px body) (`:1115`) | ❌ |
| Mono reserved for IDs/code/shortcuts | JetBrains Mono loaded but **shadowed** by Cascadia Mono in `.mono` (`:38`) and absent in `pre.log` (`:143`) — download mostly wasted on Windows | ⚠️ |

### 3. Color & theme
| Best-in-class | Ours | Verdict |
|---|---|---|
| One token name, two values (Geist/Fluent); ≥4.5:1 text, ≥3:1 UI/focus | Full token pairs both themes + `color-scheme` ✅; white-on-violet 5.70 ✅; dark muted/faint pass AA on both surfaces (6.21–6.71 / 5.37–5.80) ✅ | ✅ architecture |
| Single sparing accent; gradients marketing-only (Linear/Vercel/Raycast) | Violet solid for actions ✅, gradient confined to logo+progress ✅ — **deliberate divergence**: creator-niche identity, already disciplined | ✅ by design |
| Light mode fully tokenized | **Light breaks:** `.okmsg` 1.52:1 on white, `.dot.yes` 1.33:1 on its tinted bg (`rgba(16,185,129,.12)` composite), `#cancel`/`#cancel-all` 1.76:1 on their `--panel2` button surface, `--faint` 3.36:1 on `--bg` (11px hints), dark `.skel` slab on white (`:135,151,160,176,25`) — all hardcoded dark-era hex | ❌ worst defect cluster |
| Focus ring ≥3:1, two-tone preferred (Fluent/Linear) | 2px `--acc-hi` outline ✅ but input focus shadow still old indigo `rgba(113,112,255,.25)` (`:122`) | ⚠️ one-line fix |

### 4. Components
| Best-in-class | Ours | Verdict |
|---|---|---|
| Controls 32–36px, radius 4–8px, cards 8–12px | Buttons 36px/r8 ✅, small 30px/r7 (off-ladder), seg ≈40px vs inputs 38px | ⚠️ minor |
| Every input type styled + visible focus | **`type=number/checkbox/file` excluded from base & focus rules** (`:120,123`) — core Settings expert fields fall back to UA styling (UA focus outline remains, but unstyled ~UA height) | ❌ |
| Two ghost systems merged; one primary pattern | `.ghost` vs `.btn-ghost` duplicated CSS (`:133,173`, both live); `.btn-solid` partially overlaps `.primary` (subset — merge needs care) | ⚠️ |
| Toasts: sandboxed, ≥24px targets, no tiny dismiss | Toasts good (role status/alert) but dismiss ≈16px target (`:199`), no stack cap/hover-pause | ⚠️ |

### 5. Settings organization (niche + general agree)
| Best-in-class | Ours | Verdict |
|---|---|---|
| Left category nav + detail pane + **search-in-settings** deep-linking the exact control; Advanced collapsed (ComfyUI dialog, Eleken/UX research) | Grouped single scroll + Expert section (segregated last group, **not collapsed**) + presets ✅; **no nav, no search** — 31 fields (schema: `pipeline_server.py:1380` SETTINGS_SCHEMA, exactly 31 keys) is past the ≤16 "just group it" point | ⚠️→❌ at current size |
| Presets over raw params; numbers only under Advanced (Descript/VEED/Leonardo) | Fast/Balanced/Best presets ✅; Expert keys segregated into own last group (not collapsed ⚠️); saves sync to Create ✅ (quality-pass fix) | ✅ presets · ⚠️ expert collapse |

### 6. Jobs & progress UX (niche benchmark: ComfyUI Job History)
| Best-in-class | Ours | Verdict |
|---|---|---|
| Docked job-panel tab (badge always visible; panel opens on click), All/Completed/Failed tabs, summary line, search/sort, thumbnail rows, copy-error on failed (ComfyUI Job History) | Active job in Create render card ✅ (bar %, stage, log, stop); History = plain table rebuilt every 15s — **rebuild destroys focus/buttons mid-Tab**, no filters/search/status tabs | ❌ biggest niche gap |
| Cancel-current vs Clear-pending distinct (ComfyUI documents these as separate actions; regressions here drew public correction commitments) | Stop rendering + Cancel-all in History exist but scattered across views | ⚠️ |
| Optimistic actions, determinate progress, exact-size skeletons | Generate double-click-guarded ✅; storyboard skeleton ≠ row shape → shift; log force-scrolls every 3s tick even if user scrolled up (`:829`) | ⚠️ |
| Diagnostics first-class: test-connection cards, copy-error, deep link to exact setting (AutoClip/ComfyUI) | Connect wizard + Studio Problems exist ✅; Problems has no auto-load/badge; grey service dots ambiguous when server down (`:61,643`) | ⚠️ |

### 7. Storyboard / media library
| Best-in-class | Ours | Verdict |
|---|---|---|
| Scene cards w/ status chips + contextual editor w/ level breadcrumb (Descript); thumbnail libraries w/ hover **and** keyboard actions (VEED/Runway) | Storyboard rows w/ stills, dots, redo/edit per scene ✅; edit form inline (destroys on rebuild after save ` :743`) | ⚠️ |
| Finished work as thumbnail cards w/ poster, duration, Re-run/Reuse (VEED/Runway/OpusClip) | History outputs = table rows + inline player (watch-player preloads first episode at init — wasted range request). No poster/duration/Re-run | ⚠️ |

### 8. Performance (single-file vanilla)
| Best-in-class | Ours | Verdict |
|---|---|---|
| `content-visibility:auto` on long lists; fixed row heights; no virtualization code needed | Storyboard/jobs unvirtualized; full `innerHTML` rebuilds (storyboard on every save/job-done; jobs every 15s even hidden) | ❌ churn |
| Skeletons exact-footprint, reduced-motion off | Skeleton reserved height wrong shape + dark mid-stop in light | ⚠️ |
| Polling pauses when hidden; rAF-batched updates | 3s/15s/30s polls run in hidden views; log read-after-write layout thrash per tick | ⚠️ |
| Fonts: self-host or system stack for local apps | Google Fonts render-blocking in `<head>` for a localhost app; full variable axis + mostly-unused mono; offline first-paint risk | ⚠️ (intent docs even said no-CDN) |

### 9. Accessibility
Present: progressbar roles, seg aria, palette dialog+focus-return, toasts live regions, reduced-motion gating, text+symbol status (not color-only). Missing: `aria-current` on nav, palette focus trap + `aria-activedescendant`, live region for job status text, labelled ↗ icon link, ≥24px targets (toast-x ~16px, checkboxes ~14px), seg labels pointing at hidden selects.

---

## Improvement plan

### Phase 0 — quick wins (small diffs; items 2, 3, 6 need the care noted, not mechanical swaps)
1. **Light-theme contrast cluster:** `.okmsg` → `var(--ok)` (5.48:1 light ✅); `.dot.yes` → `var(--ok)` + token border; `#cancel` **and `#cancel-all`** (same rule `:135`) → `var(--err)` (light `#BE123C` = 5.52:1 on `--panel2` ✅ — `--bad` light at 4.13:1 still fails AA); skeleton mid-stop → `var(--line2)` (visible pulse both themes — `--panel2` would flatline the shimmer); light `--faint` → current light `--muted` value (4.85:1 ✅, note hierarchy flattening vs muted). *(Audit §3)*
2. **Style number/checkbox/file inputs with split rules** (`:120,123`): number/file join the text-input rule; checkbox gets its own rule (`accent-color: var(--acc)` + explicit ~16–18px box) — do **not** add checkbox to the shared 38px-min-height rule.
3. **Focus ring color:** replace old indigo shadow with `color-mix(in srgb, var(--acc-hi) 25%, transparent)` (hex tokens can't go inside `rgba(var())`); drop the no-op hover border rule (`:121`, confirmed safe).
4. **Type hierarchy:** panel `h2` → 13px/600 `var(--txt)`; settings `.set-group h3` → 15px/600 rule (kill UA ~16.4px default).
5. **Storyboard images** `loading="lazy" decoding="async"`; remove watch-player preload block (Watch click handler already sets `src`).
6. **Merge duplicate settings fetchers** (`refreshSettings` + `primeOverridesFromSettings` → one fetch applying both) — halves settings GETs per pair (2→1, plus a tracks GET when a track is set); merged fn must keep the summary error text (`:1005`) and a single music preselect. ~15 lines with behaviour care.
7. **Safe-now cleanups:** duplicated `.set-group` rule (`:167-168`) and stale copy ("Dashboard did not start the redo" `:714`; readiness hint `(top of the Create tab)` `:362` — button is in Studio). **Verify-first, do not blind-delete:** `syncStudioTheme` cookie writes (dead in-page, but the `studio_theme` cookie also serves a direct :8000/v3 visit — decide deliberately); `.ghost`/`.btn-ghost` consolidation (both selectors live — needs template rewrites); `.render-card` rules are complementary, merge-only (`:88` sticky + `:169` flex).
8. **A11y one-liners:** `aria-current="page"` toggling in `showView`; `aria-label` on ↗ link; `aria-hidden` on decorative nav SVGs (~9 icons); toast-x target ≥24px.
9. **JetBrains Mono first** in `.mono`/`pre.log` (and other mono stacks `:56,150,157` if consistent use is the goal).

### Phase 1 — polish (small-medium diffs)
10. **Stop rebuild churn:** skip jobs-table `innerHTML` rebuild when payload signature unchanged; pause all pollers on `document.hidden`; log auto-scroll only when already near bottom; storyboard save updates the row in place (or restores edit state/scroll after rebuild).
11. **Settings nav + search:** sticky horizontal chip nav (group anchors) + search box filtering/highlighting fields by label — the benchmark pattern for 31-field settings; keep Expert last.
12. **Responsive fixes:** hide `#queue-summary` ≤900px; real ≤640px density (main padding 16px, `.sbrow` thumb 96px, settings label 150px); reconsider Render-card-above-form ≤1150px (keep primary action visible but don't invert form order — move only the Generate button row, or accept and document).
13. **Palette a11y:** `aria-activedescendant` + scroll-selected-into-view + minimal Tab trap; selected-row style already exists.
14. **Silent-failure surfacing:** health/jobs/outputs fetches set a visible stale/offline note instead of empty-catch blanks; service dots get an explicit "unknown" title/state.
21. **Spacing tokens:** introduce `--sp-*` ramp and burn down the 38 inline `style=` overrides + off-scale 7/9/11px one-offs (§1).
22. **Width alignment:** cap Create grid to the same 1180px measure as other views (or consciously widen all) — one measure everywhere (§1).
23. **Panel-hover noise:** remove or scope the whole-card hover border (`:116`) to interactive panels only.
24. **Control-height ladder:** align seg height to inputs (38px), fix small-button radius to the 8px ladder, toast stack cap + hover-pause (§4).
25. **Problems auto-load + badge:** load problems when Studio first opens (rate-limit-aware: issues endpoint is 6/min) and show a count badge on the Studio nav item — benchmark parity (§6).
26. **Copy-error + live regions:** "Copy error" action on failed jobs/problems lines; `aria-live` job-status text; seg labels point at visible controls instead of hidden selects (`:266→272`); skeleton blocks sized to the real storyboard row footprint (§6/§8/§9).

### Phase 2 — niche parity features (medium)
15. **History upgrade → docked job panel patterns:** All/Completed/Failed filter tabs (Failed only when failures exist; a Running filter is our addition, not ComfyUI's), summary line ("2 running · 3 queued"), search, sort by recent/duration; distinct Cancel-current vs Clear-pending buttons in one place. (ComfyUI Job History)
16. **Finished-episodes thumbnail cards:** `<video preload="metadata">` poster frames, duration/chapter/date on card, actions Watch / Download / Re-run with same settings / Make variant (9:16↔16:9). (VEED/Runway/OpusClip)
17. **"App Mode" quick-generate strip** on Create: preset-first row (episode preset drives quality/platform/style), everything else stays under Advanced. (ComfyUI App Mode, CapCut pre-generate choices)
18. **Self-host fonts** (Inter variable + JetBrains Mono woff2 under `static/fonts/`, `@font-face`): kills render-blocking CDN risk for the offline installer; fonts are OFL-licensed for bundling.
19. **Settings section nav becomes left rail** inside Settings view at wide widths (two-pane: group list 220px + fields), collapsing to chips <900px — matches benchmark pattern exactly.
20. **`content-visibility:auto`** on storyboard rows/jobs rows once heights stabilize (Phase 1 item 10 first).

### Deliberate divergences (keep, documented)
- **Violet→pink gradient** confined to logo + progress: matches creator-niche identity (Runway/Premiere-class), not Linear-style monochrome. Solid violet primary already follows the one-accent rule.
- **Google Fonts** until Phase 2 self-hosting lands — acceptable online, flagged risk offline.
- **Storyboard page-scroll** (no virtualization) until Phase 2 item 20; ~27–100 rows is fine once rebuild churn stops.

### Expected outcome
Phase 0+1 → ~8.0/10 (contrast-safe light theme, all inputs styled/focusable, no focus-destroying rebuilds, searchable settings; sidebar collapse, spacing tokens, toast cap and Problems badge included above — without them it stalls at ~7.5). Phase 2 → ~8.5/10 (job panel + card library reach niche best-in-class). Remaining known ceiling: single-file vanilla CSS limits true two-pane resizable layouts (Descript-style) — not worth a framework rewrite for this app's scale.

## Key sources
- Fluent 2 spacing/layout & elevation: https://fluent2.microsoft.design/layout · https://fluent2.microsoft.design/elevation
- Fluent 2 typography & color tokens: https://fluent2.microsoft.design/typography · https://fluent2.microsoft.design/color-tokens2
- Vercel Geist colors (token roles, borders-first): https://vercel.com/geist/colors
- Linear observed tokens (sidebar/type extractions): https://tastekit.dev/apps/linear/app/DESIGN.md · https://linear.app/now/how-we-redesigned-the-linear-ui
- Material 3 density & window size classes: https://m3.material.io/foundations/layout/grids-spacing/density · https://m3.material.io/foundations/layout/applying-layout/window-size-classes
- ComfyUI Job History / Settings / App Mode: https://docs.comfy.org/interface/job-history · https://docs.comfy.org/interface/settings/overview · https://docs.comfy.org/interface/app-mode
- Descript properties/export docs: https://help.descript.com/descript-tour/properties-panel · https://help.descript.com/hc/en-us/articles/28868035473421

*Skipped in this audit: live browser rendering (contrast computed, not measured), backend/API review. Verification pass (independent subagent) recomputed contrast spot-checks and corrected Phase-0 token choices, the Expert-collapse wording, ComfyUI tab names, and score calibration (7.0 now / ~8.0 / ~8.5) — all folded in above.*
