# UI/UX research: making ESPI live easier to use

Date: 2026-11-29. Base: `origin/main` at `fa852f0`. Scope: the Qt front end (`src/espi_live/qt_app.py`, 10,565 lines). This is a research and recommendation note. It changes no code.

## How this was done

- Read the Qt UI on current main: toolbar, controls dock, menus, status strip, tips, dialogs and the HTML guide loader.
- Searched the web for established desktop and instrument UI patterns, then read the primary sources listed at the end. Sources I could not read are marked as such, and nothing from them is presented as fact.
- Did **not** run the app, take screenshots or test with users. Every observation about the UI comes from reading code, so anything about how it *looks* or *feels* needs a check in a running window.
- Lens: the frontend-design guidance (choices specific to the subject, structure that carries information) and the senior-frontend guidance (state assumptions and verifiable targets). Its React/Next.js and bundle-size material does not apply to a Qt desktop app, so only the accessibility checklist and the "verifiable success criteria" idea are used.

## What the UI is today

| Area | What exists (verified in code) |
|---|---|
| Toolbar | One flat row: **Simple UI** toggle, view modes (Raw, Previous, Reference, Phase when a piezo is connected), Raw difference, **Record AVI**, Freeze (Space), Save frame (S), Set reference (F), Compare (C), Pixels (P), Reset last (R), Reset average (A), then a zoom cluster (slider, Fit, 1:1). Freeze, the resets and the zoom cluster are marked advanced. |
| Controls dock | Collapsible sections with aligned label columns: Cameras, Camera, iPhone, ESPI measurement, Phase shifting, Fringe enhancement, Display, Saved frame details. Section collapse state is remembered. |
| Simple UI | A toolbar toggle that hides every control not marked `basic`. Saved in `QSettings`. |
| Menus | View (docks, tips, interface size, fit/actual size, freeze, split/overlay), Devices, Help. |
| Status strip | A wrapping strip: source badge (camera or DUMMY MODE), FROZEN badge, view hint, rotating "Did you know" tip, error-report notice, rates and pixel readout. |
| Guidance | Tooltips on nearly every control (`set_tooltip`), rotating tips (`tips.py`), a bundled HTML user guide (about 50 headings), a Settings guide dialog, a What's new dialog. |
| Dialogs | Startup camera dialog (frame rate, resolution, shared-USB bandwidth estimate), DAQ dialog with a safety checklist that gates "Allow drive signals", Compare, Pixels, wiring diagram. |
| Layout | Dockable and floatable Controls and Log, layout saved and versioned (`LAYOUT_VERSION`), interface-size scaling (Ctrl +/-/0). |
| Safety cues | Red DUMMY MODE banner, title and badge so synthetic data is never mistaken for camera data. |

## What already follows good practice

These match the patterns in the research, so the recommendations below build on them instead of replacing them.

1. **Progressive disclosure exists** (Simple UI plus collapsible sections). The shape is right; see R2 for how it can be sharper.
2. **Run controls are separate from configuration.** The toolbar holds actions and the dock holds settings, the same split the navigate microscopy software documents as its "Acquisition Bar" versus "Settings Notebooks".
3. **Shortcuts are visible in the labels** ("Save frame (S)"), which is what the NN/g accelerator guidance asks for.
4. **The DAQ checklist is a forcing function** placed exactly where a mistake has a physical cost (driving a piezo).
5. **Panels detach**, which navigate also treats as a core convention.
6. **Dummy-mode labelling is redundant on purpose** (banner, title, badge, stamped frames), which is correct for an instrument where fake data must never pass as real.

## Findings from the research

- **Two levels, no more.** NN/g: designs beyond two disclosure levels "typically have low usability" because people get lost between levels; the control that reveals more must set expectations for what is behind it (information scent); several routes to the same secondary options are "rarely a good idea". Pick primary features from frequency of use plus usability testing, since analytics alone cannot separate "wanted" from "landed there by mistake".
- **Staged disclosure (wizards) suits independent steps** and is problematic when steps interact and people must go back and forth (NN/g, same article).
- **Accelerators should be additional, never the only way**; show common ones in the interface (right-aligned or in parentheses, styled apart from the label); do not push every shortcut at novices; offer a contextual hint after someone does an action the long way; a full cheat sheet is a last resort because few people look; give feedback when a shortcut runs and allow undo (NN/g accelerators article, 2024).
- **Command palettes** teach shortcuts by showing them beside each command, tolerate typos with fuzzy matching, add aliases, and filter by context (Superhuman). That blog is about an email client with hundreds of commands; this app has about 15, so the payoff is smaller (see R4).
- **Instrument UIs benefit from a fixed run-control bar, task-grouped settings and an explicit task-to-location table in the docs**, and disable controls with a stated reason when hardware is simulated or unconfigured (navigate user-interface overview). A workshop white paper recommends co-designing microscope GUIs with daily users and treats the live viewer as the hardest part to get right (search snippet; PDF not read).
- **Colormaps.** Search results consistently recommend perceptually uniform maps (viridis family, cividis for colour-vision deficiency) and warn against jet/rainbow. I could not read the cited paper (PMC6070163 returned a bot-check page), so this rests on search snippets only. Main currently has no palette selector in `processing.py`, so this is background, not an action item.

## Recommendations

Ordered by value for a lab user who wants to get from "camera on" to "saved fringe frame" with few mistakes. Effort is a rough size: S under a day, M a few days, L about a week or more.

### R1. Show the measurement sequence, not only the controls (M)

The toolbar is a flat row of about a dozen buttons whose order mixes view choice (Raw, Previous, Reference), actions (Save, Set reference) and tools (Compare, Pixels). Someone new has to know that the working order is *Raw to position, then set a reference, then watch Previous/Reference, then save*.

- Group the toolbar by task with separators and keep that order: **View** | **Reference and reset** | **Capture** (Record, Save) | **Inspect** (Freeze, Compare, Pixels) | **Zoom**.
- Make the view hint in the status strip state the *next sensible action* for the current view (for example, in Reference view with no reference: "Press F to set a reference").
- Do not build a blocking wizard: NN/g notes wizards break down when steps interact, and ESPI work moves back and forth between Raw and the difference views.

Success check: a first-time user, given a demo run, saves a reference-difference frame without opening the guide.

### R2. Tighten the two-level model and its labels (S)

- Keep exactly two levels: basic (always shown) and everything else (Simple UI off). Dialogs (Compare, Pixels, DAQ) are separate tasks, not a third level.
- "Simple UI" says how it looks, not what you get. A label with more information scent, such as **Basic controls only**, or a tooltip lead that names what is hidden (Phase shifting, Fringe enhancement, Display, resets, zoom bar), would help.
- Review the inversion that "Help tips" is hidden in Simple UI. People in the simple view are the likeliest to benefit from tips, while NN/g's point is that *accelerator* hints should wait until the basics are learned. Decide deliberately which tips are basic and show those in both modes.
- Use frequency data when choosing what is "basic". The app already uploads logs; if setting-change counts can be derived from them, use that together with a few lab sessions, not either alone.

### R3. Keep keyboard shortcuts findable without nagging (S)

- The only complete shortcut list is the tooltip of a disabled menu item ("Wheel to zoom, drag to pan, Q or Esc to quit"). A tooltip is not reachable by keyboard-only or touch users (NN/g).
- Add **Help > Keyboard shortcuts** as a small table dialog, and give each action in the menus its real shortcut text, so the menu teaches the shortcuts.
- Style the "(S)" suffix in toolbar labels lighter than the label, as NN/g suggests, so experts spot it and novices ignore it.
- Give feedback when a shortcut runs (a short status-bar message such as "Reference set"), since single-letter keys act without a click.

### R4. Do not build a command palette yet (decision)

With about 15 commands a palette adds a second route to everything, which NN/g warns against. Revisit if the command count grows (DAQ, piezo, multi-camera actions are already pushing it). If built: one shortcut opens and closes it, every row shows its shortcut, fuzzy match plus aliases, and context filters out only commands that cannot apply (Superhuman's rules).

### R5. Separate "state" from "advice" in the status strip (M)

The strip carries source, frozen, error notices, rates, the pixel readout, the view hint and rotating tips on one wrapping row.

- Keep a fixed **state** group that never wraps away: source (Camera or DUMMY), recording, frozen, armed outputs, error.
- Put advice (hint, tips) after it and let that part shrink or wrap.
- Do not rely on colour alone for state. DUMMY and FROZEN use colour badges today; the text carries the meaning, which is right, so keep text and add an icon or shape for recording and armed states.
- Stop reusing red across unrelated meanings (see "Visual direction"): the checked Raw difference button, the DUMMY badge and error text all use shades of red.
- Check whether an *armed outputs* indicator stays on screen after the DAQ checklist is accepted. I did not verify this; if it is only in the DAQ dialog, add it to the state group.

### R6. Accessibility floor for a lab PC (M)

Measured in `qt_app.py`: 1 `setAccessibleName`/`setAccessibleDescription` call and 0 `setTabOrder` calls, with 38 `setStyleSheet`/`_styled` call sites and about a dozen distinct hard-coded hex colours.

- Add accessible names to the image view, the zoom slider and any icon-only status-bar button (Check for updates, Request feature, Open in Codex).
- Set a deliberate tab order: toolbar, then Controls dock top to bottom, then log.
- Move the hex colours into one small token table (see "Visual direction") so contrast can be checked once. Target WCAG AA contrast (4.5:1 for text) for badges and banners, and verify the dark theme: some styles use `palette(...)` and some use fixed colours.
- Visible keyboard focus on checkable toolbar buttons.

### R7. Say why a control is unavailable (S)

Several controls depend on hardware ("Needs two processing cameras", Phase needs a piezo, exposure and gain are simulated in dummy mode). Where a control is disabled or hidden by state, show the reason in its tooltip and, for hidden ones such as Phase, say in the view hint how to get it. Navigate's docs call out disabled states for simulated hardware as an explicit convention.

### R8. Layout presets by task (M)

Docks already float and save. Add three one-click presets in View, **Align** (image large, Camera section only), **Measure** (toolbar plus Phase/ESPI sections) and **Review** (Compare/Pixels, log hidden), instead of asking people to arrange panels by hand. Keep `LAYOUT_VERSION` bumping so old saved layouts do not fight the presets.

### R9. A task-to-location table in the guide (S)

Navigate's guide opens with a table: "to do X, go to Y". The bundled guide has about 50 headings but starts from features. Add a table near the top, for example: *position the sample: Raw view, Camera section; compare to a start state: Set reference, Reference view; inspect single pixels: Pixels (P)*.

### R10. First run (S to M)

The startup camera dialog is the one blocking step and it is well scoped (independent per-camera choices, bandwidth estimate). Do not extend it. For everything after it, a dismissible, non-blocking "Getting started" strip with three checks (see live image, set reference, save a frame) would give a new user a path without a wizard. Hide it permanently once the three have been done once.

## Visual direction (frontend-design lens)

The subject is a measurement instrument whose product is the image. The chrome should recede and one accent should mean one thing.

- **Neutral chrome, image as the hero.** Keep the system theme for panels so light and dark both work; avoid decorative cards, gradients and per-section colours.
- **One state palette, used only for state, one meaning per colour.** Colours in use today (verified in `qt_app.py`): green `#1f6f3f` Camera badge; dark red `#8b0000` DUMMY banner and badge; amber `#e0a000` FROZEN badge; red `#c03030` the checked Raw difference button; red `#c00000` error and safety text; red `#c62828` the USB over-budget total; orange `#d9480f` the piezo role in the DAQ dialog. Dark red therefore means three different things (synthetic data, a processing mode, a fault). Give each state one colour, name the tokens once, and check AA contrast on both themes. Raw difference is a *mode*, so it should look like the other checked mode buttons or use a non-alarm accent, keeping red for DUMMY and faults.
- **Type.** Use the platform UI font for controls and a monospace face only for numbers that must align (pixel readout, exposure, gain, rates, log). Sentence-case labels, as the code already does. Avoid all-caps eyebrows and decorative labels.
- **Copy.** Name actions the way the lab does and keep the same name through the flow ("Save frame" then "Frame saved"). Keep error messages specific about what failed and what to do.
- **Motion.** None needed; a status-bar message and a one-shot highlight on the changed control is enough. Do not animate the image area.

## Assumptions to confirm (from the senior-frontend checklist)

The skill asks for four assumptions before recommending anything. These are my working values; please correct them.

1. **Primary device:** the Windows camera PC (one or two monitors, mouse and keyboard, possibly remote-desktop). Because of remote sessions, the CPU fallback view must stay usable.
2. **Responsiveness target:** the live image keeps its current display rate; UI changes must not add work on the display path (the engine already runs off the UI thread).
3. **Audience:** lab users with ESPI knowledge but little software experience; developers use the same build.
4. **Accessibility target:** WCAG AA for text contrast and keyboard operation, best effort otherwise. No named accessibility owner yet.

## Verifiable success criteria

- **Task time:** in a session with three lab users on the demo source, each completes "set a reference and save a difference frame" with no help in under two minutes. Record the time before and after R1 to R3.
- **Discoverability:** each shortcut in the list is reachable from Help > Keyboard shortcuts and the menus (checked by reading the menu actions).
- **Accessibility:** zero unnamed interactive widgets (a script can walk the widget tree), contrast at least 4.5:1 for every status colour in both themes, full tab-through of toolbar and dock.
- **No regressions:** the existing UI tests pass, and `py_compile` passes on changed files.

## Suggested order

1. R3, R2, R7, R9 (small, low risk, no layout change).
2. R1 and R5 together (they touch the same toolbar and status strip).
3. R6 (needs the colour tokens from R5).
4. R8 and R10 once the above is in and tested with lab users.
5. R4 only if the command count keeps growing.

## Sources

Read in full:

- Nielsen Norman Group, *Progressive Disclosure*: https://www.nngroup.com/articles/progressive-disclosure/
- Nielsen Norman Group, *Accelerators Maximize Efficiency in User Interfaces* (2024): https://www.nngroup.com/articles/ui-accelerators/
- navigate microscope control software, *UI Overview*: https://thedeanlab.github.io/navigate/02_user_guide/03_user_interface_walkthrough/01_ui_overview.html
- Superhuman, *How to build a remarkable command palette* (2021): https://blog.superhuman.com/how-to-build-a-remarkable-command-palette/

Used from search-result summaries only (not opened):

- *Software for Microscopy Workshop White Paper*: https://arxiv.org/pdf/2005.00082
- ICALEPCS 2019 beamline-control UI paper: https://epaper.kek.jp/icalepcs2019/papers/tucpr05.pdf
- Colormap guidance (viridis, cividis, avoid jet): PMC6070163 returned a bot-check page and could not be read: https://pmc.ncbi.nlm.nih.gov/articles/PMC6070163
