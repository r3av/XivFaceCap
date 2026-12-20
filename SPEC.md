# XivFaceCap — Specification & Multi-Agent Wave Plan

## 1. Overview & Goals

**XivFaceCap** is a lightweight, decoupled **Final Fantasy XIV Dalamud plugin (API Level 15, .NET 10.0, Patch 7.5x)** that captures facial expressions from an **iPhone (ARKit)**, **VMC OSC sender**, or **browser webcam (MediaPipe WASM)**, normalizes them into the **52 canonical Apple ARKit blendshapes**, and applies them as pose-delta transforms onto:

1. **Feature A (MVP — Waves 0–3):** The target actor inside **GPose** (`IClientState.IsGPosing`), with live preview, neutral calibration, 5 VTuber macro sliders, a **Lock / Freeze Pose** hotkey, and optional one-click **Bake Expression to Brio** IPC snapshot.
2. **Feature B (Wave 4 / Phase 5, after Feature A is stable):** An isolated offscreen **`CharaView`** bust preview rendered inside a borderless, click-through (`ImGuiWindowFlags.NoInputs`) ImGui corner overlay (bottom-left or bottom-right) for streaming/VTuber corner rigs.

---

## 2. Target User Flows

### Flow 1 — First-Run 3-Step Onboarding Wizard (`MainWindow`)
Triggered automatically when no active `RigPoseProfile` exists (or re-runnable on demand):
1. **Pick Source:** Choose **Browser Webcam**, **iPhone (iFacialMocap)**, or **VMC OSC**.
   - Displays local PC IPv4 addresses with a **Copy** button, active ports (`49983`, `39539`, `39540`), and a **Launch Webcam Tracker** button (`http://127.0.0.1:<port>/`).
   - Displays a clear live status pill: `Waiting…`, `Connected · XX FPS`, or `No packets — check Windows Firewall / iOS Local Network`.
2. **Auto-Detect Race / Profile:** While in GPose, reads the target actor's race, tribe, gender, and head ID (`GposeActorService`), matches an existing profile, or runs the 5-second **Auto-Bootstrap Expression Profiler** (`SkeletonScanner`) to sample built-in FFXIV expressions relative to neutral.
3. **Look Straight & Calibrate:** Captures a 1.5-second baseline ("Rest Face") in `NeutralCalibrator` and exits the wizard to the compact main controls.

### Flow 2 — Live GPose Face Capture (Feature A)
- Active **only** when `IClientState.IsGPosing == true`.
- Applies pose-delta blends post-animation via `PoseHookService.WriteFaceDeltas(...)` so idle/emote ticks do not snap the face back.
- Header controls:
  - **Calibrate** button + bindable hotkey.
  - **Lock / Freeze Pose** button + bindable hotkey (holds current `BoneDelta[]` snapshot for screenshots).
  - **Open Profiles Folder** button.
  - Optional **Bake Expression to Brio** button (one-shot IPC call; **never** writes per-frame to Brio's undo stack).
- Conflict warnings: non-blocking banner if Brio Face Control or GPose "Look at camera" is active.
- **5 Macro Sliders** (each with live `IN → OUT` indicator dots):
  1. *Mouth Open Threshold*
  2. *Eye Blink Offset*
  3. *Smile / Brow Sensitivity*
  4. *Smoothing*
  5. *Head / Body Follow*
- **Tracking-Lost Fallback (>500 ms without packet):** User selects **Freeze last pose** or **Fade back to neutral**.

### Flow 3 — Zero-Install Browser Webcam Tracking
- User clicks **Launch Webcam Tracker** (opens `http://127.0.0.1:<port>/` served directly by the plugin's `WebSocketTrackerServer`).
- Browser loads `@mediapipe/tasks-vision` `FaceLandmarker` from pinned CDN (`runningMode: "VIDEO"`, `outputFaceBlendshapes: true`, `outputFacialTransformationMatrixes: true`).
- **Camera preview defaults to OFF** for streamer privacy (explicit opt-in toggle to preview).
- Streams compact JSON frames to `ws://127.0.0.1:<port>/ws` on the same port.

### Flow 4 — Offscreen `CharaView` Corner Overlay (Feature B — Wave 4)
- Renders an isolated bust preview mirroring the local player's appearance via `CharaView` (not `CharaViewPortrait`) with fixed studio lighting and subtle head/neck/shoulder tilt.
- Rendered inside a borderless, click-through (`NoInputs`) ImGui window snapped to bottom-left or bottom-right.
- Controls: **Horizontal Mirror** toggle, independent **30 / 60 FPS cap**, **auto-pause during loading screens**, transparent `(0,0,0,0)` clear verified first with `#00FF00` chroma-key fallback for OBS Window/Game Capture.
- Isolated failure boundary: any `CharaView` exception or patch incompatibility disables Feature B gracefully without affecting Feature A.

### Flow 5 — Diagnostics & Auto-Bootstrap (`DebugTab`)
- Read-only live 52-blendshape meters.
- Live scanned Dawntrail head bone names & rest transforms (`SkeletonScanner`).
- Manual trigger for the 5-second expression-diff auto-bootstrapper and profile JSON export.

---

## 3. Explicit Non-Goals (Strict Scope Boundaries)

Agents MUST NOT implement any of the following:
- **No** external modder IPC API (`XivFaceCap.Api`, `ExpressionMixer`, `ClipPlayer`, `.xfc.json` clips, or scripting languages).
- **No** Python sidecar, OpenCV, PyInstaller bundles, or `SidecarProcessManager`.
- **No** `IBoneOutputSink` class hierarchy — both Feature A and Feature B call one minimal unsafe helper: `unsafe void WriteFaceDeltas(hkaPose* targetPose, ReadOnlySpan<BoneDelta> deltas)`.
- **No** `Spout2.NET` integration or custom DX11 `AlphaBlitPass` shaders in initial builds.
- **No** manual Euler-degree `BoneMapperWindow` as the primary workflow, and **no** summing weighted Euler degrees anywhere in the codebase.
- **No** full-body tracking in MVP (only keep `/VMC/Ext/Bone/Pos` parsing non-breaking for future expansion).
- **No** ML/neural reenactment, custom MLP calibration, audio/telemetry-driven VTubing, Havok `.pap` injection, external WebGPU renderers, or world-space skybox clones.
- **No** guessing or fabricating native memory offsets, `FFXIVClientStructs` layouts, or removed pre-Dawntrail bone names (`j_f_ulip`, `j_f_dlip`, `j_f_face`).

---

## 4. Data Contracts, Storage Schemas & Signal Math

There is no SQL database. Persistence uses Dalamud's plugin configuration JSON and profile JSON files stored in Dalamud's plugin config directory (`IDalamudPluginInterface.ConfigDirectory`).

### 4.1 Core Domain Models (Locked in Wave 0 — `XivFaceCap.Core/Model/`)

| Type | Kind | Fields / Contract |
|---|---|---|
| `BlendShapeId` | `enum` (`0..51`) | Canonical 52 Apple ARKit blendshapes (`BrowDownLeft` .. `TongueOut`) + bidirectional canonical camelCase name map (`"browDownLeft"`, `"jawOpen"`, etc.). |
| `TrackingSourceKind` | `enum` | `None`, `IFacialMocap`, `VmcOsc`, `BrowserWebcam`. |
| `FaceTrackingFrame` | `sealed record` / immutable snapshot | `float[] BlendShapes` (length 52, clamped `[0, 1]`), `Quaternion HeadRotation`, `Quaternion LeftEyeRotation`, `Quaternion RightEyeRotation`, `long TimestampUtcTicks`, `TrackingSourceKind Source`. |
| `FrameMailbox` | Lock-free single-slot container | Atomic `Interlocked.Exchange` write / `Volatile.Read` read. Tracks `LastPacketUtcTicks`, rolling FPS estimate, and `DroppedOrOverwrittenCount`. Consumers always read newest frame—never queue stale frames. |
| `BoneDelta` | `readonly record struct` | `string BoneName`, `Vector3 TranslationDelta`, `Quaternion RotationDelta`. |
| `ActorFaceMetadata` | `readonly record struct` | `uint ObjectId`, `byte RaceId`, `byte TribeId`, `byte Gender`, `byte HeadId`, `float HeadScale`. |
| `ScannedBoneInfo` | `readonly record struct` | `int Index`, `string Name`, `int ParentIndex`, `Vector3 RestTranslation`, `Quaternion RestRotation`, `Vector3 RestScale`. |
| `SkeletonScanSnapshot` | `sealed record` | `ActorFaceMetadata Actor`, `IReadOnlyList<ScannedBoneInfo> Bones`, `DateTimeOffset CapturedUtc`. |

### 4.2 Profile JSON Schema (`RigPoseProfile`, `schemaVersion: 1`)
Stored under `<PluginConfigDir>/profiles/<id>.json`. Shipped default at `src/XivFaceCap.Plugin/Profiles/dawntrail_base_template.json` is a schema-valid empty/template profile populated in-game via `SkeletonScanner`.

```json
{
  "schemaVersion": 1,
  "id": "dawntrail_base_template",
  "name": "Dawntrail Base Template",
  "raceId": 0,
  "tribeId": 0,
  "gender": 0,
  "headId": 0,
  "referenceHeadScale": 1.0,
  "source": "template",
  "createdUtc": "2026-01-01T00:00:00Z",
  "entries": {
    "jawOpen": [
      {
        "boneName": "j_f_ago",
        "translation": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0]
      }
    ]
  }
}
```
Validation rules (`ProfileSerializer`):
- `schemaVersion` must equal `1`.
- Every key in `entries` must match a canonical `BlendShapeId` name.
- `translation` must have 3 finite floats; `rotation` must have 4 finite floats (normalized on load; zero-norm rejected).
- `referenceHeadScale` must be `> 0`.

### 4.3 Plugin Configuration Schema (`Configuration : IPluginConfiguration`)
- `Version = 1`
- `ActiveSource`: `TrackingSourceKind` (default `BrowserWebcam`)
- `PhoneIpAddress`: `string` (default `""`)
- `IFacialMocapPort`: `int` (default `49983`)
- `VmcOscPort`: `int` (default `39539`)
- `WebTrackerPort`: `int` (default `39540`)
- `TrackingLostMode`: `Freeze | FadeToNeutral` (default `FadeToNeutral`), `TrackingLostTimeoutMs = 500`, `FadeToNeutralSeconds = 0.5f`
- `BlinkLinkMode`: `Auto | Always | Off` (default `Auto`), `BlinkLinkYawDegrees = 20f`
- `MacroSettings`: `MouthOpenThreshold`, `EyeBlinkOffset`, `SmileBrowSensitivity`, `Smoothing`, `HeadBodyFollow` (normalized floats with clamped ranges)
- `ActiveProfileId`: `string`
- `WizardCompleted`: `bool`
- `CalibrateHotkey` / `FreezePoseHotkey`: virtual-key + modifier structs
- `StreamRig`: `{ Enabled, Corner (BottomLeft|BottomRight), HorizontalMirror, FpsCap (30|60), UseChromaKey, ChromaKeyHex ("#00FF00") }`

### 4.4 Signal Conditioning & Pose-Delta Math
Execution order per render tick:
1. `FrameMailbox.TryReadLatest()` + tracking-lost check (`> 500 ms` → Freeze or linear fade toward neutral).
2. `NeutralCalibrator`: subtracts 1–2s baseline averages + configurable deadzone, clamps `[0, 1]`.
3. `OneEuroFilter`: per-channel adaptive low-pass smoothing (parameterized by *Smoothing* macro slider).
4. `EyeBlinkLinker`: when `Always`, or `Auto` with `|headYaw| > 20°`, links `EyeBlinkLeft` & `EyeBlinkRight` to `max` / weighted average to prevent far-eye flutter.
5. Macro slider shaping (*Mouth Open Threshold*, *Eye Blink Offset*, *Smile / Brow Sensitivity*, *Head / Body Follow*).
6. `PoseDeltaSolver`:
   - Accumulates overlapping deltas per bone strictly in local bone space (**no Euler degree summing**):
     - **Rotation:** Ensure hemisphere consistency ($q.w \ge 0$), convert each delta quaternion to its axis-angle rotation vector $\vec{\omega}_i = \log(\Delta q_i)$, accumulate $\vec{\omega} = \sum_i w_i \vec{\omega}_i$, clamp magnitude $\|\vec{\omega}\| \le \theta_{\max}$, and map back via $\exp(\vec{\omega})$ to a normalized unit `Quaternion`.
     - **Translation:** Linear weighted sum scaled by `actorHeadScale / profile.ReferenceHeadScale` and clamped to safe bounds.
   - Emits compact `ReadOnlySpan<BoneDelta>` for `WriteFaceDeltas`.

---

## 5. Network Interfaces, Wire Contracts & Security Model

### 5.1 Security & Trust Model (No Cloud Auth)
- **Local-only plugin:** No user accounts, remote servers, or API secrets.
- **Loopback enforcement:** `WebSocketTrackerServer` binds strictly to `IPAddress.Loopback` (`127.0.0.1`) using `TcpListener` + `WebSocket.CreateFromStream` (avoids Windows `HttpListener` URLACL admin requirements).
- **Origin & payload hardening:** WebSocket upgrades reject non-loopback `Origin` headers (allows `http://127.0.0.1:<port>` and `http://localhost:<port>`). Max WebSocket message size: `64 KB`. Only one active webcam client at a time (new valid connection cleanly closes previous client).
- **UDP hardening:** `IFacialMocapProvider` and `VmcOscProvider` bind user-configured UDP ports and silently discard malformed, oversized (`> 64 KB`), or unrecognized datagrams without throwing or log-flooding.
- **Webcam privacy:** MediaPipe runs 100% client-side in browser WASM; `<video>` preview defaults to **OFF**.

### 5.2 Local HTTP + WebSocket Routes (`WebSocketTrackerServer`, `127.0.0.1:<port>`, default `39540`)

| Method & Path | Response / Wire Contract |
|---|---|
| `GET /` | `200 OK` (`text/html; charset=utf-8`), serves `src/web-tracker/index.html`. |
| `GET /tracker.js` | `200 OK` (`application/javascript; charset=utf-8`), serves `src/web-tracker/tracker.js`. |
| `GET /health` | `200 OK` (`application/json`): `{ "status": "ok", "protocolVersion": 1, "wsPath": "/ws" }`. |
| `GET /ws` (`Upgrade: websocket`) | RFC 6455 WebSocket stream. Rejects invalid `Origin` with `403 Forbidden`. |

**WebSocket Client → Plugin JSON Frame (`v: 1`):**
```json
{
  "v": 1,
  "ts": 1734700000123,
  "bs": {
    "jawOpen": 0.42,
    "eyeBlinkLeft": 0.10
  },
  "head": [0.0, 0.0, 0.0, 1.0],
  "eyeL": [0.0, 0.0, 0.0, 1.0],
  "eyeR": [0.0, 0.0, 0.0, 1.0]
}
```
- `bs`: sparse or full map of canonical camelCase ARKit blendshape names → float `[0, 1]` (missing keys default to `0f`; out-of-range values clamped).
- `head`, `eyeL`, `eyeR`: optional `[x, y, z, w]` unit quaternions (default `[0, 0, 0, 1]`).
- **Plugin → Client Status Message:** `{ "v": 1, "type": "status", "connected": true }`.

### 5.3 iFacialMocap UDP v2 (`IFacialMocapProvider`, UDP `49983`)
- **Outbound Handshake** (sent to `<phoneIP>:49983` or optional broadcast `255.255.255.255:49983`):
  `iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719|sendDataVersion=v2`
- **Inbound Datagram Format:** `|`-separated entries.
  - Blendshapes: `<name>&<value>` where `<value>` is `0..100` (including negative floats from FaceMotion3D), divided by `100f` and clamped `[0, 1]`.
  - Pose transforms: `=head#<rx>,<ry>,<rz>,<tx>,<ty>,<tz>`, `rightEye#<rx>,<ry>,<rz>`, `leftEye#<rx>,<ry>,<rz>` (Euler degrees converted to `Quaternion`).

### 5.4 VMC OSC UDP (`VmcOscProvider`, UDP `39539`)
- Zero-dependency internal OSC 1.0 parser supporting single messages and `#bundle` packets.
- `/VMC/Ext/Blend/Val` (`string name`, `float value`): stages blendshape value (case-sensitive ARKit & standard VRM aliases mapped cleanly).
- `/VMC/Ext/Blend/Apply` (no args): commits staged blendshapes + latest head/eye rotations to `FrameMailbox`.
- `/VMC/Ext/Bone/Pos` (`string bone`, `float px, py, pz, qx, qy, qz, qw`): updates `Head`, `LeftEye`, `RightEye` quaternions; ignores other body bones without error.

### 5.5 Brio IPC Bridge (`BrioIpcBridge`, Wave 3)
- Runtime-discovered via Dalamud IPC subscribers; checks Brio API version first.
- Graceful fallback (`IsAvailable = false`) whenever Brio is not installed or IPC signature differs.
- Actions: detect active Brio posing/face-control conflict, optional actor freeze, one-shot **Bake Expression to Brio** snapshot.

---

## 6. Repository Layout

```text
XivFaceCap/
├── SPEC.md
├── AGENTS.md
├── XivFaceCap.sln
├── Directory.Build.props
├── .editorconfig
├── .env.example
├── scripts/
│   └── hydrate-worktree-env.sh
├── src/
│   ├── XivFaceCap.Core/                 # Pure .NET 10 library (zero Dalamud/FFXIV/NuGet deps)
│   │   ├── Model/
│   │   ├── Providers/
│   │   ├── Processing/
│   │   └── Profiles/
│   ├── XivFaceCap.Plugin/               # Dalamud API 15 plugin host (Dalamud.NET.Sdk 15.0.0)
│   │   ├── Plugin.cs
│   │   ├── Configuration.cs
│   │   ├── XivFaceCap.Plugin.json
│   │   ├── Game/
│   │   ├── StreamRig/                   # Wave 4 (Phase 5) only
│   │   ├── UI/
│   │   └── Profiles/
│   └── web-tracker/                     # Static zero-build browser page
│       ├── index.html
│       └── tracker.js
└── tests/
    └── XivFaceCap.Core.Tests/           # xUnit tests
```

---

## 7. Multi-Agent Wave Plan

> **Stop for human review & merge gate after every wave.** Parallel workers operate in isolated Git worktrees and MUST NOT edit files outside their assigned folder slice.

### Wave 0 (Serial — 1 agent on `main`): Bootstrap, Contracts & Smoke Test
- **Owns:** Solution root (`XivFaceCap.sln`, `Directory.Build.props`, `.editorconfig`, `.gitignore`, `.env.example`, `scripts/hydrate-worktree-env.sh`), `.csproj` files, locked contracts in `src/XivFaceCap.Core/Model/`, `src/XivFaceCap.Core/Providers/IFaceTrackingSource.cs`, `src/XivFaceCap.Core/Processing/ITrackingPipeline.cs`, `src/XivFaceCap.Core/Processing/MacroSettings.cs`, `src/XivFaceCap.Core/Profiles/RigPoseProfile.cs`, minimal compiling stub for `src/XivFaceCap.Plugin/` (`Dalamud.NET.Sdk` `15.0.0`, `EnableWindowsTargeting=true`, optional `DALAMUD_HOME` override, `Profiles/dawntrail_base_template.json`), and `tests/XivFaceCap.Core.Tests/SmokeTests.cs`.
- **Exit Gate:** `dotnet restore`, `dotnet build XivFaceCap.sln`, `dotnet test`, and `dotnet format --verify-no-changes` all pass cleanly on `main`.

### Wave 1 (Parallel — 3 flat workers in isolated worktrees): Core Engine & Web Tracker *(Phase 1)*
Depends on Wave 0 contracts on `main`.

| Worker | Disjoint Folder Ownership | Deliverables |
|---|---|---|
| **1A — Providers** | `src/XivFaceCap.Core/Providers/` (excl. locked `IFaceTrackingSource.cs`), `tests/XivFaceCap.Core.Tests/Providers/` | `IFacialMocapProvider.cs`, `OscPacketParser.cs`, `VmcOscProvider.cs`, `WebSocketTrackerServer.cs` (HTTP static server + RFC 6455 WS upgrade on `127.0.0.1`) + xUnit tests for v2 `&` parsing (incl. negative values), OSC error handling, WS JSON/Origin validation, and `FrameMailbox` concurrency. |
| **1B — Processing & Profiles** | `src/XivFaceCap.Core/Processing/` (excl. locked interfaces), `src/XivFaceCap.Core/Profiles/` (excl. locked DTO), `tests/XivFaceCap.Core.Tests/Processing/`, `tests/XivFaceCap.Core.Tests/Profiles/` | `NeutralCalibrator.cs`, `OneEuroFilter.cs`, `EyeBlinkLinker.cs`, `PoseDeltaSolver.cs`, `TrackingPipeline.cs` (incl. >500 ms Freeze/Fade), `ProfileSerializer.cs` + xUnit tests for filter stability, blink linking, overlapping quaternion delta blending, and profile JSON validation. |
| **1C — Web Tracker** | `src/web-tracker/` | `index.html` + `tracker.js` using pinned `@mediapipe/tasks-vision` `FaceLandmarker`, camera selector, preview **OFF by default**, auto-reconnect to `ws://127.0.0.1:<port>/ws`, emitting locked `v: 1` JSON frames. |

- **Exit Gate:** All 3 worktrees merge cleanly to `main`; `dotnet test` passes 100%; `web-tracker/` matches `WebSocketTrackerServer` routes and JSON schema.

### Wave 2 (Parallel — 2 flat workers in isolated worktrees): Plugin Skeleton, GPose Gate & Read-Only `SkeletonScanner` *(Phase 2)*
Depends on Wave 1 on `main`. **Mandatory pre-step:** Inspect actual restored `Dalamud` and `FFXIVClientStructs` assemblies in NuGet cache before writing any `unsafe` code.

| Worker | Disjoint Folder Ownership | Deliverables |
|---|---|---|
| **2A — Plugin Host & Read-Only Game Services** | `src/XivFaceCap.Plugin/Plugin.cs`, `Configuration.cs`, `Game/GposeActorService.cs`, `Game/SkeletonScanner.cs`, `Profiles/dawntrail_base_template.json` | `IAsyncDalamudPlugin` lifecycle, `/facecap` command, config persistence, `GposeActorService` (`IsGPosing`, `IPlayerState`/`IObjectTable`, race/head ID), read-only `SkeletonScanner` (live Dawntrail bone dump + 5-second built-in expression-diff auto-bootstrapper). **No native pose writes yet.** |
| **2B — Debug UI** | `src/XivFaceCap.Plugin/UI/DebugTab.cs`, `src/XivFaceCap.Plugin/UI/UiHelpers.cs` | Read-only 52-blendshape live meters, scanned bone table, Auto-Bootstrap Profiler trigger button, and JSON export controls. |

- **Exit Gate:** Clean `dotnet build` against Dalamud API 15 SDK + `dotnet test` green + read-only Dawntrail bone dump verified in GPose.

### Wave 3 (Parallel — 3 flat workers + brief coordinator wiring): Live GPose Hook, VTuber UX & Brio IPC *(Phases 3–4)*
Depends on Wave 2 on `main`. Workers do NOT edit `Plugin.cs` (coordinator wires services into `Plugin.cs` after merging 3A–3C).

| Worker | Disjoint Folder Ownership | Deliverables |
|---|---|---|
| **3A — Pose Hook** | `src/XivFaceCap.Plugin/Game/PoseHookService.cs` | Post-animation hook + single shared unsafe helper `WriteFaceDeltas(hkaPose*, ReadOnlySpan<BoneDelta>)`. Safe jaw-only (`j_f_ago`) test mode up to full face + head/eye rotation, Lock/Freeze pose state, GPose "Look at camera" warning flag. |
| **3B — Brio IPC** | `src/XivFaceCap.Plugin/Game/BrioIpcBridge.cs` | Runtime-checked Brio IPC subscriber: face-control conflict detection, optional actor freeze, one-shot **Bake Expression to Brio** snapshot, graceful fallback when absent/mismatched. |
| **3C — VTuber UX** | `src/XivFaceCap.Plugin/UI/MainWindow.cs`, `OnboardingWizard.cs`, `NetworkDiagnostics.cs` | 3-step onboarding wizard, local IPv4 list + Copy button, active ports + status pill, Calibrate/Freeze buttons + hotkeys, Open Profiles Folder, 5 macro sliders with live `IN → OUT` dots, tracking-lost selector, conflict warning banners. |

- **Exit Gate:** Coordinator wires `Plugin.cs`; `dotnet build` & `dotnet test` green; Feature A verified end-to-end in GPose with iPhone ARKit and browser `web-tracker/`.

### Wave 4 (Serial — 1 agent): Feature B Offscreen `CharaView` Corner Rig *(Phase 5)*
Depends on Feature A (Wave 3) being stable on `main`.
- **Owns:** `src/XivFaceCap.Plugin/StreamRig/CharaViewRigService.cs`, `src/XivFaceCap.Plugin/StreamRig/CornerOverlayWindow.cs`, plus minimal toggle hook in `Plugin.cs` / `MainWindow.cs`.
- **Deliverables:** Isolated `CharaView` bust preview mirroring local player appearance, fixed studio lighting, subtle head/neck/shoulder tilt, click-through (`NoInputs`) corner window (bottom-left / bottom-right), Horizontal Mirror toggle, independent 30/60 FPS cap, loading-screen auto-pause, transparent clear check with `#00FF00` chroma-key fallback, and full exception isolation so `CharaView` failures never degrade Feature A.
- **Exit Gate:** Clean build & tests; Feature A confirmed unaffected when `CharaView` is disabled or throws.
