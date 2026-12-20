# AGENTS.md — XivFaceCap Repository Contract

Read `SPEC.md` before making changes. This file defines exact toolchain versions, commands, architectural invariants, and multi-agent worktree boundaries.

---

## 1. Stack & Toolchain

- **Runtime / SDK:** `.NET 10.0` (SDK `10.0.115+`), C# latest, `<Nullable>enable</Nullable>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` (for new code).
- **Plugin SDK:** `Dalamud.NET.Sdk` `15.0.0` (Dalamud API Level 15, FFXIV Patch 7.5x), `<EnableWindowsTargeting>true</EnableWindowsTargeting>` so Linux agents/CI compile `XivFaceCap.Plugin` cross-platform. Optional local Windows `DALAMUD_HOME` override via `.env`.
- **`XivFaceCap.Core` Dependencies:** **Zero third-party NuGet packages.** Use .NET 10 BCL only (`System.Numerics`, `System.Net.Sockets`, `System.Net.WebSockets`, `System.Text.Json`) plus our internal zero-dependency OSC 1.0 parser.
- **Tests (`XivFaceCap.Core.Tests`):** `xUnit` (`xunit`, `xunit.runner.visualstudio`, `Microsoft.NET.Test.Sdk`).
- **Web Tracker (`src/web-tracker/`):** Zero-build static HTML + ES module JS loading pinned `@mediapipe/tasks-vision` from CDN; served directly by `WebSocketTrackerServer` on `http://127.0.0.1:<port>/`. No `node_modules` build step required (if JS tooling is ever added later, use `pnpm`).

---

## 2. Standard Commands

Run from the repository (or worktree) root:

```bash
# Restore dependencies
dotnet restore XivFaceCap.sln

# Build full solution (Core + Plugin + Tests)
dotnet build XivFaceCap.sln --no-restore

# Build Core only (fast loop)
dotnet build src/XivFaceCap.Core/XivFaceCap.Core.csproj

# Run full test suite
dotnet test XivFaceCap.sln --no-build

# Run a single test class / filter
dotnet test tests/XivFaceCap.Core.Tests/XivFaceCap.Core.Tests.csproj --filter "FullyQualifiedName~<TestClassName>"

# Lint / formatting check
dotnet format XivFaceCap.sln --verify-no-changes

# Hydrate optional local .env (e.g. DALAMUD_HOME) into a fresh Git worktree
./scripts/hydrate-worktree-env.sh <path-to-worktree>
```

---

## 3. Architectural & Safety Invariants

1. **Pure Core Boundary:** `src/XivFaceCap.Core/` MUST NEVER reference Dalamud, `FFXIVClientStructs`, ImGui, or Windows-only APIs.
2. **Unsafe Quarantine:** `unsafe` blocks and raw pointers are permitted **only** in:
   - `src/XivFaceCap.Plugin/Game/PoseHookService.cs`
   - `src/XivFaceCap.Plugin/Game/SkeletonScanner.cs`
   - `src/XivFaceCap.Plugin/StreamRig/CharaViewRigService.cs`
3. **Never Guess Native Internals:** Before writing any `FFXIVClientStructs` or Havok `hkaPose*` code, inspect the actual restored NuGet assemblies/metadata. Never fabricate offsets, struct fields, or removed pre-Dawntrail bone names (`j_f_ulip`, `j_f_dlip`, `j_f_face`).
4. **Dalamud API 15 Compliance:** Implement `IAsyncDalamudPlugin`. Read local player state via `IPlayerState` and `IObjectTable` — **never** use removed `IClientState.LocalPlayer` or `LocalContentId`.
5. **Non-Blocking Thread Safety:** Never call `Thread.Sleep` or synchronous socket/file I/O inside Dalamud's Framework update callback. All UDP/TCP/WebSocket loops run on background tasks with `CancellationToken` shutdown and clean disposal in `Dispose()`.
6. **Lock-Free Frame Handoff:** Background providers publish via `FrameMailbox` (`Interlocked.Exchange`). Never queue stale tracking frames.
7. **Pose-Delta Math Only:** Never sum weighted Euler degrees. Accumulate local `BoneDelta` values using hemisphere-consistent axis-angle rotation-vector blending and head-scale-normalized translations.
8. **Single Pose Writer:** Both Feature A and Feature B call `PoseHookService.WriteFaceDeltas(hkaPose*, ReadOnlySpan<BoneDelta>)`. Do **not** create an `IBoneOutputSink` hierarchy.
9. **Local Security & Privacy:** `WebSocketTrackerServer` MUST bind strictly to `127.0.0.1` (never `0.0.0.0`) via `TcpListener` + `WebSocket.CreateFromStream` (no Windows URLACL required), validate loopback `Origin`, and cap frames at 64 KB. Browser camera preview MUST default to **OFF**.
10. **Strict Scope Discipline:** Do **not** build anything listed under `SPEC.md` §3 Non-Goals (no `XivFaceCap.Api`, no Python sidecar, no `Spout2.NET`, no `.xfc.json` clips, no per-frame Brio undo writes).

---

## 4. Folder Ownership & Multi-Agent Worktree Rules

| Wave / Slice | Allowed Paths (Exclusive Write Scope) |
|---|---|
| **Wave 0 (Serial)** | Root config/scripts, `.csproj` files, `Core/Model/*`, `Core/Providers/IFaceTrackingSource.cs`, `Core/Processing/ITrackingPipeline.cs`, `Core/Processing/MacroSettings.cs`, `Core/Profiles/RigPoseProfile.cs`, minimal `Plugin/` stub, `Core.Tests/SmokeTests.cs` |
| **Wave 1A** | `src/XivFaceCap.Core/Providers/` (except `IFaceTrackingSource.cs`), `tests/XivFaceCap.Core.Tests/Providers/` |
| **Wave 1B** | `src/XivFaceCap.Core/Processing/` (except locked interfaces), `src/XivFaceCap.Core/Profiles/` (except `RigPoseProfile.cs`), `tests/XivFaceCap.Core.Tests/Processing/`, `tests/XivFaceCap.Core.Tests/Profiles/` |
| **Wave 1C** | `src/web-tracker/` |
| **Wave 2A** | `src/XivFaceCap.Plugin/Plugin.cs`, `Configuration.cs`, `Game/GposeActorService.cs`, `Game/SkeletonScanner.cs`, `Profiles/dawntrail_base_template.json` |
| **Wave 2B** | `src/XivFaceCap.Plugin/UI/DebugTab.cs`, `src/XivFaceCap.Plugin/UI/UiHelpers.cs` |
| **Wave 3A** | `src/XivFaceCap.Plugin/Game/PoseHookService.cs` |
| **Wave 3B** | `src/XivFaceCap.Plugin/Game/BrioIpcBridge.cs` |
| **Wave 3C** | `src/XivFaceCap.Plugin/UI/MainWindow.cs`, `OnboardingWizard.cs`, `NetworkDiagnostics.cs` |
| **Wave 4** | `src/XivFaceCap.Plugin/StreamRig/`, plus coordinator-approved minimal wiring in `Plugin.cs` / `MainWindow.cs` |

### Hard Rules for All Agents
- **Never edit files outside your assigned slice.** If a locked Wave 0 contract needs a change, stop and report the blocker instead of modifying shared files in a parallel worktree.
- **Never read, modify, or commit `.env` or `.env.*`** (only `.env.example` is version-controlled).
- **Never hand-edit generated files** (`bin/`, `obj/`, `*.g.cs`, NuGet lock/generated assets) or applied schema migrations.
- **Never commit build artifacts or local profile dumps** containing user-specific data.

---

## 5. Worker Definition of Done

Before reporting a slice complete:
1. Only files inside your assigned ownership slice were added or modified.
2. `dotnet build XivFaceCap.sln --no-restore` succeeds with zero warnings in touched files.
3. `dotnet test XivFaceCap.sln --no-build` passes 100% (including new unit tests for Core slices).
4. `dotnet format XivFaceCap.sln --verify-no-changes` passes cleanly.
5. Report lists touched files, tests run, and any contract or integration notes for the coordinator.
