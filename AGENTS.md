# AGENTS.md — XivFaceCap Repository Contract

Read `SPEC.md` before making changes. This file defines exact toolchain versions, commands, architectural invariants, and repository boundaries for XivFaceCap v2.0.

---

## 1. Stack & Toolchain

- **Runtime / SDK:** `.NET 10.0` (SDK `10.0.115+`), C# latest, `<Nullable>enable</Nullable>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
- **Plugin SDK:** `Dalamud.NET.Sdk` `15.0.0` (Dalamud API Level 15, FFXIV Patch 7.5x), `<EnableWindowsTargeting>true</EnableWindowsTargeting>` so Linux agents/CI compile `XivFaceCap.Plugin` cross-platform. Optional local Windows `DALAMUD_HOME` override via `.env`.
- **`XivFaceCap.Core` Dependencies:** **Zero third-party NuGet packages.** Use .NET 10 BCL only (`System.Numerics`, `System.Net.Sockets`, `System.Text.Json`) plus our internal zero-dependency OSC 1.0 parser and pure-BCL `MediaPipeFaceMath`.
- **`XivFaceCap.Plugin` Native Tracking Dependencies:** `Microsoft.ML.OnnxRuntime` (`1.22.1`, CPU/AVX2 x64) with `onnxruntime.dll` resolved via `OnnxNativeLoader` (`NativeLibrary.SetDllImportResolver`) for Dalamud's `AssemblyLoadContext`, plus Dalamud API 15's bundled `TerraFX.Interop.Windows` for native Windows MediaFoundation webcam capture (`MediaFoundationCamera`).
- **Tests (`XivFaceCap.Core.Tests`):** `xUnit` (`xunit`, `xunit.runner.visualstudio`, `Microsoft.NET.Test.Sdk`).

---

## 2. Standard Commands

Run from the repository (or worktree) root:

```bash
# Restore dependencies
dotnet restore XivFaceCap.sln

# Build full solution (Core + Plugin + Tests)
dotnet build XivFaceCap.sln -c Release --no-restore

# Build Core only (fast loop)
dotnet build src/XivFaceCap.Core/XivFaceCap.Core.csproj

# Run full test suite
dotnet test XivFaceCap.sln -c Release --no-build

# Run a single test class / filter
dotnet test tests/XivFaceCap.Core.Tests/XivFaceCap.Core.Tests.csproj --filter "FullyQualifiedName~<TestClassName>"

# Lint / formatting check
dotnet format XivFaceCap.sln --no-restore --verify-no-changes

# Hydrate optional local .env (e.g. DALAMUD_HOME) into a fresh Git worktree
./scripts/hydrate-worktree-env.sh <path-to-worktree>
```

---

## 3. Architectural & Safety Invariants

1. **Pure Core Boundary:** `src/XivFaceCap.Core/` MUST NEVER reference Dalamud, `FFXIVClientStructs`, ImGui, ONNX Runtime, or Windows-only APIs.
2. **Unsafe Quarantine:** `unsafe` blocks and raw pointers are permitted **only** in these four files:
   - `src/XivFaceCap.Plugin/Tracking/MediaFoundationCamera.cs`
   - `src/XivFaceCap.Plugin/Game/PosegraphRigBuilder.cs`
   - `src/XivFaceCap.Plugin/Game/PoseHookService.cs`
   - `src/XivFaceCap.Plugin/StreamRig/CharaViewRigService.cs`
3. **Never Guess Native Internals:** Before writing any `FFXIVClientStructs`, Havok `hkaPose*`, or Windows COM/MediaFoundation code, inspect the actual restored NuGet/Dalamud assemblies and metadata. Never fabricate offsets, struct fields, or removed pre-Dawntrail bone names (`j_f_ulip`, `j_f_dlip`, `j_f_face`).
4. **Dalamud API 15 Compliance:** Implement `IAsyncDalamudPlugin`. Read local player state via `IPlayerState` and `IObjectTable` — **never** use removed `IClientState.LocalPlayer` or `LocalContentId`.
5. **Non-Blocking Thread Safety:** Never call `Thread.Sleep` or synchronous camera/network/file I/O inside Dalamud's Framework update callback. All MediaFoundation capture, ONNX inference, and UDP loops run on dedicated background threads/tasks with `CancellationToken` shutdown and clean disposal in `DisposeAsync()`.
6. **Lock-Free Frame Handoff:** Background providers publish via `FrameMailbox` (`Interlocked.Exchange`). Never queue stale tracking frames.
7. **Pose-Delta Math Only:** Never sum weighted Euler degrees. Accumulate local `BoneDelta` values using hemisphere-consistent axis-angle rotation-vector blending and head-scale-normalized translations.
8. **Single Pose Writer:** Both GPose/Brio and the offscreen `CharaView` OBS Stream Rig write facial poses through `PoseHookService.WriteFaceDeltas(hkaPose*, ReadOnlySpan<BoneDelta>)`. Do **not** create an `IBoneOutputSink` hierarchy.
9. **Local Privacy & Model Provenance:** Native webcam capture and ONNX inference run 100% locally in-process; the optional mirrored ImGui camera preview MUST default to **OFF**. Downloaded ONNX models (`face_detector.onnx`, `face_landmarks.onnx`, `face_blendshapes.onnx`) MUST be verified against pinned byte size and SHA-256 checksums before loading.
10. **Strict Scope Discipline:** Do **not** build browser web-trackers, Python sidecars, `Spout2.NET`, `.xfc.json` clips, or per-frame Brio undo writes.

---

## 4. Hard Rules for All Agents

- **Never edit files outside your assigned slice.** If a shared contract needs a change, stop and report the blocker instead of modifying shared files in a parallel worktree.
- **Never read, modify, or commit `.env` or `.env.*`** (only `.env.example` is version-controlled).
- **Never hand-edit generated files** (`bin/`, `obj/`, `*.g.cs`, NuGet lock/generated assets).
- **Never commit build artifacts or local profile dumps** containing user-specific data.

---

## 5. Worker Definition of Done

Before reporting a slice complete:
1. Only files inside your assigned ownership slice were added or modified.
2. `dotnet build XivFaceCap.sln -c Release --no-restore` succeeds with zero warnings.
3. `dotnet test XivFaceCap.sln -c Release --no-build` passes 100%.
4. `dotnet format XivFaceCap.sln --no-restore --verify-no-changes` passes cleanly.
5. Report lists touched files, tests run, and any contract or integration notes.
