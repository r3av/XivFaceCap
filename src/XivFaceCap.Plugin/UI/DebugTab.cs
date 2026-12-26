using System.Globalization;
using System.Numerics;
using System.Text;
using Dalamud.Bindings.ImGui;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Diagnostic ImGui tab displaying live GPose actor status, skeleton scanning,
/// auto-bootstrap profiling, scanned Dawntrail bone transforms, and ARKit blendshape meters.
/// </summary>
public sealed class DebugTab
{
    private const float BlendShapeZeroThreshold = 0.01f;
    private const float BonesTableHeight = 240f;
    private const float BlendShapesTableHeight = 260f;
    private const int FilterMaxLength = 128;

    private static readonly ImGuiTableFlags ScrollTableFlags =
        ImGuiTableFlags.RowBg |
        ImGuiTableFlags.Borders |
        ImGuiTableFlags.ScrollY |
        ImGuiTableFlags.Resizable;

    private readonly GposeActorService _gposeActorService;
    private readonly SkeletonScanner _skeletonScanner;
    private readonly Func<FaceTrackingFrame> _getLatestFrame;
    private readonly Func<TrackingConnectionStatus> _getConnectionStatus;
    private readonly string _profilesDirectory;
    private readonly Action<RigPoseProfile>? _onProfileExported;
    private readonly Func<XivFaceCap.Core.Processing.TrackingPipelineResult?>? _getLatestPipelineResult;
    private readonly Func<string>? _getActiveHookStage;
    private readonly Func<int>? _getLastAppliedBoneCount;
    private readonly Func<RigPoseProfile?>? _getActiveProfile;
    private readonly Func<IReadOnlyList<BoneDelta>>? _getActiveBoneDeltas;

    private readonly Dictionary<int, string> _boneNameByIndex = new();
    private readonly List<ScannedBoneInfo> _filteredBones = new();
    private readonly List<BlendShapeId> _visibleBlendShapes = new(BlendShapeNames.Count);

    private SkeletonScanSnapshot? _cachedSnapshot;
    private RigPoseProfile? _lastSeenProfile;

    private bool _facialBonesOnly = true;
    private bool _hideZeroBlendShapes;
    private int _selectedTestTimelineIndex;
    private string _boneFilter = string.Empty;
    private string _blendShapeFilter = string.Empty;
    private string _lastExportedPath = string.Empty;
    private string _profileActionNotice = string.Empty;
    private string _profileActionError = string.Empty;
    private string _boneCopyNotice = string.Empty;
    private string _activeProfileCopyNotice = string.Empty;
    private string _diagnosticsCopyNotice = string.Empty;
    private string _testerStatusMessage = string.Empty;
    private bool _testerStatusSuccess;

    public DebugTab(
        GposeActorService gposeActorService,
        SkeletonScanner skeletonScanner,
        Func<FaceTrackingFrame> getLatestFrame,
        Func<TrackingConnectionStatus> getConnectionStatus,
        string profilesDirectory,
        Action<RigPoseProfile>? onProfileExported = null,
        Func<XivFaceCap.Core.Processing.TrackingPipelineResult?>? getLatestPipelineResult = null,
        Func<string>? getActiveHookStage = null,
        Func<int>? getLastAppliedBoneCount = null,
        Func<RigPoseProfile?>? getActiveProfile = null,
        Func<IReadOnlyList<BoneDelta>>? getActiveBoneDeltas = null)
    {
        _gposeActorService = gposeActorService ?? throw new ArgumentNullException(nameof(gposeActorService));
        _skeletonScanner = skeletonScanner ?? throw new ArgumentNullException(nameof(skeletonScanner));
        _getLatestFrame = getLatestFrame ?? throw new ArgumentNullException(nameof(getLatestFrame));
        _getConnectionStatus = getConnectionStatus ?? throw new ArgumentNullException(nameof(getConnectionStatus));
        _profilesDirectory = profilesDirectory ?? throw new ArgumentNullException(nameof(profilesDirectory));
        _onProfileExported = onProfileExported;
        _getLatestPipelineResult = getLatestPipelineResult;
        _getActiveHookStage = getActiveHookStage;
        _getLastAppliedBoneCount = getLastAppliedBoneCount;
        _getActiveProfile = getActiveProfile;
        _getActiveBoneDeltas = getActiveBoneDeltas;
    }

    public void Draw()
    {
        var actor = _gposeActorService.GetTargetActor();
        var snapshot = _skeletonScanner.LastSnapshot;
        var connectionStatus = _getConnectionStatus();
        var bootstrapStatus = _skeletonScanner.BootstrapStatus;

        if (!ReferenceEquals(bootstrapStatus.GeneratedProfile, _lastSeenProfile))
        {
            _lastSeenProfile = bootstrapStatus.GeneratedProfile;
            _lastExportedPath = string.Empty;
            _profileActionNotice = string.Empty;
            _profileActionError = string.Empty;
        }

        DrawLiveStatusBar(actor, snapshot, connectionStatus);
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawScannerAndBootstrap(actor, bootstrapStatus);
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawActiveProfileAndDeltasSection();
        ImGui.Spacing();

        DrawDiagnosticsAndExpressionTesterSection(actor);
        ImGui.Spacing();

        DrawScannedBonesSection(snapshot);
        ImGui.Spacing();

        DrawBlendShapesSection();
    }

    private void DrawLiveStatusBar(
        ResolvedGposeActor? actor,
        SkeletonScanSnapshot? snapshot,
        TrackingConnectionStatus connectionStatus)
    {
        bool isGPosing = _gposeActorService.IsGPosing;
        UiHelpers.StatusPill(
            isGPosing ? "In GPose" : "Not in GPose",
            isGPosing ? StatusColors.Connected : StatusColors.Muted);

        ImGui.SameLine();
        UiHelpers.ColoredText(StatusColors.Muted, "|");
        ImGui.SameLine();

        UiHelpers.StatusPill(
            connectionStatus.State.ToString(),
            UiHelpers.GetConnectionColor(connectionStatus.State));

        ImGui.SameLine();
        ImGui.TextUnformatted(string.Create(CultureInfo.InvariantCulture, $"{connectionStatus.FramesPerSecond:0.0} FPS"));

        if (!string.IsNullOrWhiteSpace(connectionStatus.Message))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Muted, $"- {connectionStatus.Message}");
        }

        if (_getActiveHookStage is not null || _getLastAppliedBoneCount is not null)
        {
            string hookStage = _getActiveHookStage?.Invoke() ?? "Unavailable";
            int appliedBones = _getLastAppliedBoneCount?.Invoke() ?? 0;
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(CultureInfo.InvariantCulture, $"Hook: {hookStage} | Applied Bones: {appliedBones}"));
        }

        if (actor is null)
        {
            string localPlayerHint = _gposeActorService.IsLocalPlayerLoaded
                ? "local player loaded"
                : "no local player loaded";
            UiHelpers.ColoredText(StatusColors.Muted, $"Target Actor: None ({localPlayerHint})");
            return;
        }

        var metadata = actor.Metadata;
        float headScale = snapshot is not null && snapshot.Actor.ObjectId == actor.EntityId
            ? snapshot.Actor.HeadScale
            : metadata.HeadScale;

        ImGui.TextUnformatted($"Target Actor: {actor.Name}");
        if (actor.IsLocalPlayer)
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Info, "[Local Player]");
        }

        ImGui.SameLine();
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"(0x{actor.EntityId:X})"));

        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Race {metadata.RaceId} / Tribe {metadata.TribeId} / Sex {metadata.Gender} / Head {metadata.HeadId} | HeadScale {headScale:0.000}"));
    }

    private void DrawScannerAndBootstrap(ResolvedGposeActor? actor, AutoBootstrapStatus status)
    {
        ImGui.TextUnformatted("Skeleton Scanner & Auto-Bootstrap Profiler");
        ImGui.Spacing();

        ImGui.Checkbox("Facial / Head Bones Only", ref _facialBonesOnly);
        ImGui.SameLine();
        UiHelpers.HelpMarker("When enabled, scans only facial and head skeleton bones rather than the full body rig.");

        bool isRunning = status.State == AutoBootstrapState.Running;
        bool canStartAction = actor is not null && !isRunning;

        ImGui.BeginDisabled(!canStartAction);
        if (ImGui.Button("Scan Live Skeleton", Vector2.Zero) && actor is not null)
        {
            ExecuteScan(actor);
        }

        ImGui.SameLine();
        if (ImGui.Button("Run Posegraph Face Scan (All PAPs)", Vector2.Zero) && actor is not null)
        {
            ExecuteAutoBootstrap(actor);
        }

        ImGui.SameLine();
        if (ImGui.Button("Run Legacy Live Scan (7 sec)", Vector2.Zero) && actor is not null)
        {
            ExecuteLegacyAutoBootstrap(actor);
        }

        ImGui.EndDisabled();

        if (isRunning)
        {
            ImGui.SameLine();
            if (ImGui.Button("Cancel", Vector2.Zero))
            {
                _skeletonScanner.CancelAutoBootstrap();
            }
        }

        if (status.State is AutoBootstrapState.Running or AutoBootstrapState.Completed)
        {
            float progress = ComputeBootstrapProgress(status);
            string overlay = status.TotalSteps > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{status.CompletedSteps} / {status.TotalSteps}")
                : status.State.ToString();
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), overlay);
        }

        if (status.State != AutoBootstrapState.Idle || !string.IsNullOrWhiteSpace(status.Message))
        {
            var stateColor = GetBootstrapColor(status.State);
            string label = string.IsNullOrWhiteSpace(status.CurrentStep)
                ? status.State.ToString()
                : $"{status.State}: {status.CurrentStep}";
            UiHelpers.StatusPill(label, stateColor);

            if (!string.IsNullOrWhiteSpace(status.Message))
            {
                ImGui.SameLine();
                UiHelpers.ColoredText(stateColor, $"- {status.Message}");
            }
        }

        if (status.GeneratedProfile is { } profile)
        {
            DrawGeneratedProfileActions(profile);
        }

        string lastError = _skeletonScanner.LastError;
        if (!string.IsNullOrWhiteSpace(lastError))
        {
            UiHelpers.ColoredText(StatusColors.Error, $"Scanner Error: {lastError}");
        }

        if (!string.IsNullOrWhiteSpace(_profileActionError))
        {
            UiHelpers.ColoredText(StatusColors.Error, _profileActionError);
        }
    }

    private void DrawGeneratedProfileActions(RigPoseProfile profile)
    {
        int mappedShapes = profile.Entries.Count;
        int totalDeltas = CountTotalBoneDeltas(profile);

        ImGui.Spacing();
        ImGui.TextUnformatted(
            string.Create(
                CultureInfo.InvariantCulture,
                $"Generated Profile: {profile.Id} ({mappedShapes} blendshapes, {totalDeltas} bone deltas)"));

        if (ImGui.Button("Export Profile JSON", Vector2.Zero))
        {
            try
            {
                string savedPath = _skeletonScanner.ExportProfileToDirectory(profile, _profilesDirectory);
                _lastExportedPath = savedPath;
                _profileActionNotice = string.Empty;
                _profileActionError = string.Empty;
                _onProfileExported?.Invoke(profile);
            }
            catch (Exception ex)
            {
                _lastExportedPath = string.Empty;
                _profileActionNotice = string.Empty;
                _profileActionError = $"Failed to export profile: {ex.Message}";
            }
        }

        ImGui.SameLine();
        if (ImGui.Button("Copy Profile JSON", Vector2.Zero))
        {
            try
            {
                string json = ProfileSerializer.Serialize(profile);
                ImGui.SetClipboardText(json);
                _profileActionNotice = "Copied profile JSON to clipboard.";
                _profileActionError = string.Empty;
            }
            catch (Exception ex)
            {
                _profileActionNotice = string.Empty;
                _profileActionError = $"Failed to copy profile JSON: {ex.Message}";
            }
        }

        if (!string.IsNullOrWhiteSpace(_lastExportedPath))
        {
            UiHelpers.ColoredText(StatusColors.Connected, $"Saved profile to: {_lastExportedPath}");
        }

        if (!string.IsNullOrWhiteSpace(_profileActionNotice))
        {
            UiHelpers.ColoredText(StatusColors.Connected, _profileActionNotice);
        }
    }

    private void DrawActiveProfileAndDeltasSection()
    {
        if (!ImGui.CollapsingHeader("Active Profile & Live Output Deltas", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        RigPoseProfile? activeProfile = _getActiveProfile?.Invoke();
        if (activeProfile is null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Active Profile: (none loaded)");
        }
        else
        {
            int mappedShapes = activeProfile.Entries.Count;
            int genuineCount = DawntrailFacialBones.CountGenuineExpressionEntries(activeProfile);
            if (activeProfile.HasFaceRig && activeProfile.FaceRig is { } rig)
            {
                FaceTrackingFrame latest = _getLatestFrame();
                XivFaceCap.Core.Processing.TrackingPipelineResult? pipe = _getLatestPipelineResult?.Invoke();
                string solverMode;
                if (latest.HasLandmarks)
                {
                    if (latest.HasLandmarkSigmas)
                    {
                        float sum = 0f;
                        ReadOnlySpan<float> sigs = latest.LandmarkSigmas;
                        for (int i = 0; i < sigs.Length; i++)
                        {
                            sum += sigs[i];
                        }

                        float meanSigma = sigs.Length > 0 ? sum / sigs.Length : 0f;
                        solverMode = string.Create(
                            CultureInfo.InvariantCulture,
                            $"GNM GLR-Small Landmarks ({latest.Landmarks2D.Length} pts, mean σ={meanSigma:0.0000})");
                    }
                    else
                    {
                        solverMode = string.Create(
                            CultureInfo.InvariantCulture,
                            $"GNM GLR-Small Landmarks ({latest.Landmarks2D.Length} pts)");
                    }
                }
                else
                {
                    solverMode = "MediaPipe ARKit-52 + GNM OpenXR Displacements (Native 60 FPS)";
                }

                ImGui.TextUnformatted(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"Active Profile: {activeProfile.Id} [Posegraph Rig: {rig.Bones.Count} bones, {rig.Extremes.Count}/7 extremes, {rig.AnimationsSampled} anims, {rig.FramesSampled} frames]"));
                UiHelpers.ColoredText(StatusColors.Connected, $"Solver Mode: {solverMode}");
                if (pipe is not null)
                {
                    (float pitch, float yaw, float roll) = XivFaceCap.Core.Processing.TrackingPipeline.ExtractPitchYawRollDegrees(
                        pipe.ConditionedFrame.HeadRotation);
                    UiHelpers.ColoredText(
                        StatusColors.Muted,
                        string.Create(
                            CultureInfo.InvariantCulture,
                            $"Head Pose (conditioned): P={pitch:+0.0;-0.0;0.0}° Y={yaw:+0.0;-0.0;0.0}° R={roll:+0.0;-0.0;0.0}°"));
                    if (pipe.BodyPose is { HasAnyActive: true } bp)
                    {
                        (float spP, float spY, float spR) = XivFaceCap.Core.Processing.TrackingPipeline.ExtractPitchYawRollDegrees(
                            bp.SpineRotationDelta);
                        UiHelpers.ColoredText(
                            StatusColors.Muted,
                            string.Create(
                                CultureInfo.InvariantCulture,
                                $"Body/Hands: Spine w={bp.SpineWeight:0.00} (P={spP:+0.0;-0.0;0.0}° Y={spY:+0.0;-0.0;0.0}° R={spR:+0.0;-0.0;0.0}°) | Arms L={bp.LeftArm.UpperArmWeight:0.00}/{bp.LeftArm.ForearmWeight:0.00} R={bp.RightArm.UpperArmWeight:0.00}/{bp.RightArm.ForearmWeight:0.00} | Hands L={bp.LeftHand.Weight:0.00} R={bp.RightHand.Weight:0.00}"));
                    }
                }
            }
            else
            {
                ImGui.TextUnformatted(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"Active Profile: {activeProfile.Id} ({mappedShapes} shapes, {genuineCount} genuine j_f_* deltas)"));
                UiHelpers.ColoredText(StatusColors.Muted, "Solver Mode: Legacy Pose Deltas (re-scan for Posegraph Rig)");
            }

            if (ImGui.Button("Copy Active Profile JSON", Vector2.Zero))
            {
                try
                {
                    ImGui.SetClipboardText(ProfileSerializer.Serialize(activeProfile));
                    _activeProfileCopyNotice = "Copied active profile JSON.";
                }
                catch (Exception ex)
                {
                    _activeProfileCopyNotice = $"Copy failed: {ex.Message}";
                }
            }

            if (!string.IsNullOrWhiteSpace(_activeProfileCopyNotice))
            {
                ImGui.SameLine();
                UiHelpers.ColoredText(StatusColors.Connected, _activeProfileCopyNotice);
            }
        }

        IReadOnlyList<BoneDelta> activeDeltas = _getActiveBoneDeltas?.Invoke() ?? [];
        ImGui.TextUnformatted(
            string.Create(CultureInfo.InvariantCulture, $"Live Output BoneDelta[]: {activeDeltas.Count} active"));

        if (activeDeltas.Count > 0)
        {
            int shown = 0;
            foreach (BoneDelta delta in activeDeltas
                .OrderByDescending(static d => ComputeDeltaAngleDegrees(d.RotationDelta) + (d.TranslationDelta.Length() * 2000f))
                .Take(8))
            {
                float deg = ComputeDeltaAngleDegrees(delta.RotationDelta);
                float mm = delta.TranslationDelta.Length() * 1000f;
                UiHelpers.ColoredText(
                    StatusColors.Muted,
                    string.Create(CultureInfo.InvariantCulture, $"  {delta.BoneName}: {deg:0.0}° | {mm:0.00} mm"));
                shown++;
            }

            if (activeDeltas.Count > shown)
            {
                UiHelpers.ColoredText(
                    StatusColors.Muted,
                    string.Create(CultureInfo.InvariantCulture, $"  ... +{activeDeltas.Count - shown} more"));
            }
        }
    }

    private void DrawDiagnosticsAndExpressionTesterSection(ResolvedGposeActor? actor)
    {
        if (!ImGui.CollapsingHeader("Scan Diagnostics & Expression Tester", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        if (actor is not null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, $"Live Actor: {_skeletonScanner.InspectLiveTimelineState(actor)}");
        }
        else
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Live Actor: Enter GPose and select a character to test expressions.");
        }

        IReadOnlyList<DiscoveredExpressionTimeline> testTimelines = _skeletonScanner.GetAvailableTestTimelines();
        bool isRunningScan = _skeletonScanner.BootstrapStatus.State == AutoBootstrapState.Running;
        bool canTest = actor is not null && !isRunningScan;

        ImGui.BeginDisabled(!canTest);
        if (ImGui.Button("Lips 1 (Whisper)", Vector2.Zero) && actor is not null)
        {
            RunLipsQuickTest(actor, testTimelines, "Lips 1", 628);
        }

        ImGui.SameLine();
        if (ImGui.Button("Lips 2 (Normal)", Vector2.Zero) && actor is not null)
        {
            RunLipsQuickTest(actor, testTimelines, "Lips 2", 631);
        }

        ImGui.SameLine();
        if (ImGui.Button("Lips 3 (Shout)", Vector2.Zero) && actor is not null)
        {
            RunLipsQuickTest(actor, testTimelines, "Lips 3", 634);
        }

        ImGui.SameLine();
        if (ImGui.Button("Stop Lips", Vector2.Zero) && actor is not null)
        {
            _testerStatusSuccess = _skeletonScanner.TryPreviewTimeline(actor, 0, isLipsOverride: true, out _testerStatusMessage);
        }

        if (testTimelines.Count > 0)
        {
            if (_selectedTestTimelineIndex < 0 || _selectedTestTimelineIndex >= testTimelines.Count)
            {
                _selectedTestTimelineIndex = 0;
            }

            ImGui.SetNextItemWidth(240f);
            string comboItems = BuildExpressionComboItems(testTimelines);
            ImGui.Combo("##exprTesterCombo", ref _selectedTestTimelineIndex, comboItems);

            ImGui.SameLine();
            if (ImGui.Button("Play Expression", Vector2.Zero) && actor is not null)
            {
                DiscoveredExpressionTimeline selected = testTimelines[_selectedTestTimelineIndex];
                _testerStatusSuccess = _skeletonScanner.TryPreviewTimeline(
                    actor,
                    selected.TimelineId,
                    selected.IsLipsOverride,
                    out _testerStatusMessage);
            }

            ImGui.SameLine();
            if (ImGui.Button("Reset Face", Vector2.Zero) && actor is not null)
            {
                _testerStatusSuccess = _skeletonScanner.TryResetPreviewTimelines(actor, out _testerStatusMessage);
            }
        }

        ImGui.EndDisabled();

        if (!string.IsNullOrWhiteSpace(_testerStatusMessage))
        {
            UiHelpers.ColoredText(
                _testerStatusSuccess ? StatusColors.Connected : StatusColors.Warning,
                _testerStatusMessage);
        }

        ImGui.Spacing();
        BootstrapDiagnosticReport? report = _skeletonScanner.LastDiagnostics;
        if (report is null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Last Scan Report: (run Auto-Bootstrap Face Scan first)");
            return;
        }

        UiHelpers.ColoredText(
            report.FrozenSpeedObserved ? StatusColors.Warning : StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Last Scan [{report.ScanMode}]: {report.Steps.Count} steps | {report.TotalActionTimelineRows} rows | {report.FacialPoseKeyCount} facial | {report.SpeakKeyCount} speak | {report.ExpressionEmoteCount} emotes | BaseTL={report.BaseFacialTimelineId} StopTL={report.SpeakStopTimelineId} | Frozen={report.FrozenSpeedObserved}"));

        if (!string.IsNullOrWhiteSpace(report.FaceSkeletonPath))
        {
            UiHelpers.ColoredText(StatusColors.Muted, $"Face Skeleton: {report.FaceSkeletonPath}");
        }

        if (!string.IsNullOrWhiteSpace(report.FacePapDirectory))
        {
            UiHelpers.ColoredText(StatusColors.Muted, $"Face PAP Dir: {report.FacePapDirectory}");
        }

        if (!string.IsNullOrWhiteSpace(report.JawCandidatesSummary))
        {
            UiHelpers.ColoredText(StatusColors.Muted, $"Jaw Candidates: {report.JawCandidatesSummary}");
        }

        if (!string.IsNullOrWhiteSpace(report.DiscoveryError))
        {
            UiHelpers.ColoredText(StatusColors.Error, $"Discovery Error: {report.DiscoveryError}");
        }

        if (ImGui.Button("Copy Scan Diagnostics", Vector2.Zero))
        {
            try
            {
                ImGui.SetClipboardText(_skeletonScanner.FormatDiagnosticsReport());
                _diagnosticsCopyNotice = "Copied diagnostics report.";
            }
            catch (Exception ex)
            {
                _diagnosticsCopyNotice = $"Copy failed: {ex.Message}";
            }
        }

        if (!string.IsNullOrWhiteSpace(_diagnosticsCopyNotice))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Connected, _diagnosticsCopyNotice);
        }

        if (report.Steps.Count > 0 && ImGui.BeginTable("##scanDiagnosticsTable", 5, ScrollTableFlags, new Vector2(0f, 180f), 0f))
        {
            ImGui.TableSetupColumn("Step", ImGuiTableColumnFlags.WidthStretch, 1.2f, 0u);
            ImGui.TableSetupColumn("Timeline", ImGuiTableColumnFlags.WidthStretch, 1.3f, 0u);
            ImGui.TableSetupColumn("Moved", ImGuiTableColumnFlags.WidthFixed, 52f, 0u);
            ImGui.TableSetupColumn("Max° / mm", ImGuiTableColumnFlags.WidthFixed, 86f, 0u);
            ImGui.TableSetupColumn("Shapes", ImGuiTableColumnFlags.WidthStretch, 1.5f, 0u);
            ImGui.TableSetupScrollFreeze(0, 1);
            ImGui.TableHeadersRow();

            for (int i = 0; i < report.Steps.Count; i++)
            {
                BootstrapStepDiagnostic step = report.Steps[i];
                ImGui.TableNextRow();

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(step.Label);

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(string.Create(CultureInfo.InvariantCulture, $"{step.TimelineId} ({step.ResolvedKey})"));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(step.MovedBoneCount.ToString(CultureInfo.InvariantCulture));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(string.Create(CultureInfo.InvariantCulture, $"{step.MaxAngleDegrees:0.0}°/{step.MaxTranslationMm:0.0}"));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(step.PopulatedShapes.Count > 0 ? string.Join(", ", step.PopulatedShapes) : "-");
            }

            ImGui.EndTable();
        }
    }

    private void RunLipsQuickTest(
        ResolvedGposeActor actor,
        IReadOnlyList<DiscoveredExpressionTimeline> testTimelines,
        string prefix,
        ushort fallbackTimelineId)
    {
        ushort timelineId = fallbackTimelineId;
        for (int i = 0; i < testTimelines.Count; i++)
        {
            if (testTimelines[i].IsLipsOverride && testTimelines[i].Label.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                timelineId = testTimelines[i].TimelineId;
                break;
            }
        }

        _testerStatusSuccess = _skeletonScanner.TryPreviewTimeline(actor, timelineId, isLipsOverride: true, out _testerStatusMessage);
    }

    private static string BuildExpressionComboItems(IReadOnlyList<DiscoveredExpressionTimeline> items)
    {
        var sb = new StringBuilder(items.Count * 32);
        for (int i = 0; i < items.Count; i++)
        {
            string kindTag = items[i].IsLipsOverride ? " [Lips]" : string.Empty;
            sb.Append(items[i].Label);
            sb.Append(kindTag);
            sb.Append(" (");
            sb.Append(items[i].TimelineId.ToString(CultureInfo.InvariantCulture));
            sb.Append(')');
            sb.Append('\0');
        }

        sb.Append('\0');
        return sb.ToString();
    }

    private static float ComputeDeltaAngleDegrees(Quaternion q)
    {
        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < 1e-12f)
        {
            return 0f;
        }

        Quaternion unit = Quaternion.Normalize(q);
        float absW = Math.Clamp(MathF.Abs(unit.W), 0f, 1f);
        return 2f * MathF.Acos(absW) * (180f / MathF.PI);
    }

    private void DrawScannedBonesSection(SkeletonScanSnapshot? snapshot)
    {
        if (!ImGui.CollapsingHeader("Scanned Dawntrail Bones", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        UpdateBoneCacheIfNeeded(snapshot);

        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Filter:");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(220f);
        ImGui.InputText("##boneFilter", ref _boneFilter, FilterMaxLength);

        _filteredBones.Clear();
        int totalBones = 0;

        if (snapshot is not null)
        {
            var bones = snapshot.Bones;
            totalBones = bones.Count;
            bool hasFilter = !string.IsNullOrWhiteSpace(_boneFilter);

            for (int i = 0; i < totalBones; i++)
            {
                var bone = bones[i];
                if (!hasFilter || bone.Name.Contains(_boneFilter, StringComparison.OrdinalIgnoreCase))
                {
                    _filteredBones.Add(bone);
                }
            }
        }

        ImGui.SameLine();
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(CultureInfo.InvariantCulture, $"Showing {_filteredBones.Count} / {totalBones} bones"));

        ImGui.SameLine();
        ImGui.BeginDisabled(_filteredBones.Count == 0);
        if (ImGui.Button("Copy Bone Names", Vector2.Zero))
        {
            CopyVisibleBoneNames();
        }

        ImGui.EndDisabled();

        if (!string.IsNullOrWhiteSpace(_boneCopyNotice))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Connected, _boneCopyNotice);
        }

        if (snapshot is null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "No skeleton scan captured yet.");
            return;
        }

        if (ImGui.BeginTable("##scannedBonesTable", 5, ScrollTableFlags, new Vector2(0f, BonesTableHeight), 0f))
        {
            ImGui.TableSetupColumn("Index", ImGuiTableColumnFlags.WidthFixed, 48f, 0u);
            ImGui.TableSetupColumn("Bone Name", ImGuiTableColumnFlags.WidthStretch, 1.3f, 0u);
            ImGui.TableSetupColumn("Parent", ImGuiTableColumnFlags.WidthStretch, 1.1f, 0u);
            ImGui.TableSetupColumn("Rest Translation", ImGuiTableColumnFlags.WidthStretch, 1.4f, 0u);
            ImGui.TableSetupColumn("Rest Rotation", ImGuiTableColumnFlags.WidthStretch, 1.5f, 0u);
            ImGui.TableSetupScrollFreeze(0, 1);
            ImGui.TableHeadersRow();

            for (int i = 0; i < _filteredBones.Count; i++)
            {
                var bone = _filteredBones[i];
                ImGui.TableNextRow();

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(bone.Index.ToString(CultureInfo.InvariantCulture));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(bone.Name);

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(FormatParentLabel(bone.ParentIndex));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(UiHelpers.FormatVector3(bone.RestTranslation));

                ImGui.TableNextColumn();
                ImGui.TextUnformatted(UiHelpers.FormatQuaternion(bone.RestRotation));
            }

            ImGui.EndTable();
        }
    }

    private void DrawBlendShapesSection()
    {
        if (!ImGui.CollapsingHeader("Live 52 ARKit Blendshapes", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        var frame = _getLatestFrame();

        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Filter:");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(200f);
        ImGui.InputText("##blendShapeFilter", ref _blendShapeFilter, FilterMaxLength);

        ImGui.SameLine();
        ImGui.Checkbox("Hide Zero (< 0.01)", ref _hideZeroBlendShapes);

        UiHelpers.ColoredText(StatusColors.Muted, $"Source: {frame.Source}");
        (float rawPitch, float rawYaw, float rawRoll) = XivFaceCap.Core.Processing.TrackingPipeline.ExtractPitchYawRollDegrees(frame.HeadRotation);
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Raw Head: P {rawPitch:+0.0;-0.0;0.0}° | Y {rawYaw:+0.0;-0.0;0.0}° | R {rawRoll:+0.0;-0.0;0.0}°  {UiHelpers.FormatQuaternion(frame.HeadRotation)}"));

        XivFaceCap.Core.Processing.TrackingPipelineResult? pipelineResult = _getLatestPipelineResult?.Invoke();
        if (pipelineResult is not null)
        {
            (float outPitch, float outYaw, float outRoll) = XivFaceCap.Core.Processing.TrackingPipeline.ExtractPitchYawRollDegrees(
                pipelineResult.ConditionedFrame.HeadRotation);
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Output Head: P {outPitch:+0.0;-0.0;0.0}° | Y {outYaw:+0.0;-0.0;0.0}° | R {outRoll:+0.0;-0.0;0.0}°  {UiHelpers.FormatQuaternion(pipelineResult.ConditionedFrame.HeadRotation)}"));
        }

        UiHelpers.ColoredText(
            StatusColors.Muted,
            $"LeftEye: {UiHelpers.FormatQuaternion(frame.LeftEyeRotation)} | RightEye: {UiHelpers.FormatQuaternion(frame.RightEyeRotation)}");

        _visibleBlendShapes.Clear();
        bool hasFilter = !string.IsNullOrWhiteSpace(_blendShapeFilter);

        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            var id = (BlendShapeId)i;
            string name = BlendShapeNames.ToCanonicalName(id);
            float value = frame[id];

            if (_hideZeroBlendShapes && value < BlendShapeZeroThreshold)
            {
                continue;
            }

            if (hasFilter && !name.Contains(_blendShapeFilter, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            _visibleBlendShapes.Add(id);
        }

        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(CultureInfo.InvariantCulture, $"Showing {_visibleBlendShapes.Count} / {BlendShapeNames.Count} blendshapes"));

        if (ImGui.BeginTable("##blendShapesTable", 4, ScrollTableFlags, new Vector2(0f, BlendShapesTableHeight), 0f))
        {
            ImGui.TableSetupColumn("Blendshape", ImGuiTableColumnFlags.WidthStretch, 1.15f, 0u);
            ImGui.TableSetupColumn("Value", ImGuiTableColumnFlags.WidthStretch, 0.85f, 0u);
            ImGui.TableSetupColumn("Blendshape##Right", ImGuiTableColumnFlags.WidthStretch, 1.15f, 0u);
            ImGui.TableSetupColumn("Value##Right", ImGuiTableColumnFlags.WidthStretch, 0.85f, 0u);
            ImGui.TableSetupScrollFreeze(0, 1);
            ImGui.TableHeadersRow();

            for (int i = 0; i < _visibleBlendShapes.Count; i += 2)
            {
                ImGui.TableNextRow();

                var leftId = _visibleBlendShapes[i];
                ImGui.TableNextColumn();
                ImGui.AlignTextToFramePadding();
                ImGui.TextUnformatted(BlendShapeNames.ToCanonicalName(leftId));

                ImGui.TableNextColumn();
                UiHelpers.BlendShapeMeter(string.Empty, frame[leftId]);

                if (i + 1 < _visibleBlendShapes.Count)
                {
                    var rightId = _visibleBlendShapes[i + 1];
                    ImGui.TableNextColumn();
                    ImGui.AlignTextToFramePadding();
                    ImGui.TextUnformatted(BlendShapeNames.ToCanonicalName(rightId));

                    ImGui.TableNextColumn();
                    UiHelpers.BlendShapeMeter(string.Empty, frame[rightId]);
                }
                else
                {
                    ImGui.TableNextColumn();
                    ImGui.TableNextColumn();
                }
            }

            ImGui.EndTable();
        }
    }

    private void ExecuteScan(ResolvedGposeActor actor)
    {
        try
        {
            _profileActionError = string.Empty;
            _boneCopyNotice = string.Empty;
            _skeletonScanner.ScanActor(actor, _facialBonesOnly);
        }
        catch (Exception ex)
        {
            _profileActionError = $"Failed to scan skeleton: {ex.Message}";
        }
    }

    private void ExecuteAutoBootstrap(ResolvedGposeActor actor)
    {
        try
        {
            _lastExportedPath = string.Empty;
            _profileActionNotice = string.Empty;
            _profileActionError = string.Empty;
            _skeletonScanner.StartAutoBootstrap(actor);
        }
        catch (Exception ex)
        {
            _profileActionError = $"Failed to start auto-bootstrap: {ex.Message}";
        }
    }

    private void ExecuteLegacyAutoBootstrap(ResolvedGposeActor actor)
    {
        try
        {
            _lastExportedPath = string.Empty;
            _profileActionNotice = string.Empty;
            _profileActionError = string.Empty;
            _skeletonScanner.StartLegacyLiveBootstrap(actor);
        }
        catch (Exception ex)
        {
            _profileActionError = $"Failed to start legacy live scan: {ex.Message}";
        }
    }

    private void UpdateBoneCacheIfNeeded(SkeletonScanSnapshot? snapshot)
    {
        if (ReferenceEquals(snapshot, _cachedSnapshot))
        {
            return;
        }

        _cachedSnapshot = snapshot;
        _boneNameByIndex.Clear();
        _boneCopyNotice = string.Empty;

        if (snapshot is null)
        {
            return;
        }

        var bones = snapshot.Bones;
        for (int i = 0; i < bones.Count; i++)
        {
            var bone = bones[i];
            _boneNameByIndex[bone.Index] = bone.Name;
        }
    }

    private string FormatParentLabel(int parentIndex)
    {
        if (parentIndex < 0)
        {
            return "-";
        }

        if (_boneNameByIndex.TryGetValue(parentIndex, out string? parentName))
        {
            return string.Create(CultureInfo.InvariantCulture, $"{parentName} ({parentIndex})");
        }

        return string.Create(CultureInfo.InvariantCulture, $"#{parentIndex}");
    }

    private void CopyVisibleBoneNames()
    {
        var builder = new StringBuilder(_filteredBones.Count * 24);
        for (int i = 0; i < _filteredBones.Count; i++)
        {
            if (i > 0)
            {
                builder.Append('\n');
            }

            builder.Append(_filteredBones[i].Name);
        }

        try
        {
            ImGui.SetClipboardText(builder.ToString());
            _boneCopyNotice = string.Create(CultureInfo.InvariantCulture, $"Copied {_filteredBones.Count} names");
        }
        catch (Exception ex)
        {
            _boneCopyNotice = string.Empty;
            _profileActionError = $"Failed to copy bone names: {ex.Message}";
        }
    }

    private static float ComputeBootstrapProgress(AutoBootstrapStatus status)
    {
        if (status.TotalSteps > 0)
        {
            return Math.Clamp((float)status.CompletedSteps / status.TotalSteps, 0f, 1f);
        }

        return status.State == AutoBootstrapState.Completed ? 1f : 0f;
    }

    private static int CountTotalBoneDeltas(RigPoseProfile profile)
    {
        int total = 0;
        foreach (var entries in profile.Entries.Values)
        {
            total += entries.Count;
        }

        return total;
    }

    private static Vector4 GetBootstrapColor(AutoBootstrapState state)
    {
        return state switch
        {
            AutoBootstrapState.Running => StatusColors.Listening,
            AutoBootstrapState.Completed => StatusColors.Connected,
            AutoBootstrapState.Failed => StatusColors.Error,
            AutoBootstrapState.Cancelled => StatusColors.Warning,
            AutoBootstrapState.Idle => StatusColors.Muted,
            _ => StatusColors.Muted,
        };
    }
}
