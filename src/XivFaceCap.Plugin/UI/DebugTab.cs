using System.Globalization;
using System.Numerics;
using System.Text;
using Dalamud.Bindings.ImGui;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Diagnostic ImGui tab displaying live GPose actor status, Posegraph .pap rig builder diagnostics,
/// head/eye Euler readouts, applied bone deltas, scanned Dawntrail bones, and 52 ARKit blendshape bars.
/// </summary>
public sealed class DebugTab
{
    private const float BlendShapeZeroThreshold = 0.01f;
    private const float BonesTableHeight = 220f;
    private const float BlendShapesTableHeight = 260f;
    private const int FilterMaxLength = 128;

    private static readonly ImGuiTableFlags ScrollTableFlags =
        ImGuiTableFlags.RowBg |
        ImGuiTableFlags.Borders |
        ImGuiTableFlags.ScrollY |
        ImGuiTableFlags.Resizable;

    private readonly GposeActorService _gposeActorService;
    private readonly PosegraphRigBuilder _rigBuilder;
    private readonly Func<FaceTrackingFrame> _getLatestFrame;
    private readonly Func<TrackingConnectionStatus> _getConnectionStatus;
    private readonly string _profilesDirectory;
    private readonly Action<RigPoseProfile>? _onProfileExported;
    private readonly Func<TrackingPipelineResult?>? _getLatestPipelineResult;
    private readonly Func<string>? _getActiveHookStage;
    private readonly Func<int>? _getLastAppliedBoneCount;
    private readonly Func<RigPoseProfile?>? _getActiveProfile;
    private readonly Func<IReadOnlyList<BoneDelta>>? _getActiveBoneDeltas;

    private readonly Dictionary<int, string> _boneNameByIndex = new();
    private readonly List<ScannedBoneInfo> _filteredBones = new();
    private readonly List<BlendShapeId> _visibleBlendShapes = new(BlendShapeNames.Count);

    private SkeletonScanSnapshot? _cachedSnapshot;
    private RigPoseProfile? _lastSeenProfile;

    private static readonly string[] BoneCategoryFilterLabels =
    [
        "All Bones",
        "Facial Bones Only",
        "Hands & Arms Only",
    ];

    private bool _facialBonesOnly = true;
    private int _boneCategoryFilter;
    private bool _hideZeroBlendShapes;
    private string _boneFilter = string.Empty;
    private string _blendShapeFilter = string.Empty;
    private string _lastExportedPath = string.Empty;
    private string _profileActionNotice = string.Empty;
    private string _profileActionError = string.Empty;
    private string _boneCopyNotice = string.Empty;
    private string _activeProfileCopyNotice = string.Empty;
    private string _diagnosticsCopyNotice = string.Empty;

    public DebugTab(
        GposeActorService gposeActorService,
        PosegraphRigBuilder rigBuilder,
        Func<FaceTrackingFrame> getLatestFrame,
        Func<TrackingConnectionStatus> getConnectionStatus,
        string profilesDirectory,
        Action<RigPoseProfile>? onProfileExported = null,
        Func<TrackingPipelineResult?>? getLatestPipelineResult = null,
        Func<string>? getActiveHookStage = null,
        Func<int>? getLastAppliedBoneCount = null,
        Func<RigPoseProfile?>? getActiveProfile = null,
        Func<IReadOnlyList<BoneDelta>>? getActiveBoneDeltas = null)
    {
        _gposeActorService = gposeActorService ?? throw new ArgumentNullException(nameof(gposeActorService));
        _rigBuilder = rigBuilder ?? throw new ArgumentNullException(nameof(rigBuilder));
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
        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        SkeletonScanSnapshot? snapshot = _rigBuilder.LastSnapshot;
        TrackingConnectionStatus connectionStatus = _getConnectionStatus();
        RigBuildStatus buildStatus = _rigBuilder.Status;

        if (!ReferenceEquals(buildStatus.GeneratedProfile, _lastSeenProfile))
        {
            _lastSeenProfile = buildStatus.GeneratedProfile;
            _lastExportedPath = string.Empty;
            _profileActionNotice = string.Empty;
            _profileActionError = string.Empty;
        }

        DrawLiveStatusBar(actor, snapshot, connectionStatus);
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawActiveProfileAndDeltasSection();
        ImGui.Spacing();

        DrawHandDiagnosticsSection();
        ImGui.Spacing();

        DrawRigBuilderDiagnosticsSection(actor, buildStatus);
        ImGui.Spacing();

        DrawBlendShapesSection();
        ImGui.Spacing();

        DrawScannedBonesSection(snapshot);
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
            string.Create(CultureInfo.InvariantCulture, $"(0x{actor.EntityId:X})"));

        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Race {metadata.RaceId} / Tribe {metadata.TribeId} / Sex {metadata.Gender} / Head {metadata.HeadId} | HeadScale {headScale:0.000}"));
    }

    private void DrawActiveProfileAndDeltasSection()
    {
        if (!ImGui.CollapsingHeader("Active Posegraph Rig, Head/Eye Pose & Output Deltas", ImGuiTreeNodeFlags.DefaultOpen))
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
            if (activeProfile.HasFaceRig && activeProfile.FaceRig is { } rig)
            {
                ImGui.TextUnformatted(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"Active Profile: {activeProfile.Id} [Posegraph Rig: {rig.Bones.Count} bones, {rig.Extremes.Count}/7 extremes, {rig.AnimationsSampled} anims, {rig.FramesSampled} frames]"));
                UiHelpers.ColoredText(StatusColors.Connected, "Solver Mode: Posegraph Geometric Rig + GNM OpenXR Displacements");
            }
            else
            {
                UiHelpers.ColoredText(
                    StatusColors.Warning,
                    $"Active Profile: {activeProfile.Id} (no Posegraph FaceRig data — run Build Posegraph Rig)");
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

        TrackingPipelineResult? pipe = _getLatestPipelineResult?.Invoke();
        if (pipe is not null)
        {
            (float headP, float headY, float headR) = TrackingPipeline.ExtractPitchYawRollDegrees(
                pipe.ConditionedFrame.HeadRotation);
            (float leftP, float leftY, _) = TrackingPipeline.ExtractPitchYawRollDegrees(
                pipe.ConditionedFrame.LeftEyeRotation);
            (float rightP, float rightY, _) = TrackingPipeline.ExtractPitchYawRollDegrees(
                pipe.ConditionedFrame.RightEyeRotation);

            UiHelpers.ColoredText(
                StatusColors.Info,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Head Euler: P={headP:+0.0;-0.0;0.0}° Y={headY:+0.0;-0.0;0.0}° R={headR:+0.0;-0.0;0.0}°"));
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Eye Gaze:   L=(P={leftP:+0.0;-0.0;0.0}°, Y={leftY:+0.0;-0.0;0.0}°)  R=(P={rightP:+0.0;-0.0;0.0}°, Y={rightY:+0.0;-0.0;0.0}°)"));
        }

        IReadOnlyList<BoneDelta> activeDeltas = _getActiveBoneDeltas?.Invoke() ?? [];
        ImGui.TextUnformatted(
            string.Create(CultureInfo.InvariantCulture, $"Applied BoneDelta[]: {activeDeltas.Count} active"));

        if (activeDeltas.Count > 0)
        {
            int shown = 0;
            foreach (BoneDelta delta in activeDeltas
                .OrderByDescending(static d => ComputeDeltaAngleDegrees(d.RotationDelta) + (d.TranslationDelta.Length() * 2000f))
                .Take(10))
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

    private void DrawHandDiagnosticsSection()
    {
        if (!ImGui.CollapsingHeader("Hand Tracking Diagnostics", ImGuiTreeNodeFlags.None))
        {
            return;
        }

        HandPoseOutput? handPose = _getLatestPipelineResult?.Invoke()?.HandPose;
        if (handPose is null || !handPose.HasAnyActive)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Hand tracking inactive or no hands detected.");
            return;
        }

        if (handPose.SpineWeight > 1e-4f)
        {
            (float spP, float spY, float spR) = TrackingPipeline.ExtractPitchYawRollDegrees(handPose.SpineRotationDelta);
            UiHelpers.ColoredText(
                StatusColors.Info,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Spine Lean: W={handPose.SpineWeight:0.00} | P={spP:+0.0;-0.0;0.0}° Y={spY:+0.0;-0.0;0.0}° R={spR:+0.0;-0.0;0.0}°"));
            ImGui.Spacing();
        }

        DrawHandSideDiagnostics("Left", handPose.LeftArm, handPose.LeftHand);
        ImGui.Spacing();
        DrawHandSideDiagnostics("Right", handPose.RightArm, handPose.RightHand);
    }

    private static void DrawHandSideDiagnostics(string label, ArmIkTarget arm, HandPoseTarget hand)
    {
        string mode = arm.UseDirectArmRotations ? "Pose/VMC Direct" : "2-Bone IK";
        Vector3 offsetCm = arm.WristOffsetFromHeadMeters * 100f;
        const float radToDeg = 180f / MathF.PI;

        ImGui.TextUnformatted(
            string.Create(
                CultureInfo.InvariantCulture,
                $"{label}: Hand W={hand.Weight:0.00} | Arm W={arm.ArmWeight:0.00} ({mode}) | Wrist W={arm.WristWeight:0.00}"));
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"  Wrist Offset (cm): X={offsetCm.X:+0.0;-0.0;0.0} Y={offsetCm.Y:+0.0;-0.0;0.0} Z={offsetCm.Z:+0.0;-0.0;0.0}"));
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"  Thumb Distal: {hand.ThumbDistalCurlRad * radToDeg:0.0}°"));
        DrawFingerCurlLine("Index", hand.Index, radToDeg);
        DrawFingerCurlLine("Middle", hand.Middle, radToDeg);
        DrawFingerCurlLine("Ring", hand.Ring, radToDeg);
        DrawFingerCurlLine("Pinky", hand.Pinky, radToDeg);
    }

    private static void DrawFingerCurlLine(string name, FingerCurlTarget finger, float radToDeg)
    {
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"  {name}: MCP={finger.McpCurlRad * radToDeg:0.0}° (splay {finger.McpSplayRad * radToDeg:+0.0;-0.0;0.0}°) PIP={finger.PipCurlRad * radToDeg:0.0}° DIP={finger.DipCurlRad * radToDeg:0.0}°"));
    }

    private void DrawRigBuilderDiagnosticsSection(ResolvedGposeActor? actor, RigBuildStatus status)
    {
        if (!ImGui.CollapsingHeader("Posegraph Rig Builder & Diagnostics", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        ImGui.Checkbox("Facial / Head Bones Only (Skeleton Inspector)", ref _facialBonesOnly);

        bool isRunning = status.State == RigBuildState.Running;
        bool canStartAction = actor is not null && !isRunning;

        ImGui.BeginDisabled(!canStartAction);
        if (ImGui.Button("Scan Live Skeleton", Vector2.Zero) && actor is not null)
        {
            _rigBuilder.ScanActor(actor, _facialBonesOnly);
        }

        ImGui.SameLine();
        if (ImGui.Button("Build Posegraph Rig (.pap Scan)", Vector2.Zero) && actor is not null)
        {
            _rigBuilder.StartBuild(actor);
        }

        ImGui.EndDisabled();

        if (isRunning)
        {
            ImGui.SameLine();
            if (ImGui.Button("Cancel", Vector2.Zero))
            {
                _rigBuilder.CancelBuild();
            }
        }

        if (status.State is RigBuildState.Running or RigBuildState.Completed)
        {
            float progress = ComputeBuildProgress(status);
            string overlay = status.TotalSteps > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{status.CompletedSteps} / {status.TotalSteps}")
                : status.State.ToString();
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), overlay);
        }

        if (status.State != RigBuildState.Idle || !string.IsNullOrWhiteSpace(status.Message))
        {
            Vector4 stateColor = GetBuildStateColor(status.State);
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

        string lastError = _rigBuilder.LastError;
        if (!string.IsNullOrWhiteSpace(lastError))
        {
            UiHelpers.ColoredText(StatusColors.Error, $"Rig Builder Error: {lastError}");
        }

        if (!string.IsNullOrWhiteSpace(_profileActionError))
        {
            UiHelpers.ColoredText(StatusColors.Error, _profileActionError);
        }

        RigBuildDiagnostics? diag = _rigBuilder.LastDiagnostics;
        if (diag is not null)
        {
            ImGui.Spacing();
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Last Scan: {diag.ActorSummary} | PAP dir: {diag.FacePapDirectory} | {diag.AnimationsSampled} anims, {diag.FramesSampled} frames, {diag.CoupledBoneCount} coupled bones"));

            if (!string.IsNullOrWhiteSpace(diag.ExtremesSummary))
            {
                UiHelpers.ColoredText(StatusColors.Muted, $"Extremes: {diag.ExtremesSummary}");
            }

            if (!string.IsNullOrWhiteSpace(diag.ValidationError))
            {
                UiHelpers.ColoredText(StatusColors.Warning, $"Validation: {diag.ValidationError}");
            }

            if (ImGui.Button("Copy Rig Diagnostics Report", Vector2.Zero))
            {
                ImGui.SetClipboardText(_rigBuilder.FormatDiagnosticsReport());
                _diagnosticsCopyNotice = "Copied diagnostics report.";
            }

            if (!string.IsNullOrWhiteSpace(_diagnosticsCopyNotice))
            {
                ImGui.SameLine();
                UiHelpers.ColoredText(StatusColors.Connected, _diagnosticsCopyNotice);
            }
        }
    }

    private void DrawGeneratedProfileActions(RigPoseProfile profile)
    {
        int boneCount = profile.FaceRig?.Bones.Count ?? 0;
        int extremeCount = profile.FaceRig?.Extremes.Count ?? 0;

        ImGui.Spacing();
        ImGui.TextUnformatted(
            string.Create(
                CultureInfo.InvariantCulture,
                $"Generated Profile: {profile.Id} ({boneCount} rig bones, {extremeCount}/7 extremes)"));

        if (ImGui.Button("Export Profile JSON", Vector2.Zero))
        {
            try
            {
                string savedPath = _rigBuilder.ExportProfileToDirectory(profile, _profilesDirectory);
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
                ImGui.SetClipboardText(ProfileSerializer.Serialize(profile));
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

    private void DrawBlendShapesSection()
    {
        if (!ImGui.CollapsingHeader("Live 52 ARKit Blendshapes", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        FaceTrackingFrame frame = _getLatestFrame();
        ReadOnlySpan<float> weights = frame.Weights;

        ImGui.SetNextItemWidth(220f);
        ImGui.InputTextWithHint("##blendShapeFilter", "Filter blendshape...", ref _blendShapeFilter, FilterMaxLength);
        ImGui.SameLine();
        ImGui.Checkbox("Hide zero", ref _hideZeroBlendShapes);

        _visibleBlendShapes.Clear();
        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            var id = (BlendShapeId)i;
            string name = BlendShapeNames.ToCanonicalName(id);
            float value = i < weights.Length ? weights[i] : 0f;

            if (_hideZeroBlendShapes && MathF.Abs(value) < BlendShapeZeroThreshold)
            {
                continue;
            }

            if (!string.IsNullOrWhiteSpace(_blendShapeFilter)
                && !name.Contains(_blendShapeFilter, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            _visibleBlendShapes.Add(id);
        }

        if (ImGui.BeginTable("##arkitBlendShapesTable", 2, ScrollTableFlags, new Vector2(0f, BlendShapesTableHeight)))
        {
            ImGui.TableSetupScrollFreeze(0, 1);
            ImGui.TableSetupColumn("Blendshape", ImGuiTableColumnFlags.WidthFixed, 175f);
            ImGui.TableSetupColumn("Weight", ImGuiTableColumnFlags.WidthStretch);
            ImGui.TableHeadersRow();

            for (int i = 0; i < _visibleBlendShapes.Count; i++)
            {
                BlendShapeId id = _visibleBlendShapes[i];
                int index = (int)id;
                float value = index < weights.Length ? weights[index] : 0f;

                ImGui.TableNextRow();
                ImGui.TableSetColumnIndex(0);
                ImGui.TextUnformatted(BlendShapeNames.ToCanonicalName(id));

                ImGui.TableSetColumnIndex(1);
                UiHelpers.BlendShapeMeter(string.Empty, value);
            }

            ImGui.EndTable();
        }
    }

    private void DrawScannedBonesSection(SkeletonScanSnapshot? snapshot)
    {
        if (!ImGui.CollapsingHeader("Scanned Skeleton Bones", ImGuiTreeNodeFlags.None))
        {
            return;
        }

        if (snapshot is null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "No skeleton scan yet. Click 'Scan Live Skeleton' in GPose.");
            return;
        }

        if (!ReferenceEquals(snapshot, _cachedSnapshot))
        {
            _cachedSnapshot = snapshot;
            _boneNameByIndex.Clear();
            for (int i = 0; i < snapshot.Bones.Count; i++)
            {
                ScannedBoneInfo b = snapshot.Bones[i];
                _boneNameByIndex.TryAdd(b.Index, b.Name);
            }
        }

        ImGui.SetNextItemWidth(190f);
        ImGui.InputTextWithHint("##boneFilter", "Filter bone name...", ref _boneFilter, FilterMaxLength);
        ImGui.SameLine();
        ImGui.SetNextItemWidth(160f);
        ImGui.Combo("##boneCategoryFilter", ref _boneCategoryFilter, BoneCategoryFilterLabels, BoneCategoryFilterLabels.Length);
        ImGui.SameLine();
        if (ImGui.Button("Copy Bone List", Vector2.Zero))
        {
            var sb = new StringBuilder(2048);
            for (int i = 0; i < snapshot.Bones.Count; i++)
            {
                ScannedBoneInfo bone = snapshot.Bones[i];
                sb.AppendLine(string.Create(
                    CultureInfo.InvariantCulture,
                    $"[{bone.Index}] {bone.Name} (parent {bone.ParentIndex}) T=({UiHelpers.FormatVector3(bone.RestTranslation)}) R=({UiHelpers.FormatQuaternion(bone.RestRotation)})"));
            }

            ImGui.SetClipboardText(sb.ToString());
            _boneCopyNotice = $"Copied {snapshot.Bones.Count} bones.";
        }

        if (!string.IsNullOrWhiteSpace(_boneCopyNotice))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Connected, _boneCopyNotice);
        }

        _filteredBones.Clear();
        for (int i = 0; i < snapshot.Bones.Count; i++)
        {
            ScannedBoneInfo bone = snapshot.Bones[i];
            if (_boneCategoryFilter == 1 && !DawntrailFacialBones.IsGenuineExpressionBone(bone.Name))
            {
                continue;
            }

            if (_boneCategoryFilter == 2 && !DawntrailHandBones.IsAllowedHandOrArmBone(bone.Name))
            {
                continue;
            }

            if (!string.IsNullOrWhiteSpace(_boneFilter)
                && !bone.Name.Contains(_boneFilter, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            _filteredBones.Add(bone);
        }

        if (ImGui.BeginTable("##scannedBonesTable", 4, ScrollTableFlags, new Vector2(0f, BonesTableHeight)))
        {
            ImGui.TableSetupScrollFreeze(0, 1);
            ImGui.TableSetupColumn("Bone", ImGuiTableColumnFlags.WidthFixed, 140f);
            ImGui.TableSetupColumn("Parent", ImGuiTableColumnFlags.WidthFixed, 120f);
            ImGui.TableSetupColumn("Rest Translation", ImGuiTableColumnFlags.WidthStretch);
            ImGui.TableSetupColumn("Rest Rotation", ImGuiTableColumnFlags.WidthStretch);
            ImGui.TableHeadersRow();

            for (int i = 0; i < _filteredBones.Count; i++)
            {
                ScannedBoneInfo bone = _filteredBones[i];
                string parentLabel = bone.ParentIndex >= 0
                    && _boneNameByIndex.TryGetValue(bone.ParentIndex, out string? pName)
                    ? pName
                    : bone.ParentIndex.ToString(CultureInfo.InvariantCulture);

                ImGui.TableNextRow();
                ImGui.TableSetColumnIndex(0);
                ImGui.TextUnformatted(bone.Name);
                ImGui.TableSetColumnIndex(1);
                ImGui.TextUnformatted(parentLabel);
                ImGui.TableSetColumnIndex(2);
                ImGui.TextUnformatted(UiHelpers.FormatVector3(bone.RestTranslation));
                ImGui.TableSetColumnIndex(3);
                ImGui.TextUnformatted(UiHelpers.FormatQuaternion(bone.RestRotation));
            }

            ImGui.EndTable();
        }
    }

    private static float ComputeBuildProgress(RigBuildStatus status)
    {
        if (status.State == RigBuildState.Completed)
        {
            return 1.0f;
        }

        return status.TotalSteps > 0
            ? Math.Clamp((float)status.CompletedSteps / status.TotalSteps, 0f, 1f)
            : 0f;
    }

    private static Vector4 GetBuildStateColor(RigBuildState state)
    {
        return state switch
        {
            RigBuildState.Completed => StatusColors.Connected,
            RigBuildState.Running => StatusColors.Info,
            RigBuildState.Failed => StatusColors.Error,
            RigBuildState.Cancelled => StatusColors.Warning,
            _ => StatusColors.Muted,
        };
    }

    private static float ComputeDeltaAngleDegrees(Quaternion q)
    {
        float w = Math.Clamp(MathF.Abs(q.W), 0f, 1f);
        return 2f * MathF.Acos(w) * (180f / MathF.PI);
    }
}
