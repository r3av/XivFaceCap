using System.Globalization;
using System.Numerics;
using System.Text;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game.Character;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using FFXIVClientStructs.Havok.Animation.Rig;
using FFXIVClientStructs.Havok.Common.Base.Container.Array;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using Lumina.Excel;
using Lumina.Excel.Sheets;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Lifecycle state of the non-blocking expression-diff auto-bootstrapper.
/// </summary>
public enum AutoBootstrapState
{
    Idle = 0,
    Running = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4,
}

/// <summary>
/// Status snapshot reported by <see cref="SkeletonScanner"/> during auto-bootstrap.
/// </summary>
public sealed record AutoBootstrapStatus(
    AutoBootstrapState State,
    string CurrentStep,
    int CompletedSteps,
    int TotalSteps,
    string Message,
    RigPoseProfile? GeneratedProfile);

/// <summary>
/// Per-step diagnostic summary captured during auto-bootstrap face profiling.
/// </summary>
public sealed record BootstrapStepDiagnostic(
    string StepKey,
    string Label,
    ushort TimelineId,
    string ResolvedKey,
    bool IsLipsOverride,
    int CapturedFacialBoneCount,
    int MovedBoneCount,
    float MaxAngleDegrees,
    float MaxTranslationMm,
    IReadOnlyList<string> PopulatedShapes,
    IReadOnlyList<string> TopMovedBones);

/// <summary>
/// Full diagnostic report from the most recent auto-bootstrap discovery/scan run.
/// </summary>
public sealed record BootstrapDiagnosticReport(
    DateTimeOffset CapturedUtc,
    string ActorSummary,
    int TotalActionTimelineRows,
    int FacialPoseKeyCount,
    int SpeakKeyCount,
    int ExpressionEmoteCount,
    ushort BaseFacialTimelineId,
    ushort SpeakStopTimelineId,
    bool FrozenSpeedObserved,
    string DiscoveryError,
    IReadOnlyList<BootstrapStepDiagnostic> Steps);

/// <summary>
/// Discovered in-game facial expression or GPose speaking timeline available for manual preview testing.
/// </summary>
public sealed record DiscoveredExpressionTimeline(
    string Label,
    string Key,
    ushort TimelineId,
    bool IsLipsOverride);

/// <summary>
/// Read-only Havok skeleton scanner and non-blocking built-in expression-diff auto-bootstrapper.
/// Raw pointer access is quarantined to this file; pose buffers are never mutated in Wave 2.
/// </summary>
public sealed unsafe class SkeletonScanner : IDisposable
{
    private const uint FacialSlotIndex = 2;
    private const uint LipsSlotIndex = 7;
    private const uint ExpressionEmoteCategoryId = 3;
    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const int MaxBootstrapSteps = 20;
    private const float MinValidScale = 0.05f;
    private const float WarmupDurationSeconds = 0.15f;
    private const float SettleDurationSeconds = 0.35f;
    private const float PeakSampleDurationSeconds = 1.4f;
    private const float NormalSpeakPeakDurationSeconds = 0.9f;
    private const float MaxFrameDeltaSeconds = 0.25f;
    private const float MinDeltaAngleDegrees = 0.25f;
    private const float MinDeltaTranslationMeters = 0.0002f;
    private const float MinJawPeakUpgradeDegrees = 2.0f;
    private const float FrozenSpeedThreshold = 0.1f;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float RadiansToDegrees = 180f / MathF.PI;
    private const ushort FallbackBaseFacialTimelineId = 604;
    private const ushort FallbackSpeakStopTimelineId = 154;

    private const string BaseFacialTimelineKey = "facial/pose/base";
    private const string SpeakStopTimelineKey = "speak/stop";
    private const string JawBoneName = "j_f_ago";
    private const string LeftUpperEyelidBoneName = "j_f_mabup_01_l";
    private const string RightUpperEyelidBoneName = "j_f_mabup_01_r";

    private static readonly TimelineStepSpec[] TimelineStepSpecs =
    [
        new("shuteyes", "Shut Eyes", ["facial/pose/bow", "facial/pose/meditate"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.EyelidOnly, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight, 611),
        new("wink_l", "Wink (Left)", ["facial/pose/wink_l"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.WinkAutoSide, FacialBoneRegion.EyelidOnly, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeSquintLeft, 6262),
        new("wink_r", "Wink (Right)", ["facial/pose/wink"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.WinkAutoSide, FacialBoneRegion.EyelidOnly, BlendShapeId.EyeBlinkRight, BlendShapeId.EyeSquintRight, 621),
        new("speak_shout", "Speaking 3 (Shout)", ["speak/shout_long", "speak/shout_middle", "speak/shout_short"], LipsSlotIndex, true, true, PeakSampleDurationSeconds, ExpressionTargetKind.Single, FacialBoneRegion.JawAndLipsOnly, BlendShapeId.JawOpen, null, 634),
        new("speak_normal", "Speaking 2 (Normal)", ["speak/normal_long", "speak/normal_middle", "speak/normal_short"], LipsSlotIndex, true, true, NormalSpeakPeakDurationSeconds, ExpressionTargetKind.JawPeakUpgrade, FacialBoneRegion.JawAndLipsOnly, BlendShapeId.JawOpen, null, 631),
        new("smile", "Smile / Grin", ["facial/pose/smile_st", "facial/pose/smile"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.MouthAndCheekOnly, BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight, 606),
        new("big_grin", "Big Grin", ["facial/pose/grin", "facial/pose/bizsmile"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.MouthAndCheekOnly, BlendShapeId.MouthStretchLeft, BlendShapeId.MouthStretchRight, 6226),
        new("frown", "Sad", ["facial/pose/cry"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.MouthAndCheekOnly, BlendShapeId.MouthFrownLeft, BlendShapeId.MouthFrownRight, 612),
        new("pucker", "Pucker Up", ["facial/pose/kiss"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Single, FacialBoneRegion.MouthAndCheekOnly, BlendShapeId.MouthPucker, null, 623),
        new("surprised", "Surprised / Amazed", ["facial/pose/surprised", "facial/pose/freeze", "facial/pose/stunned"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.SurprisedComposite, FacialBoneRegion.AllFacial, BlendShapeId.BrowInnerUp, null, 618),
        new("endure", "Endure", ["facial/pose/clench"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.JawAndLipsOnly, BlendShapeId.MouthPressLeft, BlendShapeId.MouthPressRight, 6253),
        new("ponder", "Ponder", ["facial/pose/f_umm"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Single, FacialBoneRegion.JawAndLipsOnly, BlendShapeId.MouthShrugLower, null, 6261),
        new("sneer", "Sneer", ["facial/pose/bad"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.NoseAndUpperLipOnly, BlendShapeId.NoseSneerLeft, BlendShapeId.NoseSneerRight, 622),
        new("angry", "Annoyed / Furrow", ["facial/pose/angry_st", "facial/pose/spewing", "facial/pose/doubtful"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.BrowOnly, BlendShapeId.BrowDownLeft, BlendShapeId.BrowDownRight, 610),
        new("worried", "Worried", ["facial/pose/worry"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Single, FacialBoneRegion.BrowOnly, BlendShapeId.BrowInnerUp, null, 620),
        new("beam", "Beam", ["facial/pose/satisfied"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, FacialBoneRegion.CheekOnly, BlendShapeId.CheekSquintLeft, BlendShapeId.CheekSquintRight, 6216),
    ];

    private readonly IDataManager _dataManager;
    private readonly IPluginLog _log;

    private readonly Dictionary<BoneCaptureKey, Quaternion> _referenceEyelidRotations = [];
    private readonly Dictionary<BoneCaptureKey, LocalBoneTransform> _neutralPose = [];
    private readonly Dictionary<BoneCaptureKey, LocalBoneTransform> _bestCandidatePose = [];
    private readonly Dictionary<string, Dictionary<string, AccumulatedBoneDelta>> _accumulatedEntries = new(StringComparer.Ordinal);
    private readonly HashSet<BlendShapeId> _populatedShapes = [];
    private readonly List<BootstrapStep> _steps = [];
    private readonly List<BootstrapStepDiagnostic> _stepDiagnostics = [];
    private readonly List<DiscoveredExpressionTimeline> _cachedTestTimelines = [];

    private bool _timelineCacheInitialized;
    private ushort _cachedBaseFacialTimelineId;
    private ushort _cachedSpeakStopTimelineId;
    private DiscoveryTelemetry _discoveryTelemetry;

    private nint _activeActorAddress;
    private uint _activeActorEntityId;
    private ActorFaceMetadata _activeActorMetadata = ActorFaceMetadata.Default;
    private string _activeActorName = string.Empty;
    private ushort _baseFacialTimelineId;
    private ushort _speakStopTimelineId;
    private bool _hasSavedTimelines;
    private ushort _savedFacialTimeline;
    private ushort _savedLipsOverride;
    private float _savedOverallSpeed = 1.0f;
    private float _savedFacialSlotSpeed = 1.0f;
    private float _savedLipsSlotSpeed = 1.0f;
    private bool _hasBestCandidate;
    private float _bestCandidateScore;
    private float _bestCandidateTieBreak;
    private float _bestJawOpenAngleDeg;
    private bool _frozenSpeedObserved;
    private bool _pendingRestore;
    private int _stepIndex = -1;
    private float _stepElapsedSeconds;
    private bool _disposed;

    public SkeletonScanner(IDataManager dataManager, IPluginLog log)
    {
        ArgumentNullException.ThrowIfNull(dataManager);
        ArgumentNullException.ThrowIfNull(log);

        _dataManager = dataManager;
        _log = log;
    }

    public SkeletonScanSnapshot? LastSnapshot { get; private set; }

    public BootstrapDiagnosticReport? LastDiagnostics { get; private set; }

    public string LastError { get; private set; } = string.Empty;

    public AutoBootstrapStatus BootstrapStatus { get; private set; } = new(
        AutoBootstrapState.Idle,
        string.Empty,
        0,
        0,
        "Idle.",
        null);

    public SkeletonScanSnapshot? ScanActor(ResolvedGposeActor actor, bool facialBonesOnly = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (actor is null || actor.Address == nint.Zero)
        {
            LastError = "No valid GPose actor is currently selected.";
            return null;
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out CharacterBase* characterBase, out string error))
        {
            LastError = error;
            return null;
        }

        Skeleton* skeleton = characterBase->Skeleton;
        if (skeleton == null || skeleton->PartialSkeletons == null || skeleton->PartialSkeletonCount == 0)
        {
            LastError = "Actor has no initialized partial skeletons.";
            return null;
        }

        if (skeleton->PartialSkeletonCount > MaxPartialSkeletons)
        {
            LastError = $"Actor reported an unexpected partial skeleton count ({skeleton->PartialSkeletonCount}).";
            return null;
        }

        float headScale = ReadHeadScale(gameObject, characterBase);
        var bones = new List<ScannedBoneInfo>();
        int globalIndexOffset = 0;

        for (int partialIdx = 0; partialIdx < skeleton->PartialSkeletonCount; partialIdx++)
        {
            hkaPose* pose = skeleton->PartialSkeletons[partialIdx].GetHavokPose(0);
            if (pose == null || pose->Skeleton == null)
            {
                continue;
            }

            hkaSkeleton* hkaSkel = pose->Skeleton;
            int boneCount = hkaSkel->Bones.Length;
            if (boneCount <= 0 || boneCount > MaxBonesPerPartialSkeleton || hkaSkel->Bones.Data == null)
            {
                continue;
            }

            hkArray<hkQsTransformf>* restArray = SelectRestPoseArray(pose, hkaSkel, boneCount);
            if (restArray == null)
            {
                continue;
            }

            string[] boneNames = ReadBoneNames(hkaSkel, boneCount);
            short[] parentIndices = ReadParentIndices(hkaSkel, boneCount);
            bool[]? facialMask = facialBonesOnly ? BuildFacialBoneMask(partialIdx, boneNames, parentIndices) : null;

            for (int i = 0; i < boneCount; i++)
            {
                if (facialMask is not null && !facialMask[i])
                {
                    continue;
                }

                hkQsTransformf transform = restArray->Data[i];
                Vector3 translation = SanitizeVector3(transform.Translation.X, transform.Translation.Y, transform.Translation.Z, Vector3.Zero);
                Quaternion rotation = SanitizeQuaternion(transform.Rotation.X, transform.Rotation.Y, transform.Rotation.Z, transform.Rotation.W);
                Vector3 scale = SanitizeVector3(transform.Scale.X, transform.Scale.Y, transform.Scale.Z, Vector3.One);

                int localParent = parentIndices[i];
                int globalParent = localParent >= 0 && localParent < boneCount
                    ? globalIndexOffset + localParent
                    : -1;

                bones.Add(new ScannedBoneInfo(
                    globalIndexOffset + i,
                    boneNames[i],
                    globalParent,
                    translation,
                    rotation,
                    scale));
            }

            globalIndexOffset += boneCount;
        }

        if (bones.Count == 0)
        {
            LastError = facialBonesOnly
                ? "No facial bones were found on the selected actor."
                : "No readable bones were found on the selected actor.";
            return null;
        }

        ActorFaceMetadata updatedMetadata = actor.Metadata with { HeadScale = headScale };
        var snapshot = new SkeletonScanSnapshot(updatedMetadata, bones, DateTimeOffset.UtcNow);
        LastSnapshot = snapshot;
        LastError = string.Empty;
        return snapshot;
    }

    public bool StartAutoBootstrap(ResolvedGposeActor actor)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (actor is null || actor.Address == nint.Zero)
        {
            FailBootstrap("No valid GPose actor is currently selected.");
            return false;
        }

        if (BootstrapStatus.State == AutoBootstrapState.Running)
        {
            FailBootstrap("Auto-bootstrap is already running.");
            return false;
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out CharacterBase* characterBase, out string error))
        {
            FailBootstrap(error);
            return false;
        }

        Character* character = gameObject->IsCharacter() ? gameObject->GetAsCharacter() : null;
        if (character == null)
        {
            FailBootstrap("Selected GPose actor is not a Character and cannot play expression timelines.");
            return false;
        }

        Skeleton* skeleton = characterBase->Skeleton;
        if (skeleton == null || skeleton->PartialSkeletons == null || skeleton->PartialSkeletonCount == 0 || skeleton->PartialSkeletonCount > MaxPartialSkeletons)
        {
            FailBootstrap("Selected actor has no readable skeleton.");
            return false;
        }

        List<BootstrapStep> discoveredSteps = DiscoverBootstrapSteps(out ushort baseFacialTimelineId, out ushort speakStopTimelineId, out DiscoveryTelemetry telemetry);
        _discoveryTelemetry = telemetry;
        _activeActorName = actor.Name;
        _activeActorMetadata = actor.Metadata with { HeadScale = ReadHeadScale(gameObject, characterBase) };

        if (discoveredSteps.Count == 0)
        {
            string failMessage = string.IsNullOrWhiteSpace(telemetry.DiscoveryError)
                ? $"No built-in facial expression or speaking timelines were discovered in game data (scanned {telemetry.TotalActionTimelineRows} ActionTimeline rows, {telemetry.FacialPoseKeyCount} facial/pose, {telemetry.SpeakKeyCount} speak, {telemetry.ExpressionEmoteCount} expression emotes)."
                : $"Timeline discovery failed: {telemetry.DiscoveryError}";
            LastError = failMessage;
            LastDiagnostics = BuildDiagnosticReport(telemetry, frozenSpeedObserved: false, []);
            FailBootstrap(failMessage);
            return false;
        }

        ClearActiveState();
        _discoveryTelemetry = telemetry;
        _baseFacialTimelineId = baseFacialTimelineId;
        _speakStopTimelineId = speakStopTimelineId;
        _steps.AddRange(discoveredSteps);
        _activeActorAddress = actor.Address;
        _activeActorEntityId = actor.EntityId;
        _activeActorName = actor.Name;
        _activeActorMetadata = actor.Metadata with { HeadScale = ReadHeadScale(gameObject, characterBase) };
        CaptureReferenceEyelidRotations(skeleton);

        _savedFacialTimeline = character->Timeline.TimelineSequencer.GetSlotTimeline(FacialSlotIndex);
        _savedLipsOverride = character->Timeline.LipsOverride;
        _savedOverallSpeed = character->Timeline.OverallSpeed;
        _savedFacialSlotSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(FacialSlotIndex);
        _savedLipsSlotSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(LipsSlotIndex);
        _hasSavedTimelines = true;

        EnsurePlaybackSpeeds(character);
        ResetControlledTimelines(character);

        _stepIndex = -1;
        _stepElapsedSeconds = 0f;
        ResetCandidateSampling();
        _pendingRestore = false;

        int totalSteps = _steps.Count + 1;
        float totalDuration = SettleDurationSeconds;
        for (int i = 0; i < _steps.Count; i++)
        {
            totalDuration += _steps[i].DurationSeconds;
        }

        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Running,
            "Neutral Baseline",
            0,
            totalSteps,
            $"Capturing neutral baseline ({totalSteps} steps, ~{totalDuration:0.0}s)...",
            null);

        _log.Information(
            "Started XivFaceCap auto-bootstrap for actor '{ActorName}' with {StepCount} steps (baseFacial={BaseId}, speakStop={StopId}, rows={RowCount}, facialKeys={FacialCount}, speakKeys={SpeakCount}, exprEmotes={EmoteCount}).",
            actor.Name,
            _steps.Count,
            _baseFacialTimelineId,
            _speakStopTimelineId,
            telemetry.TotalActionTimelineRows,
            telemetry.FacialPoseKeyCount,
            telemetry.SpeakKeyCount,
            telemetry.ExpressionEmoteCount);
        return true;
    }

    public void CancelAutoBootstrap()
    {
        if (BootstrapStatus.State != AutoBootstrapState.Running)
        {
            return;
        }

        // Defer native timeline restoration to the next TickAutoBootstrap call with a verified live actor.
        _pendingRestore = _activeActorAddress != nint.Zero;
        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Cancelled,
            BootstrapStatus.CurrentStep,
            BootstrapStatus.CompletedSteps,
            BootstrapStatus.TotalSteps,
            "Auto-bootstrap cancelled.",
            null);
    }

    public void TickAutoBootstrap(ResolvedGposeActor? currentActor, float deltaSeconds)
    {
        if (_disposed)
        {
            return;
        }

        if (_pendingRestore)
        {
            if (IsMatchingActor(currentActor) && TryGetValidatedCharacter(currentActor!.Address, out Character* cancelCharacter))
            {
                RestoreSavedTimelines(cancelCharacter);
            }

            ClearActiveState();
            return;
        }

        if (BootstrapStatus.State != AutoBootstrapState.Running)
        {
            return;
        }

        if (!IsMatchingActor(currentActor))
        {
            string currentStep = BootstrapStatus.CurrentStep;
            int completed = BootstrapStatus.CompletedSteps;
            int total = BootstrapStatus.TotalSteps;
            if (_stepDiagnostics.Count > 0)
            {
                LastDiagnostics = BuildDiagnosticReport(_discoveryTelemetry, _frozenSpeedObserved, _stepDiagnostics);
            }

            ClearActiveState();
            BootstrapStatus = new AutoBootstrapStatus(
                AutoBootstrapState.Failed,
                currentStep,
                completed,
                total,
                "Auto-bootstrap stopped because the GPose actor changed or GPose exited.",
                null);
            return;
        }

        float safeDelta = float.IsFinite(deltaSeconds) && deltaSeconds > 0f
            ? Math.Min(deltaSeconds, MaxFrameDeltaSeconds)
            : 0f;
        _stepElapsedSeconds += safeDelta;

        bool isNeutralStep = _stepIndex < 0;
        bool isDynamicPeakStep = !isNeutralStep && _steps[_stepIndex].IsDynamicPeak;
        float targetDuration = isNeutralStep ? SettleDurationSeconds : _steps[_stepIndex].DurationSeconds;
        bool shouldSampleCandidate = (isNeutralStep || isDynamicPeakStep) && _stepElapsedSeconds >= WarmupDurationSeconds;

        if (!TryGetCharacterBase(currentActor!.Address, out GameObject* gameObject, out CharacterBase* characterBase, out string error))
        {
            FailAndClear(error);
            return;
        }

        Character* character = gameObject->IsCharacter() ? gameObject->GetAsCharacter() : null;
        if (character == null)
        {
            FailAndClear("Selected GPose actor is no longer a valid Character.");
            return;
        }

        if (float.IsFinite(character->Timeline.OverallSpeed) && character->Timeline.OverallSpeed < FrozenSpeedThreshold)
        {
            _frozenSpeedObserved = true;
            EnsurePlaybackSpeeds(character);
        }

        if (!shouldSampleCandidate && _stepElapsedSeconds < targetDuration)
        {
            return;
        }

        if (shouldSampleCandidate)
        {
            Dictionary<BoneCaptureKey, LocalBoneTransform>? samplePose = CaptureLiveFacialPose(characterBase);
            if (samplePose is not null && samplePose.Count > 0)
            {
                if (isNeutralStep)
                {
                    UpdateBestNeutralCandidate(samplePose);
                }
                else
                {
                    UpdateBestPeakCandidate(samplePose);
                }
            }
        }

        if (_stepElapsedSeconds < targetDuration)
        {
            return;
        }

        Dictionary<BoneCaptureKey, LocalBoneTransform>? capturedPose = _hasBestCandidate
            ? ClonePoseDictionary(_bestCandidatePose)
            : CaptureLiveFacialPose(characterBase);
        if (capturedPose is null || capturedPose.Count == 0)
        {
            RestoreSavedTimelines(character);
            FailAndClear("Failed to capture live facial bone transforms.");
            return;
        }

        int totalSteps = _steps.Count + 1;

        if (isNeutralStep)
        {
            _neutralPose.Clear();
            foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in capturedPose)
            {
                _neutralPose[pair.Key] = pair.Value;
            }

            _stepIndex = 0;
            _stepElapsedSeconds = 0f;
            ResetCandidateSampling();
            ApplyStepTimeline(character, _steps[0]);

            BootstrapStatus = new AutoBootstrapStatus(
                AutoBootstrapState.Running,
                _steps[0].Label,
                1,
                totalSteps,
                $"Sampling '{_steps[0].Label}'...",
                null);
            return;
        }

        RecordStepDeltas(_steps[_stepIndex], capturedPose);
        _stepIndex++;
        ResetCandidateSampling();

        if (_stepIndex < _steps.Count)
        {
            _stepElapsedSeconds = 0f;
            ApplyStepTimeline(character, _steps[_stepIndex]);

            BootstrapStatus = new AutoBootstrapStatus(
                AutoBootstrapState.Running,
                _steps[_stepIndex].Label,
                _stepIndex + 1,
                totalSteps,
                $"Sampling '{_steps[_stepIndex].Label}'...",
                null);
            return;
        }

        RestoreSavedTimelines(character);
        LastDiagnostics = BuildDiagnosticReport(_discoveryTelemetry, _frozenSpeedObserved, _stepDiagnostics);
        RigPoseProfile profile = BuildGeneratedProfile();
        ProfileValidationResult validation = ProfileSerializer.Validate(profile);

        if (!validation.IsValid)
        {
            string message = "Generated profile failed validation: " + string.Join(" ", validation.Errors);
            ClearActiveState();
            BootstrapStatus = new AutoBootstrapStatus(
                AutoBootstrapState.Failed,
                "Validation",
                totalSteps,
                totalSteps,
                message,
                null);
            return;
        }

        int shapeCount = profile.Entries.Count;
        if (shapeCount == 0)
        {
            string emptyMessage = _frozenSpeedObserved
                ? "No facial movement was detected because GPose Motion Freeze (Spacebar) or Brio Actor Freeze kept resetting animation speed to 0. Turn Freeze OFF and try again."
                : "No facial movement was detected during the scan. Make sure GPose Motion Freeze (Spacebar) and Brio Actor Freeze are OFF, then check Debug -> Scan Diagnostics.";
            ClearActiveState();
            BootstrapStatus = new AutoBootstrapStatus(
                AutoBootstrapState.Failed,
                "No Movement Detected",
                totalSteps,
                totalSteps,
                emptyMessage,
                null);
            _log.Warning("XivFaceCap auto-bootstrap finished with 0 facial deltas: {Message}", emptyMessage);
            return;
        }

        string summary = BuildCapturedSummary(profile);
        string completionMessage = _frozenSpeedObserved
            ? $"Learned {shapeCount} expressions ({summary}) in '{profile.Id}' (note: GPose/Brio speed=0 was overridden during scan)."
            : $"Learned {shapeCount} expressions ({summary}) in '{profile.Id}'.";

        ClearActiveState();
        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Completed,
            "Completed",
            totalSteps,
            totalSteps,
            completionMessage,
            profile);
        _log.Information("Completed XivFaceCap auto-bootstrap: {Message}", completionMessage);
    }

    public string ExportProfileToDirectory(RigPoseProfile profile, string profilesDirectory)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentException.ThrowIfNullOrWhiteSpace(profilesDirectory);

        ProfileValidationResult validation = ProfileSerializer.Validate(profile);
        if (!validation.IsValid)
        {
            throw new InvalidDataException("Invalid rig pose profile: " + string.Join(" ", validation.Errors));
        }

        string safeId = SanitizeFileStem(profile.Id);
        Directory.CreateDirectory(profilesDirectory);
        string fullPath = Path.Combine(profilesDirectory, $"{safeId}.json");
        ProfileSerializer.SaveToFile(fullPath, profile);
        return fullPath;
    }

    public string FormatDiagnosticsReport()
    {
        BootstrapDiagnosticReport? report = LastDiagnostics;
        if (report is null)
        {
            return "No auto-bootstrap diagnostic report has been captured yet.";
        }

        var sb = new StringBuilder(1024);
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"XivFaceCap Auto-Bootstrap Diagnostics ({report.CapturedUtc:O})"));
        sb.AppendLine($"Actor: {report.ActorSummary}");
        sb.AppendLine(string.Create(
            CultureInfo.InvariantCulture,
            $"Discovery: ActionTimelineRows={report.TotalActionTimelineRows}, FacialPoseKeys={report.FacialPoseKeyCount}, SpeakKeys={report.SpeakKeyCount}, ExpressionEmotes={report.ExpressionEmoteCount}, BaseFacialTL={report.BaseFacialTimelineId}, SpeakStopTL={report.SpeakStopTimelineId}"));
        sb.AppendLine($"FrozenSpeedObserved: {report.FrozenSpeedObserved}");
        if (!string.IsNullOrWhiteSpace(report.DiscoveryError))
        {
            sb.AppendLine($"DiscoveryError: {report.DiscoveryError}");
        }

        sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"Steps ({report.Steps.Count}):"));
        for (int i = 0; i < report.Steps.Count; i++)
        {
            BootstrapStepDiagnostic s = report.Steps[i];
            string kind = s.IsLipsOverride ? "lips" : "facial";
            string shapes = s.PopulatedShapes.Count > 0 ? string.Join(", ", s.PopulatedShapes) : "-";
            string top = s.TopMovedBones.Count > 0 ? string.Join(", ", s.TopMovedBones) : "-";
            sb.AppendLine(string.Create(
                CultureInfo.InvariantCulture,
                $"  [{s.StepKey}] {s.Label} | TL={s.TimelineId} ({s.ResolvedKey}, {kind}) | bones={s.CapturedFacialBoneCount} moved={s.MovedBoneCount} | max={s.MaxAngleDegrees:0.00}deg/{s.MaxTranslationMm:0.00}mm | shapes=[{shapes}] | top=[{top}]"));
        }

        return sb.ToString();
    }

    public IReadOnlyList<DiscoveredExpressionTimeline> GetAvailableTestTimelines()
    {
        EnsureTimelineCache();
        return _cachedTestTimelines;
    }

    public bool TryPreviewTimeline(ResolvedGposeActor actor, ushort timelineId, bool isLipsOverride, out string statusMessage)
    {
        if (_disposed)
        {
            statusMessage = "Skeleton scanner is disposed.";
            return false;
        }

        if (BootstrapStatus.State == AutoBootstrapState.Running)
        {
            statusMessage = "Cannot preview while auto-bootstrap scan is running.";
            return false;
        }

        if (actor is null || actor.Address == nint.Zero)
        {
            statusMessage = "No valid GPose actor selected.";
            return false;
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out _, out string error))
        {
            statusMessage = error;
            return false;
        }

        Character* character = gameObject->IsCharacter() ? gameObject->GetAsCharacter() : null;
        if (character == null)
        {
            statusMessage = "Selected GPose actor is not a Character.";
            return false;
        }

        EnsureTimelineCache();
        bool wasFrozen = float.IsFinite(character->Timeline.OverallSpeed) && character->Timeline.OverallSpeed < FrozenSpeedThreshold;
        EnsurePlaybackSpeeds(character);

        if (isLipsOverride)
        {
            character->Timeline.SetLipsOverrideTimeline(timelineId);
            if (timelineId == 0 && _cachedSpeakStopTimelineId != 0)
            {
                character->Timeline.TimelineSequencer.PlayTimeline(_cachedSpeakStopTimelineId, null);
            }
        }
        else if (timelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(timelineId, null);
        }

        string kindLabel = isLipsOverride ? "Lips override" : "Facial timeline";
        statusMessage = wasFrozen
            ? $"{kindLabel} {timelineId} applied (GPose speed was 0; temporarily set to 1.0 — turn Motion Freeze OFF if it snaps back)."
            : $"{kindLabel} {timelineId} applied.";
        return true;
    }

    public bool TryResetPreviewTimelines(ResolvedGposeActor actor, out string statusMessage)
    {
        if (_disposed)
        {
            statusMessage = "Skeleton scanner is disposed.";
            return false;
        }

        if (BootstrapStatus.State == AutoBootstrapState.Running)
        {
            statusMessage = "Cannot reset while auto-bootstrap scan is running.";
            return false;
        }

        if (actor is null || actor.Address == nint.Zero)
        {
            statusMessage = "No valid GPose actor selected.";
            return false;
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out _, out string error))
        {
            statusMessage = error;
            return false;
        }

        Character* character = gameObject->IsCharacter() ? gameObject->GetAsCharacter() : null;
        if (character == null)
        {
            statusMessage = "Selected GPose actor is not a Character.";
            return false;
        }

        EnsureTimelineCache();
        character->Timeline.SetLipsOverrideTimeline(0);
        if (_cachedSpeakStopTimelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(_cachedSpeakStopTimelineId, null);
        }

        if (_cachedBaseFacialTimelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(_cachedBaseFacialTimelineId, null);
        }

        statusMessage = $"Reset to base facial ({_cachedBaseFacialTimelineId}) and stopped lips ({_cachedSpeakStopTimelineId}).";
        return true;
    }

    public string InspectLiveTimelineState(ResolvedGposeActor actor)
    {
        if (_disposed || actor is null || actor.Address == nint.Zero)
        {
            return "No active GPose actor.";
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out CharacterBase* characterBase, out string error))
        {
            return $"Unavailable: {error}";
        }

        Character* character = gameObject->IsCharacter() ? gameObject->GetAsCharacter() : null;
        if (character == null)
        {
            return "Selected actor is not a Character.";
        }

        float overallSpeed = character->Timeline.OverallSpeed;
        ushort facialTimeline = character->Timeline.TimelineSequencer.GetSlotTimeline(FacialSlotIndex);
        float facialSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(FacialSlotIndex);
        ushort lipsOverride = character->Timeline.LipsOverride;
        ushort lipsSlotTimeline = character->Timeline.TimelineSequencer.GetSlotTimeline(LipsSlotIndex);
        float lipsSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(LipsSlotIndex);
        Dictionary<BoneCaptureKey, LocalBoneTransform>? liveFacial = CaptureLiveFacialPose(characterBase);
        int facialBoneCount = liveFacial?.Count ?? 0;

        return string.Create(
            CultureInfo.InvariantCulture,
            $"Speed {overallSpeed:0.00} | Facial TL {facialTimeline} (spd {facialSpeed:0.00}) | LipsOverride {lipsOverride} / Slot7 TL {lipsSlotTimeline} (spd {lipsSpeed:0.00}) | FacialBones {facialBoneCount}");
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        // Never dereference cached native actor pointers during shutdown/dispose.
        ClearActiveState();
    }

    private void EnsureTimelineCache()
    {
        if (_timelineCacheInitialized)
        {
            return;
        }

        _ = DiscoverBootstrapSteps(out _, out _, out _);
    }

    private List<BootstrapStep> DiscoverBootstrapSteps(
        out ushort baseFacialTimelineId,
        out ushort speakStopTimelineId,
        out DiscoveryTelemetry telemetry)
    {
        baseFacialTimelineId = 0;
        speakStopTimelineId = 0;
        var ordered = new List<BootstrapStep>(MaxBootstrapSteps);
        int totalRows = 0;
        int facialPoseKeyCount = 0;
        int speakKeyCount = 0;
        int expressionEmoteCount = 0;
        string discoveryError = string.Empty;

        try
        {
            ExcelSheet<ActionTimeline>? timelineSheet = _dataManager.GetExcelSheet<ActionTimeline>();
            if (timelineSheet is null)
            {
                discoveryError = "IDataManager.GetExcelSheet<ActionTimeline>() returned null.";
                LastError = discoveryError;
                telemetry = new DiscoveryTelemetry(0, 0, 0, 0, 0, 0, discoveryError);
                return ordered;
            }

            var byRowId = new Dictionary<ushort, ActionTimelineCandidate>();
            var byKey = new Dictionary<string, ActionTimelineCandidate>(StringComparer.Ordinal);
            var duplicatesByKey = new Dictionary<string, List<ActionTimelineCandidate>>(StringComparer.Ordinal);

            foreach (ActionTimeline row in timelineSheet)
            {
                if (row.RowId == 0 || row.RowId > ushort.MaxValue)
                {
                    continue;
                }

                totalRows++;
                string key = row.Key.ExtractText().Trim();
                if (key.Length == 0)
                {
                    continue;
                }

                string normalizedKey = key.ToLowerInvariant();
                if (normalizedKey.StartsWith("facial/pose/", StringComparison.Ordinal))
                {
                    facialPoseKeyCount++;
                }
                else if (normalizedKey.StartsWith("speak/", StringComparison.Ordinal))
                {
                    speakKeyCount++;
                }

                // Patch 7.5x Lumina ActionTimeline stores the effective timeline slot (2 = Facial, 7 = Lips)
                // in Stance rather than Slot (Slot is 0 on these rows). Index key-first and never reject Slot == 0.
                var candidate = new ActionTimelineCandidate((ushort)row.RowId, key, normalizedKey, row.Stance, row.Slot);
                byRowId[candidate.RowId] = candidate;

                if (!byKey.TryAdd(normalizedKey, candidate))
                {
                    if (!duplicatesByKey.TryGetValue(normalizedKey, out List<ActionTimelineCandidate>? dups))
                    {
                        dups = [byKey[normalizedKey]];
                        duplicatesByKey[normalizedKey] = dups;
                    }

                    dups.Add(candidate);
                }
            }

            baseFacialTimelineId = ResolveTimelineCandidate(byKey, duplicatesByKey, byRowId, [BaseFacialTimelineKey], FacialSlotIndex, FallbackBaseFacialTimelineId)?.RowId ?? 0;
            speakStopTimelineId = ResolveTimelineCandidate(byKey, duplicatesByKey, byRowId, [SpeakStopTimelineKey], LipsSlotIndex, FallbackSpeakStopTimelineId)?.RowId ?? 0;

            var discoveredExpressions = new List<DiscoveredExpressionTimeline>();
            var seenTestKeys = new HashSet<(ushort TimelineId, bool IsLipsOverride)>();

            if (baseFacialTimelineId != 0 && byRowId.TryGetValue(baseFacialTimelineId, out ActionTimelineCandidate baseCandidate))
            {
                if (seenTestKeys.Add((baseCandidate.RowId, false)))
                {
                    discoveredExpressions.Add(new DiscoveredExpressionTimeline("Straight Face", baseCandidate.Key, baseCandidate.RowId, false));
                }
            }

            AddSpeakingTestTimeline(byKey, duplicatesByKey, byRowId, "Lips 1 (Whisper)", ["speak/whisper_long", "speak/whisper_middle", "speak/whisper_short"], 628, discoveredExpressions, seenTestKeys);
            AddSpeakingTestTimeline(byKey, duplicatesByKey, byRowId, "Lips 2 (Normal)", ["speak/normal_long", "speak/normal_middle", "speak/normal_short"], 631, discoveredExpressions, seenTestKeys);
            AddSpeakingTestTimeline(byKey, duplicatesByKey, byRowId, "Lips 3 (Shout)", ["speak/shout_long", "speak/shout_middle", "speak/shout_short"], 634, discoveredExpressions, seenTestKeys);

            ExcelSheet<Emote>? emoteSheet = _dataManager.GetExcelSheet<Emote>();
            if (emoteSheet is not null)
            {
                var emoteList = new List<DiscoveredExpressionTimeline>();
                foreach (Emote emote in emoteSheet)
                {
                    if (emote.EmoteCategory.RowId != ExpressionEmoteCategoryId || emote.ActionTimeline.Count == 0)
                    {
                        continue;
                    }

                    uint rawTimelineId = emote.ActionTimeline[0].RowId;
                    if (rawTimelineId == 0 || rawTimelineId > ushort.MaxValue)
                    {
                        continue;
                    }

                    ushort tlId = (ushort)rawTimelineId;
                    string emoteName = emote.Name.ExtractText().Trim();
                    string tlKey = byRowId.TryGetValue(tlId, out ActionTimelineCandidate foundTl) ? foundTl.Key : $"row:{tlId}";
                    if (emoteName.Length == 0)
                    {
                        emoteName = tlKey;
                    }

                    expressionEmoteCount++;
                    if (seenTestKeys.Add((tlId, false)))
                    {
                        emoteList.Add(new DiscoveredExpressionTimeline(emoteName, tlKey, tlId, false));
                    }
                }

                emoteList.Sort(static (a, b) => string.Compare(a.Label, b.Label, StringComparison.OrdinalIgnoreCase));
                discoveredExpressions.AddRange(emoteList);
            }

            _cachedTestTimelines.Clear();
            _cachedTestTimelines.AddRange(discoveredExpressions);
            _cachedBaseFacialTimelineId = baseFacialTimelineId;
            _cachedSpeakStopTimelineId = speakStopTimelineId;
            _timelineCacheInitialized = true;

            for (int i = 0; i < TimelineStepSpecs.Length && ordered.Count < MaxBootstrapSteps; i++)
            {
                TimelineStepSpec spec = TimelineStepSpecs[i];
                ActionTimelineCandidate? resolved = ResolveTimelineCandidate(
                    byKey,
                    duplicatesByKey,
                    byRowId,
                    spec.CandidateKeys,
                    spec.ExpectedSlot,
                    spec.FallbackTimelineId);

                if (resolved.HasValue)
                {
                    ordered.Add(new BootstrapStep(
                        spec.Key,
                        spec.Label,
                        resolved.Value.RowId,
                        resolved.Value.Key,
                        spec.ExpectedSlot,
                        spec.IsLipsOverride,
                        spec.IsDynamicPeak,
                        spec.DurationSeconds,
                        spec.TargetKind,
                        spec.RegionFilter,
                        spec.PrimaryShape,
                        spec.SecondaryShape));
                }
            }
        }
        catch (Exception ex)
        {
            discoveryError = ex.Message;
            LastError = $"Timeline discovery error: {ex.Message}";
            _log.Warning(ex, "Failed to scan ActionTimeline/Emote Excel sheets for auto-bootstrap timelines.");
        }

        telemetry = new DiscoveryTelemetry(
            totalRows,
            facialPoseKeyCount,
            speakKeyCount,
            expressionEmoteCount,
            baseFacialTimelineId,
            speakStopTimelineId,
            discoveryError);
        return ordered;
    }

    private static void AddSpeakingTestTimeline(
        Dictionary<string, ActionTimelineCandidate> byKey,
        Dictionary<string, List<ActionTimelineCandidate>> duplicatesByKey,
        Dictionary<ushort, ActionTimelineCandidate> byRowId,
        string label,
        string[] candidateKeys,
        ushort fallbackId,
        List<DiscoveredExpressionTimeline> target,
        HashSet<(ushort TimelineId, bool IsLipsOverride)> seen)
    {
        ActionTimelineCandidate? resolved = ResolveTimelineCandidate(byKey, duplicatesByKey, byRowId, candidateKeys, LipsSlotIndex, fallbackId);
        if (resolved.HasValue && seen.Add((resolved.Value.RowId, true)))
        {
            target.Add(new DiscoveredExpressionTimeline(label, resolved.Value.Key, resolved.Value.RowId, true));
        }
    }

    private static ActionTimelineCandidate? ResolveTimelineCandidate(
        Dictionary<string, ActionTimelineCandidate> byKey,
        Dictionary<string, List<ActionTimelineCandidate>> duplicatesByKey,
        Dictionary<ushort, ActionTimelineCandidate> byRowId,
        string[] candidateKeys,
        uint expectedSlot,
        ushort fallbackTimelineId)
    {
        for (int i = 0; i < candidateKeys.Length; i++)
        {
            string normalized = candidateKeys[i].ToLowerInvariant();
            if (duplicatesByKey.TryGetValue(normalized, out List<ActionTimelineCandidate>? dups))
            {
                for (int d = 0; d < dups.Count; d++)
                {
                    if (dups[d].Stance == expectedSlot || dups[d].Slot == expectedSlot)
                    {
                        return dups[d];
                    }
                }

                return dups[0];
            }

            if (byKey.TryGetValue(normalized, out ActionTimelineCandidate single))
            {
                return single;
            }
        }

        if (fallbackTimelineId != 0 && byRowId.TryGetValue(fallbackTimelineId, out ActionTimelineCandidate fallback))
        {
            return fallback;
        }

        return null;
    }

    private BootstrapDiagnosticReport BuildDiagnosticReport(
        DiscoveryTelemetry telemetry,
        bool frozenSpeedObserved,
        IReadOnlyList<BootstrapStepDiagnostic> steps)
    {
        string actorSummary = string.Create(
            CultureInfo.InvariantCulture,
            $"{_activeActorName} (R{_activeActorMetadata.RaceId} T{_activeActorMetadata.TribeId} S{_activeActorMetadata.Gender} H{_activeActorMetadata.HeadId}, Scale {_activeActorMetadata.HeadScale:0.000})");
        return new BootstrapDiagnosticReport(
            DateTimeOffset.UtcNow,
            actorSummary,
            telemetry.TotalActionTimelineRows,
            telemetry.FacialPoseKeyCount,
            telemetry.SpeakKeyCount,
            telemetry.ExpressionEmoteCount,
            telemetry.BaseFacialTimelineId,
            telemetry.SpeakStopTimelineId,
            frozenSpeedObserved,
            telemetry.DiscoveryError,
            steps.ToArray());
    }

    private void CaptureReferenceEyelidRotations(Skeleton* skeleton)
    {
        _referenceEyelidRotations.Clear();
        if (skeleton == null || skeleton->PartialSkeletons == null)
        {
            return;
        }

        ushort partialCount = skeleton->PartialSkeletonCount;
        if (partialCount == 0 || partialCount > MaxPartialSkeletons)
        {
            return;
        }

        for (int partialIdx = 0; partialIdx < partialCount; partialIdx++)
        {
            hkaPose* pose = skeleton->PartialSkeletons[partialIdx].GetHavokPose(0);
            if (pose == null || pose->Skeleton == null)
            {
                continue;
            }

            hkaSkeleton* hkaSkel = pose->Skeleton;
            int boneCount = hkaSkel->Bones.Length;
            if (boneCount <= 0
                || boneCount > MaxBonesPerPartialSkeleton
                || hkaSkel->Bones.Data == null
                || hkaSkel->ReferencePose.Length != boneCount
                || hkaSkel->ReferencePose.Data == null)
            {
                continue;
            }

            string[] boneNames = ReadBoneNames(hkaSkel, boneCount);
            for (int i = 0; i < boneCount; i++)
            {
                string name = boneNames[i];
                if (string.Equals(name, LeftUpperEyelidBoneName, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(name, RightUpperEyelidBoneName, StringComparison.OrdinalIgnoreCase))
                {
                    hkQsTransformf rest = hkaSkel->ReferencePose.Data[i];
                    Quaternion rot = SanitizeQuaternion(rest.Rotation.X, rest.Rotation.Y, rest.Rotation.Z, rest.Rotation.W);
                    _referenceEyelidRotations[new BoneCaptureKey(partialIdx, name)] = rot;
                }
            }
        }
    }

    private Dictionary<BoneCaptureKey, LocalBoneTransform>? CaptureLiveFacialPose(CharacterBase* characterBase)
    {
        Skeleton* skeleton = characterBase->Skeleton;
        if (skeleton == null || skeleton->PartialSkeletons == null || skeleton->PartialSkeletonCount == 0 || skeleton->PartialSkeletonCount > MaxPartialSkeletons)
        {
            return null;
        }

        var captured = new Dictionary<BoneCaptureKey, LocalBoneTransform>();

        for (int partialIdx = 0; partialIdx < skeleton->PartialSkeletonCount; partialIdx++)
        {
            hkaPose* pose = skeleton->PartialSkeletons[partialIdx].GetHavokPose(0);
            if (pose == null || pose->Skeleton == null)
            {
                continue;
            }

            hkaSkeleton* hkaSkel = pose->Skeleton;
            int boneCount = hkaSkel->Bones.Length;
            if (boneCount <= 0 || boneCount > MaxBonesPerPartialSkeleton || hkaSkel->Bones.Data == null)
            {
                continue;
            }

            hkArray<hkQsTransformf>* localArray = SelectLiveLocalPoseArray(pose, boneCount);
            if (localArray == null)
            {
                continue;
            }

            string[] boneNames = ReadBoneNames(hkaSkel, boneCount);
            for (int i = 0; i < boneCount; i++)
            {
                string boneName = boneNames[i];
                if (!IsGenuineFacialBone(boneName))
                {
                    continue;
                }

                hkQsTransformf transform = localArray->Data[i];
                if (!IsFinite(transform.Translation.X, transform.Translation.Y, transform.Translation.Z)
                    || !IsFinite(transform.Rotation.X, transform.Rotation.Y, transform.Rotation.Z, transform.Rotation.W))
                {
                    continue;
                }

                Quaternion rotation = SanitizeQuaternion(
                    transform.Rotation.X,
                    transform.Rotation.Y,
                    transform.Rotation.Z,
                    transform.Rotation.W);
                var translation = new Vector3(
                    transform.Translation.X,
                    transform.Translation.Y,
                    transform.Translation.Z);

                captured[new BoneCaptureKey(partialIdx, boneName)] = new LocalBoneTransform(translation, rotation);
            }
        }

        return captured;
    }

    private void UpdateBestNeutralCandidate(Dictionary<BoneCaptureKey, LocalBoneTransform> samplePose)
    {
        float deviation = 0f;
        int matched = 0;
        foreach (KeyValuePair<BoneCaptureKey, Quaternion> pair in _referenceEyelidRotations)
        {
            if (samplePose.TryGetValue(pair.Key, out LocalBoneTransform live))
            {
                deviation += ComputeQuaternionAngleRadians(pair.Value, live.Rotation);
                matched++;
            }
        }

        // Smaller eyelid deviation from ReferencePose means eyes are open (immune to random auto-blinks).
        float score = matched > 0 ? deviation : 0f;
        if (!_hasBestCandidate || score < _bestCandidateScore)
        {
            ReplaceBestCandidate(samplePose, score, 0f);
        }
    }

    private void UpdateBestPeakCandidate(Dictionary<BoneCaptureKey, LocalBoneTransform> samplePose)
    {
        float jawAngle = 0f;
        float lipEnergy = 0f;

        foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in samplePose)
        {
            if (!_neutralPose.TryGetValue(pair.Key, out LocalBoneTransform neutral))
            {
                continue;
            }

            if (string.Equals(pair.Key.BoneName, JawBoneName, StringComparison.OrdinalIgnoreCase))
            {
                float angle = ComputeQuaternionAngleRadians(neutral.Rotation, pair.Value.Rotation);
                if (angle > jawAngle)
                {
                    jawAngle = angle;
                }
            }

            if (MatchesBoneRegion(pair.Key.BoneName, FacialBoneRegion.JawAndLipsOnly))
            {
                float angle = ComputeQuaternionAngleRadians(neutral.Rotation, pair.Value.Rotation);
                float trans = (pair.Value.Translation - neutral.Translation).Length();
                lipEnergy += angle + (trans * 10f);
            }
        }

        if (!_hasBestCandidate
            || jawAngle > _bestCandidateScore + 1e-4f
            || (MathF.Abs(jawAngle - _bestCandidateScore) <= 1e-4f && lipEnergy > _bestCandidateTieBreak))
        {
            ReplaceBestCandidate(samplePose, jawAngle, lipEnergy);
        }
    }

    private void ReplaceBestCandidate(Dictionary<BoneCaptureKey, LocalBoneTransform> samplePose, float score, float tieBreak)
    {
        _bestCandidatePose.Clear();
        foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in samplePose)
        {
            _bestCandidatePose[pair.Key] = pair.Value;
        }

        _bestCandidateScore = score;
        _bestCandidateTieBreak = tieBreak;
        _hasBestCandidate = true;
    }

    private void ResetCandidateSampling()
    {
        _bestCandidatePose.Clear();
        _hasBestCandidate = false;
        _bestCandidateScore = 0f;
        _bestCandidateTieBreak = 0f;
    }

    private void RecordStepDeltas(BootstrapStep step, Dictionary<BoneCaptureKey, LocalBoneTransform> expressionPose)
    {
        var deltas = new List<(string BoneName, Vector3 TranslationDelta, Vector3 RotationVector, float AngleDeg, float TransMm)>();
        float maxAngleDeg = 0f;
        float maxTransMm = 0f;

        foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in expressionPose)
        {
            if (!MatchesBoneRegion(pair.Key.BoneName, step.RegionFilter))
            {
                continue;
            }

            if (!_neutralPose.TryGetValue(pair.Key, out LocalBoneTransform neutral))
            {
                continue;
            }

            Vector3 dt = pair.Value.Translation - neutral.Translation;
            Quaternion rawDelta = Quaternion.Conjugate(neutral.Rotation) * pair.Value.Rotation;
            float lenSq = rawDelta.LengthSquared();
            if (!float.IsFinite(lenSq) || lenSq < MinQuaternionLengthSquared)
            {
                continue;
            }

            Quaternion dq = Quaternion.Normalize(rawDelta);
            if (dq.W < 0f)
            {
                dq = new Quaternion(-dq.X, -dq.Y, -dq.Z, -dq.W);
            }

            dq = NormalizeZeroQuaternion(dq);
            Vector3 rotVec = PoseDeltaSolver.QuaternionToRotationVector(dq);
            float angleDeg = rotVec.Length() * RadiansToDegrees;
            float transMm = dt.Length() * 1000f;

            if (angleDeg < MinDeltaAngleDegrees && dt.Length() < MinDeltaTranslationMeters)
            {
                continue;
            }

            if (angleDeg > maxAngleDeg)
            {
                maxAngleDeg = angleDeg;
            }

            if (transMm > maxTransMm)
            {
                maxTransMm = transMm;
            }

            deltas.Add((pair.Key.BoneName, dt, rotVec, angleDeg, transMm));
        }

        var stepPopulatedShapes = new HashSet<BlendShapeId>();
        if (deltas.Count > 0)
        {
            switch (step.TargetKind)
            {
                case ExpressionTargetKind.Single:
                    if (!_populatedShapes.Contains(step.PrimaryShape))
                    {
                        float jawDeg = 0f;
                        foreach ((string boneName, Vector3 dt, Vector3 rotVec, float angleDeg, _) in deltas)
                        {
                            AccumulateDelta(step.PrimaryShape, boneName, dt, rotVec);
                            if (string.Equals(boneName, JawBoneName, StringComparison.OrdinalIgnoreCase) && angleDeg > jawDeg)
                            {
                                jawDeg = angleDeg;
                            }
                        }

                        if (step.PrimaryShape == BlendShapeId.JawOpen)
                        {
                            _bestJawOpenAngleDeg = MathF.Max(_bestJawOpenAngleDeg, jawDeg);
                        }

                        stepPopulatedShapes.Add(step.PrimaryShape);
                    }

                    break;

                case ExpressionTargetKind.JawPeakUpgrade:
                    {
                        float candidateJawDeg = ComputeMaxJawBoneAngleDegrees(deltas);
                        bool shouldPopulate = !_populatedShapes.Contains(BlendShapeId.JawOpen)
                            || (_bestJawOpenAngleDeg < MinJawPeakUpgradeDegrees && candidateJawDeg > _bestJawOpenAngleDeg + 0.05f);
                        if (shouldPopulate)
                        {
                            string jawKey = BlendShapeNames.ToCanonicalName(BlendShapeId.JawOpen);
                            _accumulatedEntries.Remove(jawKey);
                            foreach ((string boneName, Vector3 dt, Vector3 rotVec, _, _) in deltas)
                            {
                                AccumulateDelta(BlendShapeId.JawOpen, boneName, dt, rotVec);
                            }

                            _bestJawOpenAngleDeg = candidateJawDeg;
                            stepPopulatedShapes.Add(BlendShapeId.JawOpen);
                        }

                        break;
                    }

                case ExpressionTargetKind.WinkAutoSide:
                    {
                        float leftEnergy = 0f;
                        float rightEnergy = 0f;
                        for (int i = 0; i < deltas.Count; i++)
                        {
                            float energy = deltas[i].AngleDeg + deltas[i].TransMm;
                            if (IsLeftBone(deltas[i].BoneName))
                            {
                                leftEnergy += energy;
                            }
                            else if (IsRightBone(deltas[i].BoneName))
                            {
                                rightEnergy += energy;
                            }
                        }

                        bool hasSideBones = leftEnergy > 0f || rightEnergy > 0f;
                        bool winkIsLeft = leftEnergy >= rightEnergy;
                        BlendShapeId blinkShape = winkIsLeft ? BlendShapeId.EyeBlinkLeft : BlendShapeId.EyeBlinkRight;
                        BlendShapeId squintShape = winkIsLeft ? BlendShapeId.EyeSquintLeft : BlendShapeId.EyeSquintRight;
                        BlendShapeId? targetShape = !_populatedShapes.Contains(blinkShape)
                            ? blinkShape
                            : (!_populatedShapes.Contains(squintShape) ? squintShape : null);

                        if (targetShape.HasValue)
                        {
                            bool populatedAny = false;
                            foreach ((string boneName, Vector3 dt, Vector3 rotVec, _, _) in deltas)
                            {
                                if (hasSideBones && (winkIsLeft ? !IsLeftBone(boneName) : !IsRightBone(boneName)))
                                {
                                    continue;
                                }

                                AccumulateDelta(targetShape.Value, boneName, dt, rotVec);
                                populatedAny = true;
                            }

                            if (populatedAny)
                            {
                                stepPopulatedShapes.Add(targetShape.Value);
                            }
                        }

                        break;
                    }

                case ExpressionTargetKind.Paired:
                    if (step.SecondaryShape.HasValue)
                    {
                        bool allowLeft = !_populatedShapes.Contains(step.PrimaryShape);
                        bool allowRight = !_populatedShapes.Contains(step.SecondaryShape.Value);
                        foreach ((string boneName, Vector3 dt, Vector3 rotVec, _, _) in deltas)
                        {
                            AccumulatePairedDelta(step.PrimaryShape, step.SecondaryShape.Value, allowLeft, allowRight, boneName, dt, rotVec, stepPopulatedShapes);
                        }
                    }

                    break;

                case ExpressionTargetKind.SurprisedComposite:
                    {
                        float surprisedJawDeg = ComputeMaxJawBoneAngleDegrees(deltas);
                        bool upgradeJawOpen = !_populatedShapes.Contains(BlendShapeId.JawOpen)
                            || (_bestJawOpenAngleDeg < MinJawPeakUpgradeDegrees && surprisedJawDeg > _bestJawOpenAngleDeg + 0.05f);
                        if (upgradeJawOpen)
                        {
                            _accumulatedEntries.Remove(BlendShapeNames.ToCanonicalName(BlendShapeId.JawOpen));
                        }

                        bool allowEyeWideL = !_populatedShapes.Contains(BlendShapeId.EyeWideLeft);
                        bool allowEyeWideR = !_populatedShapes.Contains(BlendShapeId.EyeWideRight);
                        bool allowBrowOutL = !_populatedShapes.Contains(BlendShapeId.BrowOuterUpLeft);
                        bool allowBrowOutR = !_populatedShapes.Contains(BlendShapeId.BrowOuterUpRight);
                        bool allowBrowInner = !_populatedShapes.Contains(BlendShapeId.BrowInnerUp);
                        bool allowFunnel = !_populatedShapes.Contains(BlendShapeId.MouthFunnel);

                        foreach ((string boneName, Vector3 dt, Vector3 rotVec, _, _) in deltas)
                        {
                            if (MatchesBoneRegion(boneName, FacialBoneRegion.EyelidOnly))
                            {
                                AccumulatePairedDelta(BlendShapeId.EyeWideLeft, BlendShapeId.EyeWideRight, allowEyeWideL, allowEyeWideR, boneName, dt, rotVec, stepPopulatedShapes);
                            }
                            else if (MatchesBoneRegion(boneName, FacialBoneRegion.BrowOnly))
                            {
                                if (IsLeftBone(boneName))
                                {
                                    if (allowBrowOutL)
                                    {
                                        AccumulateDelta(BlendShapeId.BrowOuterUpLeft, boneName, dt, rotVec);
                                        stepPopulatedShapes.Add(BlendShapeId.BrowOuterUpLeft);
                                    }
                                }
                                else if (IsRightBone(boneName))
                                {
                                    if (allowBrowOutR)
                                    {
                                        AccumulateDelta(BlendShapeId.BrowOuterUpRight, boneName, dt, rotVec);
                                        stepPopulatedShapes.Add(BlendShapeId.BrowOuterUpRight);
                                    }
                                }
                                else if (allowBrowInner)
                                {
                                    AccumulateDelta(BlendShapeId.BrowInnerUp, boneName, dt, rotVec);
                                    stepPopulatedShapes.Add(BlendShapeId.BrowInnerUp);
                                }
                            }
                            else if (MatchesBoneRegion(boneName, FacialBoneRegion.JawAndLipsOnly))
                            {
                                if (allowFunnel)
                                {
                                    AccumulateDelta(BlendShapeId.MouthFunnel, boneName, dt, rotVec);
                                    stepPopulatedShapes.Add(BlendShapeId.MouthFunnel);
                                }

                                if (upgradeJawOpen)
                                {
                                    AccumulateDelta(BlendShapeId.JawOpen, boneName, dt, rotVec);
                                    stepPopulatedShapes.Add(BlendShapeId.JawOpen);
                                }
                            }
                        }

                        if (upgradeJawOpen && stepPopulatedShapes.Contains(BlendShapeId.JawOpen))
                        {
                            _bestJawOpenAngleDeg = surprisedJawDeg;
                        }

                        break;
                    }
            }
        }

        _populatedShapes.UnionWith(stepPopulatedShapes);

        string[] populatedNames = stepPopulatedShapes
            .Select(BlendShapeNames.ToCanonicalName)
            .OrderBy(static n => n, StringComparer.Ordinal)
            .ToArray();
        string[] topMovedBones = deltas
            .OrderByDescending(static d => d.AngleDeg + (d.TransMm * 2f))
            .Take(5)
            .Select(static d => string.Create(CultureInfo.InvariantCulture, $"{d.BoneName}:{d.AngleDeg:0.0}d/{d.TransMm:0.0}mm"))
            .ToArray();

        _stepDiagnostics.Add(new BootstrapStepDiagnostic(
            step.Key,
            step.Label,
            step.TimelineId,
            step.ResolvedKey,
            step.IsLipsOverride,
            expressionPose.Count,
            deltas.Count,
            maxAngleDeg,
            maxTransMm,
            populatedNames,
            topMovedBones));

        _log.Information(
            "Auto-bootstrap step '{StepKey}' (timeline {TimelineId} '{ResolvedKey}', lips={IsLips}): {DeltaCount} bone deltas (max {MaxAngle:0.0}deg / {MaxTransMm:0.0}mm) -> {ShapeCount} shapes.",
            step.Key,
            step.TimelineId,
            step.ResolvedKey,
            step.IsLipsOverride,
            deltas.Count,
            maxAngleDeg,
            maxTransMm,
            stepPopulatedShapes.Count);
    }

    private static float ComputeMaxJawBoneAngleDegrees(List<(string BoneName, Vector3 TranslationDelta, Vector3 RotationVector, float AngleDeg, float TransMm)> deltas)
    {
        float maxDeg = 0f;
        for (int i = 0; i < deltas.Count; i++)
        {
            if (string.Equals(deltas[i].BoneName, JawBoneName, StringComparison.OrdinalIgnoreCase) && deltas[i].AngleDeg > maxDeg)
            {
                maxDeg = deltas[i].AngleDeg;
            }
        }

        return maxDeg;
    }

    private void AccumulatePairedDelta(
        BlendShapeId leftShape,
        BlendShapeId rightShape,
        bool allowLeft,
        bool allowRight,
        string boneName,
        Vector3 translationDelta,
        Vector3 rotationVector,
        HashSet<BlendShapeId> stepPopulatedShapes)
    {
        if (IsLeftBone(boneName))
        {
            if (allowLeft)
            {
                AccumulateDelta(leftShape, boneName, translationDelta, rotationVector);
                stepPopulatedShapes.Add(leftShape);
            }
        }
        else if (IsRightBone(boneName))
        {
            if (allowRight)
            {
                AccumulateDelta(rightShape, boneName, translationDelta, rotationVector);
                stepPopulatedShapes.Add(rightShape);
            }
        }
        else
        {
            Vector3 halfTranslation = translationDelta * 0.5f;
            Vector3 halfRotVec = rotationVector * 0.5f;
            if (allowLeft)
            {
                AccumulateDelta(leftShape, boneName, halfTranslation, halfRotVec);
                stepPopulatedShapes.Add(leftShape);
            }

            if (allowRight)
            {
                AccumulateDelta(rightShape, boneName, halfTranslation, halfRotVec);
                stepPopulatedShapes.Add(rightShape);
            }
        }
    }

    private void AccumulateDelta(
        BlendShapeId shape,
        string boneName,
        Vector3 translationDelta,
        Vector3 rotationVector)
    {
        string shapeKey = BlendShapeNames.ToCanonicalName(shape);
        if (!_accumulatedEntries.TryGetValue(shapeKey, out Dictionary<string, AccumulatedBoneDelta>? boneMap))
        {
            boneMap = new Dictionary<string, AccumulatedBoneDelta>(StringComparer.Ordinal);
            _accumulatedEntries[shapeKey] = boneMap;
        }

        if (boneMap.TryGetValue(boneName, out AccumulatedBoneDelta existing))
        {
            boneMap[boneName] = new AccumulatedBoneDelta(
                existing.TranslationDelta + translationDelta,
                existing.RotationVector + rotationVector);
        }
        else
        {
            boneMap[boneName] = new AccumulatedBoneDelta(translationDelta, rotationVector);
        }
    }

    private RigPoseProfile BuildGeneratedProfile()
    {
        var entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal);

        foreach (KeyValuePair<string, Dictionary<string, AccumulatedBoneDelta>> shapePair in _accumulatedEntries.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            var list = new List<BoneDeltaEntry>(shapePair.Value.Count);
            foreach (KeyValuePair<string, AccumulatedBoneDelta> bonePair in shapePair.Value.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
            {
                Vector3 dt = bonePair.Value.TranslationDelta;
                Quaternion dq = PoseDeltaSolver.RotationVectorToQuaternion(bonePair.Value.RotationVector);
                float lenSq = dq.LengthSquared();
                if (!float.IsFinite(lenSq) || lenSq < MinQuaternionLengthSquared)
                {
                    dq = Quaternion.Identity;
                }
                else
                {
                    dq = Quaternion.Normalize(dq);
                }

                if (dq.W < 0f)
                {
                    dq = new Quaternion(-dq.X, -dq.Y, -dq.Z, -dq.W);
                }

                list.Add(new BoneDeltaEntry
                {
                    BoneName = bonePair.Key,
                    Translation = [NormalizeZero(dt.X), NormalizeZero(dt.Y), NormalizeZero(dt.Z)],
                    Rotation = [NormalizeZero(dq.X), NormalizeZero(dq.Y), NormalizeZero(dq.Z), NormalizeZero(dq.W)],
                });
            }

            if (list.Count > 0)
            {
                entries[shapePair.Key] = list;
            }
        }

        string profileId = $"auto_r{_activeActorMetadata.RaceId}_t{_activeActorMetadata.TribeId}_g{_activeActorMetadata.Gender}_h{_activeActorMetadata.HeadId}";
        string profileName = $"Auto-Bootstrap R{_activeActorMetadata.RaceId} T{_activeActorMetadata.TribeId} G{_activeActorMetadata.Gender} H{_activeActorMetadata.HeadId}";
        float headScale = float.IsFinite(_activeActorMetadata.HeadScale) && _activeActorMetadata.HeadScale > MinValidScale
            ? _activeActorMetadata.HeadScale
            : 1.0f;

        return new RigPoseProfile
        {
            SchemaVersion = RigPoseProfile.CurrentSchemaVersion,
            Id = profileId,
            Name = profileName,
            RaceId = _activeActorMetadata.RaceId,
            TribeId = _activeActorMetadata.TribeId,
            Gender = _activeActorMetadata.Gender,
            HeadId = _activeActorMetadata.HeadId,
            ReferenceHeadScale = headScale,
            Source = "auto-bootstrap",
            CreatedUtc = DateTimeOffset.UtcNow,
            Entries = entries,
        };
    }

    private static void EnsurePlaybackSpeeds(Character* character)
    {
        if (!float.IsFinite(character->Timeline.OverallSpeed) || character->Timeline.OverallSpeed < 0.5f)
        {
            character->Timeline.OverallSpeed = 1.0f;
        }

        float facialSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(FacialSlotIndex);
        if (!float.IsFinite(facialSpeed) || facialSpeed < 0.5f)
        {
            character->Timeline.TimelineSequencer.SetSlotSpeed(FacialSlotIndex, 1.0f);
        }

        float lipsSpeed = character->Timeline.TimelineSequencer.GetSlotSpeed(LipsSlotIndex);
        if (!float.IsFinite(lipsSpeed) || lipsSpeed < 0.5f)
        {
            character->Timeline.TimelineSequencer.SetSlotSpeed(LipsSlotIndex, 1.0f);
        }
    }

    private void ApplyStepTimeline(Character* character, BootstrapStep step)
    {
        EnsurePlaybackSpeeds(character);

        if (step.IsLipsOverride)
        {
            if (_baseFacialTimelineId != 0)
            {
                character->Timeline.TimelineSequencer.PlayTimeline(_baseFacialTimelineId, null);
            }

            character->Timeline.SetLipsOverrideTimeline(step.TimelineId);
            return;
        }

        ResetControlledTimelines(character);
        character->Timeline.TimelineSequencer.PlayTimeline(step.TimelineId, null);
    }

    private void ResetControlledTimelines(Character* character)
    {
        character->Timeline.SetLipsOverrideTimeline(0);
        if (_speakStopTimelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(_speakStopTimelineId, null);
        }

        if (_baseFacialTimelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(_baseFacialTimelineId, null);
        }
    }

    private void RestoreSavedTimelines(Character* character)
    {
        if (!_hasSavedTimelines)
        {
            return;
        }

        character->Timeline.SetLipsOverrideTimeline(_savedLipsOverride);
        if (_savedLipsOverride == 0 && _speakStopTimelineId != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(_speakStopTimelineId, null);
        }

        ushort restoreFacial = _savedFacialTimeline != 0 ? _savedFacialTimeline : _baseFacialTimelineId;
        if (restoreFacial != 0)
        {
            character->Timeline.TimelineSequencer.PlayTimeline(restoreFacial, null);
        }

        if (float.IsFinite(_savedOverallSpeed))
        {
            character->Timeline.OverallSpeed = _savedOverallSpeed;
        }

        if (float.IsFinite(_savedFacialSlotSpeed))
        {
            character->Timeline.TimelineSequencer.SetSlotSpeed(FacialSlotIndex, _savedFacialSlotSpeed);
        }

        if (float.IsFinite(_savedLipsSlotSpeed))
        {
            character->Timeline.TimelineSequencer.SetSlotSpeed(LipsSlotIndex, _savedLipsSlotSpeed);
        }
    }

    private bool IsMatchingActor(ResolvedGposeActor? actor)
    {
        return actor is not null
            && actor.Address != nint.Zero
            && actor.Address == _activeActorAddress
            && actor.EntityId == _activeActorEntityId;
    }

    private void FailBootstrap(string message)
    {
        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Failed,
            string.Empty,
            0,
            0,
            message,
            null);
    }

    private void FailAndClear(string message)
    {
        string currentStep = BootstrapStatus.CurrentStep;
        int completed = BootstrapStatus.CompletedSteps;
        int total = BootstrapStatus.TotalSteps;
        if (_stepDiagnostics.Count > 0)
        {
            LastDiagnostics = BuildDiagnosticReport(_discoveryTelemetry, _frozenSpeedObserved, _stepDiagnostics);
        }

        ClearActiveState();
        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Failed,
            currentStep,
            completed,
            total,
            message,
            null);
    }

    private void ClearActiveState()
    {
        _referenceEyelidRotations.Clear();
        _neutralPose.Clear();
        _bestCandidatePose.Clear();
        _accumulatedEntries.Clear();
        _populatedShapes.Clear();
        _steps.Clear();
        _stepDiagnostics.Clear();
        _activeActorAddress = nint.Zero;
        _activeActorEntityId = 0;
        _activeActorMetadata = ActorFaceMetadata.Default;
        _activeActorName = string.Empty;
        _baseFacialTimelineId = 0;
        _speakStopTimelineId = 0;
        _hasSavedTimelines = false;
        _savedFacialTimeline = 0;
        _savedLipsOverride = 0;
        _savedOverallSpeed = 1.0f;
        _savedFacialSlotSpeed = 1.0f;
        _savedLipsSlotSpeed = 1.0f;
        _hasBestCandidate = false;
        _bestCandidateScore = 0f;
        _bestCandidateTieBreak = 0f;
        _bestJawOpenAngleDeg = 0f;
        _frozenSpeedObserved = false;
        _pendingRestore = false;
        _stepIndex = -1;
        _stepElapsedSeconds = 0f;
    }

    private static bool TryGetCharacterBase(
        nint address,
        out GameObject* gameObject,
        out CharacterBase* characterBase,
        out string error)
    {
        gameObject = (GameObject*)address;
        characterBase = null;

        if (gameObject == null)
        {
            error = "Actor pointer is null.";
            return false;
        }

        DrawObject* drawObject = gameObject->DrawObject;
        if (drawObject == null)
        {
            error = "Actor DrawObject is not initialized.";
            return false;
        }

        if (drawObject->GetObjectType() != FFXIVClientStructs.FFXIV.Client.Graphics.Scene.ObjectType.CharacterBase)
        {
            error = "Actor DrawObject is not a CharacterBase.";
            return false;
        }

        characterBase = (CharacterBase*)drawObject;
        error = string.Empty;
        return true;
    }

    private static bool TryGetValidatedCharacter(nint address, out Character* character)
    {
        character = null;
        if (address == nint.Zero)
        {
            return false;
        }

        GameObject* gameObject = (GameObject*)address;
        if (gameObject == null || !gameObject->IsCharacter())
        {
            return false;
        }

        character = gameObject->GetAsCharacter();
        return character != null;
    }

    private static float ReadHeadScale(GameObject* gameObject, CharacterBase* characterBase)
    {
        float drawScaleY = characterBase->Scale.Y;
        if (float.IsFinite(drawScaleY) && drawScaleY > MinValidScale)
        {
            return drawScaleY;
        }

        if (gameObject != null && gameObject->IsCharacter())
        {
            Character* character = gameObject->GetAsCharacter();
            if (character != null && float.IsFinite(character->ModelScale) && character->ModelScale > MinValidScale)
            {
                return character->ModelScale;
            }
        }

        return 1.0f;
    }

    private static hkArray<hkQsTransformf>* SelectRestPoseArray(hkaPose* pose, hkaSkeleton* hkaSkel, int boneCount)
    {
        if (hkaSkel->ReferencePose.Length == boneCount && hkaSkel->ReferencePose.Data != null)
        {
            return &hkaSkel->ReferencePose;
        }

        if (pose->LocalPose.Length == boneCount && pose->LocalPose.Data != null)
        {
            return &pose->LocalPose;
        }

        return null;
    }

    private static hkArray<hkQsTransformf>* SelectLiveLocalPoseArray(hkaPose* pose, int boneCount)
    {
        hkArray<hkQsTransformf>* localArray = pose->LocalInSync != 0
            ? &pose->LocalPose
            : pose->GetSyncedPoseLocalSpace();

        if (localArray != null && localArray->Length == boneCount && localArray->Data != null)
        {
            return localArray;
        }

        if (pose->LocalPose.Length == boneCount && pose->LocalPose.Data != null)
        {
            return &pose->LocalPose;
        }

        return null;
    }

    private static string[] ReadBoneNames(hkaSkeleton* hkaSkel, int boneCount)
    {
        var names = new string[boneCount];
        for (int i = 0; i < boneCount; i++)
        {
            hkaBone bone = hkaSkel->Bones.Data[i];
            nuint pointerBits = (nuint)bone.Name.StringAndFlag & ~(nuint)1;
            names[i] = pointerBits != 0
                ? (bone.Name.String ?? string.Empty)
                : string.Empty;
        }

        return names;
    }

    private static short[] ReadParentIndices(hkaSkeleton* hkaSkel, int boneCount)
    {
        var parents = new short[boneCount];
        if (hkaSkel->ParentIndices.Length == boneCount && hkaSkel->ParentIndices.Data != null)
        {
            for (int i = 0; i < boneCount; i++)
            {
                parents[i] = hkaSkel->ParentIndices.Data[i];
            }
        }
        else
        {
            Array.Fill(parents, (short)-1);
        }

        return parents;
    }

    private static bool[] BuildFacialBoneMask(int partialIdx, string[] boneNames, short[] parentIndices)
    {
        int count = boneNames.Length;
        var mask = new bool[count];

        for (int i = 0; i < count; i++)
        {
            if (partialIdx > 0)
            {
                mask[i] = true;
                continue;
            }

            string name = boneNames[i];
            if (name.StartsWith("j_f_", StringComparison.OrdinalIgnoreCase)
                || name.StartsWith("j_mimi", StringComparison.OrdinalIgnoreCase)
                || IsHeadOrNeckRoot(name))
            {
                mask[i] = true;
                continue;
            }

            int cursor = parentIndices[i];
            int hops = 0;
            while (cursor >= 0 && cursor < count && hops < count)
            {
                if (IsHeadOrNeckRoot(boneNames[cursor]))
                {
                    mask[i] = true;
                    break;
                }

                cursor = parentIndices[cursor];
                hops++;
            }
        }

        return mask;
    }

    private static bool IsHeadOrNeckRoot(string boneName)
    {
        return string.Equals(boneName, "j_kao", StringComparison.OrdinalIgnoreCase)
            || string.Equals(boneName, "j_kubi", StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsGenuineFacialBone(string boneName)
    {
        return DawntrailFacialBones.IsGenuineExpressionBone(boneName);
    }

    private static bool MatchesBoneRegion(string boneName, FacialBoneRegion filter)
    {
        return DawntrailFacialBones.MatchesRegion(boneName, filter);
    }

    private static float ComputeQuaternionAngleRadians(Quaternion a, Quaternion b)
    {
        float dot = MathF.Abs(Quaternion.Dot(a, b));
        dot = Math.Clamp(dot, 0f, 1f);
        return 2f * MathF.Acos(dot);
    }

    private static Dictionary<BoneCaptureKey, LocalBoneTransform> ClonePoseDictionary(Dictionary<BoneCaptureKey, LocalBoneTransform> source)
    {
        var copy = new Dictionary<BoneCaptureKey, LocalBoneTransform>(source.Count);
        foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in source)
        {
            copy[pair.Key] = pair.Value;
        }

        return copy;
    }

    private static string BuildCapturedSummary(RigPoseProfile profile)
    {
        var tags = new List<string>(4);
        if (profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.JawOpen)))
        {
            tags.Add("jaw");
        }

        if (profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.EyeBlinkLeft))
            || profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.EyeBlinkRight)))
        {
            tags.Add("blinks");
        }

        if (profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.MouthSmileLeft))
            || profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.MouthSmileRight)))
        {
            tags.Add("smile");
        }

        if (profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.BrowDownLeft))
            || profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.BrowDownRight))
            || profile.Entries.ContainsKey(BlendShapeNames.ToCanonicalName(BlendShapeId.BrowInnerUp)))
        {
            tags.Add("brows");
        }

        return tags.Count > 0 ? string.Join(", ", tags) : "facial expressions";
    }

    private static bool IsLeftBone(string boneName)
    {
        return boneName.EndsWith("_l", StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsRightBone(string boneName)
    {
        return boneName.EndsWith("_r", StringComparison.OrdinalIgnoreCase);
    }

    private static Vector3 SanitizeVector3(float x, float y, float z, Vector3 fallback)
    {
        return IsFinite(x, y, z) ? new Vector3(x, y, z) : fallback;
    }

    private static Quaternion SanitizeQuaternion(float x, float y, float z, float w)
    {
        if (!IsFinite(x, y, z, w))
        {
            return Quaternion.Identity;
        }

        var q = new Quaternion(x, y, z, w);
        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < MinQuaternionLengthSquared)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }

    private static bool IsFinite(float x, float y, float z)
    {
        return float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z);
    }

    private static bool IsFinite(float x, float y, float z, float w)
    {
        return float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z) && float.IsFinite(w);
    }

    private static Quaternion NormalizeZeroQuaternion(Quaternion q)
    {
        return new Quaternion(
            NormalizeZero(q.X),
            NormalizeZero(q.Y),
            NormalizeZero(q.Z),
            NormalizeZero(q.W));
    }

    private static float NormalizeZero(float value)
    {
        return value == 0f ? 0f : value;
    }

    private static string SanitizeFileStem(string rawId)
    {
        HashSet<char> invalidChars = [.. Path.GetInvalidFileNameChars(), '/', '\\', ':'];
        char[] buffer = new char[rawId.Length];
        for (int i = 0; i < rawId.Length; i++)
        {
            char ch = rawId[i];
            buffer[i] = invalidChars.Contains(ch) ? '_' : ch;
        }

        string sanitized = new string(buffer).Trim(' ', '.', '_');
        return sanitized.Length > 0 ? sanitized : "profile";
    }

    private enum ExpressionTargetKind
    {
        Single = 0,
        Paired = 1,
        SurprisedComposite = 2,
        WinkAutoSide = 3,
        JawPeakUpgrade = 4,
    }

    private readonly record struct ActionTimelineCandidate(
        ushort RowId,
        string Key,
        string NormalizedKey,
        byte Stance,
        byte Slot);

    private readonly record struct DiscoveryTelemetry(
        int TotalActionTimelineRows,
        int FacialPoseKeyCount,
        int SpeakKeyCount,
        int ExpressionEmoteCount,
        ushort BaseFacialTimelineId,
        ushort SpeakStopTimelineId,
        string DiscoveryError);

    private readonly record struct TimelineStepSpec(
        string Key,
        string Label,
        string[] CandidateKeys,
        uint ExpectedSlot,
        bool IsLipsOverride,
        bool IsDynamicPeak,
        float DurationSeconds,
        ExpressionTargetKind TargetKind,
        FacialBoneRegion RegionFilter,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape,
        ushort FallbackTimelineId);

    private sealed record BootstrapStep(
        string Key,
        string Label,
        ushort TimelineId,
        string ResolvedKey,
        uint Slot,
        bool IsLipsOverride,
        bool IsDynamicPeak,
        float DurationSeconds,
        ExpressionTargetKind TargetKind,
        FacialBoneRegion RegionFilter,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape);

    private readonly record struct BoneCaptureKey(int PartialIndex, string BoneName);

    private readonly record struct LocalBoneTransform(Vector3 Translation, Quaternion Rotation);

    private readonly record struct AccumulatedBoneDelta(Vector3 TranslationDelta, Vector3 RotationVector);
}
