using System.Numerics;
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
/// Read-only Havok skeleton scanner and non-blocking built-in expression-diff auto-bootstrapper.
/// Raw pointer access is quarantined to this file; pose buffers are never mutated in Wave 2.
/// </summary>
public sealed unsafe class SkeletonScanner : IDisposable
{
    private const uint FacialSlotIndex = 2;
    private const uint LipsSlotIndex = 7;
    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const int MaxBootstrapSteps = 12;
    private const float MinValidScale = 0.05f;
    private const float WarmupDurationSeconds = 0.15f;
    private const float SettleDurationSeconds = 0.45f;
    private const float PeakSampleDurationSeconds = 1.0f;
    private const float MaxFrameDeltaSeconds = 0.25f;
    private const float MinDeltaAngleDegrees = 0.25f;
    private const float MinDeltaTranslationMeters = 0.0002f;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float RadiansToDegrees = 180f / MathF.PI;

    private const string BaseFacialTimelineKey = "facial/pose/base";
    private const string SpeakStopTimelineKey = "speak/stop";
    private const string JawBoneName = "j_f_ago";
    private const string LeftUpperEyelidBoneName = "j_f_mabup_01_l";
    private const string RightUpperEyelidBoneName = "j_f_mabup_01_r";

    private static readonly TimelineStepSpec[] TimelineStepSpecs =
    [
        new("shuteyes", "Shut Eyes", ["facial/pose/bow"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.EyelidOnly, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight),
        new("speak_shout", "Speaking (Jaw Open)", ["speak/shout_long", "speak/shout_middle", "speak/shout_short", "speak/normal_long"], LipsSlotIndex, true, true, PeakSampleDurationSeconds, ExpressionTargetKind.Single, BoneRegionFilter.JawAndLipsOnly, BlendShapeId.JawOpen, null),
        new("smile", "Smile", ["facial/pose/smile"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.MouthAndCheekOnly, BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight),
        new("grin", "Grin", ["facial/pose/grin", "facial/pose/smile_st"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.MouthAndCheekOnly, BlendShapeId.MouthStretchLeft, BlendShapeId.MouthStretchRight),
        new("frown", "Frown", ["facial/pose/cry"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.MouthAndCheekOnly, BlendShapeId.MouthFrownLeft, BlendShapeId.MouthFrownRight),
        new("angry", "Angry", ["facial/pose/angry_st", "facial/pose/doubtful"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.BrowOnly, BlendShapeId.BrowDownLeft, BlendShapeId.BrowDownRight),
        new("surprised", "Surprised", ["facial/pose/surprised"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.SurprisedComposite, BoneRegionFilter.AllFacial, BlendShapeId.BrowInnerUp, null),
        new("beam", "Beam", ["facial/pose/satisfied"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Paired, BoneRegionFilter.CheekOnly, BlendShapeId.CheekSquintLeft, BlendShapeId.CheekSquintRight),
        new("pucker", "Pucker", ["facial/pose/kiss"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Single, BoneRegionFilter.MouthAndCheekOnly, BlendShapeId.MouthPucker, null),
        new("worried", "Worried", ["facial/pose/worry"], FacialSlotIndex, false, false, SettleDurationSeconds, ExpressionTargetKind.Single, BoneRegionFilter.BrowOnly, BlendShapeId.BrowInnerUp, null),
    ];

    private readonly IDataManager _dataManager;
    private readonly IPluginLog _log;

    private readonly Dictionary<BoneCaptureKey, Quaternion> _referenceEyelidRotations = [];
    private readonly Dictionary<BoneCaptureKey, LocalBoneTransform> _neutralPose = [];
    private readonly Dictionary<BoneCaptureKey, LocalBoneTransform> _bestCandidatePose = [];
    private readonly Dictionary<string, Dictionary<string, AccumulatedBoneDelta>> _accumulatedEntries = new(StringComparer.Ordinal);
    private readonly HashSet<BlendShapeId> _populatedShapes = [];
    private readonly List<BootstrapStep> _steps = [];

    private nint _activeActorAddress;
    private uint _activeActorEntityId;
    private ActorFaceMetadata _activeActorMetadata = ActorFaceMetadata.Default;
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

        List<BootstrapStep> discoveredSteps = DiscoverBootstrapSteps(out ushort baseFacialTimelineId, out ushort speakStopTimelineId);
        if (discoveredSteps.Count == 0)
        {
            FailBootstrap("No built-in facial expression or speaking timelines were discovered in game data.");
            return false;
        }

        ClearActiveState();
        _baseFacialTimelineId = baseFacialTimelineId;
        _speakStopTimelineId = speakStopTimelineId;
        _steps.AddRange(discoveredSteps);
        _activeActorAddress = actor.Address;
        _activeActorEntityId = actor.EntityId;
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
            "Started XivFaceCap auto-bootstrap for actor '{ActorName}' with {StepCount} steps (baseFacial={BaseId}, speakStop={StopId}).",
            actor.Name,
            _steps.Count,
            _baseFacialTimelineId,
            _speakStopTimelineId);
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

        if (!shouldSampleCandidate && _stepElapsedSeconds < targetDuration)
        {
            return;
        }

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
            const string emptyMessage = "No facial movement was detected during the scan. Make sure GPose Motion Freeze (Spacebar) and Brio Actor Freeze are OFF, then try again.";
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
        string completionMessage = $"Learned {shapeCount} expressions ({summary}) in '{profile.Id}'.";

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

    private List<BootstrapStep> DiscoverBootstrapSteps(out ushort baseFacialTimelineId, out ushort speakStopTimelineId)
    {
        baseFacialTimelineId = 0;
        speakStopTimelineId = 0;
        var ordered = new List<BootstrapStep>(MaxBootstrapSteps);

        try
        {
            ExcelSheet<ActionTimeline>? timelineSheet = _dataManager.GetExcelSheet<ActionTimeline>();
            if (timelineSheet is null)
            {
                return ordered;
            }

            var rowByKeyAndSlot = new Dictionary<(string Key, uint Slot), ushort>();
            foreach (ActionTimeline row in timelineSheet)
            {
                if (row.RowId == 0 || row.RowId > ushort.MaxValue)
                {
                    continue;
                }

                string key = row.Key.ExtractText().Trim();
                if (key.Length == 0)
                {
                    continue;
                }

                string normalizedKey = key.ToLowerInvariant();
                if (row.Slot == FacialSlotIndex && string.Equals(normalizedKey, BaseFacialTimelineKey, StringComparison.Ordinal))
                {
                    baseFacialTimelineId = (ushort)row.RowId;
                }
                else if (row.Slot == LipsSlotIndex && string.Equals(normalizedKey, SpeakStopTimelineKey, StringComparison.Ordinal))
                {
                    speakStopTimelineId = (ushort)row.RowId;
                }

                rowByKeyAndSlot.TryAdd((normalizedKey, row.Slot), (ushort)row.RowId);
            }

            for (int i = 0; i < TimelineStepSpecs.Length && ordered.Count < MaxBootstrapSteps; i++)
            {
                TimelineStepSpec spec = TimelineStepSpecs[i];
                for (int j = 0; j < spec.CandidateKeys.Length; j++)
                {
                    string candidateKey = spec.CandidateKeys[j].ToLowerInvariant();
                    if (rowByKeyAndSlot.TryGetValue((candidateKey, spec.ExpectedSlot), out ushort timelineId))
                    {
                        ordered.Add(new BootstrapStep(
                            spec.Key,
                            spec.Label,
                            timelineId,
                            spec.ExpectedSlot,
                            spec.IsLipsOverride,
                            spec.IsDynamicPeak,
                            spec.DurationSeconds,
                            spec.TargetKind,
                            spec.RegionFilter,
                            spec.PrimaryShape,
                            spec.SecondaryShape));
                        break;
                    }
                }
            }
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to scan ActionTimeline Excel sheet for auto-bootstrap timelines.");
        }

        return ordered;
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

            if (MatchesBoneRegion(pair.Key.BoneName, BoneRegionFilter.JawAndLipsOnly))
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
        var deltas = new List<(string BoneName, Vector3 TranslationDelta, Vector3 RotationVector)>();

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

            if (angleDeg < MinDeltaAngleDegrees && dt.Length() < MinDeltaTranslationMeters)
            {
                continue;
            }

            deltas.Add((pair.Key.BoneName, dt, rotVec));
        }

        var stepPopulatedShapes = new HashSet<BlendShapeId>();
        if (deltas.Count > 0)
        {
            switch (step.TargetKind)
            {
                case ExpressionTargetKind.Single:
                    if (!_populatedShapes.Contains(step.PrimaryShape))
                    {
                        foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                        {
                            AccumulateDelta(step.PrimaryShape, boneName, dt, rotVec);
                        }

                        stepPopulatedShapes.Add(step.PrimaryShape);
                    }

                    break;

                case ExpressionTargetKind.Paired:
                    if (step.SecondaryShape.HasValue)
                    {
                        bool allowLeft = !_populatedShapes.Contains(step.PrimaryShape);
                        bool allowRight = !_populatedShapes.Contains(step.SecondaryShape.Value);
                        foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                        {
                            AccumulatePairedDelta(step.PrimaryShape, step.SecondaryShape.Value, allowLeft, allowRight, boneName, dt, rotVec, stepPopulatedShapes);
                        }
                    }

                    break;

                case ExpressionTargetKind.SurprisedComposite:
                    bool fallbackJawOpen = !_populatedShapes.Contains(BlendShapeId.JawOpen);
                    bool allowEyeWideL = !_populatedShapes.Contains(BlendShapeId.EyeWideLeft);
                    bool allowEyeWideR = !_populatedShapes.Contains(BlendShapeId.EyeWideRight);
                    bool allowBrowOutL = !_populatedShapes.Contains(BlendShapeId.BrowOuterUpLeft);
                    bool allowBrowOutR = !_populatedShapes.Contains(BlendShapeId.BrowOuterUpRight);
                    bool allowBrowInner = !_populatedShapes.Contains(BlendShapeId.BrowInnerUp);
                    bool allowFunnel = !_populatedShapes.Contains(BlendShapeId.MouthFunnel);

                    foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                    {
                        if (MatchesBoneRegion(boneName, BoneRegionFilter.EyelidOnly))
                        {
                            AccumulatePairedDelta(BlendShapeId.EyeWideLeft, BlendShapeId.EyeWideRight, allowEyeWideL, allowEyeWideR, boneName, dt, rotVec, stepPopulatedShapes);
                        }
                        else if (MatchesBoneRegion(boneName, BoneRegionFilter.BrowOnly))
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
                        else if (MatchesBoneRegion(boneName, BoneRegionFilter.JawAndLipsOnly))
                        {
                            if (allowFunnel)
                            {
                                AccumulateDelta(BlendShapeId.MouthFunnel, boneName, dt, rotVec);
                                stepPopulatedShapes.Add(BlendShapeId.MouthFunnel);
                            }

                            if (fallbackJawOpen)
                            {
                                AccumulateDelta(BlendShapeId.JawOpen, boneName, dt, rotVec);
                                stepPopulatedShapes.Add(BlendShapeId.JawOpen);
                            }
                        }
                    }

                    break;
            }
        }

        _populatedShapes.UnionWith(stepPopulatedShapes);
        _log.Information(
            "Auto-bootstrap step '{StepKey}' (timeline {TimelineId}, slot {Slot}): {DeltaCount} bone deltas -> {ShapeCount} shapes.",
            step.Key,
            step.TimelineId,
            step.Slot,
            deltas.Count,
            stepPopulatedShapes.Count);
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
        ResetControlledTimelines(character);

        if (step.IsLipsOverride)
        {
            character->Timeline.SetLipsOverrideTimeline(step.TimelineId);
            return;
        }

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
        _activeActorAddress = nint.Zero;
        _activeActorEntityId = 0;
        _activeActorMetadata = ActorFaceMetadata.Default;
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
        return boneName.StartsWith("j_f_", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_face", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_l", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_r", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_noanim_", StringComparison.OrdinalIgnoreCase);
    }

    private static bool MatchesBoneRegion(string boneName, BoneRegionFilter filter)
    {
        return filter switch
        {
            BoneRegionFilter.AllFacial => true,
            BoneRegionFilter.EyelidOnly =>
                boneName.Contains("mab", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("dmemoto", StringComparison.OrdinalIgnoreCase),
            BoneRegionFilter.JawAndLipsOnly =>
                boneName.Contains("ago", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("lip", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("haguki", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("bero", StringComparison.OrdinalIgnoreCase),
            BoneRegionFilter.MouthAndCheekOnly =>
                boneName.Contains("ago", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("lip", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("haguki", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("bero", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("hoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("shoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("dhoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("hana", StringComparison.OrdinalIgnoreCase),
            BoneRegionFilter.BrowOnly =>
                boneName.Contains("mayu", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("miken", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("uhana", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("hana", StringComparison.OrdinalIgnoreCase),
            BoneRegionFilter.CheekOnly =>
                boneName.Contains("hoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("shoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("dhoho", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("dmemoto", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("mabdn", StringComparison.OrdinalIgnoreCase),
            _ => true,
        };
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
    }

    private enum BoneRegionFilter
    {
        AllFacial = 0,
        EyelidOnly = 1,
        JawAndLipsOnly = 2,
        MouthAndCheekOnly = 3,
        BrowOnly = 4,
        CheekOnly = 5,
    }

    private readonly record struct TimelineStepSpec(
        string Key,
        string Label,
        string[] CandidateKeys,
        uint ExpectedSlot,
        bool IsLipsOverride,
        bool IsDynamicPeak,
        float DurationSeconds,
        ExpressionTargetKind TargetKind,
        BoneRegionFilter RegionFilter,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape);

    private sealed record BootstrapStep(
        string Key,
        string Label,
        ushort TimelineId,
        uint Slot,
        bool IsLipsOverride,
        bool IsDynamicPeak,
        float DurationSeconds,
        ExpressionTargetKind TargetKind,
        BoneRegionFilter RegionFilter,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape);

    private readonly record struct BoneCaptureKey(int PartialIndex, string BoneName);

    private readonly record struct LocalBoneTransform(Vector3 Translation, Quaternion Rotation);

    private readonly record struct AccumulatedBoneDelta(Vector3 TranslationDelta, Vector3 RotationVector);
}
