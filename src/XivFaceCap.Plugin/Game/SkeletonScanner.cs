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
    private const uint FacialExpressionEmoteCategoryId = 3;
    private const uint MaxSequencerSlots = 14;
    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const int MaxBootstrapSteps = 10;
    private const float MinValidScale = 0.05f;
    private const float SettleDurationSeconds = 0.45f;
    private const float MaxFrameDeltaSeconds = 0.25f;
    private const float MinDeltaAngleDegrees = 0.25f;
    private const float MinDeltaTranslationMeters = 0.0002f;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float RadiansToDegrees = 180f / MathF.PI;

    private static readonly ExpressionSpec[] ExpressionSpecs =
    [
        new("shuteyes", "Shut Eyes", ["shuteyes"], ["shut eyes"], ExpressionTargetKind.Paired, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight),
        new("smile", "Smile", ["smile"], ["smile"], ExpressionTargetKind.Paired, BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight),
        new("frown", "Frown", ["frown", "sad"], ["frown", "sad"], ExpressionTargetKind.Paired, BlendShapeId.MouthFrownLeft, BlendShapeId.MouthFrownRight),
        new("angry", "Angry", ["angry"], ["angry"], ExpressionTargetKind.Paired, BlendShapeId.BrowDownLeft, BlendShapeId.BrowDownRight),
        new("surprised", "Surprised", ["surprised"], ["surprised"], ExpressionTargetKind.SurprisedComposite, BlendShapeId.BrowInnerUp, null),
        new("beam", "Beam", ["beam"], ["beam"], ExpressionTargetKind.Paired, BlendShapeId.CheekSquintLeft, BlendShapeId.CheekSquintRight),
        new("grin", "Grin", ["grin"], ["grin"], ExpressionTargetKind.Paired, BlendShapeId.MouthStretchLeft, BlendShapeId.MouthStretchRight),
        new("pucker", "Pucker", ["pucker"], ["pucker"], ExpressionTargetKind.Single, BlendShapeId.MouthPucker, null),
        new("worried", "Worried", ["worried"], ["worried"], ExpressionTargetKind.Single, BlendShapeId.BrowInnerUp, null),
        new("wink", "Wink", ["wink"], ["wink"], ExpressionTargetKind.AutoSide, BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight),
        new("smirk", "Smirk", ["smirk"], ["smirk"], ExpressionTargetKind.AutoSide, BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight),
    ];

    private static readonly LipsSpec[] LipsSpecs =
    [
        new("lips_a", "Lips / A", "a", string.Empty, BlendShapeId.JawOpen),
        new("lips_u", "Lips / U", "u", "pucker", BlendShapeId.MouthPucker),
        new("lips_o", "Lips / O", "o", string.Empty, BlendShapeId.MouthFunnel),
    ];

    private readonly IDataManager _dataManager;
    private readonly IPluginLog _log;

    private readonly Dictionary<uint, ushort> _savedSlotTimelines = [];
    private readonly Dictionary<BoneCaptureKey, LocalBoneTransform> _neutralPose = [];
    private readonly Dictionary<string, Dictionary<string, AccumulatedBoneDelta>> _accumulatedEntries = new(StringComparer.Ordinal);
    private readonly List<BootstrapStep> _steps = [];

    private nint _activeActorAddress;
    private uint _activeActorEntityId;
    private ActorFaceMetadata _activeActorMetadata = ActorFaceMetadata.Default;
    private bool _savedLipsOverrideValid;
    private ushort _savedLipsOverride;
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

        List<BootstrapStep> discoveredSteps = DiscoverBootstrapSteps();
        if (discoveredSteps.Count == 0)
        {
            FailBootstrap("No built-in facial expression or lip timelines were discovered in game data.");
            return false;
        }

        ClearActiveState();
        _steps.AddRange(discoveredSteps);
        _activeActorAddress = actor.Address;
        _activeActorEntityId = actor.EntityId;
        _activeActorMetadata = actor.Metadata with { HeadScale = ReadHeadScale(gameObject, characterBase) };

        int maxSlots = Math.Min((int)MaxSequencerSlots, character->Timeline.TimelineSequencer.TimelineIds.Length);
        bool hasLipsSteps = false;
        foreach (BootstrapStep step in _steps)
        {
            if (step.IsLipsOverride)
            {
                hasLipsSteps = true;
                continue;
            }

            if (step.Slot < (uint)maxSlots && !_savedSlotTimelines.ContainsKey(step.Slot))
            {
                _savedSlotTimelines[step.Slot] = character->Timeline.TimelineSequencer.GetSlotTimeline(step.Slot);
            }
        }

        if (hasLipsSteps)
        {
            _savedLipsOverride = character->Timeline.LipsOverride;
            _savedLipsOverrideValid = true;
        }

        ResetControlledTimelines(character);

        _stepIndex = -1;
        _stepElapsedSeconds = 0f;
        _pendingRestore = false;

        int totalSteps = _steps.Count + 1;
        BootstrapStatus = new AutoBootstrapStatus(
            AutoBootstrapState.Running,
            "Neutral Baseline",
            0,
            totalSteps,
            $"Capturing neutral baseline ({totalSteps} steps, ~{totalSteps * SettleDurationSeconds:0.0}s)...",
            null);

        _log.Information(
            "Started XivFaceCap auto-bootstrap for actor '{ActorName}' with {StepCount} expression steps.",
            actor.Name,
            _steps.Count);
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
        if (_stepElapsedSeconds < SettleDurationSeconds)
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

        Dictionary<BoneCaptureKey, LocalBoneTransform>? capturedPose = CaptureLiveFacialPose(characterBase);
        if (capturedPose is null || capturedPose.Count == 0)
        {
            RestoreSavedTimelines(character);
            FailAndClear("Failed to capture live facial bone transforms.");
            return;
        }

        int totalSteps = _steps.Count + 1;

        if (_stepIndex < 0)
        {
            _neutralPose.Clear();
            foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in capturedPose)
            {
                _neutralPose[pair.Key] = pair.Value;
            }

            _stepIndex = 0;
            _stepElapsedSeconds = 0f;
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
        string completionMessage = shapeCount > 0
            ? $"Generated profile '{profile.Id}' with {shapeCount} blendshape mappings."
            : $"Completed '{profile.Id}', but no facial bone deltas exceeded the threshold.";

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

    private List<BootstrapStep> DiscoverBootstrapSteps()
    {
        var selectedByKey = new Dictionary<string, BootstrapStep>(StringComparer.Ordinal);
        var coveredSpecKeys = new HashSet<string>(StringComparer.Ordinal);

        try
        {
            ExcelSheet<Emote>? emoteSheet = _dataManager.GetExcelSheet<Emote>();
            if (emoteSheet is not null)
            {
                // Pass 1: prioritize facial expression category emotes (EmoteCategory row 3).
                ScanEmoteSheet(emoteSheet, expressionsCategoryOnly: true, selectedByKey, coveredSpecKeys);
                // Pass 2: fill any missing specs via exact TextCommand matches from other categories.
                ScanEmoteSheet(emoteSheet, expressionsCategoryOnly: false, selectedByKey, coveredSpecKeys);
            }
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to scan Emote Excel sheet for auto-bootstrap expressions.");
        }

        try
        {
            ExcelSheet<ActionTimeline>? timelineSheet = _dataManager.GetExcelSheet<ActionTimeline>();
            if (timelineSheet is not null)
            {
                ScanLipsTimelines(timelineSheet, selectedByKey, coveredSpecKeys);
            }
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to scan ActionTimeline Excel sheet for lip-sync timelines.");
        }

        string[] priorityOrder =
        [
            "shuteyes",
            "lips_a",
            "smile",
            "frown",
            "angry",
            "surprised",
            "beam",
            "pucker",
            "lips_u",
            "lips_o",
            "grin",
            "worried",
            "wink",
            "smirk",
        ];

        var ordered = new List<BootstrapStep>(MaxBootstrapSteps);
        foreach (string key in priorityOrder)
        {
            if (ordered.Count >= MaxBootstrapSteps)
            {
                break;
            }

            if (selectedByKey.TryGetValue(key, out BootstrapStep? step))
            {
                ordered.Add(step);
            }
        }

        return ordered;
    }

    private static void ScanEmoteSheet(
        ExcelSheet<Emote> emoteSheet,
        bool expressionsCategoryOnly,
        Dictionary<string, BootstrapStep> selectedByKey,
        HashSet<string> coveredSpecKeys)
    {
        foreach (Emote emote in emoteSheet)
        {
            bool isExpressionCategory = emote.EmoteCategory.IsValid && emote.EmoteCategory.RowId == FacialExpressionEmoteCategoryId;
            if (expressionsCategoryOnly && !isExpressionCategory)
            {
                continue;
            }

            if (!expressionsCategoryOnly && isExpressionCategory)
            {
                continue;
            }

            if (!TryExtractEmoteTimeline(emote, out ushort timelineId, out uint slot))
            {
                continue;
            }

            string emoteName = emote.Name.ExtractText().Trim().ToLowerInvariant();
            List<string> commands = ExtractNormalizedCommands(emote);

            foreach (ExpressionSpec spec in ExpressionSpecs)
            {
                if (coveredSpecKeys.Contains(spec.Key))
                {
                    continue;
                }

                bool commandMatched = MatchesAnyAlias(commands, spec.Aliases);
                bool nameMatched = expressionsCategoryOnly && MatchesAnyAlias([emoteName], spec.NameAliases);
                if (!commandMatched && !nameMatched)
                {
                    continue;
                }

                selectedByKey[spec.Key] = new BootstrapStep(
                    spec.Key,
                    spec.Label,
                    timelineId,
                    slot,
                    IsLipsOverride: false,
                    spec.TargetKind,
                    spec.PrimaryShape,
                    spec.SecondaryShape);
                coveredSpecKeys.Add(spec.Key);
                break;
            }
        }
    }

    private static void ScanLipsTimelines(
        ExcelSheet<ActionTimeline> timelineSheet,
        Dictionary<string, BootstrapStep> selectedByKey,
        HashSet<string> coveredSpecKeys)
    {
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

            foreach (LipsSpec lips in LipsSpecs)
            {
                if (coveredSpecKeys.Contains(lips.Key))
                {
                    continue;
                }

                if (!string.IsNullOrEmpty(lips.SkipIfSpecCovered) && coveredSpecKeys.Contains(lips.SkipIfSpecCovered))
                {
                    continue;
                }

                if (!MatchesLipsKey(key, lips.Vowel))
                {
                    continue;
                }

                selectedByKey[lips.Key] = new BootstrapStep(
                    lips.Key,
                    lips.Label,
                    (ushort)row.RowId,
                    row.Slot,
                    IsLipsOverride: true,
                    ExpressionTargetKind.Single,
                    lips.TargetShape,
                    null);
                coveredSpecKeys.Add(lips.Key);
                break;
            }
        }
    }

    private static bool TryExtractEmoteTimeline(Emote emote, out ushort timelineId, out uint slot)
    {
        timelineId = 0;
        slot = 0;
        bool foundFallback = false;

        foreach (RowRef<ActionTimeline> timelineRef in emote.ActionTimeline)
        {
            if (!timelineRef.IsValid || timelineRef.RowId == 0 || timelineRef.RowId > ushort.MaxValue)
            {
                continue;
            }

            if (!timelineRef.TryGetValue(out ActionTimeline timeline))
            {
                continue;
            }

            if (timeline.Slot >= MaxSequencerSlots)
            {
                continue;
            }

            string key = timeline.Key.ExtractText();
            if (key.Contains("face", StringComparison.OrdinalIgnoreCase)
                || key.Contains("kao", StringComparison.OrdinalIgnoreCase))
            {
                timelineId = (ushort)timeline.RowId;
                slot = timeline.Slot;
                return true;
            }

            if (!foundFallback)
            {
                timelineId = (ushort)timeline.RowId;
                slot = timeline.Slot;
                foundFallback = true;
            }
        }

        return foundFallback;
    }

    private static List<string> ExtractNormalizedCommands(Emote emote)
    {
        var commands = new List<string>(4);
        if (!emote.TextCommand.IsValid || !emote.TextCommand.TryGetValue(out TextCommand textCommand))
        {
            return commands;
        }

        AddNormalizedCommand(commands, textCommand.Command.ExtractText());
        AddNormalizedCommand(commands, textCommand.ShortCommand.ExtractText());
        AddNormalizedCommand(commands, textCommand.Alias.ExtractText());
        AddNormalizedCommand(commands, textCommand.ShortAlias.ExtractText());
        return commands;
    }

    private static void AddNormalizedCommand(List<string> destination, string raw)
    {
        string normalized = raw.Trim().TrimStart('/').ToLowerInvariant();
        if (normalized.Length > 0)
        {
            destination.Add(normalized);
        }
    }

    private static bool MatchesAnyAlias(IReadOnlyList<string> candidates, string[] aliases)
    {
        for (int i = 0; i < candidates.Count; i++)
        {
            string candidate = candidates[i];
            for (int j = 0; j < aliases.Length; j++)
            {
                if (string.Equals(candidate, aliases[j], StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool MatchesLipsKey(string key, string vowel)
    {
        string token = $"lips/{vowel}";
        int index = key.IndexOf(token, StringComparison.OrdinalIgnoreCase);
        while (index >= 0)
        {
            bool validStart = index == 0 || key[index - 1] is '/' or '_' or '-';
            int endIndex = index + token.Length;
            bool validEnd = endIndex == key.Length || key[endIndex] is '/' or '_' or '-' || char.IsAsciiDigit(key[endIndex]);
            if (validStart && validEnd)
            {
                return true;
            }

            index = key.IndexOf(token, index + 1, StringComparison.OrdinalIgnoreCase);
        }

        return false;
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
            short[] parentIndices = ReadParentIndices(hkaSkel, boneCount);
            bool[] facialMask = BuildFacialBoneMask(partialIdx, boneNames, parentIndices);

            for (int i = 0; i < boneCount; i++)
            {
                if (!facialMask[i])
                {
                    continue;
                }

                string boneName = boneNames[i];
                if (boneName.Length == 0)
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

    private void RecordStepDeltas(BootstrapStep step, Dictionary<BoneCaptureKey, LocalBoneTransform> expressionPose)
    {
        var deltas = new List<(string BoneName, Vector3 TranslationDelta, Vector3 RotationVector)>();

        foreach (KeyValuePair<BoneCaptureKey, LocalBoneTransform> pair in expressionPose)
        {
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

        if (deltas.Count == 0)
        {
            return;
        }

        switch (step.TargetKind)
        {
            case ExpressionTargetKind.Single:
                foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                {
                    AccumulateDelta(step.PrimaryShape, boneName, dt, rotVec);
                }

                break;

            case ExpressionTargetKind.Paired:
                if (step.SecondaryShape.HasValue)
                {
                    foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                    {
                        AccumulatePairedDelta(step.PrimaryShape, step.SecondaryShape.Value, boneName, dt, rotVec);
                    }
                }

                break;

            case ExpressionTargetKind.AutoSide:
                if (step.SecondaryShape.HasValue)
                {
                    BlendShapeId chosenShape = DetectDominantSideShape(deltas, step.PrimaryShape, step.SecondaryShape.Value);
                    foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                    {
                        AccumulateDelta(chosenShape, boneName, dt, rotVec);
                    }
                }

                break;

            case ExpressionTargetKind.SurprisedComposite:
                foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
                {
                    if (boneName.Contains("mab", StringComparison.OrdinalIgnoreCase)
                        || boneName.Contains("eye", StringComparison.OrdinalIgnoreCase))
                    {
                        AccumulatePairedDelta(BlendShapeId.EyeWideLeft, BlendShapeId.EyeWideRight, boneName, dt, rotVec);
                    }
                    else if (boneName.Contains("mayu", StringComparison.OrdinalIgnoreCase)
                        || boneName.Contains("brow", StringComparison.OrdinalIgnoreCase))
                    {
                        if (IsLeftBone(boneName))
                        {
                            AccumulateDelta(BlendShapeId.BrowOuterUpLeft, boneName, dt, rotVec);
                        }
                        else if (IsRightBone(boneName))
                        {
                            AccumulateDelta(BlendShapeId.BrowOuterUpRight, boneName, dt, rotVec);
                        }
                        else
                        {
                            AccumulateDelta(BlendShapeId.BrowInnerUp, boneName, dt, rotVec);
                        }
                    }
                }

                break;
        }
    }

    private void AccumulatePairedDelta(
        BlendShapeId leftShape,
        BlendShapeId rightShape,
        string boneName,
        Vector3 translationDelta,
        Vector3 rotationVector)
    {
        if (IsLeftBone(boneName))
        {
            AccumulateDelta(leftShape, boneName, translationDelta, rotationVector);
        }
        else if (IsRightBone(boneName))
        {
            AccumulateDelta(rightShape, boneName, translationDelta, rotationVector);
        }
        else
        {
            Vector3 halfTranslation = translationDelta * 0.5f;
            Vector3 halfRotVec = rotationVector * 0.5f;
            AccumulateDelta(leftShape, boneName, halfTranslation, halfRotVec);
            AccumulateDelta(rightShape, boneName, halfTranslation, halfRotVec);
        }
    }

    private static BlendShapeId DetectDominantSideShape(
        List<(string BoneName, Vector3 TranslationDelta, Vector3 RotationVector)> deltas,
        BlendShapeId leftShape,
        BlendShapeId rightShape)
    {
        float leftEnergy = 0f;
        float rightEnergy = 0f;

        foreach ((string boneName, Vector3 dt, Vector3 rotVec) in deltas)
        {
            float energy = rotVec.Length() + (dt.Length() * 10f);
            if (IsLeftBone(boneName))
            {
                leftEnergy += energy;
            }
            else if (IsRightBone(boneName))
            {
                rightEnergy += energy;
            }
        }

        return rightEnergy > leftEnergy ? rightShape : leftShape;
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

    private void ApplyStepTimeline(Character* character, BootstrapStep step)
    {
        ResetControlledTimelines(character);

        if (step.IsLipsOverride)
        {
            character->Timeline.SetLipsOverrideTimeline(step.TimelineId);
            return;
        }

        int maxSlots = Math.Min((int)MaxSequencerSlots, character->Timeline.TimelineSequencer.TimelineIds.Length);
        if (step.Slot < (uint)maxSlots)
        {
            character->Timeline.TimelineSequencer.SetSlotTimeline(step.Slot, step.TimelineId);
        }
    }

    private void ResetControlledTimelines(Character* character)
    {
        int maxSlots = Math.Min((int)MaxSequencerSlots, character->Timeline.TimelineSequencer.TimelineIds.Length);
        foreach (uint slot in _savedSlotTimelines.Keys)
        {
            if (slot < (uint)maxSlots)
            {
                character->Timeline.TimelineSequencer.SetSlotTimeline(slot, 0);
            }
        }

        if (_savedLipsOverrideValid)
        {
            character->Timeline.SetLipsOverrideTimeline(0);
        }
    }

    private void RestoreSavedTimelines(Character* character)
    {
        int maxSlots = Math.Min((int)MaxSequencerSlots, character->Timeline.TimelineSequencer.TimelineIds.Length);
        foreach (KeyValuePair<uint, ushort> pair in _savedSlotTimelines)
        {
            if (pair.Key < (uint)maxSlots)
            {
                character->Timeline.TimelineSequencer.SetSlotTimeline(pair.Key, pair.Value);
            }
        }

        if (_savedLipsOverrideValid)
        {
            character->Timeline.SetLipsOverrideTimeline(_savedLipsOverride);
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
        _savedSlotTimelines.Clear();
        _neutralPose.Clear();
        _accumulatedEntries.Clear();
        _steps.Clear();
        _activeActorAddress = nint.Zero;
        _activeActorEntityId = 0;
        _activeActorMetadata = ActorFaceMetadata.Default;
        _savedLipsOverrideValid = false;
        _savedLipsOverride = 0;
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
        AutoSide = 2,
        SurprisedComposite = 3,
    }

    private readonly record struct ExpressionSpec(
        string Key,
        string Label,
        string[] Aliases,
        string[] NameAliases,
        ExpressionTargetKind TargetKind,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape);

    private readonly record struct LipsSpec(
        string Key,
        string Label,
        string Vowel,
        string SkipIfSpecCovered,
        BlendShapeId TargetShape);

    private sealed record BootstrapStep(
        string Key,
        string Label,
        ushort TimelineId,
        uint Slot,
        bool IsLipsOverride,
        ExpressionTargetKind TargetKind,
        BlendShapeId PrimaryShape,
        BlendShapeId? SecondaryShape);

    private readonly record struct BoneCaptureKey(int PartialIndex, string BoneName);

    private readonly record struct LocalBoneTransform(Vector3 Translation, Quaternion Rotation);

    private readonly record struct AccumulatedBoneDelta(Vector3 TranslationDelta, Vector3 RotationVector);
}
