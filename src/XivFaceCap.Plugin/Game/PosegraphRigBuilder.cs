using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game.Character;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using FFXIVClientStructs.FFXIV.Client.System.Resource.Handle;
using FFXIVClientStructs.Havok.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Animation.Playback;
using FFXIVClientStructs.Havok.Animation.Playback.Control;
using FFXIVClientStructs.Havok.Animation.Rig;
using FFXIVClientStructs.Havok.Common.Base.Container.Array;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using FFXIVClientStructs.Havok.Common.Base.Types;
using FFXIVClientStructs.Havok.Common.Serialize.Resource;
using FFXIVClientStructs.Havok.Common.Serialize.Util;
using Lumina.Excel;
using Lumina.Excel.Sheets;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Lifecycle state of the non-blocking Havok <c>.pap</c> Posegraph rig builder.
/// </summary>
public enum RigBuildState
{
    Idle = 0,
    Running = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4,
}

/// <summary>
/// Progress and result snapshot reported by <see cref="PosegraphRigBuilder"/>.
/// </summary>
public sealed record RigBuildStatus(
    RigBuildState State,
    string CurrentStep,
    int CompletedSteps,
    int TotalSteps,
    string Message,
    RigPoseProfile? GeneratedProfile);

/// <summary>
/// Diagnostic summary for a single extracted facial extreme (<c>close_l/r</c>, <c>wide_l/r</c>, <c>squint_l/r</c>, <c>jaw</c>).
/// </summary>
public sealed record RigExtremeDiagnostic(
    string ExtremeKey,
    string Label,
    string ClipName,
    int BoneCount,
    float MaxAngleDegrees,
    float MaxTranslationMm,
    IReadOnlyList<string> TopMovedBones);

/// <summary>
/// Full diagnostic report from the most recent Havok <c>.pap</c> Posegraph rig build.
/// </summary>
public sealed record RigBuildDiagnostics(
    DateTimeOffset CapturedUtc,
    string ActorSummary,
    string FaceSkeletonPath,
    string FacePapDirectory,
    int ResidentBindingCount,
    int NonResidentFileCount,
    int AnimationsSampled,
    int FramesSampled,
    int CoupledBoneCount,
    string ExtremesSummary,
    string ValidationError,
    IReadOnlyList<RigExtremeDiagnostic> Extremes);

/// <summary>
/// Pure Havok <c>.pap</c> Posegraph rig builder and read-only skeleton scanner.
/// Reads an actor's face skeleton, samples its resident and non-resident facial/lip-sync <c>.pap</c>
/// animation corpus in non-blocking batches, and extracts rest transforms, 7 facial extremes,
/// per-bone <c>tr_to_rot</c> 3x3 ridge regression matrices, and exact game-legal rotation/translation bounds.
/// Raw pointer access is quarantined to this file alongside <see cref="PoseHookService"/> and
/// <see cref="XivFaceCap.Plugin.StreamRig.CharaViewRigService"/>.
/// </summary>
public sealed unsafe class PosegraphRigBuilder : IDisposable
{
    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const float MinValidScale = 0.05f;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float RadiansToDegrees = 180f / MathF.PI;

    private const float PapSampleFps = 30.0f;
    private const int MaxPapSamplesPerClip = 120;
    private const float MaxPapDurationSeconds = 10.0f;
    private const int MaxPapAnimationCount = 512;
    private const uint PapMagic = 0x20706170u; // "pap "
    private const int MaxNonResidentPapFiles = 256;
    private const long PapBatchBudgetMs = 12;
    private const float MinTransForCouplingMeters = 5e-4f;
    private const double RidgeLambda = 1e-6;
    private const float MinPrimaryExtremeAngleRad = 0.05f;

    private const string JawBoneName = "j_f_ago";

    private readonly IDataManager _dataManager;
    private readonly IPluginLog _log;

    private nint _activeActorAddress;
    private uint _activeActorEntityId;
    private ActorFaceMetadata _activeActorMetadata = ActorFaceMetadata.Default;
    private string _activeActorName = string.Empty;
    private PosegraphPapScanState? _papScan;
    private bool _disposed;

    public PosegraphRigBuilder(IDataManager dataManager, IPluginLog log)
    {
        ArgumentNullException.ThrowIfNull(dataManager);
        ArgumentNullException.ThrowIfNull(log);

        _dataManager = dataManager;
        _log = log;
    }

    public SkeletonScanSnapshot? LastSnapshot { get; private set; }

    public RigBuildDiagnostics? LastDiagnostics { get; private set; }

    public string LastError { get; private set; } = string.Empty;

    public RigBuildStatus Status { get; private set; } = new(
        RigBuildState.Idle,
        string.Empty,
        0,
        0,
        "Idle.",
        null);

    public bool IsRunning => Status.State == RigBuildState.Running;

    /// <summary>
    /// Reads the actor's Havok skeleton hierarchy, rest transforms, and head scale without mutating game state.
    /// </summary>
    public SkeletonScanSnapshot? ScanActor(ResolvedGposeActor actor, bool facialBonesOnly = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (actor is null || actor.Address == nint.Zero)
        {
            LastError = "No valid actor is currently selected.";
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

    /// <summary>
    /// Starts a non-blocking Havok <c>.pap</c> Posegraph rig extraction for the given actor.
    /// Resident <c>face.pap</c> bindings are sampled immediately; non-resident facial/lip-sync
    /// <c>.pap</c> files are queued and sampled incrementally via <see cref="TickBuild"/>.
    /// </summary>
    public bool StartBuild(ResolvedGposeActor actor)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (actor is null || actor.Address == nint.Zero)
        {
            FailBuild("No valid actor is currently selected.");
            return false;
        }

        if (Status.State == RigBuildState.Running)
        {
            FailBuild("Posegraph rig build is already running.");
            return false;
        }

        if (!TryGetCharacterBase(actor.Address, out GameObject* gameObject, out CharacterBase* characterBase, out string error))
        {
            FailBuild(error);
            return false;
        }

        Skeleton* skeleton = characterBase->Skeleton;
        if (skeleton == null || skeleton->PartialSkeletons == null || skeleton->PartialSkeletonCount == 0 || skeleton->PartialSkeletonCount > MaxPartialSkeletons)
        {
            FailBuild("Selected actor has no readable skeleton.");
            return false;
        }

        if (!TryFindBestFaceSkeleton(skeleton, out _, out hkaSkeleton* faceSkeleton, out string faceSkeletonPath))
        {
            FailBuild("No face partial skeleton containing Dawntrail j_f_* bones was found on this actor.");
            return false;
        }

        int boneCount = faceSkeleton->Bones.Length;
        if (boneCount <= 0
            || boneCount > MaxBonesPerPartialSkeleton
            || faceSkeleton->ReferencePose.Length != boneCount
            || faceSkeleton->ReferencePose.Data == null)
        {
            FailBuild("Actor face skeleton is missing ReferencePose data.");
            return false;
        }

        var loadedResources = new List<nint>();
        var residentBindings = new Dictionary<string, (nint BindingPtr, string FullName)>(StringComparer.Ordinal);
        string animDir = string.Empty;

        try
        {
            if (characterBase->GetModelType() == CharacterBase.ModelType.Human)
            {
                Human* human = (Human*)characterBase;
                if (human->FacePapHandle != null)
                {
                    string residentPath = ReadStdString(&human->FacePapHandle->FileName).Replace('\\', '/');
                    animDir = ExtractAnimDirectoryFromResidentPath(residentPath);

                    if (human->FacePapHandle->HavokAnimationContainer != null)
                    {
                        IndexResidentHandleBindings(human->FacePapHandle, residentBindings);
                    }
                }

                if (animDir.Length == 0 && faceSkeletonPath.Length > 0)
                {
                    animDir = DeriveAnimDirectoryFromSkeletonPath(faceSkeletonPath);
                }

                if (animDir.Length == 0 && human->RaceSexId > 0 && human->FaceId > 0)
                {
                    animDir = string.Create(CultureInfo.InvariantCulture, $"chara/human/c{human->RaceSexId:D4}/animation/f{human->FaceId:D4}");
                }
            }
            else if (faceSkeletonPath.Length > 0)
            {
                animDir = DeriveAnimDirectoryFromSkeletonPath(faceSkeletonPath);
            }

            if (residentBindings.Count == 0 && animDir.Length > 0)
            {
                TryLoadPapFileBindings(
                    $"{animDir}/resident/face.pap",
                    loadedResources,
                    residentBindings,
                    addStrippedPrefixAliases: true);
            }

            if (residentBindings.Count == 0 && animDir.Length == 0)
            {
                FailBuild("Could not resolve resident face.pap or animation directory for this actor.");
                return false;
            }

            hkaAnimationBinding* baseNormalBinding = null;
            if (residentBindings.TryGetValue("cfxf_base", out (nint BindingPtr, string FullName) baseEntry))
            {
                hkaAnimationBinding* candidateBase = (hkaAnimationBinding*)baseEntry.BindingPtr;
                if (candidateBase != null && candidateBase->BlendHint.Value == hkaAnimationBinding.BlendHintEnum.Normal)
                {
                    baseNormalBinding = candidateBase;
                }
            }

            string[] boneNames = ReadBoneNames(faceSkeleton, boneCount);
            short[] parentIndices = ReadParentIndices(faceSkeleton, boneCount);
            var refT = new Vector3[boneCount];
            var refQ = new Quaternion[boneCount];
            var refQInv = new Quaternion[boneCount];

            bool gotBasePose = baseNormalBinding != null
                && TrySampleSingleFrameLocalPose(faceSkeleton, baseNormalBinding, refT, refQ);
            if (!gotBasePose)
            {
                for (int b = 0; b < boneCount; b++)
                {
                    LocalBoneTransform rt = ToLocalBoneTransform(faceSkeleton->ReferencePose.Data[b]);
                    refT[b] = rt.Translation;
                    refQ[b] = rt.Rotation;
                }
            }

            for (int b = 0; b < boneCount; b++)
            {
                refQInv[b] = Quaternion.Conjugate(refQ[b]);
            }

            var boneIndexByName = new Dictionary<string, int>(boneCount, StringComparer.OrdinalIgnoreCase);
            for (int b = 0; b < boneCount; b++)
            {
                if (!string.IsNullOrEmpty(boneNames[b]))
                {
                    boneIndexByName.TryAdd(boneNames[b], b);
                }
            }

            List<string> nonResidentQueue = DiscoverFacialPapPaths(animDir);
            var state = new PosegraphPapScanState(
                animDir,
                faceSkeletonPath,
                boneNames,
                parentIndices,
                faceSkeleton->FloatSlots.Length,
                refT,
                refQ,
                refQInv,
                CreateExtremeTrackers(boneIndexByName),
                nonResidentQueue,
                residentBindings.Count);

            ClearActiveState();
            _activeActorAddress = actor.Address;
            _activeActorEntityId = actor.EntityId;
            _activeActorName = actor.Name;
            _activeActorMetadata = actor.Metadata with { HeadScale = ReadHeadScale(gameObject, characterBase) };
            _papScan = state;

            // Sample resident face.pap immediately on tick 0 (deduplicating prefix aliases by pointer).
            var seenPtrs = new HashSet<nint>();
            foreach ((nint BindingPtr, string FullName) entry in residentBindings.Values)
            {
                if (!seenPtrs.Add(entry.BindingPtr))
                {
                    continue;
                }

                SampleBindingIntoRigState(
                    faceSkeleton,
                    (hkaAnimationBinding*)entry.BindingPtr,
                    baseNormalBinding,
                    entry.FullName,
                    state);
            }

            if (state.NonResidentQueue.Count == 0)
            {
                FinalizeBuild(state);
                return Status.State == RigBuildState.Completed;
            }

            Status = new RigBuildStatus(
                RigBuildState.Running,
                "Analyzing facial .pap animations",
                1,
                state.TotalWorkUnits,
                $"Scanning {state.NonResidentQueue.Count} facial animation files (resident done)...",
                null);
            LastError = string.Empty;
            return true;
        }
        catch (Exception ex)
        {
            ClearActiveState();
            string message = $"Posegraph .pap rig build failed to start: {ex.Message}";
            LastError = message;
            FailBuild(message);
            _log.Warning(ex, "Posegraph .pap rig build failed to start.");
            return false;
        }
        finally
        {
            ReleaseLoadedResources(loadedResources);
        }
    }

    /// <summary>
    /// Advances an active Posegraph <c>.pap</c> corpus build within a 12ms per-frame time budget.
    /// Call once per Framework update tick.
    /// </summary>
    public void TickBuild(ResolvedGposeActor? currentActor)
    {
        if (_disposed)
        {
            return;
        }

        PosegraphPapScanState? state = _papScan;
        if (state is null || Status.State != RigBuildState.Running)
        {
            return;
        }

        if (!IsMatchingActor(currentActor))
        {
            ClearActiveState();
            Status = new RigBuildStatus(
                RigBuildState.Failed,
                "Analyzing facial .pap animations",
                state.NextQueueIndex + 1,
                state.TotalWorkUnits,
                "Posegraph rig build stopped because the target actor changed or became unavailable.",
                null);
            return;
        }

        if (!TryGetCharacterBase(currentActor!.Address, out _, out CharacterBase* characterBase, out string error))
        {
            ClearActiveState();
            FailBuild(error);
            return;
        }

        Skeleton* skeleton = characterBase->Skeleton;
        if (skeleton == null
            || skeleton->PartialSkeletons == null
            || !TryFindBestFaceSkeleton(skeleton, out _, out hkaSkeleton* faceSkeleton, out _)
            || faceSkeleton->Bones.Length != state.BoneNames.Length)
        {
            ClearActiveState();
            FailBuild("Actor face skeleton changed during Posegraph .pap build.");
            return;
        }

        var residentTempResources = new List<nint>();
        var residentBindings = new Dictionary<string, (nint BindingPtr, string FullName)>(StringComparer.Ordinal);
        hkaAnimationBinding* baseNormalBinding = null;

        try
        {
            if (characterBase->GetModelType() == CharacterBase.ModelType.Human)
            {
                Human* human = (Human*)characterBase;
                if (human->FacePapHandle != null && human->FacePapHandle->HavokAnimationContainer != null)
                {
                    IndexResidentHandleBindings(human->FacePapHandle, residentBindings);
                }
            }

            if (residentBindings.Count == 0 && state.AnimDir.Length > 0)
            {
                TryLoadPapFileBindings(
                    $"{state.AnimDir}/resident/face.pap",
                    residentTempResources,
                    residentBindings,
                    addStrippedPrefixAliases: true);
            }

            if (residentBindings.TryGetValue("cfxf_base", out (nint BindingPtr, string FullName) baseEntry))
            {
                hkaAnimationBinding* candidateBase = (hkaAnimationBinding*)baseEntry.BindingPtr;
                if (candidateBase != null && candidateBase->BlendHint.Value == hkaAnimationBinding.BlendHintEnum.Normal)
                {
                    baseNormalBinding = candidateBase;
                }
            }

            var sw = Stopwatch.StartNew();
            var fileResources = new List<nint>();
            var fileBindings = new Dictionary<string, (nint BindingPtr, string FullName)>(StringComparer.Ordinal);
            var seenPtrs = new HashSet<nint>();

            while (state.NextQueueIndex < state.NonResidentQueue.Count && sw.ElapsedMilliseconds < PapBatchBudgetMs)
            {
                string papPath = state.NonResidentQueue[state.NextQueueIndex++];
                fileResources.Clear();
                fileBindings.Clear();
                seenPtrs.Clear();

                try
                {
                    if (TryLoadPapFileBindings(papPath, fileResources, fileBindings, addStrippedPrefixAliases: false))
                    {
                        foreach ((nint BindingPtr, string FullName) entry in fileBindings.Values)
                        {
                            if (!seenPtrs.Add(entry.BindingPtr))
                            {
                                continue;
                            }

                            SampleBindingIntoRigState(
                                faceSkeleton,
                                (hkaAnimationBinding*)entry.BindingPtr,
                                baseNormalBinding,
                                entry.FullName,
                                state);
                        }
                    }
                    else
                    {
                        state.SkippedBindings++;
                    }
                }
                finally
                {
                    ReleaseLoadedResources(fileResources);
                }
            }

            int completed = 1 + state.NextQueueIndex;
            if (state.NextQueueIndex < state.NonResidentQueue.Count)
            {
                Status = new RigBuildStatus(
                    RigBuildState.Running,
                    "Analyzing facial .pap animations",
                    completed,
                    state.TotalWorkUnits,
                    string.Create(CultureInfo.InvariantCulture, $"Analyzed {state.NextQueueIndex}/{state.NonResidentQueue.Count} files ({state.AnimationsSampled} anims, {state.FramesSampled} frames)..."),
                    null);
                return;
            }

            FinalizeBuild(state);
        }
        catch (Exception ex)
        {
            ClearActiveState();
            string message = $"Posegraph .pap build failed: {ex.Message}";
            LastError = message;
            FailBuild(message);
            _log.Warning(ex, "Posegraph .pap corpus build failed during tick.");
        }
        finally
        {
            ReleaseLoadedResources(residentTempResources);
        }
    }

    /// <summary>
    /// Cancels an in-progress Posegraph rig build.
    /// </summary>
    public void CancelBuild()
    {
        if (Status.State != RigBuildState.Running)
        {
            return;
        }

        string step = Status.CurrentStep;
        int completed = Status.CompletedSteps;
        int total = Status.TotalSteps;
        ClearActiveState();
        Status = new RigBuildStatus(
            RigBuildState.Cancelled,
            step,
            completed,
            total,
            "Posegraph rig build cancelled.",
            null);
    }

    /// <summary>
    /// Validates and writes a generated <see cref="RigPoseProfile"/> to disk as JSON.
    /// </summary>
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

    /// <summary>
    /// Formats <see cref="LastDiagnostics"/> into a human-readable summary for the Debug tab or clipboard.
    /// </summary>
    public string FormatDiagnosticsReport()
    {
        RigBuildDiagnostics? report = LastDiagnostics;
        if (report is null)
        {
            return "No Posegraph rig build diagnostics have been captured yet.";
        }

        var sb = new StringBuilder(1024);
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"XivFaceCap Posegraph Rig Diagnostics ({report.CapturedUtc:O})"));
        sb.AppendLine($"Actor: {report.ActorSummary}");
        if (!string.IsNullOrWhiteSpace(report.FaceSkeletonPath))
        {
            sb.AppendLine($"FaceSkeleton: {report.FaceSkeletonPath}");
        }

        if (!string.IsNullOrWhiteSpace(report.FacePapDirectory))
        {
            sb.AppendLine($"FacePapDir: {report.FacePapDirectory}");
        }

        sb.AppendLine(string.Create(
            CultureInfo.InvariantCulture,
            $"Corpus: ResidentBindings={report.ResidentBindingCount}, NonResidentFiles={report.NonResidentFileCount}, AnimationsSampled={report.AnimationsSampled}, FramesSampled={report.FramesSampled}, CoupledBones={report.CoupledBoneCount}"));

        if (!string.IsNullOrWhiteSpace(report.ExtremesSummary))
        {
            sb.AppendLine($"Summary: {report.ExtremesSummary}");
        }

        if (!string.IsNullOrWhiteSpace(report.ValidationError))
        {
            sb.AppendLine($"ValidationError: {report.ValidationError}");
        }

        sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"Extremes ({report.Extremes.Count}):"));
        for (int i = 0; i < report.Extremes.Count; i++)
        {
            RigExtremeDiagnostic e = report.Extremes[i];
            string top = e.TopMovedBones.Count > 0 ? string.Join(", ", e.TopMovedBones) : "-";
            sb.AppendLine(string.Create(
                CultureInfo.InvariantCulture,
                $"  [{e.ExtremeKey}] {e.Label} | clip={e.ClipName} | bones={e.BoneCount} | max={e.MaxAngleDegrees:0.00}deg/{e.MaxTranslationMm:0.00}mm | top=[{top}]"));
        }

        return sb.ToString();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        CancelBuild();
        ClearActiveState();
        _disposed = true;
    }

    private void FinalizeBuild(PosegraphPapScanState state)
    {
        int boneCount = state.BoneNames.Length;
        var rigBones = new List<FaceRigBone>(boneCount);
        int coupledBoneCount = 0;

        Span<double> aMat = stackalloc double[9];
        Span<double> bMat = stackalloc double[9];
        Span<float> xMat = stackalloc float[9];

        for (int b = 0; b < boneCount; b++)
        {
            xMat.Clear();
            if (state.MaxAbsDt[b] > MinTransForCouplingMeters)
            {
                int sOff = b * 6;
                double xx = state.DtTDt[sOff];
                double xy = state.DtTDt[sOff + 1];
                double xz = state.DtTDt[sOff + 2];
                double yy = state.DtTDt[sOff + 3];
                double yz = state.DtTDt[sOff + 4];
                double zz = state.DtTDt[sOff + 5];

                aMat[0] = xx + RidgeLambda;
                aMat[1] = xy;
                aMat[2] = xz;
                aMat[3] = xy;
                aMat[4] = yy + RidgeLambda;
                aMat[5] = yz;
                aMat[6] = xz;
                aMat[7] = yz;
                aMat[8] = zz + RidgeLambda;

                int rOff = b * 9;
                for (int k = 0; k < 9; k++)
                {
                    bMat[k] = state.DtTRv[rOff + k];
                }

                if (Matrix3x3Math.SolveLinear3x3(aMat, bMat, xMat))
                {
                    coupledBoneCount++;
                }
            }

            Quaternion rq = NormalizeZeroQuaternion(SanitizeQuaternion(state.RefQ[b].X, state.RefQ[b].Y, state.RefQ[b].Z, state.RefQ[b].W));
            Vector3 rt = state.RefT[b];
            Vector3 rMin = state.RotMin[b];
            Vector3 rMax = state.RotMax[b];
            Vector3 tMin = state.TransMin[b];
            Vector3 tMax = state.TransMax[b];

            rigBones.Add(new FaceRigBone
            {
                Name = state.BoneNames[b],
                ParentIndex = state.ParentIndices[b],
                RefTranslation = [NormalizeZero(rt.X), NormalizeZero(rt.Y), NormalizeZero(rt.Z)],
                RefRotation = [rq.X, rq.Y, rq.Z, rq.W],
                RotMin = [NormalizeZero(rMin.X), NormalizeZero(rMin.Y), NormalizeZero(rMin.Z)],
                RotMax = [NormalizeZero(rMax.X), NormalizeZero(rMax.Y), NormalizeZero(rMax.Z)],
                TransMin = [NormalizeZero(tMin.X), NormalizeZero(tMin.Y), NormalizeZero(tMin.Z)],
                TransMax = [NormalizeZero(tMax.X), NormalizeZero(tMax.Y), NormalizeZero(tMax.Z)],
                TransToRot =
                [
                    NormalizeZero(xMat[0]), NormalizeZero(xMat[1]), NormalizeZero(xMat[2]),
                    NormalizeZero(xMat[3]), NormalizeZero(xMat[4]), NormalizeZero(xMat[5]),
                    NormalizeZero(xMat[6]), NormalizeZero(xMat[7]), NormalizeZero(xMat[8]),
                ],
            });
        }

        var extremes = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal);
        var entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal);
        var extremeDiagnostics = new List<RigExtremeDiagnostic>(state.Extremes.Length);
        var summaryParts = new List<string>(state.Extremes.Length + 3);

        for (int i = 0; i < state.Extremes.Length; i++)
        {
            ExtremeTracker tracker = state.Extremes[i];
            Dictionary<int, (Vector3 RotVec, Vector3 Trans)>? chosen = tracker.BestEntries is { Count: > 0 } && tracker.BestScore >= MinPrimaryExtremeAngleRad
                ? tracker.BestEntries
                : (tracker.BestFallbackEntries is { Count: > 0 } ? tracker.BestFallbackEntries : tracker.BestEntries);
            string chosenClip = ReferenceEquals(chosen, tracker.BestEntries) ? tracker.BestClipName : tracker.BestFallbackClipName;
            float chosenScoreRad = ReferenceEquals(chosen, tracker.BestEntries) ? tracker.BestScore : tracker.BestFallbackScore;

            if (chosen is null || chosen.Count == 0)
            {
                summaryParts.Add($"{tracker.Key}:none");
                continue;
            }

            var deltaList = new List<BoneDeltaEntry>(chosen.Count);
            float maxAngleDeg = 0f;
            float maxTransMm = 0f;
            var topBones = new List<string>(3);

            foreach (KeyValuePair<int, (Vector3 RotVec, Vector3 Trans)> pair in chosen.OrderBy(static kv => kv.Key))
            {
                string boneName = state.BoneNames[pair.Key];
                Vector3 trans = pair.Value.Trans;
                Quaternion rot = NormalizeZeroQuaternion(QuaternionMath.RotationVectorToQuaternion(pair.Value.RotVec));
                float deg = pair.Value.RotVec.Length() * RadiansToDegrees;
                float mm = trans.Length() * 1000f;
                if (deg > maxAngleDeg)
                {
                    maxAngleDeg = deg;
                }

                if (mm > maxTransMm)
                {
                    maxTransMm = mm;
                }

                if (topBones.Count < 3)
                {
                    topBones.Add(string.Create(CultureInfo.InvariantCulture, $"{boneName}({deg:0.1}d)"));
                }

                deltaList.Add(new BoneDeltaEntry
                {
                    BoneName = boneName,
                    Translation = [NormalizeZero(trans.X), NormalizeZero(trans.Y), NormalizeZero(trans.Z)],
                    Rotation = [rot.X, rot.Y, rot.Z, rot.W],
                });
            }

            extremes[tracker.Key] = deltaList;
            if (tracker.LegacyShape is { } legacyShape)
            {
                string legacyKey = BlendShapeNames.ToCanonicalName(legacyShape);
                entries[legacyKey] = deltaList
                    .Where(static e => DawntrailFacialBones.IsGenuineExpressionBone(e.BoneName))
                    .Select(static e => new BoneDeltaEntry
                    {
                        BoneName = e.BoneName,
                        Translation = [e.Translation[0], e.Translation[1], e.Translation[2]],
                        Rotation = [e.Rotation[0], e.Rotation[1], e.Rotation[2], e.Rotation[3]],
                    })
                    .ToList();
            }

            summaryParts.Add(string.Create(CultureInfo.InvariantCulture, $"{tracker.Key}:{chosenScoreRad * RadiansToDegrees:0.1}d({chosenClip})"));
            extremeDiagnostics.Add(new RigExtremeDiagnostic(
                tracker.Key,
                tracker.Label,
                chosenClip,
                deltaList.Count,
                maxAngleDeg,
                maxTransMm,
                topBones));
        }

        summaryParts.Add(string.Create(CultureInfo.InvariantCulture, $"coupled={coupledBoneCount}"));
        summaryParts.Add(string.Create(CultureInfo.InvariantCulture, $"anims={state.AnimationsSampled}"));
        summaryParts.Add(string.Create(CultureInfo.InvariantCulture, $"frames={state.FramesSampled}"));

        string profileId = $"auto_r{_activeActorMetadata.RaceId}_t{_activeActorMetadata.TribeId}_g{_activeActorMetadata.Gender}_h{_activeActorMetadata.HeadId}";
        string profileName = $"Posegraph Rig R{_activeActorMetadata.RaceId} T{_activeActorMetadata.TribeId} G{_activeActorMetadata.Gender} H{_activeActorMetadata.HeadId}";
        float headScale = float.IsFinite(_activeActorMetadata.HeadScale) && _activeActorMetadata.HeadScale > MinValidScale
            ? _activeActorMetadata.HeadScale
            : 1.0f;

        var faceRig = new FaceRigData
        {
            Bones = rigBones,
            Extremes = extremes,
            AnimationsSampled = state.AnimationsSampled,
            FramesSampled = state.FramesSampled,
            SkeletonPath = state.FaceSkeletonPath,
        };

        var profile = new RigPoseProfile
        {
            SchemaVersion = RigPoseProfile.CurrentSchemaVersion,
            Id = profileId,
            Name = profileName,
            RaceId = _activeActorMetadata.RaceId,
            TribeId = _activeActorMetadata.TribeId,
            Gender = _activeActorMetadata.Gender,
            HeadId = _activeActorMetadata.HeadId,
            ReferenceHeadScale = headScale,
            Source = "posegraph-rig",
            CreatedUtc = DateTimeOffset.UtcNow,
            Entries = entries,
            FaceRig = faceRig,
        };

        ProfileValidationResult validation = ProfileSerializer.Validate(profile);
        string extremesSummary = string.Join(", ", summaryParts);
        string actorSummary = string.Create(
            CultureInfo.InvariantCulture,
            $"{_activeActorName} (R{_activeActorMetadata.RaceId} T{_activeActorMetadata.TribeId} S{_activeActorMetadata.Gender} H{_activeActorMetadata.HeadId}, Scale {headScale:0.000})");

        LastDiagnostics = new RigBuildDiagnostics(
            DateTimeOffset.UtcNow,
            actorSummary,
            state.FaceSkeletonPath,
            state.AnimDir,
            state.ResidentBindingCount,
            state.NonResidentQueue.Count,
            state.AnimationsSampled,
            state.FramesSampled,
            coupledBoneCount,
            extremesSummary,
            validation.IsValid ? string.Empty : string.Join(" ", validation.Errors),
            extremeDiagnostics);

        int totalUnits = state.TotalWorkUnits;
        if (!validation.IsValid || state.AnimationsSampled == 0)
        {
            string message = !validation.IsValid
                ? "Generated Posegraph rig failed validation: " + string.Join(" ", validation.Errors)
                : "Posegraph .pap corpus scan found 0 readable animations for this character.";
            ClearActiveState();
            LastError = message;
            Status = new RigBuildStatus(
                RigBuildState.Failed,
                "Validation",
                totalUnits,
                totalUnits,
                message,
                null);
            return;
        }

        string completionMessage = string.Create(
            CultureInfo.InvariantCulture,
            $"Posegraph rig built: {boneCount} bones, {coupledBoneCount} coupled, {extremes.Count}/7 extremes from {state.AnimationsSampled} anims ({state.FramesSampled} frames).");
        ClearActiveState();
        LastError = string.Empty;
        Status = new RigBuildStatus(
            RigBuildState.Completed,
            "Completed",
            totalUnits,
            totalUnits,
            completionMessage,
            profile);

        _log.Information(
            "Completed Posegraph .pap corpus build: {Message} | Skeleton={SkeletonPath} | AnimDir={AnimDir} | Summary=[{Summary}]",
            completionMessage,
            state.FaceSkeletonPath,
            state.AnimDir,
            extremesSummary);
    }

    private List<string> DiscoverFacialPapPaths(string animDir)
    {
        var paths = new List<string>();
        if (string.IsNullOrWhiteSpace(animDir))
        {
            return paths;
        }

        try
        {
            ExcelSheet<ActionTimeline>? sheet = _dataManager.GetExcelSheet<ActionTimeline>();
            if (sheet is null)
            {
                return paths;
            }

            var seenNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (ActionTimeline row in sheet)
            {
                string key = row.Key.ExtractText().Trim();
                if (key.Length == 0
                    || (!key.Contains("facial", StringComparison.OrdinalIgnoreCase)
                        && !key.Contains("speak", StringComparison.OrdinalIgnoreCase)
                        && !key.Contains("lip", StringComparison.OrdinalIgnoreCase)))
                {
                    continue;
                }

                int slash = key.LastIndexOf('/');
                string leaf = (slash >= 0 ? key[(slash + 1)..] : key).Trim().ToLowerInvariant();
                if (leaf.Length == 0 || !seenNames.Add(leaf))
                {
                    continue;
                }

                string papPath = $"{animDir}/nonresident/{leaf}.pap";
                if (_dataManager.FileExists(papPath))
                {
                    paths.Add(papPath);
                    if (paths.Count >= MaxNonResidentPapFiles)
                    {
                        break;
                    }
                }
            }

            paths.Sort(StringComparer.OrdinalIgnoreCase);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "ActionTimeline scan for Posegraph facial .pap paths hit an error.");
        }

        return paths;
    }

    private bool TryLoadPapFileBindings(
        string papPath,
        List<nint> loadedResources,
        Dictionary<string, (nint BindingPtr, string FullName)> outputBindings,
        bool addStrippedPrefixAliases)
    {
        try
        {
            if (!_dataManager.FileExists(papPath))
            {
                return false;
            }

            Lumina.Data.FileResource? file = _dataManager.GetFile(papPath);
            if (file?.Data is null || file.Data.Length < 0x1A)
            {
                return false;
            }

            byte[] bytes = file.Data;
            if (BitConverter.ToUInt32(bytes, 0) != PapMagic)
            {
                return false;
            }

            short count = BitConverter.ToInt16(bytes, 8);
            int infoOffset = BitConverter.ToInt32(bytes, 0x0E);
            int havokStart = BitConverter.ToInt32(bytes, 0x12);
            int havokEnd = BitConverter.ToInt32(bytes, 0x16);

            if (count <= 0
                || count > MaxPapAnimationCount
                || infoOffset < 0x1A
                || infoOffset + ((long)count * 40L) > bytes.Length
                || havokStart < 0x1A
                || havokEnd <= havokStart
                || havokEnd > bytes.Length)
            {
                return false;
            }

            hkBuiltinTypeRegistry* typeRegistryInstance = hkBuiltinTypeRegistry.Instance();
            if (typeRegistryInstance == null)
            {
                return false;
            }

            var typeInfoRegistry = typeRegistryInstance->GetTypeInfoRegistry();
            var classNameRegistry = typeRegistryInstance->GetClassNameRegistry();
            if (typeInfoRegistry == null || classNameRegistry == null)
            {
                return false;
            }

            hkSerializeUtil.LoadOptions options = default;
            options.TypeInfoRegistry = typeInfoRegistry;
            options.ClassNameRegistry = classNameRegistry;
            options.Flags = new hkFlags<hkSerializeUtil.LoadOptionBits, int>
            {
                Storage = (int)hkSerializeUtil.LoadOptionBits.Default,
            };

            hkResource* resource;
            int havokLength = havokEnd - havokStart;
            fixed (byte* bufferPtr = bytes)
            {
                resource = hkSerializeUtil.LoadFromBuffer(bufferPtr + havokStart, havokLength, null, &options);
            }

            if (resource == null)
            {
                return false;
            }

            loadedResources.Add((nint)resource);
            hkRootLevelContainer* root = (hkRootLevelContainer*)resource->GetContentsPointer("hkRootLevelContainer", typeInfoRegistry);
            if (root == null)
            {
                return false;
            }

            hkaAnimationContainer* container = (hkaAnimationContainer*)root->findObjectByName("hkaAnimationContainer", null);
            if (container == null || container->Bindings.Data == null || container->Bindings.Length <= 0)
            {
                return false;
            }

            int bindingCount = container->Bindings.Length;
            for (int i = 0; i < count; i++)
            {
                int entryOffset = infoOffset + (i * 40);
                string rawName = Encoding.ASCII.GetString(bytes, entryOffset, 32).TrimEnd('\0').Trim();
                short havokIndex = BitConverter.ToInt16(bytes, entryOffset + 34);
                if (rawName.Length == 0 || (uint)havokIndex >= (uint)bindingCount)
                {
                    continue;
                }

                hkaAnimationBinding* binding = container->Bindings.Data[havokIndex].ptr;
                if (binding == null || binding->Animation.ptr == null)
                {
                    continue;
                }

                RegisterBindingAlias(outputBindings, rawName, (nint)binding, addStrippedPrefixAliases);
            }

            return outputBindings.Count > 0;
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Skipping unreadable .pap file '{PapPath}' during Posegraph rig build.", papPath);
            return false;
        }
    }

    private static bool TrySampleSingleFrameLocalPose(
        hkaSkeleton* skeleton,
        hkaAnimationBinding* binding,
        Vector3[] refT,
        Quaternion[] refQ)
    {
        int boneCount = skeleton->Bones.Length;
        int floatSlotCount = skeleton->FloatSlots.Length;
        if (!AreBindingTracksValid(binding, boneCount, floatSlotCount))
        {
            return false;
        }

        hkaAnimatedSkeleton* animated = (hkaAnimatedSkeleton*)NativeMemory.AllocZeroed((nuint)sizeof(hkaAnimatedSkeleton));
        hkaAnimationControl* control = (hkaAnimationControl*)NativeMemory.AllocZeroed((nuint)sizeof(hkaAnimationControl));
        hkQsTransformf* transforms = (hkQsTransformf*)NativeMemory.Alloc((nuint)(boneCount * sizeof(hkQsTransformf)));
        float* floats = (float*)NativeMemory.Alloc((nuint)(Math.Max(1, floatSlotCount) * sizeof(float)));

        bool controlAdded = false;
        try
        {
            animated->Ctor1(skeleton);
            control->Ctor1(binding);
            control->LocalTime = 0f;
            control->Weight = 1f;
            animated->addAnimationControl(control);
            controlAdded = true;

            for (int b = 0; b < boneCount; b++)
            {
                transforms[b] = skeleton->ReferencePose.Data[b];
            }

            animated->sampleAndCombineAnimations(transforms, floats);
            for (int b = 0; b < boneCount; b++)
            {
                LocalBoneTransform lt = ToLocalBoneTransform(transforms[b]);
                refT[b] = lt.Translation;
                refQ[b] = lt.Rotation;
            }

            return true;
        }
        finally
        {
            if (controlAdded)
            {
                animated->removeAnimationControl(control);
            }

            NativeMemory.Free(animated);
            NativeMemory.Free(control);
            NativeMemory.Free(transforms);
            NativeMemory.Free(floats);
        }
    }

    private static void SampleBindingIntoRigState(
        hkaSkeleton* skeleton,
        hkaAnimationBinding* binding,
        hkaAnimationBinding* baseNormalBinding,
        string clipName,
        PosegraphPapScanState state)
    {
        if (skeleton == null || binding == null || binding->Animation.ptr == null)
        {
            state.SkippedBindings++;
            return;
        }

        int boneCount = state.BoneNames.Length;
        int floatSlotCount = state.FloatSlotCount;
        if (skeleton->Bones.Length != boneCount
            || skeleton->ReferencePose.Length != boneCount
            || skeleton->ReferencePose.Data == null
            || !AreBindingTracksValid(binding, boneCount, floatSlotCount))
        {
            state.SkippedBindings++;
            return;
        }

        bool useAdditiveBase = binding->BlendHint.Value != hkaAnimationBinding.BlendHintEnum.Normal
            && baseNormalBinding != null
            && baseNormalBinding->Animation.ptr != null
            && AreBindingTracksValid(baseNormalBinding, boneCount, floatSlotCount);

        hkaAnimatedSkeleton* animated = (hkaAnimatedSkeleton*)NativeMemory.AllocZeroed((nuint)sizeof(hkaAnimatedSkeleton));
        hkaAnimationControl* control = (hkaAnimationControl*)NativeMemory.AllocZeroed((nuint)sizeof(hkaAnimationControl));
        hkaAnimationControl* baseControl = useAdditiveBase
            ? (hkaAnimationControl*)NativeMemory.AllocZeroed((nuint)sizeof(hkaAnimationControl))
            : null;
        hkQsTransformf* transforms = (hkQsTransformf*)NativeMemory.Alloc((nuint)(boneCount * sizeof(hkQsTransformf)));
        float* floats = (float*)NativeMemory.Alloc((nuint)(Math.Max(1, floatSlotCount) * sizeof(float)));

        bool controlAdded = false;
        bool baseControlAdded = false;
        try
        {
            animated->Ctor1(skeleton);
            if (baseControl != null)
            {
                baseControl->Ctor1(baseNormalBinding);
                baseControl->LocalTime = 0f;
                baseControl->Weight = 1f;
                animated->addAnimationControl(baseControl);
                baseControlAdded = true;
            }

            control->Ctor1(binding);
            control->Weight = 1f;
            animated->addAnimationControl(control);
            controlAdded = true;

            float rawDuration = binding->Animation.ptr->Duration;
            float duration = float.IsFinite(rawDuration) && rawDuration > 0f
                ? Math.Min(rawDuration, MaxPapDurationSeconds)
                : 0f;
            int sampleCount = duration <= 1e-4f
                ? 1
                : Math.Clamp((int)MathF.Floor(duration * PapSampleFps) + 1, 2, MaxPapSamplesPerClip);

            state.AnimationsSampled++;
            for (int f = 0; f < sampleCount; f++)
            {
                float time = sampleCount == 1
                    ? 0f
                    : (f == sampleCount - 1 ? duration : (duration * f) / (sampleCount - 1));

                for (int b = 0; b < boneCount; b++)
                {
                    transforms[b] = skeleton->ReferencePose.Data[b];
                }

                control->LocalTime = time;
                animated->sampleAndCombineAnimations(transforms, floats);
                state.FramesSampled++;

                for (int b = 0; b < boneCount; b++)
                {
                    LocalBoneTransform sample = ToLocalBoneTransform(transforms[b]);
                    Quaternion rawDelta = state.RefQInv[b] * sample.Rotation;
                    Quaternion qDelta = SanitizeQuaternion(rawDelta.X, rawDelta.Y, rawDelta.Z, rawDelta.W);
                    Vector3 rv = QuaternionMath.QuaternionToRotationVector(qDelta);
                    Vector3 dt = sample.Translation - state.RefT[b];

                    state.FrameRv[b] = rv;
                    state.FrameDt[b] = dt;

                    state.RotMin[b] = Vector3.Min(state.RotMin[b], rv);
                    state.RotMax[b] = Vector3.Max(state.RotMax[b], rv);
                    state.TransMin[b] = Vector3.Min(state.TransMin[b], dt);
                    state.TransMax[b] = Vector3.Max(state.TransMax[b], dt);

                    float absDt = MathF.Max(MathF.Abs(dt.X), MathF.Max(MathF.Abs(dt.Y), MathF.Abs(dt.Z)));
                    if (absDt > state.MaxAbsDt[b])
                    {
                        state.MaxAbsDt[b] = absDt;
                    }

                    int sOff = b * 6;
                    state.DtTDt[sOff] += (double)dt.X * dt.X;
                    state.DtTDt[sOff + 1] += (double)dt.X * dt.Y;
                    state.DtTDt[sOff + 2] += (double)dt.X * dt.Z;
                    state.DtTDt[sOff + 3] += (double)dt.Y * dt.Y;
                    state.DtTDt[sOff + 4] += (double)dt.Y * dt.Z;
                    state.DtTDt[sOff + 5] += (double)dt.Z * dt.Z;

                    int rOff = b * 9;
                    state.DtTRv[rOff] += (double)dt.X * rv.X;
                    state.DtTRv[rOff + 1] += (double)dt.X * rv.Y;
                    state.DtTRv[rOff + 2] += (double)dt.X * rv.Z;
                    state.DtTRv[rOff + 3] += (double)dt.Y * rv.X;
                    state.DtTRv[rOff + 4] += (double)dt.Y * rv.Y;
                    state.DtTRv[rOff + 5] += (double)dt.Y * rv.Z;
                    state.DtTRv[rOff + 6] += (double)dt.Z * rv.X;
                    state.DtTRv[rOff + 7] += (double)dt.Z * rv.Y;
                    state.DtTRv[rOff + 8] += (double)dt.Z * rv.Z;
                }

                for (int e = 0; e < state.Extremes.Length; e++)
                {
                    ExtremeTracker tracker = state.Extremes[e];
                    if (tracker.DriverBoneIndex < 0)
                    {
                        continue;
                    }

                    Vector3 driverRv = state.FrameRv[tracker.DriverBoneIndex];
                    float signedVal = tracker.Axis switch
                    {
                        0 => driverRv.X * tracker.Sign,
                        1 => driverRv.Y * tracker.Sign,
                        _ => driverRv.Z * tracker.Sign,
                    };

                    if (signedVal > tracker.BestScore)
                    {
                        tracker.BestScore = signedVal;
                        tracker.BestClipName = clipName;
                        tracker.BestEntries = CaptureExtremeGroupEntries(state, tracker.BoneFilter);
                    }

                    if (tracker.AllowMagnitudeFallback)
                    {
                        float mag = driverRv.Length();
                        if (mag > tracker.BestFallbackScore)
                        {
                            tracker.BestFallbackScore = mag;
                            tracker.BestFallbackClipName = clipName;
                            tracker.BestFallbackEntries = CaptureExtremeGroupEntries(state, tracker.BoneFilter);
                        }
                    }
                }
            }
        }
        finally
        {
            if (controlAdded)
            {
                animated->removeAnimationControl(control);
            }

            if (baseControlAdded && baseControl != null)
            {
                animated->removeAnimationControl(baseControl);
            }

            NativeMemory.Free(animated);
            NativeMemory.Free(control);
            if (baseControl != null)
            {
                NativeMemory.Free(baseControl);
            }

            NativeMemory.Free(transforms);
            NativeMemory.Free(floats);
        }
    }

    private static Dictionary<int, (Vector3 RotVec, Vector3 Trans)> CaptureExtremeGroupEntries(
        PosegraphPapScanState state,
        Func<string, bool> filter)
    {
        var map = new Dictionary<int, (Vector3 RotVec, Vector3 Trans)>();
        for (int b = 0; b < state.BoneNames.Length; b++)
        {
            if (!filter(state.BoneNames[b]))
            {
                continue;
            }

            Vector3 rv = state.FrameRv[b];
            Vector3 dt = state.FrameDt[b];
            if (rv.LengthSquared() > 1e-10f || dt.LengthSquared() > 1e-12f)
            {
                map[b] = (rv, dt);
            }
        }

        return map;
    }

    private static ExtremeTracker[] CreateExtremeTrackers(Dictionary<string, int> boneIndexByName)
    {
        static bool IsLidSide(string name, string suffix)
        {
            return name.StartsWith("j_f_mab", StringComparison.OrdinalIgnoreCase)
                && name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                && DawntrailFacialBones.IsGenuineExpressionBone(name);
        }

        static bool IsLowerLidSide(string name, string suffix)
        {
            return name.StartsWith("j_f_mabdn", StringComparison.OrdinalIgnoreCase)
                && name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                && DawntrailFacialBones.IsGenuineExpressionBone(name);
        }

        static bool IsJaw(string name)
        {
            return string.Equals(name, JawBoneName, StringComparison.OrdinalIgnoreCase);
        }

        int Find(string boneName) => boneIndexByName.TryGetValue(boneName, out int idx) ? idx : -1;

        return
        [
            new ExtremeTracker("close_l", "Eye Close (L)", Find("j_f_mabup_01_l"), 2, -1f, true, BlendShapeId.EyeBlinkLeft, n => IsLidSide(n, "_l")),
            new ExtremeTracker("close_r", "Eye Close (R)", Find("j_f_mabup_01_r"), 2, -1f, true, BlendShapeId.EyeBlinkRight, n => IsLidSide(n, "_r")),
            new ExtremeTracker("wide_l", "Eye Wide (L)", Find("j_f_mabup_01_l"), 2, 1f, false, BlendShapeId.EyeWideLeft, n => IsLidSide(n, "_l")),
            new ExtremeTracker("wide_r", "Eye Wide (R)", Find("j_f_mabup_01_r"), 2, 1f, false, BlendShapeId.EyeWideRight, n => IsLidSide(n, "_r")),
            new ExtremeTracker("squint_l", "Squint (L)", Find("j_f_mabdn_01_l"), 0, -1f, false, BlendShapeId.EyeSquintLeft, n => IsLowerLidSide(n, "_l")),
            new ExtremeTracker("squint_r", "Squint (R)", Find("j_f_mabdn_01_r"), 0, -1f, false, BlendShapeId.EyeSquintRight, n => IsLowerLidSide(n, "_r")),
            new ExtremeTracker("jaw", "Jaw Open", Find(JawBoneName), 2, -1f, true, BlendShapeId.JawOpen, IsJaw),
        ];
    }

    private static void IndexResidentHandleBindings(
        PartialAnimationPackResourceHandle* handle,
        Dictionary<string, (nint BindingPtr, string FullName)> outputBindings)
    {
        hkaAnimationContainer* container = handle->HavokAnimationContainer;
        if (container == null || container->Bindings.Data == null || container->Bindings.Length <= 0)
        {
            return;
        }

        int bindingCount = container->Bindings.Length;
        Span<PartialAnimationPackResourceHandle.Animation> anims = handle->Animations;
        for (int i = 0; i < anims.Length; i++)
        {
            string? rawName = anims[i].NameString?.Trim();
            ushort havokIndex = anims[i].HavokIndex;
            if (string.IsNullOrEmpty(rawName) || havokIndex >= (uint)bindingCount)
            {
                continue;
            }

            hkaAnimationBinding* binding = container->Bindings.Data[havokIndex].ptr;
            if (binding == null || binding->Animation.ptr == null)
            {
                continue;
            }

            RegisterBindingAlias(outputBindings, rawName, (nint)binding, addStrippedPrefixAliases: true);
        }
    }

    private static void RegisterBindingAlias(
        Dictionary<string, (nint BindingPtr, string FullName)> target,
        string rawName,
        nint bindingPtr,
        bool addStrippedPrefixAliases)
    {
        string lower = rawName.ToLowerInvariant();
        target.TryAdd(lower, (bindingPtr, rawName));

        if (addStrippedPrefixAliases && lower.StartsWith("cfxf_", StringComparison.Ordinal) && lower.Length > 5)
        {
            target.TryAdd(lower[5..], (bindingPtr, rawName));
        }
    }

    private static bool AreBindingTracksValid(hkaAnimationBinding* binding, int boneCount, int floatSlotCount)
    {
        if (binding == null || binding->Animation.ptr == null)
        {
            return false;
        }

        int transformTracks = binding->TransformTrackToBoneIndices.Length;
        if (transformTracks > 0 && binding->TransformTrackToBoneIndices.Data == null)
        {
            return false;
        }

        for (int i = 0; i < transformTracks; i++)
        {
            if ((uint)binding->TransformTrackToBoneIndices.Data[i] >= (uint)boneCount)
            {
                return false;
            }
        }

        int floatTracks = binding->FloatTrackToFloatSlotIndices.Length;
        if (floatTracks > 0 && binding->FloatTrackToFloatSlotIndices.Data == null)
        {
            return false;
        }

        for (int i = 0; i < floatTracks; i++)
        {
            if ((uint)binding->FloatTrackToFloatSlotIndices.Data[i] >= (uint)floatSlotCount)
            {
                return false;
            }
        }

        return true;
    }

    private static void ReleaseLoadedResources(List<nint> loadedResources)
    {
        for (int i = 0; i < loadedResources.Count; i++)
        {
            hkResource* resource = (hkResource*)loadedResources[i];
            if (resource != null)
            {
                resource->RemoveReference();
            }
        }

        loadedResources.Clear();
    }

    private static bool TryFindBestFaceSkeleton(
        Skeleton* skeleton,
        out int bestPartialIndex,
        out hkaSkeleton* bestSkeleton,
        out string bestSkeletonPath)
    {
        bestPartialIndex = -1;
        bestSkeleton = null;
        bestSkeletonPath = string.Empty;
        int bestScore = 0;

        for (int p = 0; p < skeleton->PartialSkeletonCount; p++)
        {
            PartialSkeleton* partial = &skeleton->PartialSkeletons[p];
            hkaPose* pose = partial->GetHavokPose(0);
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

            string[] names = ReadBoneNames(hkaSkel, boneCount);
            int genuineCount = 0;
            bool hasJaw = false;
            for (int i = 0; i < names.Length; i++)
            {
                if (DawntrailFacialBones.IsGenuineExpressionBone(names[i]))
                {
                    genuineCount++;
                    if (string.Equals(names[i], JawBoneName, StringComparison.OrdinalIgnoreCase))
                    {
                        hasJaw = true;
                    }
                }
            }

            int score = genuineCount + (hasJaw ? 1000 : 0);
            if (genuineCount > 0 && score > bestScore)
            {
                bestScore = score;
                bestPartialIndex = p;
                bestSkeleton = hkaSkel;
                bestSkeletonPath = partial->SkeletonResourceHandle != null
                    ? ReadStdString(&partial->SkeletonResourceHandle->FileName).Replace('\\', '/')
                    : string.Empty;
            }
        }

        return bestSkeleton != null;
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

    private static string ReadStdString(FFXIVClientStructs.STD.StdString* stdString)
    {
        if (stdString == null || stdString->Length == 0 || stdString->Length > 512)
        {
            return string.Empty;
        }

        return Encoding.UTF8.GetString(stdString->AsSpan()).Trim();
    }

    private static string ExtractAnimDirectoryFromResidentPath(string residentPath)
    {
        if (string.IsNullOrWhiteSpace(residentPath))
        {
            return string.Empty;
        }

        string normalized = residentPath.Trim().Replace('\\', '/');
        int idx = normalized.IndexOf("/resident/", StringComparison.OrdinalIgnoreCase);
        if (idx > 0)
        {
            return normalized[..idx];
        }

        int lastSlash = normalized.LastIndexOf('/');
        return lastSlash > 0 ? normalized[..lastSlash] : string.Empty;
    }

    private static string DeriveAnimDirectoryFromSkeletonPath(string skeletonPath)
    {
        if (string.IsNullOrWhiteSpace(skeletonPath))
        {
            return string.Empty;
        }

        string normalized = skeletonPath.Trim().Replace('\\', '/');
        int idx = normalized.IndexOf("/skeleton/face/", StringComparison.OrdinalIgnoreCase);
        if (idx <= 0)
        {
            return string.Empty;
        }

        string replaced = normalized[..idx] + "/animation/" + normalized[(idx + "/skeleton/face/".Length)..];
        int lastSlash = replaced.LastIndexOf('/');
        return lastSlash > 0 ? replaced[..lastSlash] : string.Empty;
    }

    private static LocalBoneTransform ToLocalBoneTransform(hkQsTransformf t)
    {
        Vector3 translation = SanitizeVector3(t.Translation.X, t.Translation.Y, t.Translation.Z, Vector3.Zero);
        Quaternion rotation = SanitizeQuaternion(t.Rotation.X, t.Rotation.Y, t.Rotation.Z, t.Rotation.W);
        return new LocalBoneTransform(translation, rotation);
    }

    private bool IsMatchingActor(ResolvedGposeActor? actor)
    {
        return actor is not null
            && actor.Address != nint.Zero
            && actor.Address == _activeActorAddress
            && actor.EntityId == _activeActorEntityId;
    }

    private void FailBuild(string message)
    {
        LastError = message;
        Status = new RigBuildStatus(
            RigBuildState.Failed,
            string.Empty,
            0,
            0,
            message,
            null);
    }

    private void ClearActiveState()
    {
        _activeActorAddress = nint.Zero;
        _activeActorEntityId = 0;
        _activeActorMetadata = ActorFaceMetadata.Default;
        _activeActorName = string.Empty;
        _papScan = null;
    }

    private static Vector3 SanitizeVector3(float x, float y, float z, Vector3 fallback)
    {
        return float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z)
            ? new Vector3(x, y, z)
            : fallback;
    }

    private static Quaternion SanitizeQuaternion(float x, float y, float z, float w)
    {
        if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z) || !float.IsFinite(w))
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

    private readonly record struct LocalBoneTransform(Vector3 Translation, Quaternion Rotation);

    private sealed class ExtremeTracker(
        string key,
        string label,
        int driverBoneIndex,
        int axis,
        float sign,
        bool allowMagnitudeFallback,
        BlendShapeId? legacyShape,
        Func<string, bool> boneFilter)
    {
        public string Key { get; } = key;
        public string Label { get; } = label;
        public int DriverBoneIndex { get; } = driverBoneIndex;
        public int Axis { get; } = axis;
        public float Sign { get; } = sign;
        public bool AllowMagnitudeFallback { get; } = allowMagnitudeFallback;
        public BlendShapeId? LegacyShape { get; } = legacyShape;
        public Func<string, bool> BoneFilter { get; } = boneFilter;
        public float BestScore { get; set; }
        public string BestClipName { get; set; } = string.Empty;
        public Dictionary<int, (Vector3 RotVec, Vector3 Trans)>? BestEntries { get; set; }
        public float BestFallbackScore { get; set; }
        public string BestFallbackClipName { get; set; } = string.Empty;
        public Dictionary<int, (Vector3 RotVec, Vector3 Trans)>? BestFallbackEntries { get; set; }
    }

    private sealed class PosegraphPapScanState
    {
        public PosegraphPapScanState(
            string animDir,
            string faceSkeletonPath,
            string[] boneNames,
            short[] parentIndices,
            int floatSlotCount,
            Vector3[] refT,
            Quaternion[] refQ,
            Quaternion[] refQInv,
            ExtremeTracker[] extremes,
            List<string> nonResidentQueue,
            int residentBindingCount)
        {
            AnimDir = animDir;
            FaceSkeletonPath = faceSkeletonPath;
            BoneNames = boneNames;
            ParentIndices = parentIndices;
            FloatSlotCount = floatSlotCount;
            RefT = refT;
            RefQ = refQ;
            RefQInv = refQInv;
            Extremes = extremes;
            NonResidentQueue = nonResidentQueue;
            ResidentBindingCount = residentBindingCount;

            int n = boneNames.Length;
            RotMin = new Vector3[n];
            RotMax = new Vector3[n];
            TransMin = new Vector3[n];
            TransMax = new Vector3[n];
            DtTDt = new double[n * 6];
            DtTRv = new double[n * 9];
            MaxAbsDt = new float[n];
            FrameRv = new Vector3[n];
            FrameDt = new Vector3[n];
        }

        public string AnimDir { get; }
        public string FaceSkeletonPath { get; }
        public string[] BoneNames { get; }
        public short[] ParentIndices { get; }
        public int FloatSlotCount { get; }
        public Vector3[] RefT { get; }
        public Quaternion[] RefQ { get; }
        public Quaternion[] RefQInv { get; }
        public ExtremeTracker[] Extremes { get; }
        public List<string> NonResidentQueue { get; }
        public int ResidentBindingCount { get; }
        public int TotalWorkUnits => 1 + NonResidentQueue.Count;
        public int NextQueueIndex { get; set; }
        public int AnimationsSampled { get; set; }
        public int FramesSampled { get; set; }
        public int SkippedBindings { get; set; }
        public Vector3[] RotMin { get; }
        public Vector3[] RotMax { get; }
        public Vector3[] TransMin { get; }
        public Vector3[] TransMax { get; }
        public double[] DtTDt { get; }
        public double[] DtTRv { get; }
        public float[] MaxAbsDt { get; }
        public Vector3[] FrameRv { get; }
        public Vector3[] FrameDt { get; }
    }
}
