using System.Numerics;
using Dalamud.Hooking;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game.Event;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using FFXIVClientStructs.Havok.Animation.Rig;
using FFXIVClientStructs.Havok.Common.Base.Container.Array;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Hooks <see cref="Skeleton.FinishAnimation"/> and Brio-verified <c>UpdateBonePhysics</c> to apply
/// facial expression deltas and head/eye rotations after IK and physics evaluate.
/// Drives both the active GPose/Brio actor and the offscreen CharaView Stream Rig through the single
/// <see cref="WriteFaceDeltas"/> pose writer.
/// Raw pointer access is quarantined to this file alongside PosegraphRigBuilder, CharaViewRigService,
/// and MediaFoundationCamera.
/// </summary>
public sealed unsafe class PoseHookService : IDisposable
{
    private const string UpdateBonePhysicsSignature =
        "48 89 5C 24 ?? 48 89 6C 24 ?? 48 89 74 24 ?? 57 41 54 41 56 48 83 EC ?? 48 8B 59 ?? 45 33 E4";

    private const string JawBoneName = "j_f_ago";
    private const string HeadBoneName = "j_kao";
    private const string NeckBoneName = "j_kubi";
    private const string LeftEyeBoneName = "j_f_eye_l";
    private const string RightEyeBoneName = "j_f_eye_r";
    private const float NeckHeadSplitWeight = 0.25f;
    private const float HeadSplitWeight = 0.75f;

    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const int MaxCachedSkeletons = 16;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float NonIdentityVectorLengthSquared = 1e-8f;

    private static readonly ActivePoseSnapshot EmptySnapshot = new(
        [],
        Quaternion.Identity,
        Quaternion.Identity,
        Quaternion.Identity);

    private readonly IGameInteropProvider _gameInteropProvider;
    private readonly IPluginLog _log;
    private readonly Lock _cacheLock = new();
    private readonly Dictionary<SkeletonCacheKey, SkeletonCacheEntry> _skeletonCache = new(MaxCachedSkeletons);
    private readonly List<BoneDelta> _scratchDeltas = [];

    private Hook<FinishAnimationDelegate>? _finishAnimationHook;
    private Hook<UpdateBonePhysicsDelegate>? _updateBonePhysicsHook;
    private ActivePoseSnapshot _activeSnapshot = EmptySnapshot;
    private nint _gposeCharacterBaseAddress;
    private nint _streamRigCharacterBaseAddress;
    private nint _frameGposeSkeleton;
    private bool _isEnabled = true;
    private bool _jawOnlyTestMode;
    private bool _isGPosing;
    private bool _suspendForBootstrap;
    private bool _isGposeLookAtCameraActive;
    private int _isPoseLocked;
    private int _lastAppliedBoneCount;
    private int _loggedHookError;
    private int _disposed;

    private delegate void FinishAnimationDelegate(Skeleton* thisPtr, float deltaTime);

    private delegate nint UpdateBonePhysicsDelegate(nint a1);

    public PoseHookService(IGameInteropProvider gameInteropProvider, ISigScanner sigScanner, IPluginLog log)
    {
        ArgumentNullException.ThrowIfNull(gameInteropProvider);
        ArgumentNullException.ThrowIfNull(sigScanner);
        ArgumentNullException.ThrowIfNull(log);

        _gameInteropProvider = gameInteropProvider;
        _log = log;

        TryInitializeFinishAnimationHook();
        TryInitializeUpdateBonePhysicsHook(sigScanner);

        IsHookInitialized = _finishAnimationHook is not null || _updateBonePhysicsHook is not null;
        if (_updateBonePhysicsHook is not null)
        {
            ActiveHookStage = "UpdateBonePhysics";
        }
        else if (_finishAnimationHook is not null)
        {
            ActiveHookStage = "FinishAnimation (fallback)";
        }
        else
        {
            ActiveHookStage = "Unavailable";
        }
    }

    public bool IsHookInitialized { get; }

    public string ActiveHookStage { get; }

    public string HookError { get; private set; } = string.Empty;

    public bool IsEnabled
    {
        get => Volatile.Read(ref _isEnabled);
        set
        {
            Volatile.Write(ref _isEnabled, value);
            if (!value)
            {
                Volatile.Write(ref _frameGposeSkeleton, nint.Zero);
                Volatile.Write(ref _lastAppliedBoneCount, 0);
            }
        }
    }

    public bool JawOnlyTestMode
    {
        get => Volatile.Read(ref _jawOnlyTestMode);
        set => Volatile.Write(ref _jawOnlyTestMode, value);
    }

    public bool IsPoseLocked => Volatile.Read(ref _isPoseLocked) != 0;

    public bool IsGposeLookAtCameraActive => Volatile.Read(ref _isGposeLookAtCameraActive);

    public int LastAppliedBoneCount => Volatile.Read(ref _lastAppliedBoneCount);

    public void UpdateFrameState(
        bool isGPosing,
        ResolvedGposeActor? targetActor,
        IReadOnlyList<BoneDelta> liveDeltas,
        Quaternion headRotation,
        Quaternion leftEyeRotation,
        Quaternion rightEyeRotation,
        bool suspendForBootstrap,
        nint streamRigCharacterBaseAddress = 0)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        Volatile.Write(ref _isGPosing, isGPosing);
        Volatile.Write(ref _suspendForBootstrap, suspendForBootstrap);

        nint previousGposeTarget = Volatile.Read(ref _gposeCharacterBaseAddress);
        nint gposeCharacterBase = isGPosing && !suspendForBootstrap
            ? ResolveCharacterBaseAddress(targetActor)
            : nint.Zero;
        Volatile.Write(ref _gposeCharacterBaseAddress, gposeCharacterBase);
        Volatile.Write(ref _streamRigCharacterBaseAddress, streamRigCharacterBaseAddress);

        bool lookAtActive = isGPosing && ReadGposeLookAtCameraActive();
        Volatile.Write(ref _isGposeLookAtCameraActive, lookAtActive);

        bool hasAnyTarget = gposeCharacterBase != nint.Zero || streamRigCharacterBaseAddress != nint.Zero;
        if (!hasAnyTarget || !Volatile.Read(ref _isEnabled))
        {
            Volatile.Write(ref _frameGposeSkeleton, nint.Zero);
            Volatile.Write(ref _lastAppliedBoneCount, 0);
        }
        else if (gposeCharacterBase != previousGposeTarget)
        {
            Volatile.Write(ref _frameGposeSkeleton, nint.Zero);
        }

        if (IsPoseLocked)
        {
            return;
        }

        _scratchDeltas.Clear();

        Quaternion modelHead = Quaternion.Identity;
        Quaternion modelLeftEye = Quaternion.Identity;
        Quaternion modelRightEye = Quaternion.Identity;

        if (JawOnlyTestMode)
        {
            if (liveDeltas is not null)
            {
                for (int i = 0; i < liveDeltas.Count; i++)
                {
                    BoneDelta raw = liveDeltas[i];
                    if (string.Equals(raw.BoneName, JawBoneName, StringComparison.OrdinalIgnoreCase))
                    {
                        _scratchDeltas.Add(SanitizeDelta(raw));
                    }
                }
            }
        }
        else
        {
            if (liveDeltas is not null)
            {
                for (int i = 0; i < liveDeltas.Count; i++)
                {
                    BoneDelta raw = liveDeltas[i];
                    // Strictly quarantine profile deltas to genuine Dawntrail facial bones so old/corrupt
                    // profiles can never drive j_kao, j_kubi, j_ago, hair, or body bones.
                    if (DawntrailFacialBones.IsGenuineExpressionBone(raw.BoneName))
                    {
                        _scratchDeltas.Add(SanitizeDelta(raw));
                    }
                }
            }

            modelHead = SanitizeQuaternion(headRotation);
            modelLeftEye = SanitizeQuaternion(leftEyeRotation);
            modelRightEye = SanitizeQuaternion(rightEyeRotation);
        }

        BoneDelta[] localDeltas = _scratchDeltas.Count == 0 ? [] : _scratchDeltas.ToArray();
        Volatile.Write(ref _activeSnapshot, new ActivePoseSnapshot(localDeltas, modelHead, modelLeftEye, modelRightEye));
    }

    public void SetPoseLocked(bool locked)
    {
        Volatile.Write(ref _isPoseLocked, locked ? 1 : 0);
    }

    public bool TogglePoseLock()
    {
        while (true)
        {
            int current = Volatile.Read(ref _isPoseLocked);
            int next = current == 0 ? 1 : 0;
            if (Interlocked.CompareExchange(ref _isPoseLocked, next, current) == current)
            {
                return next != 0;
            }
        }
    }

    public IReadOnlyList<BoneDelta> GetActiveDeltasSnapshot()
    {
        return Volatile.Read(ref _activeSnapshot).LocalDeltas;
    }

    public void WriteFaceDeltas(hkaPose* targetPose, ReadOnlySpan<BoneDelta> deltas)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        int appliedCount = WriteFaceDeltasInternal(targetPose, deltas);
        Volatile.Write(ref _lastAppliedBoneCount, appliedCount);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        Volatile.Write(ref _isEnabled, false);
        Volatile.Write(ref _isGPosing, false);
        Volatile.Write(ref _suspendForBootstrap, false);
        Volatile.Write(ref _gposeCharacterBaseAddress, nint.Zero);
        Volatile.Write(ref _streamRigCharacterBaseAddress, nint.Zero);
        Volatile.Write(ref _frameGposeSkeleton, nint.Zero);
        Volatile.Write(ref _isGposeLookAtCameraActive, false);
        Volatile.Write(ref _lastAppliedBoneCount, 0);
        Volatile.Write(ref _activeSnapshot, EmptySnapshot);

        DisposeHook(ref _updateBonePhysicsHook, "UpdateBonePhysics");
        DisposeHook(ref _finishAnimationHook, "Skeleton.FinishAnimation");

        lock (_cacheLock)
        {
            _skeletonCache.Clear();
        }
    }

    private void TryInitializeFinishAnimationHook()
    {
        try
        {
            nint address = Skeleton.Addresses.FinishAnimation.Value;
            if (address == nint.Zero)
            {
                HookError = "Skeleton.FinishAnimation address resolved to zero.";
                _log.Warning("{Message}", HookError);
                return;
            }

            _finishAnimationHook = _gameInteropProvider.HookFromAddress<FinishAnimationDelegate>(address, OnFinishAnimation);
            _finishAnimationHook.Enable();
            _log.Information("Initialized Skeleton.FinishAnimation hook at 0x{Address:X}.", address);
        }
        catch (Exception ex)
        {
            DisposeHook(ref _finishAnimationHook, "Skeleton.FinishAnimation");
            HookError = $"Failed to initialize Skeleton.FinishAnimation hook: {ex.Message}";
            _log.Error(ex, "Failed to initialize Skeleton.FinishAnimation hook.");
        }
    }

    private void TryInitializeUpdateBonePhysicsHook(ISigScanner sigScanner)
    {
        try
        {
            if (!sigScanner.TryScanText(UpdateBonePhysicsSignature, out nint address) || address == nint.Zero)
            {
                _log.Warning("UpdateBonePhysics signature was not found; falling back to Skeleton.FinishAnimation.");
                return;
            }

            _updateBonePhysicsHook = _gameInteropProvider.HookFromAddress<UpdateBonePhysicsDelegate>(address, OnUpdateBonePhysics);
            _updateBonePhysicsHook.Enable();
            HookError = string.Empty;
            _log.Information("Initialized UpdateBonePhysics hook at 0x{Address:X}.", address);
        }
        catch (Exception ex)
        {
            DisposeHook(ref _updateBonePhysicsHook, "UpdateBonePhysics");
            _log.Warning(ex, "Failed to initialize UpdateBonePhysics hook; falling back to Skeleton.FinishAnimation.");
        }
    }

    private void DisposeHook<T>(ref Hook<T>? hookField, string label) where T : Delegate
    {
        Hook<T>? hook = Interlocked.Exchange(ref hookField, null);
        if (hook is null)
        {
            return;
        }

        try
        {
            hook.Disable();
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to disable {HookLabel} hook during dispose.", label);
        }

        try
        {
            hook.Dispose();
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to dispose {HookLabel} hook during dispose.", label);
        }
    }

    private void OnFinishAnimation(Skeleton* skeleton, float deltaTime)
    {
        Hook<FinishAnimationDelegate>? hook = Volatile.Read(ref _finishAnimationHook);
        FinishAnimationDelegate? original = hook?.Original;
        original?.Invoke(skeleton, deltaTime);

        try
        {
            TargetMatchKind match = MatchTarget(skeleton);
            if (match == TargetMatchKind.None)
            {
                return;
            }

            if (match == TargetMatchKind.StreamRig)
            {
                // Apply immediately so CharaView's offscreen render pass sees the updated pose on the same frame.
                ApplyPoseToSkeleton(skeleton);
                return;
            }

            if (Volatile.Read(ref _updateBonePhysicsHook) is not null)
            {
                // Hand off the verified GPose skeleton to the post-IK/post-physics UpdateBonePhysics hook.
                Volatile.Write(ref _frameGposeSkeleton, (nint)skeleton);
            }
            else
            {
                ApplyPoseToSkeleton(skeleton);
            }
        }
        catch (Exception ex)
        {
            LogHookExceptionOnce(ex, "Skeleton.FinishAnimation");
        }
    }

    private nint OnUpdateBonePhysics(nint a1)
    {
        Hook<UpdateBonePhysicsDelegate>? hook = Volatile.Read(ref _updateBonePhysicsHook);
        UpdateBonePhysicsDelegate? original = hook?.Original;
        nint result = original is not null ? original(a1) : nint.Zero;

        try
        {
            nint skeletonPtr = Interlocked.Exchange(ref _frameGposeSkeleton, nint.Zero);
            if (skeletonPtr == nint.Zero)
            {
                return result;
            }

            Skeleton* skeleton = (Skeleton*)skeletonPtr;
            if (MatchTarget(skeleton) != TargetMatchKind.GposeActor)
            {
                return result;
            }

            ApplyPoseToSkeleton(skeleton);
        }
        catch (Exception ex)
        {
            LogHookExceptionOnce(ex, "UpdateBonePhysics");
        }

        return result;
    }

    private TargetMatchKind MatchTarget(Skeleton* skeleton)
    {
        if (Volatile.Read(ref _disposed) != 0
            || !Volatile.Read(ref _isEnabled)
            || skeleton == null)
        {
            return TargetMatchKind.None;
        }

        nint owner = (nint)skeleton->Owner;
        if (owner == nint.Zero)
        {
            return TargetMatchKind.None;
        }

        nint streamRigTarget = Volatile.Read(ref _streamRigCharacterBaseAddress);
        if (streamRigTarget != nint.Zero && owner == streamRigTarget)
        {
            return TargetMatchKind.StreamRig;
        }

        if (Volatile.Read(ref _isGPosing) && !Volatile.Read(ref _suspendForBootstrap))
        {
            nint gposeTarget = Volatile.Read(ref _gposeCharacterBaseAddress);
            if (gposeTarget != nint.Zero && owner == gposeTarget)
            {
                return TargetMatchKind.GposeActor;
            }
        }

        return TargetMatchKind.None;
    }

    private void ApplyPoseToSkeleton(Skeleton* skeleton)
    {
        ActivePoseSnapshot snapshot = Volatile.Read(ref _activeSnapshot);
        bool hasHead = IsNonIdentity(snapshot.HeadRotationModelSpace);
        bool hasLeftEye = IsNonIdentity(snapshot.LeftEyeRotationModelSpace);
        bool hasRightEye = IsNonIdentity(snapshot.RightEyeRotationModelSpace);

        if (snapshot.LocalDeltas.Length == 0 && !hasHead && !hasLeftEye && !hasRightEye)
        {
            Volatile.Write(ref _lastAppliedBoneCount, 0);
            return;
        }

        ushort partialCount = skeleton->PartialSkeletonCount;
        if (skeleton->PartialSkeletons == null || partialCount == 0 || partialCount > MaxPartialSkeletons)
        {
            Volatile.Write(ref _lastAppliedBoneCount, 0);
            return;
        }

        int totalApplied = 0;
        bool headAppliedOnRoot = false;
        int headBoneIndexInRoot = -1;
        int neckBoneIndexInRoot = -1;
        SkeletonCacheEntry? rootCache = null;
        hkArray<hkQsTransformf>* rootModelPose = null;

        hkaPose* rootPose = skeleton->PartialSkeletons[0].GetHavokPose(0);
        if (rootPose != null && rootPose->Skeleton != null)
        {
            rootCache = GetOrBuildSkeletonCache(rootPose->Skeleton);
            if (rootCache is not null)
            {
                if (rootCache.BoneIndexByName.TryGetValue(HeadBoneName, out int foundHead))
                {
                    headBoneIndexInRoot = foundHead;
                }

                if (rootCache.BoneIndexByName.TryGetValue(NeckBoneName, out int foundNeck))
                {
                    neckBoneIndexInRoot = foundNeck;
                }

                if (hasHead && headBoneIndexInRoot >= 0)
                {
                    headAppliedOnRoot = ApplyHeadAndNeckRotations(
                        rootPose,
                        rootCache,
                        neckBoneIndexInRoot,
                        headBoneIndexInRoot,
                        snapshot.HeadRotationModelSpace);
                    if (headAppliedOnRoot)
                    {
                        totalApplied += neckBoneIndexInRoot >= 0 ? 2 : 1;
                    }
                }
            }

            if (snapshot.LocalDeltas.Length > 0)
            {
                totalApplied += WriteFaceDeltasInternal(rootPose, snapshot.LocalDeltas);
            }

            if ((hasLeftEye || hasRightEye) && rootCache is not null)
            {
                totalApplied += ApplyEyeRotationsOnPose(
                    rootPose,
                    rootCache,
                    snapshot.LeftEyeRotationModelSpace,
                    snapshot.RightEyeRotationModelSpace,
                    Quaternion.Identity);
            }

            if (headAppliedOnRoot)
            {
                rootModelPose = rootPose->ModelInSync != 0
                    ? &rootPose->ModelPose
                    : rootPose->GetSyncedPoseModelSpace();
                if (rootModelPose == null
                    || rootModelPose->Data == null
                    || rootModelPose->Length <= 0
                    || rootModelPose->Length > MaxBonesPerPartialSkeleton)
                {
                    rootModelPose = null;
                }
            }
        }

        for (int i = 1; i < partialCount; i++)
        {
            PartialSkeleton* partial = &skeleton->PartialSkeletons[i];
            hkaPose* pose = partial->GetHavokPose(0);
            if (pose == null || pose->Skeleton == null)
            {
                continue;
            }

            SkeletonCacheEntry? childCache = GetOrBuildSkeletonCache(pose->Skeleton);
            Quaternion eyeParentOffset = Quaternion.Identity;

            if (headAppliedOnRoot && rootCache is not null && rootModelPose != null && childCache is not null)
            {
                bool reparented = TryReparentChildPartialToRoot(
                    partial,
                    pose,
                    childCache,
                    rootCache,
                    rootModelPose,
                    headBoneIndexInRoot,
                    neckBoneIndexInRoot,
                    out eyeParentOffset);

                if (reparented)
                {
                    pose->SyncModelSpace();
                    if (hkaPose.Addresses.SyncLocalSpace.Value != nint.Zero)
                    {
                        pose->SyncLocalSpace();
                    }
                }
            }

            if (!headAppliedOnRoot && hasHead && childCache is not null)
            {
                int childHeadIdx = childCache.BoneIndexByName.TryGetValue(HeadBoneName, out int fh) ? fh : -1;
                int childNeckIdx = childCache.BoneIndexByName.TryGetValue(NeckBoneName, out int fn) ? fn : -1;
                if (childHeadIdx >= 0
                    && ApplyHeadAndNeckRotations(pose, childCache, childNeckIdx, childHeadIdx, snapshot.HeadRotationModelSpace))
                {
                    totalApplied += childNeckIdx >= 0 ? 2 : 1;
                }
            }

            if (snapshot.LocalDeltas.Length > 0)
            {
                totalApplied += WriteFaceDeltasInternal(pose, snapshot.LocalDeltas);
            }

            if ((hasLeftEye || hasRightEye) && childCache is not null)
            {
                totalApplied += ApplyEyeRotationsOnPose(
                    pose,
                    childCache,
                    snapshot.LeftEyeRotationModelSpace,
                    snapshot.RightEyeRotationModelSpace,
                    eyeParentOffset);
            }
        }

        Volatile.Write(ref _lastAppliedBoneCount, totalApplied);
    }

    private static bool ApplyHeadAndNeckRotations(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        int neckIndex,
        int headIndex,
        Quaternion headDelta)
    {
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return false;
        }

        bool applied = false;
        if (neckIndex >= 0 && (uint)neckIndex < (uint)cache.RestModelRotations.Length)
        {
            Quaternion neckPart = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, headDelta, NeckHeadSplitWeight));
            Quaternion headPart = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, headDelta, HeadSplitWeight));

            applied |= ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[neckIndex], neckIndex, neckPart);
            applied |= ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[headIndex], headIndex, headPart);
        }
        else if ((uint)headIndex < (uint)cache.RestModelRotations.Length)
        {
            applied |= ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[headIndex], headIndex, headDelta);
        }

        if (applied)
        {
            pose->SyncModelSpace();
        }

        return applied;
    }

    private static int ApplyEyeRotationsOnPose(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        Quaternion leftEyeDelta,
        Quaternion rightEyeDelta,
        Quaternion eyeParentOffset)
    {
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return 0;
        }

        int applied = 0;
        if (IsNonIdentity(leftEyeDelta)
            && cache.BoneIndexByName.TryGetValue(LeftEyeBoneName, out int leftIdx)
            && (uint)leftIdx < (uint)cache.RestModelRotations.Length)
        {
            Quaternion qRestEye = SanitizeQuaternion(eyeParentOffset * cache.RestModelRotations[leftIdx]);
            if (ApplyHeadAlignedModelRotation(pose, qRestEye, leftIdx, leftEyeDelta))
            {
                applied++;
            }
        }

        if (IsNonIdentity(rightEyeDelta)
            && cache.BoneIndexByName.TryGetValue(RightEyeBoneName, out int rightIdx)
            && (uint)rightIdx < (uint)cache.RestModelRotations.Length)
        {
            Quaternion qRestEye = SanitizeQuaternion(eyeParentOffset * cache.RestModelRotations[rightIdx]);
            if (ApplyHeadAlignedModelRotation(pose, qRestEye, rightIdx, rightEyeDelta))
            {
                applied++;
            }
        }

        if (applied > 0)
        {
            pose->SyncModelSpace();
        }

        return applied;
    }

    private static bool ApplyHeadAlignedModelRotation(
        hkaPose* pose,
        Quaternion qRestModel,
        int boneIndex,
        Quaternion headAlignedDelta)
    {
        if (!IsNonIdentity(headAlignedDelta))
        {
            return false;
        }

        hkQsTransformf* modelTransform = pose->AccessBoneModelSpace(boneIndex, hkaPose.PropagateOrNot.Propagate);
        if (modelTransform == null)
        {
            return false;
        }

        Quaternion qCurr = SanitizeQuaternion(
            modelTransform->Rotation.X,
            modelTransform->Rotation.Y,
            modelTransform->Rotation.Z,
            modelTransform->Rotation.W);

        // Apply delta in the bone's neutral head-aligned frame so angled /cpose stances do not mix pitch and roll.
        Quaternion localDelta = SanitizeQuaternion(Quaternion.Conjugate(qRestModel) * headAlignedDelta * qRestModel);
        Quaternion qNew = SanitizeQuaternion(qCurr * localDelta);
        modelTransform->Rotation.X = qNew.X;
        modelTransform->Rotation.Y = qNew.Y;
        modelTransform->Rotation.Z = qNew.Z;
        modelTransform->Rotation.W = qNew.W;
        return true;
    }

    private static bool TryReparentChildPartialToRoot(
        PartialSkeleton* partial,
        hkaPose* pose,
        SkeletonCacheEntry childCache,
        SkeletonCacheEntry rootCache,
        hkArray<hkQsTransformf>* rootModelPose,
        int headBoneIndexInRoot,
        int neckBoneIndexInRoot,
        out Quaternion eyeParentOffset)
    {
        eyeParentOffset = Quaternion.Identity;
        if (hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return false;
        }

        if (childCache.RootIndices.Length == 1)
        {
            int connectedBone = partial->ConnectedBoneIndex;
            int connectedParent = partial->ConnectedParentBoneIndex;
            if ((uint)connectedBone >= (uint)childCache.BoneCount
                || (uint)connectedParent >= (uint)rootModelPose->Length)
            {
                return false;
            }

            if (!IsBoneInHeadHierarchy(rootCache, connectedParent, headBoneIndexInRoot, neckBoneIndexInRoot))
            {
                return false;
            }

            if (ReparentBoneModelSpace(pose, connectedBone, &rootModelPose->Data[connectedParent]))
            {
                Quaternion parentRest = (uint)connectedParent < (uint)rootCache.RestModelRotations.Length
                    ? rootCache.RestModelRotations[connectedParent]
                    : Quaternion.Identity;
                Quaternion childRootRest = (uint)connectedBone < (uint)childCache.RestModelRotations.Length
                    ? childCache.RestModelRotations[connectedBone]
                    : Quaternion.Identity;
                eyeParentOffset = SanitizeQuaternion(parentRest * Quaternion.Conjugate(childRootRest));
                return true;
            }

            return false;
        }

        bool anyReparented = false;
        bool headOffsetSet = false;
        for (int i = 0; i < childCache.RootIndices.Length; i++)
        {
            int rootIdx = childCache.RootIndices[i];
            if ((uint)rootIdx >= (uint)childCache.BoneNames.Length)
            {
                continue;
            }

            string rootName = childCache.BoneNames[rootIdx];
            if (string.IsNullOrEmpty(rootName)
                || !rootCache.BoneIndexByName.TryGetValue(rootName, out int parentIdx)
                || (uint)parentIdx >= (uint)rootModelPose->Length)
            {
                continue;
            }

            if (!IsBoneInHeadHierarchy(rootCache, parentIdx, headBoneIndexInRoot, neckBoneIndexInRoot))
            {
                continue;
            }

            if (ReparentBoneModelSpace(pose, rootIdx, &rootModelPose->Data[parentIdx]))
            {
                if (!headOffsetSet)
                {
                    Quaternion parentRest = (uint)parentIdx < (uint)rootCache.RestModelRotations.Length
                        ? rootCache.RestModelRotations[parentIdx]
                        : Quaternion.Identity;
                    Quaternion childRootRest = (uint)rootIdx < (uint)childCache.RestModelRotations.Length
                        ? childCache.RestModelRotations[rootIdx]
                        : Quaternion.Identity;
                    eyeParentOffset = SanitizeQuaternion(parentRest * Quaternion.Conjugate(childRootRest));
                    headOffsetSet = true;
                }

                anyReparented = true;
            }
        }

        return anyReparented;
    }

    private static bool ReparentBoneModelSpace(hkaPose* pose, int childBoneIndex, hkQsTransformf* parentModelTransform)
    {
        if (pose == null || parentModelTransform == null)
        {
            return false;
        }

        hkQsTransformf* target = pose->AccessBoneModelSpace(childBoneIndex, hkaPose.PropagateOrNot.Propagate);
        if (target == null)
        {
            return false;
        }

        if (IsFinite(parentModelTransform->Translation.X, parentModelTransform->Translation.Y, parentModelTransform->Translation.Z))
        {
            target->Translation = parentModelTransform->Translation;
        }

        Quaternion parentRot = SanitizeQuaternion(
            parentModelTransform->Rotation.X,
            parentModelTransform->Rotation.Y,
            parentModelTransform->Rotation.Z,
            parentModelTransform->Rotation.W);
        target->Rotation.X = parentRot.X;
        target->Rotation.Y = parentRot.Y;
        target->Rotation.Z = parentRot.Z;
        target->Rotation.W = parentRot.W;

        if (IsFinite(parentModelTransform->Scale.X, parentModelTransform->Scale.Y, parentModelTransform->Scale.Z))
        {
            target->Scale = parentModelTransform->Scale;
        }

        return true;
    }

    private int WriteFaceDeltasInternal(hkaPose* targetPose, ReadOnlySpan<BoneDelta> deltas)
    {
        if (targetPose == null || targetPose->Skeleton == null || deltas.IsEmpty)
        {
            return 0;
        }

        SkeletonCacheEntry? cache = GetOrBuildSkeletonCache(targetPose->Skeleton);
        if (cache is null || cache.BoneIndexByName.Count == 0)
        {
            return 0;
        }

        int boneCount = cache.BoneCount;
        bool hasAnyMatch = false;
        for (int i = 0; i < deltas.Length; i++)
        {
            ref readonly BoneDelta probe = ref deltas[i];
            if (!string.IsNullOrEmpty(probe.BoneName)
                && cache.BoneIndexByName.TryGetValue(probe.BoneName, out int probeIdx)
                && (uint)probeIdx < (uint)boneCount)
            {
                hasAnyMatch = true;
                break;
            }
        }

        if (!hasAnyMatch)
        {
            return 0;
        }

        // Prefer per-bone AccessBoneLocalSpace so writing j_f_* deltas never disturbs reparented root j_kao.
        bool usePerBoneAccessor = hkaPose.Addresses.AccessBoneLocalSpace.Value != nint.Zero;
        hkArray<hkQsTransformf>* localPose = usePerBoneAccessor ? null : TryAccessWritableLocalPoseArray(targetPose, boneCount);
        if (!usePerBoneAccessor && localPose == null)
        {
            localPose = &targetPose->LocalPose;
            if (localPose->Data == null || localPose->Length <= 0 || localPose->Length > MaxBonesPerPartialSkeleton)
            {
                return 0;
            }

            targetPose->LocalInSync = 1;
        }

        int appliedCount = 0;
        int poseLength = localPose != null ? localPose->Length : boneCount;

        for (int i = 0; i < deltas.Length; i++)
        {
            ref readonly BoneDelta delta = ref deltas[i];
            if (string.IsNullOrEmpty(delta.BoneName)
                || !cache.BoneIndexByName.TryGetValue(delta.BoneName, out int boneIndex)
                || (uint)boneIndex >= (uint)poseLength)
            {
                continue;
            }

            hkQsTransformf* transform = usePerBoneAccessor
                ? targetPose->AccessBoneLocalSpace(boneIndex)
                : &localPose->Data[boneIndex];
            if (transform == null)
            {
                continue;
            }

            Vector3 baseTrans = IsFinite(transform->Translation.X, transform->Translation.Y, transform->Translation.Z)
                ? new Vector3(transform->Translation.X, transform->Translation.Y, transform->Translation.Z)
                : Vector3.Zero;
            Vector3 deltaTrans = IsFinite(delta.TranslationDelta.X, delta.TranslationDelta.Y, delta.TranslationDelta.Z)
                ? delta.TranslationDelta
                : Vector3.Zero;
            Vector3 finalTrans = baseTrans + deltaTrans;

            Quaternion baseRot = SanitizeQuaternion(
                transform->Rotation.X,
                transform->Rotation.Y,
                transform->Rotation.Z,
                transform->Rotation.W);
            Quaternion deltaRot = SanitizeQuaternion(delta.RotationDelta);
            Quaternion finalRot = SanitizeQuaternion(baseRot * deltaRot);

            if (IsFinite(finalTrans.X, finalTrans.Y, finalTrans.Z))
            {
                transform->Translation.X = finalTrans.X;
                transform->Translation.Y = finalTrans.Y;
                transform->Translation.Z = finalTrans.Z;
            }

            transform->Rotation.X = finalRot.X;
            transform->Rotation.Y = finalRot.Y;
            transform->Rotation.Z = finalRot.Z;
            transform->Rotation.W = finalRot.W;

            appliedCount++;
        }

        if (appliedCount > 0)
        {
            targetPose->ModelInSync = 0;
            targetPose->SyncModelSpace();
        }

        return appliedCount;
    }

    private static hkArray<hkQsTransformf>* TryAccessWritableLocalPoseArray(hkaPose* targetPose, int expectedLength)
    {
        if (hkaPose.Addresses.AccessSyncedPoseLocalSpace.Value != nint.Zero)
        {
            hkArray<hkQsTransformf>* accessed = targetPose->AccessSyncedPoseLocalSpace();
            if (accessed != null
                && accessed->Data != null
                && accessed->Length >= expectedLength
                && accessed->Length <= MaxBonesPerPartialSkeleton)
            {
                return accessed;
            }
        }

        return null;
    }

    private static bool IsBoneInHeadHierarchy(
        SkeletonCacheEntry rootCache,
        int boneIndex,
        int headBoneIndex,
        int neckBoneIndex)
    {
        if (headBoneIndex < 0 && neckBoneIndex < 0)
        {
            return false;
        }

        int cursor = boneIndex;
        int hops = 0;
        int count = rootCache.ParentIndices.Length;
        while ((uint)cursor < (uint)count && hops < count)
        {
            if (cursor == headBoneIndex || cursor == neckBoneIndex)
            {
                return true;
            }

            cursor = rootCache.ParentIndices[cursor];
            hops++;
        }

        return false;
    }

    private SkeletonCacheEntry? GetOrBuildSkeletonCache(hkaSkeleton* hkaSkel)
    {
        if (hkaSkel == null)
        {
            return null;
        }

        int boneCount = hkaSkel->Bones.Length;
        if (hkaSkel->Bones.Data == null || boneCount <= 0 || boneCount > MaxBonesPerPartialSkeleton)
        {
            return null;
        }

        var key = new SkeletonCacheKey((nint)hkaSkel, boneCount);
        lock (_cacheLock)
        {
            if (_skeletonCache.TryGetValue(key, out SkeletonCacheEntry? cached))
            {
                return cached;
            }
        }

        var boneNames = new string[boneCount];
        var indexByName = new Dictionary<string, int>(boneCount, StringComparer.Ordinal);
        for (int i = 0; i < boneCount; i++)
        {
            hkaBone bone = hkaSkel->Bones.Data[i];
            nuint pointerBits = (nuint)bone.Name.StringAndFlag & ~(nuint)1;
            string name = pointerBits != 0 ? (bone.Name.String ?? string.Empty) : string.Empty;
            boneNames[i] = name;
            if (!string.IsNullOrEmpty(name))
            {
                indexByName.TryAdd(name, i);
            }
        }

        var parentIndices = new short[boneCount];
        var rootList = new List<short>(4);
        if (hkaSkel->ParentIndices.Data != null && hkaSkel->ParentIndices.Length == boneCount)
        {
            for (int i = 0; i < boneCount; i++)
            {
                short parent = hkaSkel->ParentIndices.Data[i];
                parentIndices[i] = parent;
                if (parent < 0)
                {
                    rootList.Add((short)i);
                }
            }
        }
        else
        {
            Array.Fill(parentIndices, (short)-1);
        }

        var refLocalRotations = new Quaternion[boneCount];
        bool hasRefPose = hkaSkel->ReferencePose.Data != null && hkaSkel->ReferencePose.Length == boneCount;
        for (int i = 0; i < boneCount; i++)
        {
            if (hasRefPose)
            {
                hkQsTransformf rest = hkaSkel->ReferencePose.Data[i];
                refLocalRotations[i] = SanitizeQuaternion(rest.Rotation.X, rest.Rotation.Y, rest.Rotation.Z, rest.Rotation.W);
            }
            else
            {
                refLocalRotations[i] = Quaternion.Identity;
            }
        }

        var restModelRotations = new Quaternion[boneCount];
        var state = new byte[boneCount]; // 0 = unvisited, 1 = visiting, 2 = done
        for (int i = 0; i < boneCount; i++)
        {
            ComputeRestModelRotation(i, parentIndices, refLocalRotations, restModelRotations, state);
        }

        var entry = new SkeletonCacheEntry(
            boneCount,
            boneNames,
            indexByName,
            parentIndices,
            rootList.ToArray(),
            restModelRotations);

        lock (_cacheLock)
        {
            if (_skeletonCache.TryGetValue(key, out SkeletonCacheEntry? existing))
            {
                return existing;
            }

            if (_skeletonCache.Count >= MaxCachedSkeletons)
            {
                _skeletonCache.Clear();
            }

            _skeletonCache[key] = entry;
            return entry;
        }
    }

    private static Quaternion ComputeRestModelRotation(
        int index,
        short[] parentIndices,
        Quaternion[] refLocalRotations,
        Quaternion[] restModelRotations,
        byte[] state)
    {
        if (state[index] == 2)
        {
            return restModelRotations[index];
        }

        if (state[index] == 1)
        {
            return refLocalRotations[index];
        }

        state[index] = 1;
        short parent = parentIndices[index];
        Quaternion rot = parent >= 0 && parent < parentIndices.Length
            ? SanitizeQuaternion(
                ComputeRestModelRotation(parent, parentIndices, refLocalRotations, restModelRotations, state)
                * refLocalRotations[index])
            : refLocalRotations[index];

        restModelRotations[index] = rot;
        state[index] = 2;
        return rot;
    }

    private void LogHookExceptionOnce(Exception ex, string hookName)
    {
        if (Interlocked.Exchange(ref _loggedHookError, 1) == 0)
        {
            _log.Error(ex, "Unhandled exception while applying facial bone deltas in {HookName} hook.", hookName);
        }
    }

    private static nint ResolveCharacterBaseAddress(ResolvedGposeActor? targetActor)
    {
        if (targetActor is null || targetActor.Address == nint.Zero)
        {
            return nint.Zero;
        }

        GameObject* gameObject = (GameObject*)targetActor.Address;
        if (gameObject == null)
        {
            return nint.Zero;
        }

        DrawObject* drawObject = gameObject->DrawObject;
        if (drawObject == null)
        {
            return nint.Zero;
        }

        if (drawObject->GetObjectType() != FFXIVClientStructs.FFXIV.Client.Graphics.Scene.ObjectType.CharacterBase)
        {
            return nint.Zero;
        }

        return (nint)drawObject;
    }

    private static bool ReadGposeLookAtCameraActive()
    {
        EventFramework* ef = EventFramework.Instance();
        if (ef == null)
        {
            return false;
        }

        return ef->EventSceneModule.EventGPoseController.IsFaceCameraEnabled()
            || ef->EventSceneModule.EventGPoseController.IsGazeCameraEnabled();
    }

    private static BoneDelta SanitizeDelta(BoneDelta delta)
    {
        Vector3 translation = IsFinite(delta.TranslationDelta.X, delta.TranslationDelta.Y, delta.TranslationDelta.Z)
            ? delta.TranslationDelta
            : Vector3.Zero;
        Quaternion rotation = SanitizeQuaternion(delta.RotationDelta);
        return new BoneDelta(delta.BoneName, translation, rotation);
    }

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        return SanitizeQuaternion(q.X, q.Y, q.Z, q.W);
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

    private static bool IsNonIdentity(Quaternion normalized)
    {
        float vecLenSq = (normalized.X * normalized.X) + (normalized.Y * normalized.Y) + (normalized.Z * normalized.Z);
        return float.IsFinite(vecLenSq) && vecLenSq > NonIdentityVectorLengthSquared;
    }

    private static bool IsFinite(float x, float y, float z)
    {
        return float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z);
    }

    private static bool IsFinite(float x, float y, float z, float w)
    {
        return float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z) && float.IsFinite(w);
    }

    private enum TargetMatchKind
    {
        None = 0,
        GposeActor = 1,
        StreamRig = 2,
    }

    private readonly record struct SkeletonCacheKey(nint SkeletonAddress, int BoneCount);

    private sealed record SkeletonCacheEntry(
        int BoneCount,
        string[] BoneNames,
        Dictionary<string, int> BoneIndexByName,
        short[] ParentIndices,
        short[] RootIndices,
        Quaternion[] RestModelRotations);

    private sealed record ActivePoseSnapshot(
        BoneDelta[] LocalDeltas,
        Quaternion HeadRotationModelSpace,
        Quaternion LeftEyeRotationModelSpace,
        Quaternion RightEyeRotationModelSpace);
}
