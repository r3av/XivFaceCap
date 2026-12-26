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
        Quaternion.Identity,
        HandPoseOutput.Empty);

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
        nint streamRigCharacterBaseAddress = 0,
        HandPoseOutput? handPose = null)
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
        HandPoseOutput safeHandPose = HandPoseOutput.Empty;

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
            if (handPose is not null)
            {
                safeHandPose = SanitizeHandPose(handPose);
            }
        }

        BoneDelta[] localDeltas = _scratchDeltas.Count == 0 ? [] : _scratchDeltas.ToArray();
        Volatile.Write(ref _activeSnapshot, new ActivePoseSnapshot(localDeltas, modelHead, modelLeftEye, modelRightEye, safeHandPose));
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
        bool hasHands = snapshot.HandPose.HasAnyActive;

        if (snapshot.LocalDeltas.Length == 0 && !hasHead && !hasLeftEye && !hasRightEye && !hasHands)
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
        bool spineAppliedOnRoot = false;
        bool headAppliedOnRoot = false;
        bool armsAppliedOnRoot = false;
        int spineRootInRoot = -1;
        int headBoneIndexInRoot = -1;
        int neckBoneIndexInRoot = -1;
        int leftArmRootInRoot = -1;
        int rightArmRootInRoot = -1;
        Quaternion effectiveSpineDelta = Quaternion.Identity;
        Quaternion preSpineStance = Quaternion.Identity;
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

                bool hasSpine = hasHands
                    && snapshot.HandPose.SpineWeight > 1e-4f
                    && IsNonIdentity(snapshot.HandPose.SpineRotationDelta);
                if (hasSpine)
                {
                    preSpineStance = ReadStanceRotation(rootPose, rootCache, preferHara: true);
                    int spineApplied = ApplySpineRotations(
                        rootPose,
                        rootCache,
                        snapshot.HandPose.SpineWeight,
                        snapshot.HandPose.SpineRotationDelta,
                        out effectiveSpineDelta);
                    if (spineApplied > 0)
                    {
                        spineAppliedOnRoot = true;
                        spineRootInRoot = rootCache.HandArmRig.SpineAIdx >= 0
                            ? rootCache.HandArmRig.SpineAIdx
                            : rootCache.HandArmRig.SpineCIdx;
                        totalApplied += spineApplied;
                    }
                }

                if (hasHead && headBoneIndexInRoot >= 0)
                {
                    Quaternion netHeadDelta = spineAppliedOnRoot
                        ? SanitizeQuaternion(Quaternion.Conjugate(effectiveSpineDelta) * snapshot.HeadRotationModelSpace)
                        : snapshot.HeadRotationModelSpace;
                    headAppliedOnRoot = ApplyHeadAndNeckRotations(
                        rootPose,
                        rootCache,
                        neckBoneIndexInRoot,
                        headBoneIndexInRoot,
                        netHeadDelta);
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

            if (hasHands && rootCache is not null)
            {
                Quaternion directStance = spineAppliedOnRoot ? preSpineStance : ReadStanceRotation(rootPose, rootCache);
                totalApplied += ApplyHandAndArmPose(
                    rootPose,
                    rootCache,
                    snapshot.HandPose,
                    directStance,
                    out bool leftArmApplied,
                    out bool rightArmApplied);

                if (leftArmApplied)
                {
                    armsAppliedOnRoot = true;
                    leftArmRootInRoot = rootCache.HandArmRig.LeftArm.ClavicleIdx >= 0
                        ? rootCache.HandArmRig.LeftArm.ClavicleIdx
                        : rootCache.HandArmRig.LeftArm.UpperArmIdx;
                }

                if (rightArmApplied)
                {
                    armsAppliedOnRoot = true;
                    rightArmRootInRoot = rootCache.HandArmRig.RightArm.ClavicleIdx >= 0
                        ? rootCache.HandArmRig.RightArm.ClavicleIdx
                        : rootCache.HandArmRig.RightArm.UpperArmIdx;
                }
            }

            if (spineAppliedOnRoot || headAppliedOnRoot || armsAppliedOnRoot)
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

            if ((spineAppliedOnRoot || headAppliedOnRoot || armsAppliedOnRoot) && rootCache is not null && rootModelPose != null && childCache is not null)
            {
                bool reparented = TryReparentChildPartialToRoot(
                    partial,
                    pose,
                    childCache,
                    rootCache,
                    rootModelPose,
                    headBoneIndexInRoot,
                    neckBoneIndexInRoot,
                    leftArmRootInRoot,
                    rightArmRootInRoot,
                    spineAppliedOnRoot ? spineRootInRoot : -1,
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

    private static int ApplySpineRotations(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        float spineWeight,
        Quaternion spineDelta,
        out Quaternion effectiveSpineDelta)
    {
        effectiveSpineDelta = Quaternion.Identity;
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return 0;
        }

        float w = Math.Clamp(spineWeight, 0f, 1f);
        Quaternion totalDelta = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, spineDelta, w));
        if (!IsNonIdentity(totalDelta))
        {
            return 0;
        }

        HandArmRigCache rig = cache.HandArmRig;
        int applied = 0;

        if (rig.SpineAIdx >= 0 && (uint)rig.SpineAIdx < (uint)cache.RestModelRotations.Length)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.25f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[rig.SpineAIdx], rig.SpineAIdx, part))
            {
                applied++;
            }
        }

        if (rig.SpineBIdx >= 0 && (uint)rig.SpineBIdx < (uint)cache.RestModelRotations.Length)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.30f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[rig.SpineBIdx], rig.SpineBIdx, part))
            {
                applied++;
            }
        }

        if (rig.SpineCIdx >= 0 && (uint)rig.SpineCIdx < (uint)cache.RestModelRotations.Length)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.45f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[rig.SpineCIdx], rig.SpineCIdx, part))
            {
                applied++;
            }
        }

        if (applied > 0)
        {
            pose->SyncModelSpace();
            effectiveSpineDelta = totalDelta;
        }

        return applied;
    }

    private static int ApplyHandAndArmPose(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        HandPoseOutput handPose,
        Quaternion directStanceRotation,
        out bool leftArmApplied,
        out bool rightArmApplied)
    {
        leftArmApplied = false;
        rightArmApplied = false;
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return 0;
        }

        HandArmRigCache rig = cache.HandArmRig;
        Quaternion ikStanceRotation = ReadStanceRotation(pose, cache);
        Vector3 chestHeadAnchor = ReadChestHeadAnchor(pose, cache, ikStanceRotation);

        int applied = 0;
        applied += ApplySideArmAndHand(
            pose,
            cache,
            rig.LeftArm,
            rig.LeftHand,
            handPose.LeftArm,
            handPose.LeftHand,
            directStanceRotation,
            ikStanceRotation,
            chestHeadAnchor,
            out leftArmApplied);

        applied += ApplySideArmAndHand(
            pose,
            cache,
            rig.RightArm,
            rig.RightHand,
            handPose.RightArm,
            handPose.RightHand,
            directStanceRotation,
            ikStanceRotation,
            chestHeadAnchor,
            out rightArmApplied);

        if (applied > 0)
        {
            pose->SyncModelSpace();
        }

        return applied;
    }

    private static Quaternion ReadStanceRotation(hkaPose* pose, SkeletonCacheEntry cache, bool preferHara = false)
    {
        int refIdx = preferHara && cache.HandArmRig.HaraIdx >= 0
            ? cache.HandArmRig.HaraIdx
            : (cache.HandArmRig.SpineCIdx >= 0 ? cache.HandArmRig.SpineCIdx : cache.HandArmRig.HaraIdx);
        if ((uint)refIdx >= (uint)cache.RestModelRotations.Length)
        {
            return Quaternion.Identity;
        }

        hkQsTransformf* t = pose->AccessBoneModelSpace(refIdx, hkaPose.PropagateOrNot.DontPropagate);
        if (t == null)
        {
            return Quaternion.Identity;
        }

        Quaternion qCurr = SanitizeQuaternion(t->Rotation.X, t->Rotation.Y, t->Rotation.Z, t->Rotation.W);
        return SanitizeQuaternion(qCurr * Quaternion.Conjugate(cache.RestModelRotations[refIdx]));
    }

    private static Vector3 ReadChestHeadAnchor(hkaPose* pose, SkeletonCacheEntry cache, Quaternion stanceRotation)
    {
        HandArmRigCache rig = cache.HandArmRig;
        if (rig.SpineCIdx >= 0
            && rig.HeadIdx >= 0
            && (uint)rig.SpineCIdx < (uint)cache.RestModelPositions.Length
            && (uint)rig.HeadIdx < (uint)cache.RestModelPositions.Length)
        {
            hkQsTransformf* chest = pose->AccessBoneModelSpace(rig.SpineCIdx, hkaPose.PropagateOrNot.DontPropagate);
            if (chest != null && IsFinite(chest->Translation.X, chest->Translation.Y, chest->Translation.Z))
            {
                var chestPos = new Vector3(chest->Translation.X, chest->Translation.Y, chest->Translation.Z);
                Vector3 restOffset = cache.RestModelPositions[rig.HeadIdx] - cache.RestModelPositions[rig.SpineCIdx];
                return chestPos + Vector3.Transform(restOffset, stanceRotation);
            }
        }

        if (rig.HeadIdx >= 0 && (uint)rig.HeadIdx < (uint)cache.RestModelPositions.Length)
        {
            return cache.RestModelPositions[rig.HeadIdx];
        }

        return Vector3.Zero;
    }

    private static int ApplySideArmAndHand(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        ArmRigCache armRig,
        HandRigCache handRig,
        ArmIkTarget armTarget,
        HandPoseTarget handTarget,
        Quaternion directStanceRotation,
        Quaternion ikStanceRotation,
        Vector3 chestHeadAnchor,
        out bool armApplied)
    {
        armApplied = false;
        int applied = 0;
        Quaternion stanceRotation = armTarget.UseDirectArmRotations ? directStanceRotation : ikStanceRotation;

        if (armTarget.ArmWeight > 1e-4f && armRig.UpperArmIdx >= 0 && armRig.ForearmIdx >= 0)
        {
            float armW = Math.Clamp(armTarget.ArmWeight, 0f, 1f);
            float wristW = Math.Clamp(armTarget.WristWeight, 0f, 1f);

            Quaternion clavDelta;
            Quaternion upperCanon;
            Quaternion foreCanon;
            Quaternion wristCanon;

            if (armTarget.UseDirectArmRotations)
            {
                clavDelta = armTarget.ClavicleDelta;
                upperCanon = armTarget.UpperArmModelRotation;
                foreCanon = armTarget.ForearmModelRotation;
                wristCanon = armTarget.WristModelRotation;
            }
            else
            {
                hkQsTransformf* shoulderTransform = pose->AccessBoneModelSpace(armRig.UpperArmIdx, hkaPose.PropagateOrNot.DontPropagate);
                if (shoulderTransform == null || !IsFinite(shoulderTransform->Translation.X, shoulderTransform->Translation.Y, shoulderTransform->Translation.Z))
                {
                    goto ApplyFingersOnly;
                }

                var shoulderPos = new Vector3(
                    shoulderTransform->Translation.X,
                    shoulderTransform->Translation.Y,
                    shoulderTransform->Translation.Z);

                HandRigSolver.SolveTwoBoneArmIk(
                    shoulderPos,
                    chestHeadAnchor,
                    armRig.UpperArmLength,
                    armRig.ForearmLength,
                    stanceRotation,
                    armTarget.WristOffsetFromHeadMeters,
                    armTarget.WristModelRotation,
                    handRig.IsLeft,
                    armGain: 1.0f,
                    out clavDelta,
                    out upperCanon,
                    out foreCanon,
                    out wristCanon);
            }

            if (armRig.ClavicleIdx >= 0)
            {
                Quaternion scaledClav = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, clavDelta, armW));
                if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[armRig.ClavicleIdx], armRig.ClavicleIdx, scaledClav))
                {
                    applied++;
                    armApplied = true;
                }
            }

            Quaternion qDesiredUpper = SanitizeQuaternion(
                stanceRotation * upperCanon * Quaternion.Conjugate(armRig.UpperCanonToRest) * cache.RestModelRotations[armRig.UpperArmIdx]);
            if (ApplyModelRotationTarget(pose, armRig.UpperArmIdx, qDesiredUpper, armW))
            {
                applied++;
                armApplied = true;
            }

            Quaternion qDesiredFore = SanitizeQuaternion(
                stanceRotation * foreCanon * Quaternion.Conjugate(armRig.ForearmCanonToRest) * cache.RestModelRotations[armRig.ForearmIdx]);
            if (ApplyModelRotationTarget(pose, armRig.ForearmIdx, qDesiredFore, armW))
            {
                applied++;
                armApplied = true;
            }

            if (wristW > 1e-4f && armRig.HandIdx >= 0)
            {
                Quaternion qDesiredWrist = SanitizeQuaternion(
                    stanceRotation * wristCanon * Quaternion.Conjugate(armRig.HandCanonToRest) * cache.RestModelRotations[armRig.HandIdx]);
                if (ApplyModelRotationTarget(pose, armRig.HandIdx, qDesiredWrist, wristW))
                {
                    applied++;
                }
            }
        }
        else if (armTarget.WristWeight > 1e-4f && armRig.HandIdx >= 0)
        {
            // Arm Follow OFF: preserve GPose/Brio arm pose and clamp wrist relative to live forearm (±75°).
            float wristW = Math.Clamp(armTarget.WristWeight, 0f, 1f);
            Quaternion qDesiredWrist = SanitizeQuaternion(
                stanceRotation * armTarget.WristModelRotation * Quaternion.Conjugate(armRig.HandCanonToRest) * cache.RestModelRotations[armRig.HandIdx]);

            if (armRig.ForearmIdx >= 0)
            {
                hkQsTransformf* forearmTransform = pose->AccessBoneModelSpace(armRig.ForearmIdx, hkaPose.PropagateOrNot.DontPropagate);
                if (forearmTransform != null)
                {
                    Quaternion qCurrForearm = SanitizeQuaternion(
                        forearmTransform->Rotation.X,
                        forearmTransform->Rotation.Y,
                        forearmTransform->Rotation.Z,
                        forearmTransform->Rotation.W);
                    Quaternion qRefWrist = SanitizeQuaternion(
                        qCurrForearm
                        * Quaternion.Conjugate(cache.RestModelRotations[armRig.ForearmIdx])
                        * cache.RestModelRotations[armRig.HandIdx]);
                    qDesiredWrist = HandRigSolver.ClampRelativeAngle(qRefWrist, qDesiredWrist, HandRigSolver.WristMaxDeviationRad);
                }
            }

            if (ApplyModelRotationTarget(pose, armRig.HandIdx, qDesiredWrist, wristW))
            {
                applied++;
            }
        }

    ApplyFingersOnly:
        if (handTarget.Weight > 1e-4f)
        {
            applied += ApplyHandRotations(pose, cache, handRig, handTarget);
        }

        return applied;
    }

    private static int ApplyHandRotations(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        HandRigCache rig,
        HandPoseTarget target)
    {
        if (pose == null
            || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero
            || target.Weight <= 1e-4f
            || rig.HandIdx < 0)
        {
            return 0;
        }

        hkQsTransformf* handTransform = pose->AccessBoneModelSpace(rig.HandIdx, hkaPose.PropagateOrNot.DontPropagate);
        if (handTransform == null)
        {
            return 0;
        }

        float w = Math.Clamp(target.Weight, 0f, 1f);
        Quaternion qCurrTe = SanitizeQuaternion(
            handTransform->Rotation.X,
            handTransform->Rotation.Y,
            handTransform->Rotation.Z,
            handTransform->Rotation.W);

        int applied = 0;
        applied += ApplyFinger(pose, cache, qCurrTe, rig.IsLeft, rig.Index, target.Index, w);
        applied += ApplyFinger(pose, cache, qCurrTe, rig.IsLeft, rig.Middle, target.Middle, w);
        applied += ApplyFinger(pose, cache, qCurrTe, rig.IsLeft, rig.Ring, target.Ring, w);
        applied += ApplyFinger(pose, cache, qCurrTe, rig.IsLeft, rig.Pinky, target.Pinky, w);
        applied += ApplyThumb(pose, cache, rig, qCurrTe, target, w);
        return applied;
    }

    private static int ApplyFinger(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        Quaternion qCurrTe,
        bool isLeft,
        FingerRigCache rig,
        FingerCurlTarget target,
        float weight)
    {
        int applied = 0;
        if (rig.BoneAIdx < 0)
        {
            return 0;
        }

        float splayYaw = isLeft ? -target.McpSplayRad : target.McpSplayRad;
        Quaternion qSplay = Quaternion.CreateFromAxisAngle(Vector3.UnitY, splayYaw);
        Quaternion qCurlA = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -target.McpCurlRad);
        Quaternion qDesiredA = SanitizeQuaternion(qCurrTe * cache.RefLocalRotations[rig.BoneAIdx] * qSplay * qCurlA);
        if (!TryApplyAndReadModelRotation(pose, rig.BoneAIdx, qDesiredA, weight, out Quaternion qCurrA))
        {
            return 0;
        }

        applied++;
        if (rig.BoneBIdx >= 0)
        {
            float curlB = rig.BoneCIdx >= 0
                ? target.PipCurlRad
                : target.PipCurlRad + (0.45f * target.DipCurlRad);
            Quaternion qCurlB = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -curlB);
            Quaternion qDesiredB = SanitizeQuaternion(qCurrA * cache.RefLocalRotations[rig.BoneBIdx] * qCurlB);
            if (TryApplyAndReadModelRotation(pose, rig.BoneBIdx, qDesiredB, weight, out Quaternion qCurrB))
            {
                applied++;
                if (rig.BoneCIdx >= 0)
                {
                    Quaternion qCurlC = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -target.DipCurlRad);
                    Quaternion qDesiredC = SanitizeQuaternion(qCurrB * cache.RefLocalRotations[rig.BoneCIdx] * qCurlC);
                    if (ApplyModelRotationTarget(pose, rig.BoneCIdx, qDesiredC, weight))
                    {
                        applied++;
                    }
                }
            }
        }

        return applied;
    }

    private static int ApplyThumb(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        HandRigCache rig,
        Quaternion qCurrTe,
        HandPoseTarget target,
        float weight)
    {
        if (rig.ThumbAIdx < 0)
        {
            return 0;
        }

        int applied = 0;
        Quaternion qTeDelta = SanitizeQuaternion(qCurrTe * Quaternion.Conjugate(cache.RestModelRotations[rig.HandIdx]));
        Vector3 localDir = target.ThumbDirInPalm;
        Vector3 targetModelRest =
            (localDir.X * rig.RestPalmOut)
            + (localDir.Y * rig.RestPalmBack)
            + (localDir.Z * rig.RestPalmThumb);
        Vector3 dTarget = Vector3.Transform(targetModelRest, qTeDelta);
        Vector3 dRestNow = Vector3.Transform(rig.RestThumbDir, qTeDelta);
        Quaternion qSwing = HandRigSolver.FromToRotation(dRestNow, dTarget);
        Quaternion qDesiredA = SanitizeQuaternion(qSwing * qTeDelta * cache.RestModelRotations[rig.ThumbAIdx]);

        if (!TryApplyAndReadModelRotation(pose, rig.ThumbAIdx, qDesiredA, weight, out Quaternion qCurrA))
        {
            return 0;
        }

        applied++;
        if (rig.ThumbBIdx >= 0)
        {
            Quaternion qCurlB = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -target.ThumbDistalCurlRad);
            Quaternion qDesiredB = SanitizeQuaternion(qCurrA * cache.RefLocalRotations[rig.ThumbBIdx] * qCurlB);
            if (ApplyModelRotationTarget(pose, rig.ThumbBIdx, qDesiredB, weight))
            {
                applied++;
            }
        }

        return applied;
    }

    private static bool ApplyModelRotationTarget(hkaPose* pose, int boneIndex, Quaternion desiredModel, float weight)
    {
        return TryApplyAndReadModelRotation(pose, boneIndex, desiredModel, weight, out _);
    }

    private static bool TryApplyAndReadModelRotation(
        hkaPose* pose,
        int boneIndex,
        Quaternion desiredModel,
        float weight,
        out Quaternion appliedRotation)
    {
        appliedRotation = Quaternion.Identity;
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

        Quaternion target = Quaternion.Dot(qCurr, desiredModel) < 0f
            ? new Quaternion(-desiredModel.X, -desiredModel.Y, -desiredModel.Z, -desiredModel.W)
            : desiredModel;
        Quaternion qNew = weight >= 0.9999f
            ? SanitizeQuaternion(target)
            : SanitizeQuaternion(Quaternion.Slerp(qCurr, target, weight));

        modelTransform->Rotation.X = qNew.X;
        modelTransform->Rotation.Y = qNew.Y;
        modelTransform->Rotation.Z = qNew.Z;
        modelTransform->Rotation.W = qNew.W;
        appliedRotation = qNew;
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
        int leftArmRootInRoot,
        int rightArmRootInRoot,
        int spineRootInRoot,
        out Quaternion eyeParentOffset)
    {
        eyeParentOffset = Quaternion.Identity;
        if (hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return false;
        }

        bool IsAffectedParent(int parentIdx)
        {
            return IsBoneInHeadHierarchy(rootCache, parentIdx, headBoneIndexInRoot, neckBoneIndexInRoot)
                || IsBoneInSubtree(rootCache, parentIdx, leftArmRootInRoot)
                || IsBoneInSubtree(rootCache, parentIdx, rightArmRootInRoot)
                || IsBoneInSubtree(rootCache, parentIdx, spineRootInRoot);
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

            if (!IsAffectedParent(connectedParent))
            {
                return false;
            }

            if (ReparentBoneModelSpace(pose, connectedBone, &rootModelPose->Data[connectedParent]))
            {
                if (IsBoneInHeadHierarchy(rootCache, connectedParent, headBoneIndexInRoot, neckBoneIndexInRoot))
                {
                    Quaternion parentRest = (uint)connectedParent < (uint)rootCache.RestModelRotations.Length
                        ? rootCache.RestModelRotations[connectedParent]
                        : Quaternion.Identity;
                    Quaternion childRootRest = (uint)connectedBone < (uint)childCache.RestModelRotations.Length
                        ? childCache.RestModelRotations[connectedBone]
                        : Quaternion.Identity;
                    eyeParentOffset = SanitizeQuaternion(parentRest * Quaternion.Conjugate(childRootRest));
                }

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

            if (!IsAffectedParent(parentIdx))
            {
                continue;
            }

            if (ReparentBoneModelSpace(pose, rootIdx, &rootModelPose->Data[parentIdx]))
            {
                if (!headOffsetSet && IsBoneInHeadHierarchy(rootCache, parentIdx, headBoneIndexInRoot, neckBoneIndexInRoot))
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

    private static bool IsBoneInSubtree(SkeletonCacheEntry rootCache, int boneIndex, int ancestorIndex)
    {
        if (ancestorIndex < 0)
        {
            return false;
        }

        int cursor = boneIndex;
        int hops = 0;
        int count = rootCache.ParentIndices.Length;
        while ((uint)cursor < (uint)count && hops < count)
        {
            if (cursor == ancestorIndex)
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
        var refLocalTranslations = new Vector3[boneCount];
        bool hasRefPose = hkaSkel->ReferencePose.Data != null && hkaSkel->ReferencePose.Length == boneCount;
        for (int i = 0; i < boneCount; i++)
        {
            if (hasRefPose)
            {
                hkQsTransformf rest = hkaSkel->ReferencePose.Data[i];
                refLocalRotations[i] = SanitizeQuaternion(rest.Rotation.X, rest.Rotation.Y, rest.Rotation.Z, rest.Rotation.W);
                refLocalTranslations[i] = IsFinite(rest.Translation.X, rest.Translation.Y, rest.Translation.Z)
                    ? new Vector3(rest.Translation.X, rest.Translation.Y, rest.Translation.Z)
                    : Vector3.Zero;
            }
            else
            {
                refLocalRotations[i] = Quaternion.Identity;
                refLocalTranslations[i] = Vector3.Zero;
            }
        }

        var restModelRotations = new Quaternion[boneCount];
        var restModelPositions = new Vector3[boneCount];
        var state = new byte[boneCount]; // 0 = unvisited, 1 = visiting, 2 = done
        for (int i = 0; i < boneCount; i++)
        {
            ComputeRestModelTransform(i, parentIndices, refLocalRotations, refLocalTranslations, restModelRotations, restModelPositions, state);
        }

        HandArmRigCache handArmRig = BuildHandArmRigCache(indexByName, restModelPositions);

        var entry = new SkeletonCacheEntry(
            boneCount,
            boneNames,
            indexByName,
            parentIndices,
            rootList.ToArray(),
            refLocalRotations,
            restModelRotations,
            restModelPositions,
            handArmRig);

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

    private static (Quaternion Rotation, Vector3 Position) ComputeRestModelTransform(
        int index,
        short[] parentIndices,
        Quaternion[] refLocalRotations,
        Vector3[] refLocalTranslations,
        Quaternion[] restModelRotations,
        Vector3[] restModelPositions,
        byte[] state)
    {
        if (state[index] == 2)
        {
            return (restModelRotations[index], restModelPositions[index]);
        }

        if (state[index] == 1)
        {
            return (refLocalRotations[index], refLocalTranslations[index]);
        }

        state[index] = 1;
        short parent = parentIndices[index];
        Quaternion rot;
        Vector3 pos;
        if (parent >= 0 && parent < parentIndices.Length)
        {
            (Quaternion parentRot, Vector3 parentPos) = ComputeRestModelTransform(
                parent, parentIndices, refLocalRotations, refLocalTranslations, restModelRotations, restModelPositions, state);
            rot = SanitizeQuaternion(parentRot * refLocalRotations[index]);
            pos = parentPos + Vector3.Transform(refLocalTranslations[index], parentRot);
        }
        else
        {
            rot = refLocalRotations[index];
            pos = refLocalTranslations[index];
        }

        restModelRotations[index] = rot;
        restModelPositions[index] = pos;
        state[index] = 2;
        return (rot, pos);
    }

    private static HandArmRigCache BuildHandArmRigCache(Dictionary<string, int> indexByName, Vector3[] restModelPositions)
    {
        int Find(string name) => indexByName.TryGetValue(name, out int idx) ? idx : -1;

        HandRigCache leftHand = BuildHandRig(isLeft: true, indexByName, restModelPositions);
        HandRigCache rightHand = BuildHandRig(isLeft: false, indexByName, restModelPositions);

        return new HandArmRigCache(
            HaraIdx: Find(DawntrailHandBones.RootWaist),
            SpineAIdx: Find(DawntrailHandBones.SpineA),
            SpineBIdx: Find(DawntrailHandBones.SpineB),
            SpineCIdx: Find(DawntrailHandBones.SpineC),
            HeadIdx: Find(DawntrailHandBones.Head),
            LeftArm: BuildArmRig(isLeft: true, indexByName, restModelPositions, leftHand),
            RightArm: BuildArmRig(isLeft: false, indexByName, restModelPositions, rightHand),
            LeftHand: leftHand,
            RightHand: rightHand);
    }

    private static ArmRigCache BuildArmRig(
        bool isLeft,
        Dictionary<string, int> indexByName,
        Vector3[] restPos,
        HandRigCache handRig)
    {
        int Find(string name) => indexByName.TryGetValue(name, out int idx) ? idx : -1;
        int clavIdx = Find(isLeft ? DawntrailHandBones.LeftClavicle : DawntrailHandBones.RightClavicle);
        int upperIdx = Find(isLeft ? DawntrailHandBones.LeftUpperArm : DawntrailHandBones.RightUpperArm);
        int foreIdx = Find(isLeft ? DawntrailHandBones.LeftForearm : DawntrailHandBones.RightForearm);
        int handIdx = Find(isLeft ? DawntrailHandBones.LeftHand : DawntrailHandBones.RightHand);

        Vector3 refUp = handRig.HasPalmBasis ? handRig.RestPalmBack : Vector3.UnitY;

        float upperLen = 0.28f;
        Quaternion upperCanon = Quaternion.Identity;
        if (upperIdx >= 0 && foreIdx >= 0)
        {
            Vector3 dir = restPos[foreIdx] - restPos[upperIdx];
            float len = dir.Length();
            if (float.IsFinite(len) && len > 0.02f)
            {
                upperLen = len;
                upperCanon = HandRigSolver.BuildLimbBasis(dir, refUp, isLeft);
            }
        }

        float foreLen = 0.26f;
        Quaternion foreCanon = Quaternion.Identity;
        if (foreIdx >= 0 && handIdx >= 0)
        {
            Vector3 dir = restPos[handIdx] - restPos[foreIdx];
            float len = dir.Length();
            if (float.IsFinite(len) && len > 0.02f)
            {
                foreLen = len;
                foreCanon = HandRigSolver.BuildLimbBasis(dir, refUp, isLeft);
            }
        }

        Quaternion handCanon = handRig.HasPalmBasis
            ? HandRigSolver.BuildLimbBasis(handRig.RestPalmOut, handRig.RestPalmBack, isLeft)
            : foreCanon;

        return new ArmRigCache(clavIdx, upperIdx, foreIdx, handIdx, upperLen, foreLen, upperCanon, foreCanon, handCanon);
    }

    private static HandRigCache BuildHandRig(bool isLeft, Dictionary<string, int> indexByName, Vector3[] restPos)
    {
        int Find(string name) => indexByName.TryGetValue(name, out int idx) ? idx : -1;

        int handIdx = Find(isLeft ? DawntrailHandBones.LeftHand : DawntrailHandBones.RightHand);
        int thumbA = Find(isLeft ? DawntrailHandBones.LeftThumbA : DawntrailHandBones.RightThumbA);
        int thumbB = Find(isLeft ? DawntrailHandBones.LeftThumbB : DawntrailHandBones.RightThumbB);

        FingerRigCache index = new(
            Find(isLeft ? DawntrailHandBones.LeftIndexA : DawntrailHandBones.RightIndexA),
            Find(isLeft ? DawntrailHandBones.LeftIndexB : DawntrailHandBones.RightIndexB),
            Find(isLeft ? DawntrailHandBones.LeftIndexC : DawntrailHandBones.RightIndexC));
        FingerRigCache middle = new(
            Find(isLeft ? DawntrailHandBones.LeftMiddleA : DawntrailHandBones.RightMiddleA),
            Find(isLeft ? DawntrailHandBones.LeftMiddleB : DawntrailHandBones.RightMiddleB),
            Find(isLeft ? DawntrailHandBones.LeftMiddleC : DawntrailHandBones.RightMiddleC));
        FingerRigCache ring = new(
            Find(isLeft ? DawntrailHandBones.LeftRingA : DawntrailHandBones.RightRingA),
            Find(isLeft ? DawntrailHandBones.LeftRingB : DawntrailHandBones.RightRingB),
            Find(isLeft ? DawntrailHandBones.LeftRingC : DawntrailHandBones.RightRingC));
        FingerRigCache pinky = new(
            Find(isLeft ? DawntrailHandBones.LeftPinkyA : DawntrailHandBones.RightPinkyA),
            Find(isLeft ? DawntrailHandBones.LeftPinkyB : DawntrailHandBones.RightPinkyB),
            Find(isLeft ? DawntrailHandBones.LeftPinkyC : DawntrailHandBones.RightPinkyC));

        Vector3 restOut = isLeft ? Vector3.UnitX : -Vector3.UnitX;
        Vector3 restBack = Vector3.UnitY;
        Vector3 restThumbBasis = Vector3.UnitZ;
        bool hasPalmBasis = false;

        if (handIdx >= 0 && index.BoneAIdx >= 0 && middle.BoneAIdx >= 0 && pinky.BoneAIdx >= 0)
        {
            Vector3 pHand = restPos[handIdx];
            Vector3 pIdx = restPos[index.BoneAIdx];
            Vector3 pMid = restPos[middle.BoneAIdx];
            Vector3 pPnk = restPos[pinky.BoneAIdx];
            Vector3 outVec = ((pIdx + pMid + pPnk) / 3f) - pHand;
            Vector3 radVec = pIdx - pPnk;
            if (outVec.LengthSquared() > 1e-6f && radVec.LengthSquared() > 1e-6f)
            {
                Vector3 uOut = Vector3.Normalize(outVec);
                Vector3 rawBack = isLeft ? Vector3.Cross(radVec, uOut) : Vector3.Cross(uOut, radVec);
                if (rawBack.LengthSquared() > 1e-6f)
                {
                    Vector3 uBack = Vector3.Normalize(rawBack);
                    Vector3 rawThumb = isLeft ? Vector3.Cross(uOut, uBack) : Vector3.Cross(uBack, uOut);
                    if (rawThumb.LengthSquared() > 1e-6f)
                    {
                        restOut = uOut;
                        restBack = uBack;
                        restThumbBasis = Vector3.Normalize(rawThumb);
                        hasPalmBasis = true;
                    }
                }
            }
        }

        Vector3 restThumbDir = Vector3.Normalize((0.72f * restOut) + (-0.48f * restBack) + (0.50f * restThumbBasis));
        if (thumbA >= 0 && thumbB >= 0)
        {
            Vector3 tv = restPos[thumbB] - restPos[thumbA];
            if (tv.LengthSquared() > 1e-6f)
            {
                restThumbDir = Vector3.Normalize(tv);
            }
        }

        return new HandRigCache(
            isLeft,
            handIdx,
            thumbA,
            thumbB,
            index,
            middle,
            ring,
            pinky,
            hasPalmBasis,
            restOut,
            restBack,
            restThumbBasis,
            restThumbDir);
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

    private static HandPoseOutput SanitizeHandPose(HandPoseOutput raw)
    {
        ArmIkTarget leftArm = SanitizeArmTarget(raw.LeftArm);
        ArmIkTarget rightArm = SanitizeArmTarget(raw.RightArm);
        HandPoseTarget leftHand = SanitizeHandTarget(raw.LeftHand);
        HandPoseTarget rightHand = SanitizeHandTarget(raw.RightHand);
        float spineWeight = SanitizeUnit(raw.SpineWeight);
        Quaternion spineDelta = SanitizeQuaternion(raw.SpineRotationDelta);

        bool hasAny = raw.HasAnyActive && (
            spineWeight > 1e-4f
            || leftArm.ArmWeight > 1e-4f
            || leftArm.WristWeight > 1e-4f
            || rightArm.ArmWeight > 1e-4f
            || rightArm.WristWeight > 1e-4f
            || leftHand.Weight > 1e-4f
            || rightHand.Weight > 1e-4f);

        return hasAny
            ? new HandPoseOutput(true, leftArm, rightArm, leftHand, rightHand, spineWeight, spineDelta)
            : HandPoseOutput.Empty;
    }

    private static ArmIkTarget SanitizeArmTarget(ArmIkTarget raw)
    {
        Vector3 offset = IsFinite(raw.WristOffsetFromHeadMeters.X, raw.WristOffsetFromHeadMeters.Y, raw.WristOffsetFromHeadMeters.Z)
            ? raw.WristOffsetFromHeadMeters
            : Vector3.Zero;

        return new ArmIkTarget(
            SanitizeUnit(raw.ArmWeight),
            raw.UseDirectArmRotations,
            offset,
            SanitizeQuaternion(raw.ClavicleDelta),
            SanitizeQuaternion(raw.UpperArmModelRotation),
            SanitizeQuaternion(raw.ForearmModelRotation),
            SanitizeUnit(raw.WristWeight),
            SanitizeQuaternion(raw.WristModelRotation));
    }

    private static HandPoseTarget SanitizeHandTarget(HandPoseTarget raw)
    {
        float w = SanitizeUnit(raw.Weight);
        Vector3 thumbDir = raw.ThumbDirInPalm;
        if (!IsFinite(thumbDir.X, thumbDir.Y, thumbDir.Z) || thumbDir.LengthSquared() < MinQuaternionLengthSquared)
        {
            thumbDir = HandPoseTarget.Empty.ThumbDirInPalm;
        }
        else
        {
            thumbDir = Vector3.Normalize(thumbDir);
        }

        float distal = float.IsFinite(raw.ThumbDistalCurlRad) ? raw.ThumbDistalCurlRad : 0f;
        return new HandPoseTarget(
            w,
            thumbDir,
            distal,
            SanitizeFinger(raw.Index),
            SanitizeFinger(raw.Middle),
            SanitizeFinger(raw.Ring),
            SanitizeFinger(raw.Pinky));
    }

    private static FingerCurlTarget SanitizeFinger(FingerCurlTarget raw)
    {
        return new FingerCurlTarget(
            float.IsFinite(raw.McpCurlRad) ? raw.McpCurlRad : 0f,
            float.IsFinite(raw.McpSplayRad) ? raw.McpSplayRad : 0f,
            float.IsFinite(raw.PipCurlRad) ? raw.PipCurlRad : 0f,
            float.IsFinite(raw.DipCurlRad) ? raw.DipCurlRad : 0f);
    }

    private static float SanitizeUnit(float value)
    {
        return float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
    }

    private enum TargetMatchKind
    {
        None = 0,
        GposeActor = 1,
        StreamRig = 2,
    }

    private readonly record struct SkeletonCacheKey(nint SkeletonAddress, int BoneCount);

    private readonly record struct ArmRigCache(
        int ClavicleIdx,
        int UpperArmIdx,
        int ForearmIdx,
        int HandIdx,
        float UpperArmLength,
        float ForearmLength,
        Quaternion UpperCanonToRest,
        Quaternion ForearmCanonToRest,
        Quaternion HandCanonToRest);

    private readonly record struct FingerRigCache(int BoneAIdx, int BoneBIdx, int BoneCIdx);

    private readonly record struct HandRigCache(
        bool IsLeft,
        int HandIdx,
        int ThumbAIdx,
        int ThumbBIdx,
        FingerRigCache Index,
        FingerRigCache Middle,
        FingerRigCache Ring,
        FingerRigCache Pinky,
        bool HasPalmBasis,
        Vector3 RestPalmOut,
        Vector3 RestPalmBack,
        Vector3 RestPalmThumb,
        Vector3 RestThumbDir);

    private sealed record HandArmRigCache(
        int HaraIdx,
        int SpineAIdx,
        int SpineBIdx,
        int SpineCIdx,
        int HeadIdx,
        ArmRigCache LeftArm,
        ArmRigCache RightArm,
        HandRigCache LeftHand,
        HandRigCache RightHand);

    private sealed record SkeletonCacheEntry(
        int BoneCount,
        string[] BoneNames,
        Dictionary<string, int> BoneIndexByName,
        short[] ParentIndices,
        short[] RootIndices,
        Quaternion[] RefLocalRotations,
        Quaternion[] RestModelRotations,
        Vector3[] RestModelPositions,
        HandArmRigCache HandArmRig);

    private sealed record ActivePoseSnapshot(
        BoneDelta[] LocalDeltas,
        Quaternion HeadRotationModelSpace,
        Quaternion LeftEyeRotationModelSpace,
        Quaternion RightEyeRotationModelSpace,
        HandPoseOutput HandPose);
}
