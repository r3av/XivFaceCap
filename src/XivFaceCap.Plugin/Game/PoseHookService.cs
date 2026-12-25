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
/// facial expression deltas and head-aligned rotations after IK and physics evaluate.
/// Raw pointer access is quarantined to this file alongside SkeletonScanner and CharaViewRigService.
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
        BodyPoseOutput.Empty);

    private readonly IGameInteropProvider _gameInteropProvider;
    private readonly IPluginLog _log;
    private readonly Lock _cacheLock = new();
    private readonly Dictionary<SkeletonCacheKey, SkeletonCacheEntry> _skeletonCache = new(MaxCachedSkeletons);
    private readonly List<BoneDelta> _scratchDeltas = [];

    private Hook<FinishAnimationDelegate>? _finishAnimationHook;
    private Hook<UpdateBonePhysicsDelegate>? _updateBonePhysicsHook;
    private ActivePoseSnapshot _activeSnapshot = EmptySnapshot;
    private nint _targetCharacterBaseAddress;
    private nint _frameTargetSkeleton;
    private bool _isEnabled;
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
                Volatile.Write(ref _frameTargetSkeleton, nint.Zero);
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
        BodyPoseOutput? bodyPose = null)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        Volatile.Write(ref _isGPosing, isGPosing);
        Volatile.Write(ref _suspendForBootstrap, suspendForBootstrap);

        nint previousTarget = Volatile.Read(ref _targetCharacterBaseAddress);
        nint targetCharacterBase = isGPosing && !suspendForBootstrap
            ? ResolveCharacterBaseAddress(targetActor)
            : nint.Zero;
        Volatile.Write(ref _targetCharacterBaseAddress, targetCharacterBase);

        bool lookAtActive = isGPosing && ReadGposeLookAtCameraActive();
        Volatile.Write(ref _isGposeLookAtCameraActive, lookAtActive);

        if (!isGPosing
            || suspendForBootstrap
            || targetCharacterBase == nint.Zero
            || !Volatile.Read(ref _isEnabled))
        {
            Volatile.Write(ref _frameTargetSkeleton, nint.Zero);
            Volatile.Write(ref _lastAppliedBoneCount, 0);
        }
        else if (targetCharacterBase != previousTarget)
        {
            Volatile.Write(ref _frameTargetSkeleton, nint.Zero);
        }

        if (IsPoseLocked)
        {
            return;
        }

        _scratchDeltas.Clear();

        Quaternion modelHead = Quaternion.Identity;
        Quaternion modelLeftEye = Quaternion.Identity;
        Quaternion modelRightEye = Quaternion.Identity;
        BodyPoseOutput safeBodyPose = BodyPoseOutput.Empty;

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
            if (bodyPose is { HasAnyActive: true })
            {
                safeBodyPose = SanitizeBodyPose(bodyPose);
            }
        }

        BoneDelta[] localDeltas = _scratchDeltas.Count == 0 ? [] : _scratchDeltas.ToArray();
        Volatile.Write(ref _activeSnapshot, new ActivePoseSnapshot(localDeltas, modelHead, modelLeftEye, modelRightEye, safeBodyPose));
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
        Volatile.Write(ref _targetCharacterBaseAddress, nint.Zero);
        Volatile.Write(ref _frameTargetSkeleton, nint.Zero);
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
            if (!ShouldProcessTarget(skeleton))
            {
                return;
            }

            if (Volatile.Read(ref _updateBonePhysicsHook) is not null)
            {
                // Hand off the verified target skeleton to the post-IK/post-physics UpdateBonePhysics hook.
                Volatile.Write(ref _frameTargetSkeleton, (nint)skeleton);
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
            nint skeletonPtr = Interlocked.Exchange(ref _frameTargetSkeleton, nint.Zero);
            if (skeletonPtr == nint.Zero)
            {
                return result;
            }

            Skeleton* skeleton = (Skeleton*)skeletonPtr;
            if (!ShouldProcessTarget(skeleton))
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

    private bool ShouldProcessTarget(Skeleton* skeleton)
    {
        if (Volatile.Read(ref _disposed) != 0
            || !Volatile.Read(ref _isEnabled)
            || !Volatile.Read(ref _isGPosing)
            || Volatile.Read(ref _suspendForBootstrap)
            || skeleton == null)
        {
            return false;
        }

        nint targetCharacterBase = Volatile.Read(ref _targetCharacterBaseAddress);
        return targetCharacterBase != nint.Zero && (nint)skeleton->Owner == targetCharacterBase;
    }

    private void ApplyPoseToSkeleton(Skeleton* skeleton)
    {
        ActivePoseSnapshot snapshot = Volatile.Read(ref _activeSnapshot);
        BodyPoseOutput body = snapshot.BodyPose;
        bool hasHead = IsNonIdentity(snapshot.HeadRotationModelSpace);
        bool hasLeftEye = IsNonIdentity(snapshot.LeftEyeRotationModelSpace);
        bool hasRightEye = IsNonIdentity(snapshot.RightEyeRotationModelSpace);
        bool hasBody = body.HasAnyActive;

        if (snapshot.LocalDeltas.Length == 0 && !hasHead && !hasLeftEye && !hasRightEye && !hasBody)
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
        bool bodyAppliedOnRoot = false;
        int headBoneIndexInRoot = -1;
        int neckBoneIndexInRoot = -1;
        int spineRootIndexInRoot = -1;
        SkeletonCacheEntry? rootCache = null;
        hkArray<hkQsTransformf>* rootModelPose = null;

        hkaPose* rootPose = skeleton->PartialSkeletons[0].GetHavokPose(0);
        if (rootPose != null && rootPose->Skeleton != null)
        {
            rootCache = GetOrBuildSkeletonCache(rootPose->Skeleton);
            if (rootCache is not null)
            {
                spineRootIndexInRoot = rootCache.BodyRig.SpineAIdx;
                if (rootCache.BoneIndexByName.TryGetValue(HeadBoneName, out int foundHead))
                {
                    headBoneIndexInRoot = foundHead;
                }

                if (rootCache.BoneIndexByName.TryGetValue(NeckBoneName, out int foundNeck))
                {
                    neckBoneIndexInRoot = foundNeck;
                }

                Quaternion stanceRotation = Quaternion.Identity;
                if (hasBody)
                {
                    stanceRotation = ReadStanceRotation(rootPose, rootCache);
                    int spineApplied = ApplySpineRotations(rootPose, rootCache, body);
                    if (spineApplied > 0)
                    {
                        bodyAppliedOnRoot = true;
                        totalApplied += spineApplied;
                    }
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

                if (hasBody)
                {
                    int armHandApplied = 0;
                    armHandApplied += ApplyArmRotations(rootPose, rootCache, rootCache.BodyRig.LeftArm, body.LeftArm, stanceRotation);
                    armHandApplied += ApplyArmRotations(rootPose, rootCache, rootCache.BodyRig.RightArm, body.RightArm, stanceRotation);
                    armHandApplied += ApplyHandRotations(rootPose, rootCache, rootCache.BodyRig.LeftHand, body.LeftHand);
                    armHandApplied += ApplyHandRotations(rootPose, rootCache, rootCache.BodyRig.RightHand, body.RightHand);
                    if (armHandApplied > 0)
                    {
                        bodyAppliedOnRoot = true;
                        totalApplied += armHandApplied;
                    }

                    if (bodyAppliedOnRoot)
                    {
                        rootPose->SyncModelSpace();
                    }
                }
            }

            if (snapshot.LocalDeltas.Length > 0)
            {
                totalApplied += WriteFaceDeltasInternal(rootPose, snapshot.LocalDeltas);
            }

            if (hasLeftEye || hasRightEye)
            {
                if (rootCache is not null)
                {
                    totalApplied += ApplyEyeRotationsOnPose(
                        rootPose,
                        rootCache,
                        snapshot.LeftEyeRotationModelSpace,
                        snapshot.RightEyeRotationModelSpace,
                        Quaternion.Identity);
                }
            }

            if (headAppliedOnRoot || bodyAppliedOnRoot)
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
            bool reparented = false;
            Quaternion eyeParentOffset = Quaternion.Identity;

            if ((headAppliedOnRoot || bodyAppliedOnRoot) && rootCache is not null && rootModelPose != null && childCache is not null)
            {
                reparented = TryReparentChildPartialToRoot(
                    partial,
                    pose,
                    childCache,
                    rootCache,
                    rootModelPose,
                    headBoneIndexInRoot,
                    neckBoneIndexInRoot,
                    bodyAppliedOnRoot ? spineRootIndexInRoot : -1,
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

    private static Quaternion ReadStanceRotation(hkaPose* pose, SkeletonCacheEntry cache)
    {
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return Quaternion.Identity;
        }

        int refIdx = cache.BodyRig.HaraIdx >= 0 ? cache.BodyRig.HaraIdx : cache.BodyRig.SpineAIdx;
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

    private static int ApplySpineRotations(hkaPose* pose, SkeletonCacheEntry cache, BodyPoseOutput body)
    {
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero || body.SpineWeight <= 1e-4f)
        {
            return 0;
        }

        Quaternion totalDelta = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, body.SpineRotationDelta, Math.Clamp(body.SpineWeight, 0f, 1f)));
        if (!IsNonIdentity(totalDelta))
        {
            return 0;
        }

        int applied = 0;
        if (cache.BodyRig.SpineAIdx >= 0)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.20f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[cache.BodyRig.SpineAIdx], cache.BodyRig.SpineAIdx, part))
            {
                applied++;
            }
        }

        if (cache.BodyRig.SpineBIdx >= 0)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.35f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[cache.BodyRig.SpineBIdx], cache.BodyRig.SpineBIdx, part))
            {
                applied++;
            }
        }

        if (cache.BodyRig.SpineCIdx >= 0)
        {
            Quaternion part = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, totalDelta, 0.45f));
            if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[cache.BodyRig.SpineCIdx], cache.BodyRig.SpineCIdx, part))
            {
                applied++;
            }
        }

        return applied;
    }

    private static int ApplyArmRotations(
        hkaPose* pose,
        SkeletonCacheEntry cache,
        ArmRigCache rig,
        ArmPoseTarget target,
        Quaternion stanceRotation)
    {
        if (pose == null || hkaPose.Addresses.AccessBoneModelSpace.Value == nint.Zero)
        {
            return 0;
        }

        int applied = 0;
        if (target.UpperArmWeight > 1e-4f)
        {
            float w = Math.Clamp(target.UpperArmWeight, 0f, 1f);
            if (rig.ClavicleIdx >= 0)
            {
                Quaternion clavDelta = SanitizeQuaternion(Quaternion.Slerp(Quaternion.Identity, target.ClavicleDelta, w));
                if (ApplyHeadAlignedModelRotation(pose, cache.RestModelRotations[rig.ClavicleIdx], rig.ClavicleIdx, clavDelta))
                {
                    applied++;
                }
            }

            if (rig.UpperArmIdx >= 0)
            {
                Quaternion qDesired = SanitizeQuaternion(
                    stanceRotation * target.UpperArmModelRotation * Quaternion.Conjugate(rig.UpperCanonToRest) * cache.RestModelRotations[rig.UpperArmIdx]);
                if (ApplyModelRotationTarget(pose, rig.UpperArmIdx, qDesired, w))
                {
                    applied++;
                }
            }
        }

        if (target.ForearmWeight > 1e-4f && rig.ForearmIdx >= 0)
        {
            float w = Math.Clamp(target.ForearmWeight, 0f, 1f);
            Quaternion qDesired = SanitizeQuaternion(
                stanceRotation * target.ForearmModelRotation * Quaternion.Conjugate(rig.ForearmCanonToRest) * cache.RestModelRotations[rig.ForearmIdx]);
            if (ApplyModelRotationTarget(pose, rig.ForearmIdx, qDesired, w))
            {
                applied++;
            }
        }

        if (target.WristWeight > 1e-4f && rig.HandIdx >= 0)
        {
            float w = Math.Clamp(target.WristWeight, 0f, 1f);
            Quaternion qDesired = SanitizeQuaternion(
                stanceRotation * target.WristModelRotation * Quaternion.Conjugate(rig.HandCanonToRest) * cache.RestModelRotations[rig.HandIdx]);
            if (ApplyModelRotationTarget(pose, rig.HandIdx, qDesired, w))
            {
                applied++;
            }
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
        Quaternion qSwing = BodyHandRigSolver.FromToRotation(dRestNow, dTarget);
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
        int spineRootIndexInRoot,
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

            bool inHead = IsBoneInHeadHierarchy(rootCache, connectedParent, headBoneIndexInRoot, neckBoneIndexInRoot);
            bool inMovedBody = spineRootIndexInRoot >= 0 && IsBoneInSubtree(rootCache, connectedParent, spineRootIndexInRoot);
            if (!inHead && !inMovedBody)
            {
                return false;
            }

            if (ReparentBoneModelSpace(pose, connectedBone, &rootModelPose->Data[connectedParent]))
            {
                if (inHead)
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

            bool inHead = IsBoneInHeadHierarchy(rootCache, parentIdx, headBoneIndexInRoot, neckBoneIndexInRoot);
            bool inMovedBody = spineRootIndexInRoot >= 0 && IsBoneInSubtree(rootCache, parentIdx, spineRootIndexInRoot);
            if (!inHead && !inMovedBody)
            {
                continue;
            }

            if (ReparentBoneModelSpace(pose, rootIdx, &rootModelPose->Data[parentIdx]))
            {
                if (inHead && !headOffsetSet)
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

        BodyRigCache bodyRig = BuildBodyRigCache(indexByName, restModelPositions);

        var entry = new SkeletonCacheEntry(
            boneCount,
            boneNames,
            indexByName,
            parentIndices,
            rootList.ToArray(),
            refLocalRotations,
            restModelRotations,
            restModelPositions,
            bodyRig);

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

    private static BodyRigCache BuildBodyRigCache(Dictionary<string, int> indexByName, Vector3[] restModelPositions)
    {
        int Find(string name) => indexByName.TryGetValue(name, out int idx) ? idx : -1;

        HandRigCache leftHand = BuildHandRig(isLeft: true, indexByName, restModelPositions);
        HandRigCache rightHand = BuildHandRig(isLeft: false, indexByName, restModelPositions);

        return new BodyRigCache(
            HaraIdx: Find(DawntrailBodyBones.RootWaist),
            SpineAIdx: Find(DawntrailBodyBones.SpineA),
            SpineBIdx: Find(DawntrailBodyBones.SpineB),
            SpineCIdx: Find(DawntrailBodyBones.SpineC),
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
        int clavIdx = Find(isLeft ? DawntrailBodyBones.LeftClavicle : DawntrailBodyBones.RightClavicle);
        int upperIdx = Find(isLeft ? DawntrailBodyBones.LeftUpperArm : DawntrailBodyBones.RightUpperArm);
        int foreIdx = Find(isLeft ? DawntrailBodyBones.LeftForearm : DawntrailBodyBones.RightForearm);
        int handIdx = Find(isLeft ? DawntrailBodyBones.LeftHand : DawntrailBodyBones.RightHand);

        Vector3 fallbackUp = Vector3.UnitY;
        Vector3 refUp = handRig.HasPalmBasis ? handRig.RestPalmBack : fallbackUp;

        Quaternion upperCanon = Quaternion.Identity;
        if (upperIdx >= 0 && foreIdx >= 0)
        {
            Vector3 dir = restPos[foreIdx] - restPos[upperIdx];
            if (dir.LengthSquared() > 1e-6f)
            {
                upperCanon = BodyHandRigSolver.BuildLimbBasis(dir, refUp, isLeft);
            }
        }

        Quaternion foreCanon = Quaternion.Identity;
        if (foreIdx >= 0 && handIdx >= 0)
        {
            Vector3 dir = restPos[handIdx] - restPos[foreIdx];
            if (dir.LengthSquared() > 1e-6f)
            {
                foreCanon = BodyHandRigSolver.BuildLimbBasis(dir, refUp, isLeft);
            }
        }

        Quaternion handCanon = handRig.HasPalmBasis
            ? BodyHandRigSolver.BuildLimbBasis(handRig.RestPalmOut, handRig.RestPalmBack, isLeft)
            : foreCanon;

        return new ArmRigCache(clavIdx, upperIdx, foreIdx, handIdx, upperCanon, foreCanon, handCanon);
    }

    private static HandRigCache BuildHandRig(bool isLeft, Dictionary<string, int> indexByName, Vector3[] restPos)
    {
        int Find(string name) => indexByName.TryGetValue(name, out int idx) ? idx : -1;

        int handIdx = Find(isLeft ? DawntrailBodyBones.LeftHand : DawntrailBodyBones.RightHand);
        int thumbA = Find(isLeft ? DawntrailBodyBones.LeftThumbA : DawntrailBodyBones.RightThumbA);
        int thumbB = Find(isLeft ? DawntrailBodyBones.LeftThumbB : DawntrailBodyBones.RightThumbB);

        FingerRigCache index = new(
            Find(isLeft ? DawntrailBodyBones.LeftIndexA : DawntrailBodyBones.RightIndexA),
            Find(isLeft ? DawntrailBodyBones.LeftIndexB : DawntrailBodyBones.RightIndexB),
            Find(isLeft ? DawntrailBodyBones.LeftIndexC : DawntrailBodyBones.RightIndexC));
        FingerRigCache middle = new(
            Find(isLeft ? DawntrailBodyBones.LeftMiddleA : DawntrailBodyBones.RightMiddleA),
            Find(isLeft ? DawntrailBodyBones.LeftMiddleB : DawntrailBodyBones.RightMiddleB),
            Find(isLeft ? DawntrailBodyBones.LeftMiddleC : DawntrailBodyBones.RightMiddleC));
        FingerRigCache ring = new(
            Find(isLeft ? DawntrailBodyBones.LeftRingA : DawntrailBodyBones.RightRingA),
            Find(isLeft ? DawntrailBodyBones.LeftRingB : DawntrailBodyBones.RightRingB),
            Find(isLeft ? DawntrailBodyBones.LeftRingC : DawntrailBodyBones.RightRingC));
        FingerRigCache pinky = new(
            Find(isLeft ? DawntrailBodyBones.LeftPinkyA : DawntrailBodyBones.RightPinkyA),
            Find(isLeft ? DawntrailBodyBones.LeftPinkyB : DawntrailBodyBones.RightPinkyB),
            Find(isLeft ? DawntrailBodyBones.LeftPinkyC : DawntrailBodyBones.RightPinkyC));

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

    private static BodyPoseOutput SanitizeBodyPose(BodyPoseOutput raw)
    {
        float spineW = SanitizeUnit(raw.SpineWeight);
        Quaternion spineQ = SanitizeQuaternion(raw.SpineRotationDelta);
        ArmPoseTarget leftArm = SanitizeArm(raw.LeftArm);
        ArmPoseTarget rightArm = SanitizeArm(raw.RightArm);
        HandPoseTarget leftHand = SanitizeHand(raw.LeftHand);
        HandPoseTarget rightHand = SanitizeHand(raw.RightHand);
        bool hasAny = raw.HasAnyActive && (
            spineW > 1e-4f
            || leftArm.UpperArmWeight > 1e-4f
            || leftArm.ForearmWeight > 1e-4f
            || leftArm.WristWeight > 1e-4f
            || rightArm.UpperArmWeight > 1e-4f
            || rightArm.ForearmWeight > 1e-4f
            || rightArm.WristWeight > 1e-4f
            || leftHand.Weight > 1e-4f
            || rightHand.Weight > 1e-4f);

        return hasAny
            ? new BodyPoseOutput(true, spineW, spineQ, leftArm, rightArm, leftHand, rightHand)
            : BodyPoseOutput.Empty;
    }

    private static ArmPoseTarget SanitizeArm(ArmPoseTarget raw)
    {
        return new ArmPoseTarget(
            SanitizeUnit(raw.UpperArmWeight),
            SanitizeQuaternion(raw.ClavicleDelta),
            SanitizeQuaternion(raw.UpperArmModelRotation),
            SanitizeUnit(raw.ForearmWeight),
            SanitizeQuaternion(raw.ForearmModelRotation),
            SanitizeUnit(raw.WristWeight),
            SanitizeQuaternion(raw.WristModelRotation));
    }

    private static HandPoseTarget SanitizeHand(HandPoseTarget raw)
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

    private readonly record struct SkeletonCacheKey(nint SkeletonAddress, int BoneCount);

    private readonly record struct ArmRigCache(
        int ClavicleIdx,
        int UpperArmIdx,
        int ForearmIdx,
        int HandIdx,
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

    private sealed record BodyRigCache(
        int HaraIdx,
        int SpineAIdx,
        int SpineBIdx,
        int SpineCIdx,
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
        BodyRigCache BodyRig);

    private sealed record ActivePoseSnapshot(
        BoneDelta[] LocalDeltas,
        Quaternion HeadRotationModelSpace,
        Quaternion LeftEyeRotationModelSpace,
        Quaternion RightEyeRotationModelSpace,
        BodyPoseOutput BodyPose);
}
