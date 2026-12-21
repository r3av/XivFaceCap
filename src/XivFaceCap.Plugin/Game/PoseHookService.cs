using System.Numerics;
using System.Runtime.InteropServices;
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

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Hooks <see cref="Skeleton.FinishAnimation"/> and acts as the single Havok pose writer
/// for both live GPose tracking (Feature A) and stream-rig rendering (Feature B).
/// Raw pointer access is quarantined to this file alongside SkeletonScanner and CharaViewRigService.
/// </summary>
public sealed unsafe class PoseHookService : IDisposable
{
    private const string JawBoneName = "j_f_ago";
    private const string HeadBoneName = "j_kao";
    private const string LeftEyeBoneName = "j_f_eye_l";
    private const string RightEyeBoneName = "j_f_eye_r";

    private const int MaxPartialSkeletons = 64;
    private const int MaxBonesPerPartialSkeleton = 4096;
    private const int MaxCachedSkeletons = 8;
    private const float MinQuaternionLengthSquared = 1e-12f;
    private const float NonIdentityVectorLengthSquared = 1e-8f;

    private static readonly ActivePoseSnapshot EmptySnapshot = new([], Quaternion.Identity, Quaternion.Identity, Quaternion.Identity);

    [ThreadStatic]
    private static List<BoneDelta>? t_hookScratchDeltas;

    private readonly IGameInteropProvider _gameInteropProvider;
    private readonly IPluginLog _log;
    private readonly Lock _cacheLock = new();
    private readonly Dictionary<SkeletonCacheKey, Dictionary<string, int>> _boneIndexCache = new(MaxCachedSkeletons);
    private readonly List<BoneDelta> _scratchDeltas = [];

    private Hook<FinishAnimationDelegate>? _finishAnimationHook;
    private ActivePoseSnapshot _activeSnapshot = EmptySnapshot;
    private nint _targetCharacterBaseAddress;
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

    public PoseHookService(IGameInteropProvider gameInteropProvider, IPluginLog log)
    {
        ArgumentNullException.ThrowIfNull(gameInteropProvider);
        ArgumentNullException.ThrowIfNull(log);

        _gameInteropProvider = gameInteropProvider;
        _log = log;

        try
        {
            nint address = Skeleton.Addresses.FinishAnimation.Value;
            if (address == nint.Zero)
            {
                IsHookInitialized = false;
                HookError = "Skeleton.FinishAnimation address resolved to zero.";
                _log.Warning("{Message}", HookError);
                return;
            }

            _finishAnimationHook = _gameInteropProvider.HookFromAddress<FinishAnimationDelegate>(address, OnFinishAnimation);
            _finishAnimationHook.Enable();
            IsHookInitialized = true;
            HookError = string.Empty;
            _log.Information("Initialized Skeleton.FinishAnimation hook at 0x{Address:X}.", address);
        }
        catch (Exception ex)
        {
            Hook<FinishAnimationDelegate>? failedHook = Interlocked.Exchange(ref _finishAnimationHook, null);
            if (failedHook is not null)
            {
                try
                {
                    failedHook.Dispose();
                }
                catch (Exception disposeEx)
                {
                    _log.Warning(disposeEx, "Failed to dispose partially initialized Skeleton.FinishAnimation hook.");
                }
            }

            IsHookInitialized = false;
            HookError = $"Failed to initialize Skeleton.FinishAnimation hook: {ex.Message}";
            _log.Error(ex, "Failed to initialize Skeleton.FinishAnimation hook.");
        }
    }

    public bool IsHookInitialized { get; }

    public string HookError { get; }

    public bool IsEnabled
    {
        get => Volatile.Read(ref _isEnabled);
        set
        {
            Volatile.Write(ref _isEnabled, value);
            if (!value)
            {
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
        bool suspendForBootstrap)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        Volatile.Write(ref _isGPosing, isGPosing);
        Volatile.Write(ref _suspendForBootstrap, suspendForBootstrap);

        nint targetCharacterBase = isGPosing && !suspendForBootstrap
            ? ResolveCharacterBaseAddress(targetActor)
            : nint.Zero;
        Volatile.Write(ref _targetCharacterBaseAddress, targetCharacterBase);

        bool lookAtActive = isGPosing && ReadGposeLookAtCameraActive();
        Volatile.Write(ref _isGposeLookAtCameraActive, lookAtActive);

        if (!isGPosing || suspendForBootstrap || targetCharacterBase == nint.Zero || !Volatile.Read(ref _isEnabled))
        {
            Volatile.Write(ref _lastAppliedBoneCount, 0);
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
                    if (!string.IsNullOrEmpty(raw.BoneName))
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
        Volatile.Write(ref _targetCharacterBaseAddress, nint.Zero);
        Volatile.Write(ref _isGposeLookAtCameraActive, false);
        Volatile.Write(ref _lastAppliedBoneCount, 0);
        Volatile.Write(ref _activeSnapshot, EmptySnapshot);

        Hook<FinishAnimationDelegate>? hook = Volatile.Read(ref _finishAnimationHook);
        if (hook is not null)
        {
            try
            {
                hook.Disable();
            }
            catch (Exception ex)
            {
                _log.Warning(ex, "Failed to disable Skeleton.FinishAnimation hook during dispose.");
            }

            try
            {
                hook.Dispose();
            }
            catch (Exception ex)
            {
                _log.Warning(ex, "Failed to dispose Skeleton.FinishAnimation hook during dispose.");
            }
        }

        Volatile.Write(ref _finishAnimationHook, null);

        lock (_cacheLock)
        {
            _boneIndexCache.Clear();
        }
    }

    private void OnFinishAnimation(Skeleton* skeleton, float deltaTime)
    {
        Hook<FinishAnimationDelegate>? hook = Volatile.Read(ref _finishAnimationHook);
        FinishAnimationDelegate? original = hook?.Original;
        original?.Invoke(skeleton, deltaTime);

        try
        {
            if (Volatile.Read(ref _disposed) != 0
                || !Volatile.Read(ref _isEnabled)
                || !Volatile.Read(ref _isGPosing)
                || Volatile.Read(ref _suspendForBootstrap)
                || skeleton == null)
            {
                return;
            }

            nint targetCharacterBase = Volatile.Read(ref _targetCharacterBaseAddress);
            if (targetCharacterBase == nint.Zero || (nint)skeleton->Owner != targetCharacterBase)
            {
                return;
            }

            ActivePoseSnapshot snapshot = Volatile.Read(ref _activeSnapshot);
            bool hasHead = IsNonIdentity(snapshot.HeadRotationModelSpace);
            bool hasLeftEye = IsNonIdentity(snapshot.LeftEyeRotationModelSpace);
            bool hasRightEye = IsNonIdentity(snapshot.RightEyeRotationModelSpace);
            bool hasModelDeltas = hasHead || hasLeftEye || hasRightEye;

            if (snapshot.LocalDeltas.Length == 0 && !hasModelDeltas)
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
            hkArray<hkQsTransformf>* rootModelPose = null;

            hkaPose* rootPose = skeleton->PartialSkeletons[0].GetHavokPose(0);
            if (rootPose != null && rootPose->Skeleton != null)
            {
                Dictionary<string, int>? rootBoneMap = GetOrBuildBoneIndexMap(rootPose->Skeleton);
                if (hasHead && rootBoneMap is not null && rootBoneMap.TryGetValue(HeadBoneName, out int headIdx))
                {
                    headBoneIndexInRoot = headIdx;
                    headAppliedOnRoot = true;
                }

                if (!hasModelDeltas)
                {
                    totalApplied += WriteFaceDeltasInternal(rootPose, snapshot.LocalDeltas);
                }
                else
                {
                    ReadOnlySpan<BoneDelta> rootCombined = BuildPartialPoseDeltas(rootPose, in snapshot, hasHead, hasLeftEye, hasRightEye);
                    totalApplied += WriteFaceDeltasInternal(rootPose, rootCombined);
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

                bool shouldReparentToHead = headAppliedOnRoot
                    && rootPose != null
                    && rootModelPose != null
                    && IsHeadAttachedSingleRootPartial(partial, pose->Skeleton, rootPose->Skeleton, rootModelPose->Length, headBoneIndexInRoot);

                if (shouldReparentToHead)
                {
                    // Build eye/face deltas before reparenting the partial root so eye rotations remain face-relative.
                    ReadOnlySpan<BoneDelta> combined = hasLeftEye || hasRightEye
                        ? BuildPartialPoseDeltas(pose, in snapshot, hasHead: false, hasLeftEye, hasRightEye)
                        : snapshot.LocalDeltas;

                    bool reparented = ReparentPartialRoot(pose, partial->ConnectedBoneIndex, &rootModelPose->Data[partial->ConnectedParentBoneIndex]);
                    if (combined.Length > 0)
                    {
                        totalApplied += WriteFaceDeltasInternal(pose, combined);
                    }
                    else if (reparented)
                    {
                        pose->ModelInSync = 0;
                        pose->SyncModelSpace();
                    }

                    continue;
                }

                bool applyHeadHere = !headAppliedOnRoot && hasHead;
                if (!applyHeadHere && !hasLeftEye && !hasRightEye)
                {
                    totalApplied += WriteFaceDeltasInternal(pose, snapshot.LocalDeltas);
                    continue;
                }

                ReadOnlySpan<BoneDelta> fallbackCombined = BuildPartialPoseDeltas(pose, in snapshot, applyHeadHere, hasLeftEye, hasRightEye);
                totalApplied += WriteFaceDeltasInternal(pose, fallbackCombined);
            }

            Volatile.Write(ref _lastAppliedBoneCount, totalApplied);
        }
        catch (Exception ex)
        {
            if (Interlocked.Exchange(ref _loggedHookError, 1) == 0)
            {
                _log.Error(ex, "Unhandled exception while applying facial bone deltas in Skeleton.FinishAnimation hook.");
            }
        }
    }

    private int WriteFaceDeltasInternal(hkaPose* targetPose, ReadOnlySpan<BoneDelta> deltas)
    {
        if (targetPose == null || targetPose->Skeleton == null || deltas.IsEmpty)
        {
            return 0;
        }

        Dictionary<string, int>? boneMap = GetOrBuildBoneIndexMap(targetPose->Skeleton);
        if (boneMap is null || boneMap.Count == 0)
        {
            return 0;
        }

        int boneCount = targetPose->Skeleton->Bones.Length;
        if (boneCount <= 0 || boneCount > MaxBonesPerPartialSkeleton)
        {
            return 0;
        }

        bool hasAnyMatch = false;
        for (int i = 0; i < deltas.Length; i++)
        {
            ref readonly BoneDelta probe = ref deltas[i];
            if (!string.IsNullOrEmpty(probe.BoneName)
                && boneMap.TryGetValue(probe.BoneName, out int probeIdx)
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

        hkArray<hkQsTransformf>* localPose = TryAccessWritableLocalPoseArray(targetPose, boneCount);
        bool usePerBoneAccessor = localPose == null && hkaPose.Addresses.AccessBoneLocalSpace.Value != nint.Zero;
        if (localPose == null && !usePerBoneAccessor)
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
            if (string.IsNullOrEmpty(delta.BoneName) || !boneMap.TryGetValue(delta.BoneName, out int boneIndex))
            {
                continue;
            }

            if ((uint)boneIndex >= (uint)poseLength)
            {
                continue;
            }

            hkQsTransformf* transform = localPose != null
                ? &localPose->Data[boneIndex]
                : targetPose->AccessBoneLocalSpace(boneIndex);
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

    private static bool IsHeadAttachedSingleRootPartial(
        PartialSkeleton* partial,
        hkaSkeleton* childSkeleton,
        hkaSkeleton* rootSkeleton,
        int rootModelPoseLength,
        int headBoneIndexInRoot)
    {
        if (partial == null || childSkeleton == null || rootSkeleton == null || headBoneIndexInRoot < 0)
        {
            return false;
        }

        int connectedBone = partial->ConnectedBoneIndex;
        int connectedParent = partial->ConnectedParentBoneIndex;
        if ((uint)connectedBone >= (uint)childSkeleton->Bones.Length
            || (uint)connectedParent >= (uint)rootModelPoseLength
            || childSkeleton->ParentIndices.Data == null
            || childSkeleton->ParentIndices.Length != childSkeleton->Bones.Length
            || rootSkeleton->ParentIndices.Data == null
            || rootSkeleton->ParentIndices.Length <= connectedParent)
        {
            return false;
        }

        if (childSkeleton->ParentIndices.Data[connectedBone] != -1)
        {
            return false;
        }

        int cursor = connectedParent;
        int hops = 0;
        int rootLen = rootSkeleton->ParentIndices.Length;
        while (cursor >= 0 && cursor < rootLen && hops < rootLen)
        {
            if (cursor == headBoneIndexInRoot)
            {
                return true;
            }

            cursor = rootSkeleton->ParentIndices.Data[cursor];
            hops++;
        }

        return false;
    }

    private static bool ReparentPartialRoot(hkaPose* pose, int connectedBoneIndex, hkQsTransformf* parentModelTransform)
    {
        if (pose == null || pose->Skeleton == null || parentModelTransform == null)
        {
            return false;
        }

        int boneCount = pose->Skeleton->Bones.Length;
        if ((uint)connectedBoneIndex >= (uint)boneCount || boneCount > MaxBonesPerPartialSkeleton)
        {
            return false;
        }

        hkQsTransformf* target = null;
        hkArray<hkQsTransformf>* localPose = TryAccessWritableLocalPoseArray(pose, boneCount);
        if (localPose != null)
        {
            target = &localPose->Data[connectedBoneIndex];
        }
        else if (hkaPose.Addresses.AccessBoneLocalSpace.Value != nint.Zero)
        {
            target = pose->AccessBoneLocalSpace(connectedBoneIndex);
        }
        else if (pose->LocalPose.Data != null && (uint)connectedBoneIndex < (uint)pose->LocalPose.Length)
        {
            target = &pose->LocalPose.Data[connectedBoneIndex];
            pose->LocalInSync = 1;
        }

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
        return true;
    }

    private Dictionary<string, int>? GetOrBuildBoneIndexMap(hkaSkeleton* hkaSkel)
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
            if (_boneIndexCache.TryGetValue(key, out Dictionary<string, int>? cached))
            {
                return cached;
            }
        }

        var built = new Dictionary<string, int>(boneCount, StringComparer.Ordinal);
        for (int i = 0; i < boneCount; i++)
        {
            hkaBone bone = hkaSkel->Bones.Data[i];
            nuint pointerBits = (nuint)bone.Name.StringAndFlag & ~(nuint)1;
            if (pointerBits == 0)
            {
                continue;
            }

            string? name = bone.Name.String;
            if (string.IsNullOrEmpty(name))
            {
                continue;
            }

            built.TryAdd(name, i);
        }

        lock (_cacheLock)
        {
            if (_boneIndexCache.TryGetValue(key, out Dictionary<string, int>? existing))
            {
                return existing;
            }

            if (_boneIndexCache.Count >= MaxCachedSkeletons)
            {
                _boneIndexCache.Clear();
            }

            _boneIndexCache[key] = built;
            return built;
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

    private static void ComposeRotationIfNonIdentity(
        List<BoneDelta> deltas,
        string boneName,
        Quaternion rawRotation)
    {
        Quaternion sanitized = SanitizeQuaternion(rawRotation);
        if (!IsNonIdentity(sanitized))
        {
            return;
        }

        for (int i = 0; i < deltas.Count; i++)
        {
            if (string.Equals(deltas[i].BoneName, boneName, StringComparison.OrdinalIgnoreCase))
            {
                BoneDelta existing = deltas[i];
                Quaternion composed = SanitizeQuaternion(existing.RotationDelta * sanitized);
                deltas[i] = existing with { RotationDelta = composed };
                return;
            }
        }

        deltas.Add(new BoneDelta(boneName, Vector3.Zero, sanitized));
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

    private ReadOnlySpan<BoneDelta> BuildPartialPoseDeltas(
        hkaPose* targetPose,
        in ActivePoseSnapshot snapshot,
        bool hasHead,
        bool hasLeftEye,
        bool hasRightEye)
    {
        List<BoneDelta> combined = t_hookScratchDeltas ??= [];
        combined.Clear();
        combined.AddRange(snapshot.LocalDeltas);

        if (targetPose == null || targetPose->Skeleton == null)
        {
            return CollectionsMarshal.AsSpan(combined);
        }

        Dictionary<string, int>? boneMap = GetOrBuildBoneIndexMap(targetPose->Skeleton);
        if (boneMap is null || boneMap.Count == 0)
        {
            return CollectionsMarshal.AsSpan(combined);
        }

        hkArray<hkQsTransformf>* modelPose = targetPose->ModelInSync != 0
            ? &targetPose->ModelPose
            : targetPose->GetSyncedPoseModelSpace();
        if (modelPose == null || modelPose->Data == null || modelPose->Length <= 0 || modelPose->Length > MaxBonesPerPartialSkeleton)
        {
            modelPose = &targetPose->ModelPose;
        }

        if (modelPose->Data == null || modelPose->Length <= 0 || modelPose->Length > MaxBonesPerPartialSkeleton)
        {
            return CollectionsMarshal.AsSpan(combined);
        }

        if (hasHead)
        {
            AppendModelSpaceRotation(combined, boneMap, modelPose, HeadBoneName, snapshot.HeadRotationModelSpace);
        }

        if (hasLeftEye)
        {
            AppendModelSpaceRotation(combined, boneMap, modelPose, LeftEyeBoneName, snapshot.LeftEyeRotationModelSpace);
        }

        if (hasRightEye)
        {
            AppendModelSpaceRotation(combined, boneMap, modelPose, RightEyeBoneName, snapshot.RightEyeRotationModelSpace);
        }

        return CollectionsMarshal.AsSpan(combined);
    }

    private static void AppendModelSpaceRotation(
        List<BoneDelta> combined,
        Dictionary<string, int> boneMap,
        hkArray<hkQsTransformf>* modelPose,
        string boneName,
        Quaternion modelDelta)
    {
        if (!boneMap.TryGetValue(boneName, out int boneIndex) || (uint)boneIndex >= (uint)modelPose->Length)
        {
            return;
        }

        hkQsTransformf* modelTransform = &modelPose->Data[boneIndex];
        Quaternion qModel = SanitizeQuaternion(
            modelTransform->Rotation.X,
            modelTransform->Rotation.Y,
            modelTransform->Rotation.Z,
            modelTransform->Rotation.W);

        // Q'_model = modelDelta * Q_model  =>  q'_local = q_local * (Q_model^-1 * modelDelta * Q_model)
        Quaternion deltaLocal = SanitizeQuaternion(Quaternion.Inverse(qModel) * modelDelta * qModel);
        ComposeRotationIfNonIdentity(combined, boneName, deltaLocal);
    }

    private readonly record struct SkeletonCacheKey(nint SkeletonAddress, int BoneCount);

    private sealed record ActivePoseSnapshot(
        BoneDelta[] LocalDeltas,
        Quaternion HeadRotationModelSpace,
        Quaternion LeftEyeRotationModelSpace,
        Quaternion RightEyeRotationModelSpace);
}
