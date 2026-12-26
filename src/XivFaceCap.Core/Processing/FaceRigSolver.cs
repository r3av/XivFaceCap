using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// C# port of Posegraph's geometric <c>face_rig.py</c> solver.
/// Drives eyelids and jaw from learned Havok <c>.pap</c> animation extremes, drives lips/corners/brows/cheeks/nose
/// from GNM OpenXR-baked ARKit-52 canonical landmark displacements (<see cref="ArkitLandmarkSynthesizer"/>)
/// with learned <c>tr_to_rot</c> coupling, and clamps every bone strictly to game-legal bounds.
/// </summary>
public sealed class FaceRigSolver
{
    public const float GazeDegreesPerCoef = 35.0f;
    public const float DefaultGazeLimitDegrees = 27.5f;
    public const float MinScaleFactor = 0.25f;
    public const float MaxScaleFactor = 4.0f;
    public const float RotationEpsilon = 1e-5f;
    public const float TranslationEpsilon = 1e-6f;

    // Canonical GNM Head v4.0 anchor positions (cm, +X subject left, +Y up, +Z forward)
    // used to fit the similarity transform from FFXIV skeleton meters to canonical cm.
    private static readonly Vector3 CanonicalEyeCenterLeftCm = new(3.1960064f, 3.4811230f, -0.19452913f);
    private static readonly Vector3 CanonicalEyeCenterRightCm = new(-3.1946046f, 3.4862773f, -0.19472881f);
    private static readonly Vector3 CanonicalCornerLeftCm = new(2.4496839f, -3.4362807f, 0.93916500f);
    private static readonly Vector3 CanonicalCornerRightCm = new(-2.4284644f, -3.4437761f, 0.94160807f);

    private const float DegreesToRadians = MathF.PI / 180f;
    private const float RadiansToDegrees = 180f / MathF.PI;
    private const float JawOffsetMetersPerWeight = 0.004f;

    private readonly List<BoneDelta> _outputBuffer = [];

    private CompiledBone[] _bones = [];
    private int[] _fkOrder = [];
    private bool[] _isFollowBone = [];
    private Dictionary<string, int> _boneIndexByName = new(StringComparer.OrdinalIgnoreCase);
    private CompiledExtreme[] _closeL = [];
    private CompiledExtreme[] _closeR = [];
    private CompiledExtreme[] _wideL = [];
    private CompiledExtreme[] _wideR = [];
    private CompiledExtreme[] _squintL = [];
    private CompiledExtreme[] _squintR = [];
    private CompiledExtreme[] _jaw = [];

    private Vector3[] _rv = [];
    private Vector3[] _dt = [];
    private Vector3[] _posRef = [];
    private Quaternion[] _rotRef = [];
    private Vector3[] _posNow = [];
    private Vector3[] _posAfterJaw = [];
    private Quaternion[] _rotNow = [];
    private Vector3[] _workT = [];
    private Quaternion[] _workQ = [];

    private Quaternion _toGameRotation = Quaternion.Identity;
    private float _cmToMeters = 0.01f;
    private float _referenceHeadScale = 1.0f;
    private int _jawBoneIndex = -1;

    public bool HasRig { get; private set; }

    public int BoneCount => _bones.Length;

    public int FollowBindingCount { get; private set; }

    public float EyeGazeLimitDegrees { get; private set; } = DefaultGazeLimitDegrees;

    public void SetProfile(RigPoseProfile? profile)
    {
        Clear();
        if (profile?.FaceRig is not { Bones.Count: > 0 } rig)
        {
            return;
        }

        _referenceHeadScale = float.IsFinite(profile.ReferenceHeadScale) && profile.ReferenceHeadScale > 0f
            ? profile.ReferenceHeadScale
            : 1.0f;

        int n = rig.Bones.Count;
        _bones = new CompiledBone[n];
        _isFollowBone = new bool[n];
        _boneIndexByName = new Dictionary<string, int>(n, StringComparer.OrdinalIgnoreCase);

        for (int i = 0; i < n; i++)
        {
            FaceRigBone src = rig.Bones[i];
            Vector3 refT = ReadVec3(src.RefTranslation);
            Quaternion refQ = ReadQuat(src.RefRotation);
            Vector3 rotMin = ReadVec3(src.RotMin);
            Vector3 rotMax = ReadVec3(src.RotMax);
            Vector3 transMin = ReadVec3(src.TransMin);
            Vector3 transMax = ReadVec3(src.TransMax);
            float[] trToRot = CopyMat9(src.TransToRot);

            string coreName = ExtractBoneCoreName(src.Name, out int sideSign);
            bool isGenuine = DawntrailFacialBones.IsGenuineExpressionBone(src.Name);

            _bones[i] = new CompiledBone(
                src.Name,
                src.ParentIndex >= -1 && src.ParentIndex < n ? src.ParentIndex : -1,
                refT,
                refQ,
                rotMin,
                rotMax,
                transMin,
                transMax,
                trToRot,
                coreName,
                sideSign,
                IsBrowFollowCore(coreName),
                isGenuine);

            if (!string.IsNullOrEmpty(src.Name))
            {
                _boneIndexByName.TryAdd(src.Name, i);
            }
        }

        _fkOrder = BuildTopologicalOrder(_bones);
        _rv = new Vector3[n];
        _dt = new Vector3[n];
        _posRef = new Vector3[n];
        _rotRef = new Quaternion[n];
        _posNow = new Vector3[n];
        _posAfterJaw = new Vector3[n];
        _rotNow = new Quaternion[n];
        _workT = new Vector3[n];
        _workQ = new Quaternion[n];

        for (int i = 0; i < n; i++)
        {
            _workT[i] = _bones[i].RefTranslation;
            _workQ[i] = _bones[i].RefRotation;
        }

        EvaluateFk(_workT, _workQ, _posRef, _rotRef);

        _closeL = CompileExtreme(rig.Extremes, "close_l");
        _closeR = CompileExtreme(rig.Extremes, "close_r");
        _wideL = CompileExtreme(rig.Extremes, "wide_l");
        _wideR = CompileExtreme(rig.Extremes, "wide_r");
        _squintL = CompileExtreme(rig.Extremes, "squint_l");
        _squintR = CompileExtreme(rig.Extremes, "squint_r");
        _jaw = CompileExtreme(rig.Extremes, "jaw");

        _jawBoneIndex = _boneIndexByName.TryGetValue("j_f_ago", out int jawIdx) ? jawIdx : -1;
        EyeGazeLimitDegrees = ComputeEyeGazeLimitDegrees();
        BuildFollowMap();

        HasRig = true;
    }

    public IReadOnlyList<BoneDelta> SolveFromBlendShapes(
        ReadOnlySpan<float> conditionedWeights,
        MacroSettings settings,
        float actorHeadScale)
    {
        if (!HasRig || conditionedWeights.Length != BlendShapeNames.Count)
        {
            return Array.Empty<BoneDelta>();
        }

        int n = _bones.Length;
        Array.Clear(_rv);
        Array.Clear(_dt);

        float strength = settings.ExpressionStrength;
        float eyesGain = settings.EnableEyes ? strength * settings.EyesGain : 0f;
        float browsGain = settings.EnableBrows ? strength * settings.BrowsGain : 0f;
        float jawGain = settings.EnableJaw ? strength * settings.JawGain : 0f;
        float mouthGain = settings.EnableMouth ? strength * settings.MouthGain : 0f;

        // 1. Eyelids from ARKit blendshapes.
        if (eyesGain > 1e-5f)
        {
            float closeL = Math.Clamp(conditionedWeights[(int)BlendShapeId.EyeBlinkLeft], 0f, 1f);
            float closeR = Math.Clamp(conditionedWeights[(int)BlendShapeId.EyeBlinkRight], 0f, 1f);
            float wideL = Math.Clamp(conditionedWeights[(int)BlendShapeId.EyeWideLeft], 0f, 1f);
            float wideR = Math.Clamp(conditionedWeights[(int)BlendShapeId.EyeWideRight], 0f, 1f);
            float squintL = Math.Clamp(MathF.Max(conditionedWeights[(int)BlendShapeId.EyeSquintLeft], 0.5f * conditionedWeights[(int)BlendShapeId.CheekSquintLeft]), 0f, 1f);
            float squintR = Math.Clamp(MathF.Max(conditionedWeights[(int)BlendShapeId.EyeSquintRight], 0.5f * conditionedWeights[(int)BlendShapeId.CheekSquintRight]), 0f, 1f);

            AddExtreme(_closeL, closeL * eyesGain);
            AddExtreme(_closeR, closeR * eyesGain);
            AddExtreme(_wideL, wideL * eyesGain);
            AddExtreme(_wideR, wideR * eyesGain);
            AddExtreme(_squintL, squintL * eyesGain);
            AddExtreme(_squintR, squintR * eyesGain);
        }

        // 2. Jaw from JawOpen (+ bilabial mouthClose seal damping and subtle lateral/forward translation within game bounds).
        if (jawGain > 1e-5f)
        {
            float rawJawOpen = Math.Clamp(conditionedWeights[(int)BlendShapeId.JawOpen], 0f, 1f);
            float mouthClose = Math.Clamp(conditionedWeights[(int)BlendShapeId.MouthClose], 0f, 1f);
            float effectiveJawOpen = rawJawOpen * (1f - (0.65f * mouthClose));
            float jawOpen = Math.Clamp(effectiveJawOpen * jawGain, 0f, 1f);
            AddExtreme(_jaw, jawOpen);

            if (_jawBoneIndex >= 0)
            {
                float jawLeft = Math.Clamp(conditionedWeights[(int)BlendShapeId.JawLeft], 0f, 1f);
                float jawRight = Math.Clamp(conditionedWeights[(int)BlendShapeId.JawRight], 0f, 1f);
                float jawForward = Math.Clamp(conditionedWeights[(int)BlendShapeId.JawForward], 0f, 1f);
                if (jawLeft > 1e-4f || jawRight > 1e-4f || jawForward > 1e-4f)
                {
                    Vector3 jawOffsetCanon = new(
                        (jawLeft - jawRight) * JawOffsetMetersPerWeight,
                        0f,
                        jawForward * JawOffsetMetersPerWeight);
                    Vector3 want = Vector3.Transform(jawOffsetCanon, _toGameRotation) * jawGain;
                    int jawParent = _bones[_jawBoneIndex].ParentIndex;
                    Vector3 local = jawParent >= 0
                        ? Vector3.Transform(want, Quaternion.Conjugate(_rotRef[jawParent]))
                        : want;
                    _dt[_jawBoneIndex] += local;
                }
            }
        }

        // 3. Synthesized ARKit follow-bone displacements: subtract only follow-parent motion (relative
        // to _posAfterJaw) so jaw-child _01_ bones stay jaw-relative while _02_ children do not double-move.
        if (FollowBindingCount > 0 && (browsGain > 1e-5f || mouthGain > 1e-5f))
        {
            for (int i = 0; i < n; i++)
            {
                _workT[i] = _bones[i].RefTranslation + _dt[i];
                _workQ[i] = QuaternionMath.Sanitize(_bones[i].RefRotation * QuaternionMath.RotationVectorToQuaternion(_rv[i]));
            }

            EvaluateFk(_workT, _workQ, _posAfterJaw, _rotNow);

            for (int k = 0; k < _fkOrder.Length; k++)
            {
                int b = _fkOrder[k];
                CompiledBone bone = _bones[b];
                int parent = bone.ParentIndex;

                Vector3 preT = bone.RefTranslation + _dt[b];
                Vector3 curPos = parent < 0
                    ? preT
                    : _posNow[parent] + Vector3.Transform(preT, _rotNow[parent]);

                if (_isFollowBone[b])
                {
                    float groupGain = bone.IsBrow ? browsGain : mouthGain;
                    if (groupGain > 1e-5f)
                    {
                        Vector3 dispCm = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm(bone.CoreName, bone.SideSign, conditionedWeights);
                        if (dispCm.LengthSquared() > 1e-8f)
                        {
                            Vector3 want = Vector3.Transform(dispCm, _toGameRotation) * (_cmToMeters * groupGain);
                            Vector3 followParentCarried = curPos - _posAfterJaw[b];
                            Vector3 residual = want - followParentCarried;
                            if (residual.LengthSquared() > 1e-12f)
                            {
                                Vector3 local = parent >= 0
                                    ? Vector3.Transform(residual, Quaternion.Conjugate(_rotNow[parent]))
                                    : residual;
                                _dt[b] += local;
                                _rv[b] += Matrix3x3Math.MultiplyRowVector3x3(local, bone.TransToRot);
                            }
                        }
                    }
                }

                Vector3 clampedDt = ClampVector3(_dt[b], bone.TransMin, bone.TransMax);
                Vector3 clampedRv = ClampVector3(_rv[b], bone.RotMin, bone.RotMax);
                Vector3 finalLocalT = bone.RefTranslation + clampedDt;
                Quaternion finalLocalQ = QuaternionMath.Sanitize(bone.RefRotation * QuaternionMath.RotationVectorToQuaternion(clampedRv));
                if (parent < 0)
                {
                    _posNow[b] = finalLocalT;
                    _rotNow[b] = finalLocalQ;
                }
                else
                {
                    _posNow[b] = _posNow[parent] + Vector3.Transform(finalLocalT, _rotNow[parent]);
                    _rotNow[b] = QuaternionMath.Sanitize(_rotNow[parent] * finalLocalQ);
                }
            }
        }

        return FinalizeClampedOutput(actorHeadScale);
    }

    /// <summary>
    /// Computes Posegraph's visibility-weighted conjugate eye gaze quaternion from ARKit
    /// <c>eyeLook*</c> weights. Returns <see cref="Quaternion.Identity"/> when no gaze weight
    /// exceeds the 0.1 deadzone.
    /// </summary>
    public static Quaternion ComputeConjugateGaze(
        ReadOnlySpan<float> weights,
        Quaternion rawFaceRotation,
        float limitDegrees = DefaultGazeLimitDegrees)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            return Quaternion.Identity;
        }

        static float Dz(float v) => float.IsFinite(v) && v > 0.1f ? Math.Clamp((v - 0.1f) / 0.9f, 0f, 1f) : 0f;

        float leftTowardLeft = Dz(weights[(int)BlendShapeId.EyeLookOutLeft]) - Dz(weights[(int)BlendShapeId.EyeLookInLeft]);
        float leftUp = Dz(weights[(int)BlendShapeId.EyeLookUpLeft]) - Dz(weights[(int)BlendShapeId.EyeLookDownLeft]);

        float rightTowardLeft = Dz(weights[(int)BlendShapeId.EyeLookInRight]) - Dz(weights[(int)BlendShapeId.EyeLookOutRight]);
        float rightUp = Dz(weights[(int)BlendShapeId.EyeLookUpRight]) - Dz(weights[(int)BlendShapeId.EyeLookDownRight]);

        (float visL, float visR) = ComputeEyeVisibility(rawFaceRotation);
        float totalVis = visL + visR;
        if (totalVis <= 1e-6f)
        {
            return Quaternion.Identity;
        }

        float yawDeg = ((leftTowardLeft * visL) + (rightTowardLeft * visR)) / totalVis * GazeDegreesPerCoef;
        float upDeg = ((leftUp * visL) + (rightUp * visR)) / totalVis * GazeDegreesPerCoef;

        float safeLimit = float.IsFinite(limitDegrees) && limitDegrees > 1.0f ? limitDegrees : DefaultGazeLimitDegrees;
        yawDeg = Math.Clamp(yawDeg, -safeLimit, safeLimit);
        upDeg = Math.Clamp(upDeg, -safeLimit, safeLimit);

        if (MathF.Abs(yawDeg) < 0.5f && MathF.Abs(upDeg) < 0.5f)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(yawDeg * DegreesToRadians, -upDeg * DegreesToRadians, 0f));
    }

    /// <summary>
    /// Computes squared camera-facing visibility weights for the left and right eyes given the face orientation.
    /// </summary>
    public static (float Left, float Right) ComputeEyeVisibility(Quaternion rawFaceRotation)
    {
        Quaternion rot = QuaternionMath.Sanitize(rawFaceRotation);
        float leftTowardCamera = Vector3.Transform(new Vector3(0.7f, 0f, 0.7f), rot).Z;
        float rightTowardCamera = Vector3.Transform(new Vector3(-0.7f, 0f, 0.7f), rot).Z;
        float leftWeight = MathF.Max(leftTowardCamera, 0.05f);
        float rightWeight = MathF.Max(rightTowardCamera, 0.05f);
        return (leftWeight * leftWeight, rightWeight * rightWeight);
    }

    public static bool IsBrowFollowCore(string? boneCoreName)
    {
        return boneCoreName is "mayu" or "mmayu" or "miken_01" or "dmiken";
    }

    public static bool IsFollowCore(string? boneCoreName)
    {
        return boneCoreName is "uslip" or "dslip"
            or "ulip_01" or "umlip_01" or "ulip_a" or "ulip_b" or "uago"
            or "ulip_02" or "umlip_02"
            or "dlip_01" or "dmlip_01" or "dlip_a" or "dlip_b"
            or "dlip_02" or "dmlip_02"
            or "dago"
            or "dmemoto" or "hoho" or "shoho" or "dhoho"
            or "mayu" or "mmayu" or "miken_01" or "dmiken"
            or "hana";
    }

    public static string ExtractBoneCoreName(string boneName, out int sideSign)
    {
        string lower = boneName.ToLowerInvariant();
        if (lower.StartsWith("j_f_", StringComparison.Ordinal))
        {
            lower = lower[4..];
        }

        if (lower.EndsWith("_l", StringComparison.Ordinal))
        {
            sideSign = 1;
            return lower[..^2];
        }

        if (lower.EndsWith("_r", StringComparison.Ordinal))
        {
            sideSign = -1;
            return lower[..^2];
        }

        sideSign = 0;
        return lower;
    }

    private void Clear()
    {
        HasRig = false;
        FollowBindingCount = 0;
        _bones = [];
        _fkOrder = [];
        _isFollowBone = [];
        _boneIndexByName.Clear();
        _closeL = [];
        _closeR = [];
        _wideL = [];
        _wideR = [];
        _squintL = [];
        _squintR = [];
        _jaw = [];
        _rv = [];
        _dt = [];
        _posRef = [];
        _rotRef = [];
        _posNow = [];
        _posAfterJaw = [];
        _rotNow = [];
        _workT = [];
        _workQ = [];
        _toGameRotation = Quaternion.Identity;
        _cmToMeters = 0.01f;
        _referenceHeadScale = 1.0f;
        _jawBoneIndex = -1;
        EyeGazeLimitDegrees = DefaultGazeLimitDegrees;
    }

    private void AddExtreme(CompiledExtreme[] extreme, float weight)
    {
        if (!float.IsFinite(weight) || weight <= 1e-5f)
        {
            return;
        }

        for (int i = 0; i < extreme.Length; i++)
        {
            CompiledExtreme item = extreme[i];
            _rv[item.BoneIndex] += item.RotVec * weight;
            _dt[item.BoneIndex] += item.Trans * weight;
        }
    }

    private IReadOnlyList<BoneDelta> FinalizeClampedOutput(float actorHeadScale)
    {
        float safeActorScale = float.IsFinite(actorHeadScale) && actorHeadScale > 0f
            ? actorHeadScale
            : _referenceHeadScale;
        float scaleFactor = Math.Clamp(safeActorScale / _referenceHeadScale, MinScaleFactor, MaxScaleFactor);

        _outputBuffer.Clear();
        for (int i = 0; i < _bones.Length; i++)
        {
            CompiledBone bone = _bones[i];
            if (!bone.IsGenuineExpressionBone)
            {
                continue;
            }

            Vector3 rv = ClampVector3(_rv[i], bone.RotMin, bone.RotMax);
            Vector3 dt = ClampVector3(_dt[i], bone.TransMin, bone.TransMax) * scaleFactor;

            float angle = rv.Length();
            float transLen = dt.Length();
            if (!float.IsFinite(angle))
            {
                rv = Vector3.Zero;
                angle = 0f;
            }

            if (!float.IsFinite(transLen))
            {
                dt = Vector3.Zero;
                transLen = 0f;
            }

            if (angle < RotationEpsilon && transLen < TranslationEpsilon)
            {
                continue;
            }

            Quaternion rotDelta = angle < RotationEpsilon
                ? Quaternion.Identity
                : QuaternionMath.RotationVectorToQuaternion(rv);
            Vector3 transDelta = transLen < TranslationEpsilon
                ? Vector3.Zero
                : dt;

            _outputBuffer.Add(new BoneDelta(bone.Name, transDelta, rotDelta));
        }

        if (_outputBuffer.Count == 0)
        {
            return Array.Empty<BoneDelta>();
        }

        _outputBuffer.Sort(static (left, right) => string.CompareOrdinal(left.BoneName, right.BoneName));
        return _outputBuffer.ToArray();
    }

    private CompiledExtreme[] CompileExtreme(Dictionary<string, List<BoneDeltaEntry>>? extremes, string key)
    {
        if (extremes is null || !extremes.TryGetValue(key, out List<BoneDeltaEntry>? list) || list is null || list.Count == 0)
        {
            return [];
        }

        var compiled = new List<CompiledExtreme>(list.Count);
        for (int i = 0; i < list.Count; i++)
        {
            BoneDeltaEntry entry = list[i];
            if (entry is null || !_boneIndexByName.TryGetValue(entry.BoneName, out int boneIdx))
            {
                continue;
            }

            Vector3 trans = ReadVec3(entry.Translation);
            Quaternion rot = ReadQuat(entry.Rotation);
            Vector3 rotVec = QuaternionMath.QuaternionToRotationVector(rot);
            compiled.Add(new CompiledExtreme(boneIdx, rotVec, trans));
        }

        return compiled.ToArray();
    }

    private void BuildFollowMap()
    {
        Span<Vector3> src = stackalloc Vector3[4];
        Span<Vector3> dst = stackalloc Vector3[4];
        int anchorCount = 0;

        TryAddAnchor("j_f_eye_l", CanonicalEyeCenterLeftCm, src, dst, ref anchorCount);
        TryAddAnchor("j_f_eye_r", CanonicalEyeCenterRightCm, src, dst, ref anchorCount);

        if (!TryAddAnchor("j_f_uslip_l", CanonicalCornerLeftCm, src, dst, ref anchorCount)
            && !TryAddAnchor("j_f_dslip_l", CanonicalCornerLeftCm, src, dst, ref anchorCount))
        {
            TryAddAnchor("j_f_ulip_01_l", CanonicalCornerLeftCm, src, dst, ref anchorCount);
        }

        if (!TryAddAnchor("j_f_uslip_r", CanonicalCornerRightCm, src, dst, ref anchorCount)
            && !TryAddAnchor("j_f_dslip_r", CanonicalCornerRightCm, src, dst, ref anchorCount))
        {
            TryAddAnchor("j_f_ulip_01_r", CanonicalCornerRightCm, src, dst, ref anchorCount);
        }

        if (anchorCount < 3
            || !Matrix3x3Math.FitSimilarityTransform(
                src[..anchorCount],
                dst[..anchorCount],
                ReadOnlySpan<float>.Empty,
                out Quaternion gameToCanonRot,
                out float scale,
                out _,
                out _))
        {
            FollowBindingCount = 0;
            return;
        }

        _toGameRotation = Quaternion.Conjugate(gameToCanonRot);
        _cmToMeters = 1.0f / scale;

        int count = 0;
        for (int i = 0; i < _bones.Length; i++)
        {
            CompiledBone bone = _bones[i];
            if (bone.IsGenuineExpressionBone && IsFollowCore(bone.CoreName))
            {
                _isFollowBone[i] = true;
                count++;
            }
        }

        FollowBindingCount = count;
    }

    private bool TryAddAnchor(string boneName, Vector3 canonicalPt, Span<Vector3> src, Span<Vector3> dst, ref int count)
    {
        if (count >= src.Length || !_boneIndexByName.TryGetValue(boneName, out int boneIdx))
        {
            return false;
        }

        src[count] = _posRef[boneIdx];
        dst[count] = canonicalPt;
        count++;
        return true;
    }

    private float ComputeEyeGazeLimitDegrees()
    {
        float maxRad = 0f;
        Span<string> eyeBones = ["j_f_eye_l", "j_f_eye_r"];
        for (int i = 0; i < eyeBones.Length; i++)
        {
            if (!_boneIndexByName.TryGetValue(eyeBones[i], out int idx))
            {
                continue;
            }

            CompiledBone b = _bones[idx];
            maxRad = MathF.Max(maxRad, MaxAbsComponent(b.RotMin));
            maxRad = MathF.Max(maxRad, MaxAbsComponent(b.RotMax));
        }

        float deg = maxRad * RadiansToDegrees;
        return float.IsFinite(deg) && deg > 1.0f ? deg : DefaultGazeLimitDegrees;
    }

    private void EvaluateFk(Vector3[] localT, Quaternion[] localQ, Vector3[] modelPos, Quaternion[] modelRot)
    {
        for (int k = 0; k < _fkOrder.Length; k++)
        {
            int i = _fkOrder[k];
            int parent = _bones[i].ParentIndex;
            if (parent < 0)
            {
                modelPos[i] = localT[i];
                modelRot[i] = localQ[i];
            }
            else
            {
                modelPos[i] = modelPos[parent] + Vector3.Transform(localT[i], modelRot[parent]);
                modelRot[i] = QuaternionMath.Sanitize(modelRot[parent] * localQ[i]);
            }
        }
    }

    private static int[] BuildTopologicalOrder(CompiledBone[] bones)
    {
        int n = bones.Length;
        var order = new int[n];
        var state = new byte[n]; // 0 = unvisited, 1 = visiting, 2 = visited
        int writeIdx = 0;

        void Visit(int idx)
        {
            if (state[idx] == 2 || state[idx] == 1)
            {
                return;
            }

            state[idx] = 1;
            int parent = bones[idx].ParentIndex;
            if (parent >= 0 && parent < n)
            {
                Visit(parent);
            }

            state[idx] = 2;
            order[writeIdx++] = idx;
        }

        for (int i = 0; i < n; i++)
        {
            Visit(i);
        }

        return order;
    }

    private static Vector3 ClampVector3(Vector3 v, Vector3 lo, Vector3 hi)
    {
        return new Vector3(
            Math.Clamp(v.X, lo.X, hi.X),
            Math.Clamp(v.Y, lo.Y, hi.Y),
            Math.Clamp(v.Z, lo.Z, hi.Z));
    }

    private static float MaxAbsComponent(Vector3 v)
    {
        return MathF.Max(MathF.Abs(v.X), MathF.Max(MathF.Abs(v.Y), MathF.Abs(v.Z)));
    }

    private static Vector3 ReadVec3(float[]? values)
    {
        if (values is null || values.Length != 3
            || !float.IsFinite(values[0]) || !float.IsFinite(values[1]) || !float.IsFinite(values[2]))
        {
            return Vector3.Zero;
        }

        return new Vector3(values[0], values[1], values[2]);
    }

    private static Quaternion ReadQuat(float[]? values)
    {
        if (values is null || values.Length != 4)
        {
            return Quaternion.Identity;
        }

        return QuaternionMath.Sanitize(new Quaternion(values[0], values[1], values[2], values[3]));
    }

    private static float[] CopyMat9(float[]? values)
    {
        var copy = new float[9];
        if (values is not null && values.Length == 9)
        {
            for (int i = 0; i < 9; i++)
            {
                copy[i] = float.IsFinite(values[i]) ? values[i] : 0f;
            }
        }

        return copy;
    }

    private readonly record struct CompiledBone(
        string Name,
        int ParentIndex,
        Vector3 RefTranslation,
        Quaternion RefRotation,
        Vector3 RotMin,
        Vector3 RotMax,
        Vector3 TransMin,
        Vector3 TransMax,
        float[] TransToRot,
        string CoreName,
        int SideSign,
        bool IsBrow,
        bool IsGenuineExpressionBone);

    private readonly record struct CompiledExtreme(int BoneIndex, Vector3 RotVec, Vector3 Trans);
}
