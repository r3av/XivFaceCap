using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// C# port of Posegraph's geometric <c>face_rig.py</c> solver.
/// Drives eyelids and jaw from learned animation extremes, drives lips/corners/brows/cheeks/nose
/// from canonical landmark displacements (real GNM GLR-Small 729 points or GNM OpenXR-baked ARKit-52 offsets)
/// with learned <c>tr_to_rot</c> coupling, and clamps every bone strictly to game-legal bounds.
/// </summary>
public sealed class FaceRigSolver
{
    public const float EyeClosedRatio = 0.12f;
    public const float EyeWideRatio = 1.45f;
    public const float LowerLidFullCm = 0.25f;
    public const float BlinkLow = 0.35f;
    public const float BlinkHigh = 0.75f;
    public const float JawPerLipGap = 0.80f;
    public const float DefaultFollowDeadzoneCm = 0.10f;
    public const float CalibratedFollowDeadzoneCm = 0.03f;
    public const float DefaultLipFollowDeadzoneCm = 0.045f;
    public const float CalibratedLipFollowDeadzoneCm = 0.015f;
    public const float GazeDegreesPerCoef = 35.0f;
    public const float DefaultGazeLimitDegrees = 27.5f;
    public const float MinScaleFactor = 0.25f;
    public const float MaxScaleFactor = 4.0f;
    public const float RotationEpsilon = 1e-5f;
    public const float TranslationEpsilon = 1e-6f;

    private const float LipPressZeroThresholdCm = -0.04f;
    private const float LipPressFullCm = 0.22f;
    private const float StencilSigmaCm = 0.35f;
    private const float MinPrimaryStencilWeight = 0.65f;
    private const float FollowSigmaFloorSq = 0.0004f;

    private const float DegreesToRadians = MathF.PI / 180f;
    private const float RadiansToDegrees = 180f / MathF.PI;
    private const float QuaternionEpsilonSquared = 1e-12f;
    private const float JawOffsetMetersPerWeight = 0.004f;

    private readonly List<BoneDelta> _outputBuffer = [];

    private CompiledBone[] _bones = [];
    private int[] _fkOrder = [];
    private int[] _followBindingIndexByBone = [];
    private Dictionary<string, int> _boneIndexByName = new(StringComparer.OrdinalIgnoreCase);
    private CompiledExtreme[] _closeL = [];
    private CompiledExtreme[] _closeR = [];
    private CompiledExtreme[] _wideL = [];
    private CompiledExtreme[] _wideR = [];
    private CompiledExtreme[] _squintL = [];
    private CompiledExtreme[] _squintR = [];
    private CompiledExtreme[] _jaw = [];
    private FollowBinding[] _followBindings = [];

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
    private Vector3 _fitSrcMean = Vector3.Zero;
    private Vector3 _fitDstMean = Vector3.Zero;
    private float _referenceHeadScale = 1.0f;
    private float _gameChinDropMeters;
    private int _jawBoneIndex = -1;

    public bool HasRig { get; private set; }

    public int BoneCount => _bones.Length;

    public int FollowBindingCount => _followBindings.Length;

    public float EyeGazeLimitDegrees { get; private set; } = DefaultGazeLimitDegrees;

    public float GameChinDropMeters => _gameChinDropMeters;

    public bool TryGetMappedLandmark(string boneName, out int landmarkIndex)
    {
        landmarkIndex = -1;
        if (!HasRig || string.IsNullOrEmpty(boneName) || !_boneIndexByName.TryGetValue(boneName, out int boneIdx))
        {
            return false;
        }

        int bindingIdx = _followBindingIndexByBone[boneIdx];
        if (bindingIdx < 0)
        {
            return false;
        }

        landmarkIndex = _followBindings[bindingIdx].PrimaryLandmarkIndex;
        return true;
    }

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
        _followBindingIndexByBone = new int[n];
        Array.Fill(_followBindingIndexByBone, -1);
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

            string coreName = CanonicalFaceData.ExtractBoneCoreName(src.Name, out int sideSign);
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
                CanonicalFaceData.IsBrowFollowCore(coreName),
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
        _gameChinDropMeters = ComputeGameChinDropMeters();

        HasRig = true;
    }

    public float ComputeRawJawNormalized(FaceMeasurements measures)
    {
        if (!HasRig || _jaw.Length == 0 || _gameChinDropMeters <= 1e-5f)
        {
            return 0f;
        }

        float dropCm = MathF.Max(measures.JawOpen, JawPerLipGap * measures.LipsApart);
        if (measures.LipsApart < LipPressZeroThresholdCm && dropCm > 0f)
        {
            float pressFactor = Math.Clamp(1f + ((measures.LipsApart - LipPressZeroThresholdCm) / LipPressFullCm), 0f, 1f);
            dropCm *= pressFactor;
        }

        float rawJawNorm = (dropCm * _cmToMeters) / _gameChinDropMeters;
        return float.IsFinite(rawJawNorm) ? Math.Clamp(rawJawNorm, 0f, 1f) : 0f;
    }

    public IReadOnlyList<BoneDelta> SolveFromLandmarks(
        FaceMeasurements measures,
        ReadOnlySpan<Vector3> canonicalDisplacements,
        ReadOnlySpan<float> conditionedWeights,
        MacroSettings settings,
        float actorHeadScale,
        bool isPersonallyCalibrated,
        float? smoothedJawNorm = null,
        ReadOnlySpan<float> landmarkSigmas = default)
    {
        if (!HasRig)
        {
            return Array.Empty<BoneDelta>();
        }

        if (canonicalDisplacements.Length < CanonicalFaceData.VertexCount)
        {
            return Array.Empty<BoneDelta>();
        }

        Array.Clear(_rv);
        Array.Clear(_dt);

        float strength = settings.ExpressionStrength;
        float eyesGain = settings.EnableEyes ? strength * settings.EyesGain : 0f;
        float browsGain = settings.EnableBrows ? strength * settings.BrowsGain * settings.SmileBrowSensitivity : 0f;
        float jawGain = settings.EnableJaw ? strength * settings.JawGain : 0f;
        float mouthGain = settings.EnableMouth ? strength * settings.MouthGain : 0f;
        float smileCornerGain = settings.EnableMouth ? strength * settings.MouthGain * settings.SmileBrowSensitivity : 0f;

        // 1. Eyelids: extreme interpolation from max(geometric eye-open ratio, eyeBlink blendshape)
        // refined with Google GNM's eye-wink closure rule.
        if (eyesGain > 1e-5f)
        {
            float blinkL = conditionedWeights.Length == BlendShapeNames.Count ? conditionedWeights[(int)BlendShapeId.EyeBlinkLeft] : 0f;
            float blinkR = conditionedWeights.Length == BlendShapeNames.Count ? conditionedWeights[(int)BlendShapeId.EyeBlinkRight] : 0f;

            float geomCloseL = Math.Clamp((1f - measures.EyeOpenLeft) / (1f - EyeClosedRatio), 0f, 1f);
            float geomCloseR = Math.Clamp((1f - measures.EyeOpenRight) / (1f - EyeClosedRatio), 0f, 1f);
            float clsCloseL = Math.Clamp((blinkL - BlinkLow) / (BlinkHigh - BlinkLow), 0f, 1f);
            float clsCloseR = Math.Clamp((blinkR - BlinkLow) / (BlinkHigh - BlinkLow), 0f, 1f);

            float squintL = Math.Clamp(measures.LowerLidLeft / LowerLidFullCm, 0f, 1f);
            float squintR = Math.Clamp(measures.LowerLidRight / LowerLidFullCm, 0f, 1f);

            // Conditioned blink weights already include EyeBlinkOffset; add offset to the geometric path without double-adding.
            float closeL = Math.Clamp(MathF.Max(geomCloseL + settings.EyeBlinkOffset, clsCloseL), 0f, 1f);
            float closeR = Math.Clamp(MathF.Max(geomCloseR + settings.EyeBlinkOffset, clsCloseR), 0f, 1f);
            closeL = GnmEyeWinkPostprocessor.ApplyEyeCloseRule(closeL, squintL);
            closeR = GnmEyeWinkPostprocessor.ApplyEyeCloseRule(closeR, squintR);

            float wideL = Math.Clamp((measures.EyeOpenLeft - 1f) / (EyeWideRatio - 1f), 0f, 1f);
            float wideR = Math.Clamp((measures.EyeOpenRight - 1f) / (EyeWideRatio - 1f), 0f, 1f);

            AddExtreme(_closeL, closeL * eyesGain);
            AddExtreme(_closeR, closeR * eyesGain);
            AddExtreme(_wideL, wideL * eyesGain);
            AddExtreme(_wideR, wideR * eyesGain);
            AddExtreme(_squintL, squintL * eyesGain);
            AddExtreme(_squintR, squintR * eyesGain);
        }

        // 2. Jaw: physically scaled extreme frame based on chin drop (or parted inner lips).
        if (jawGain > 1e-5f && _jaw.Length > 0 && _gameChinDropMeters > 1e-5f)
        {
            float rawJawNorm = smoothedJawNorm.HasValue && float.IsFinite(smoothedJawNorm.Value)
                ? Math.Clamp(smoothedJawNorm.Value, 0f, 1f)
                : ComputeRawJawNormalized(measures);
            float thresholded = ApplyThresholdRemap(rawJawNorm, settings.MouthOpenThreshold);
            float jawWeight = Math.Clamp(thresholded * jawGain, 0f, 1f);
            AddExtreme(_jaw, jawWeight);
        }

        // 3. Follow bones: single-pass topological FK over _fkOrder so every bone subtracts the
        // exact clamped ancestor-carried displacement (j_f_ago on lower lips, _01_ on _02_ edges).
        if (_followBindings.Length > 0 && (browsGain > 1e-5f || mouthGain > 1e-5f))
        {
            Vector3 dCornerL = canonicalDisplacements[CanonicalFaceData.CornerLeft];
            Vector3 dCornerR = canonicalDisplacements[CanonicalFaceData.CornerRight];
            float widthDeltaCm = dCornerL.X - dCornerR.X; // + when widening ("EE"/smile), - when narrowing ("O/OO"/pucker)
            float narrowL = MathF.Max(0f, -dCornerL.X);
            float narrowR = MathF.Max(0f, dCornerR.X);
            float rawNarrowCm = MathF.Max(0f, -widthDeltaCm);
            float mouthNarrowCm = (narrowL > 0f && narrowR > 0f) ? rawNarrowCm : (0.5f * rawNarrowCm);
            float mouthWidenCm = MathF.Max(0f, widthDeltaCm);
            float lipPressCm = MathF.Max(0f, -measures.LipsApart);

            float generalDeadzoneCm = isPersonallyCalibrated ? CalibratedFollowDeadzoneCm : DefaultFollowDeadzoneCm;
            float lipDeadzoneCm = isPersonallyCalibrated ? CalibratedLipFollowDeadzoneCm : DefaultLipFollowDeadzoneCm;

            for (int k = 0; k < _fkOrder.Length; k++)
            {
                int b = _fkOrder[k];
                CompiledBone bone = _bones[b];
                int parent = bone.ParentIndex;

                Vector3 preT = bone.RefTranslation + _dt[b];
                Vector3 curPos = parent < 0
                    ? preT
                    : _posNow[parent] + Vector3.Transform(preT, _rotNow[parent]);

                int fbIdx = _followBindingIndexByBone[b];
                if (fbIdx >= 0)
                {
                    float groupGain = bone.IsBrow
                        ? browsGain
                        : (IsCornerCore(bone.CoreName) ? smileCornerGain : mouthGain);
                    if (groupGain > 1e-5f)
                    {
                        Vector3 disp = SampleFollowDisplacement(_followBindings[fbIdx], canonicalDisplacements, landmarkSigmas);
                        if (MathF.Abs(disp.Z) < 1e-4f)
                        {
                            if (IsCornerCore(bone.CoreName) && bone.SideSign != 0)
                            {
                                disp.Z = Math.Clamp(-1.15f * (disp.X * bone.SideSign), -1.2f, 1.1f);
                            }
                            else if (TryGetLipProtrudeScale(bone.CoreName, out float protrudeScale))
                            {
                                disp.Z = Math.Clamp(
                                    (0.75f * mouthNarrowCm * protrudeScale)
                                    - (0.25f * mouthWidenCm * protrudeScale)
                                    - (0.35f * lipPressCm),
                                    -0.6f,
                                    0.9f);
                            }
                        }

                        Vector3 want = Vector3.Transform(disp, _toGameRotation) * (_cmToMeters * groupGain);
                        Vector3 carried = curPos - _posRef[b];
                        Vector3 residual = want - carried;
                        float boneDeadzoneCm = IsSpeechFollowCore(bone.CoreName) ? lipDeadzoneCm : generalDeadzoneCm;
                        float deadzoneMeters = boneDeadzoneCm * _cmToMeters * groupGain;
                        float resLen = residual.Length();
                        if (float.IsFinite(resLen) && resLen > deadzoneMeters)
                        {
                            residual *= 1f - (deadzoneMeters / resLen);
                            Vector3 local = parent >= 0
                                ? Vector3.Transform(residual, Quaternion.Conjugate(_rotNow[parent]))
                                : residual;
                            _dt[b] += local;
                            _rv[b] += Matrix3x3Math.MultiplyRowVector3x3(local, bone.TransToRot);
                        }
                    }
                }

                Vector3 clampedDt = ClampVector3(_dt[b], bone.TransMin, bone.TransMax);
                Vector3 clampedRv = ClampVector3(_rv[b], bone.RotMin, bone.RotMax);
                Vector3 finalLocalT = bone.RefTranslation + clampedDt;
                Quaternion finalLocalQ = SanitizeQuaternion(bone.RefRotation * PoseDeltaSolver.RotationVectorToQuaternion(clampedRv));
                if (parent < 0)
                {
                    _posNow[b] = finalLocalT;
                    _rotNow[b] = finalLocalQ;
                }
                else
                {
                    _posNow[b] = _posNow[parent] + Vector3.Transform(finalLocalT, _rotNow[parent]);
                    _rotNow[b] = SanitizeQuaternion(_rotNow[parent] * finalLocalQ);
                }
            }
        }

        return FinalizeClampedOutput(actorHeadScale);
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
        if (_followBindings.Length > 0 && (browsGain > 1e-5f || mouthGain > 1e-5f))
        {
            for (int i = 0; i < n; i++)
            {
                _workT[i] = _bones[i].RefTranslation + _dt[i];
                _workQ[i] = SanitizeQuaternion(_bones[i].RefRotation * PoseDeltaSolver.RotationVectorToQuaternion(_rv[i]));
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

                int fbIdx = _followBindingIndexByBone[b];
                if (fbIdx >= 0)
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
                Quaternion finalLocalQ = SanitizeQuaternion(bone.RefRotation * PoseDeltaSolver.RotationVectorToQuaternion(clampedRv));
                if (parent < 0)
                {
                    _posNow[b] = finalLocalT;
                    _rotNow[b] = finalLocalQ;
                }
                else
                {
                    _posNow[b] = _posNow[parent] + Vector3.Transform(finalLocalT, _rotNow[parent]);
                    _rotNow[b] = SanitizeQuaternion(_rotNow[parent] * finalLocalQ);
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

        (float visL, float visR) = FaceGeometry.ComputeEyeVisibility(rawFaceRotation);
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

    private void Clear()
    {
        HasRig = false;
        _bones = [];
        _fkOrder = [];
        _followBindingIndexByBone = [];
        _boneIndexByName.Clear();
        _closeL = [];
        _closeR = [];
        _wideL = [];
        _wideR = [];
        _squintL = [];
        _squintR = [];
        _jaw = [];
        _followBindings = [];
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
        _fitSrcMean = Vector3.Zero;
        _fitDstMean = Vector3.Zero;
        _referenceHeadScale = 1.0f;
        _gameChinDropMeters = 0f;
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
                : PoseDeltaSolver.RotationVectorToQuaternion(rv);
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
            Vector3 rotVec = PoseDeltaSolver.QuaternionToRotationVector(rot);
            compiled.Add(new CompiledExtreme(boneIdx, rotVec, trans));
        }

        return compiled.ToArray();
    }

    private void BuildFollowMap()
    {
        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        Vector3 eyeCenterL = 0.5f * (neutral[CanonicalFaceData.EyeLeftOuter] + neutral[CanonicalFaceData.EyeLeftInner]);
        Vector3 eyeCenterR = 0.5f * (neutral[CanonicalFaceData.EyeRightOuter] + neutral[CanonicalFaceData.EyeRightInner]);
        Vector3 cornerL = neutral[CanonicalFaceData.CornerLeft];
        Vector3 cornerR = neutral[CanonicalFaceData.CornerRight];

        Span<Vector3> src = stackalloc Vector3[4];
        Span<Vector3> dst = stackalloc Vector3[4];
        int anchorCount = 0;

        TryAddAnchor("j_f_eye_l", eyeCenterL, src, dst, ref anchorCount);
        TryAddAnchor("j_f_eye_r", eyeCenterR, src, dst, ref anchorCount);

        if (!TryAddAnchor("j_f_uslip_l", cornerL, src, dst, ref anchorCount)
            && !TryAddAnchor("j_f_dslip_l", cornerL, src, dst, ref anchorCount))
        {
            TryAddAnchor("j_f_ulip_01_l", cornerL, src, dst, ref anchorCount);
        }

        if (!TryAddAnchor("j_f_uslip_r", cornerR, src, dst, ref anchorCount)
            && !TryAddAnchor("j_f_dslip_r", cornerR, src, dst, ref anchorCount))
        {
            TryAddAnchor("j_f_ulip_01_r", cornerR, src, dst, ref anchorCount);
        }

        if (anchorCount < 3
            || !Matrix3x3Math.FitSimilarityTransform(
                src[..anchorCount],
                dst[..anchorCount],
                ReadOnlySpan<float>.Empty,
                out Quaternion gameToCanonRot,
                out float scale,
                out Vector3 srcMean,
                out Vector3 dstMean))
        {
            _followBindings = [];
            return;
        }

        _toGameRotation = Quaternion.Conjugate(gameToCanonRot);
        _cmToMeters = 1.0f / scale;
        _fitSrcMean = srcMean;
        _fitDstMean = dstMean;

        var bindings = new List<FollowBinding>();
        for (int i = 0; i < _bones.Length; i++)
        {
            CompiledBone bone = _bones[i];
            if (!bone.IsGenuineExpressionBone || !CanonicalFaceData.TryGetFollowCandidates(bone.CoreName, out ReadOnlySpan<int> candidates))
            {
                continue;
            }

            Vector3 inCanon = (Vector3.Transform(_posRef[i] - srcMean, gameToCanonRot) * scale) + dstMean;
            int v0 = -1;
            int v1 = -1;
            int v2 = -1;
            float d0Sq = float.MaxValue;
            float d1Sq = float.MaxValue;
            float d2Sq = float.MaxValue;

            static void InsertCandidate(int vid, float distSq, ref int i0, ref float s0, ref int i1, ref float s1, ref int i2, ref float s2)
            {
                if (distSq < s0)
                {
                    i2 = i1;
                    s2 = s1;
                    i1 = i0;
                    s1 = s0;
                    i0 = vid;
                    s0 = distSq;
                }
                else if (distSq < s1)
                {
                    i2 = i1;
                    s2 = s1;
                    i1 = vid;
                    s1 = distSq;
                }
                else if (distSq < s2)
                {
                    i2 = vid;
                    s2 = distSq;
                }
            }

            for (int c = 0; c < candidates.Length; c++)
            {
                int vid = candidates[c];
                Vector3 cv = neutral[vid];
                if (bone.SideSign != 0 && (cv.X * bone.SideSign) <= -0.05f)
                {
                    continue;
                }

                float dx = cv.X - inCanon.X;
                float dy = cv.Y - inCanon.Y;
                float distSq = (dx * dx) + (dy * dy);
                InsertCandidate(vid, distSq, ref v0, ref d0Sq, ref v1, ref d1Sq, ref v2, ref d2Sq);
            }

            if (v0 < 0)
            {
                for (int c = 0; c < candidates.Length; c++)
                {
                    int vid = candidates[c];
                    Vector3 cv = neutral[vid];
                    float dx = cv.X - inCanon.X;
                    float dy = cv.Y - inCanon.Y;
                    float distSq = (dx * dx) + (dy * dy);
                    InsertCandidate(vid, distSq, ref v0, ref d0Sq, ref v1, ref d1Sq, ref v2, ref d2Sq);
                }
            }

            if (v0 >= 0)
            {
                float twoSigmaSq = 2f * StencilSigmaCm * StencilSigmaCm;
                const float w0 = 1f;
                float w1 = v1 >= 0 ? MathF.Exp(-(d1Sq - d0Sq) / twoSigmaSq) : 0f;
                float w2 = v2 >= 0 ? MathF.Exp(-(d2Sq - d0Sq) / twoSigmaSq) : 0f;
                float sideSum = w1 + w2;
                float p0;
                float p1;
                float p2;
                if (sideSum > 0f)
                {
                    float total = w0 + sideSum;
                    if ((w0 / total) < MinPrimaryStencilWeight)
                    {
                        p0 = MinPrimaryStencilWeight;
                        float scaleSide = (1f - MinPrimaryStencilWeight) / sideSum;
                        p1 = w1 * scaleSide;
                        p2 = w2 * scaleSide;
                    }
                    else
                    {
                        p0 = w0 / total;
                        p1 = w1 / total;
                        p2 = w2 / total;
                    }
                }
                else
                {
                    p0 = 1f;
                    p1 = 0f;
                    p2 = 0f;
                }

                _followBindingIndexByBone[i] = bindings.Count;
                bindings.Add(new FollowBinding(i, v0, v1, v2, p0, p1, p2));
            }
        }

        _followBindings = bindings.ToArray();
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

    private float ComputeGameChinDropMeters()
    {
        if (_jawBoneIndex < 0 || _jaw.Length == 0 || _cmToMeters <= 1e-6f)
        {
            return 0f;
        }

        for (int i = 0; i < _bones.Length; i++)
        {
            _workT[i] = _bones[i].RefTranslation;
            _workQ[i] = _bones[i].RefRotation;
        }

        for (int i = 0; i < _jaw.Length; i++)
        {
            CompiledExtreme item = _jaw[i];
            _workT[item.BoneIndex] += item.Trans;
            _workQ[item.BoneIndex] = SanitizeQuaternion(_workQ[item.BoneIndex] * PoseDeltaSolver.RotationVectorToQuaternion(item.RotVec));
        }

        EvaluateFk(_workT, _workQ, _posNow, _rotNow);

        Vector3 frontChinCanon = CanonicalFaceData.NeutralVertices[CanonicalFaceData.FrontChin];
        Vector3 frontChinGame = Vector3.Transform((frontChinCanon - _fitDstMean) * _cmToMeters, _toGameRotation) + _fitSrcMean;
        Vector3 underChinCanon = CanonicalFaceData.NeutralVertices[CanonicalFaceData.Chin];
        Vector3 underChinGame = Vector3.Transform((underChinCanon - _fitDstMean) * _cmToMeters, _toGameRotation) + _fitSrcMean;

        Quaternion jawRotDelta = SanitizeQuaternion(_rotNow[_jawBoneIndex] * Quaternion.Conjugate(_rotRef[_jawBoneIndex]));
        Vector3 frontChinOpen = _posNow[_jawBoneIndex] + Vector3.Transform(frontChinGame - _posRef[_jawBoneIndex], jawRotDelta);
        Vector3 underChinOpen = _posNow[_jawBoneIndex] + Vector3.Transform(underChinGame - _posRef[_jawBoneIndex], jawRotDelta);

        float dropFront = frontChinGame.Y - frontChinOpen.Y;
        float dropUnder = underChinGame.Y - underChinOpen.Y;
        float drop = (dropFront > 0f && dropUnder > 0f)
            ? (0.70f * dropFront) + (0.30f * dropUnder)
            : MathF.Max(dropFront, dropUnder);
        return float.IsFinite(drop) && drop > 0f ? drop : 0f;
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
                modelRot[i] = SanitizeQuaternion(modelRot[parent] * localQ[i]);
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

    private static bool IsCornerCore(string coreName)
    {
        return coreName is "uslip" or "dslip";
    }

    private static bool IsSpeechFollowCore(string coreName)
    {
        return coreName is "uslip" or "dslip"
            or "ulip_01" or "umlip_01" or "ulip_02" or "umlip_02" or "ulip_a" or "ulip_b" or "uago"
            or "dlip_01" or "dmlip_01" or "dlip_02" or "dmlip_02" or "dlip_a" or "dlip_b"
            or "dago";
    }

    private static bool TryGetLipProtrudeScale(string coreName, out float scale)
    {
        switch (coreName)
        {
            case "ulip_02":
            case "umlip_02":
            case "dlip_02":
            case "dmlip_02":
            case "umlip_01":
            case "dmlip_01":
                scale = 1.0f;
                return true;
            case "ulip_01":
            case "dlip_01":
            case "ulip_a":
            case "ulip_b":
            case "dlip_a":
            case "dlip_b":
            case "uago":
                scale = 0.70f;
                return true;
            default:
                scale = 0f;
                return false;
        }
    }

    private static Vector3 SampleFollowDisplacement(
        in FollowBinding fb,
        ReadOnlySpan<Vector3> disps,
        ReadOnlySpan<float> sigmas)
    {
        bool hasSigmas = sigmas.Length >= CanonicalFaceData.VertexCount;

        static float TermWeight(float baseWeight, int vid, ReadOnlySpan<float> sigs, bool useSigs)
        {
            if (vid < 0 || baseWeight <= 0f)
            {
                return 0f;
            }

            if (!useSigs)
            {
                return baseWeight;
            }

            float s = sigs[vid];
            float invVar = float.IsFinite(s) && s > 0f
                ? 1f / ((s * s) + FollowSigmaFloorSq)
                : 1f / FollowSigmaFloorSq;
            return baseWeight * invVar;
        }

        float w0 = TermWeight(fb.PrimaryWeight, fb.PrimaryLandmarkIndex, sigmas, hasSigmas);
        float w1 = TermWeight(fb.SecondaryWeight, fb.SecondaryLandmarkIndex, sigmas, hasSigmas);
        float w2 = TermWeight(fb.TertiaryWeight, fb.TertiaryLandmarkIndex, sigmas, hasSigmas);
        float total = w0 + w1 + w2;
        if (!float.IsFinite(total) || total <= 1e-12f)
        {
            return disps[fb.PrimaryLandmarkIndex];
        }

        Vector3 sum = disps[fb.PrimaryLandmarkIndex] * w0;
        if (w1 > 0f)
        {
            sum += disps[fb.SecondaryLandmarkIndex] * w1;
        }

        if (w2 > 0f)
        {
            sum += disps[fb.TertiaryLandmarkIndex] * w2;
        }

        return sum / total;
    }

    private static float ApplyThresholdRemap(float value, float threshold)
    {
        if (value <= threshold || threshold >= 1f)
        {
            return 0f;
        }

        return Math.Clamp((value - threshold) / (1f - threshold), 0f, 1f);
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

        return SanitizeQuaternion(new Quaternion(values[0], values[1], values[2], values[3]));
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

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < QuaternionEpsilonSquared)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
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

    private readonly record struct FollowBinding(
        int BoneIndex,
        int PrimaryLandmarkIndex,
        int SecondaryLandmarkIndex,
        int TertiaryLandmarkIndex,
        float PrimaryWeight,
        float SecondaryWeight,
        float TertiaryWeight);
}
