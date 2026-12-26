using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Full per-tick signal-conditioning and Posegraph face-rig pipeline implementing <see cref="ITrackingPipeline"/>.
/// </summary>
public sealed class TrackingPipeline : ITrackingPipeline
{
    private const float HalfPi = MathF.PI * 0.5f;
    private const float MaxGazeAngleRadians = 35f * (MathF.PI / 180f);
    private const float MaxAccumulatedPacketDeltaSeconds = 0.25f;

    private static readonly BlendShapeId[] SmileAndBrowChannels =
    [
        BlendShapeId.MouthSmileLeft,
        BlendShapeId.MouthSmileRight,
        BlendShapeId.BrowInnerUp,
        BlendShapeId.BrowOuterUpLeft,
        BlendShapeId.BrowOuterUpRight,
        BlendShapeId.BrowDownLeft,
        BlendShapeId.BrowDownRight,
    ];

    private static readonly (BlendShapeId Left, BlendShapeId Right)[] LeftRightBlendShapePairs =
    [
        (BlendShapeId.BrowDownLeft, BlendShapeId.BrowDownRight),
        (BlendShapeId.BrowOuterUpLeft, BlendShapeId.BrowOuterUpRight),
        (BlendShapeId.CheekSquintLeft, BlendShapeId.CheekSquintRight),
        (BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight),
        (BlendShapeId.EyeLookDownLeft, BlendShapeId.EyeLookDownRight),
        (BlendShapeId.EyeLookInLeft, BlendShapeId.EyeLookInRight),
        (BlendShapeId.EyeLookOutLeft, BlendShapeId.EyeLookOutRight),
        (BlendShapeId.EyeLookUpLeft, BlendShapeId.EyeLookUpRight),
        (BlendShapeId.EyeSquintLeft, BlendShapeId.EyeSquintRight),
        (BlendShapeId.EyeWideLeft, BlendShapeId.EyeWideRight),
        (BlendShapeId.JawLeft, BlendShapeId.JawRight),
        (BlendShapeId.MouthDimpleLeft, BlendShapeId.MouthDimpleRight),
        (BlendShapeId.MouthFrownLeft, BlendShapeId.MouthFrownRight),
        (BlendShapeId.MouthLeft, BlendShapeId.MouthRight),
        (BlendShapeId.MouthLowerDownLeft, BlendShapeId.MouthLowerDownRight),
        (BlendShapeId.MouthPressLeft, BlendShapeId.MouthPressRight),
        (BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight),
        (BlendShapeId.MouthStretchLeft, BlendShapeId.MouthStretchRight),
        (BlendShapeId.MouthUpperUpLeft, BlendShapeId.MouthUpperUpRight),
        (BlendShapeId.NoseSneerLeft, BlendShapeId.NoseSneerRight),
    ];

    private readonly NeutralCalibrator _calibrator = new();
    private readonly FaceSignalFilter _signalFilter = new();
    private readonly FaceRigSolver _faceRigSolver = new();
    private readonly HandRigSolver _handRigSolver = new();

    private readonly float[] _fadeWeights = new float[BlendShapeNames.Count];
    private readonly float[] _calibratedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _filteredWeights = new float[BlendShapeNames.Count];
    private readonly float[] _cachedCalibratedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _prevCalibratedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _prevFilteredWeights = new float[BlendShapeNames.Count];

    private MacroSettings _settings = MacroSettings.Default;
    private FaceTrackingFrame? _lastActiveFrame;
    private FaceTrackingFrame? _lastFilteredFrame;
    private Quaternion _cachedRawHead = Quaternion.Identity;
    private Quaternion _cachedCalibratedHead = Quaternion.Identity;
    private Quaternion _cachedRawEyeL = Quaternion.Identity;
    private Quaternion _cachedRawEyeR = Quaternion.Identity;
    private float _cachedSmoothingIn;
    private float _cachedSmoothingOut;
    private float _cachedSmoothingSetting = float.NaN;
    private float _cachedNeutralDeadzone = float.NaN;
    private float _pendingPacketDeltaSeconds;
    private float _fadeElapsedSeconds;
    private bool _hasPrevFrame;
    private bool _wasCalibrating;

    public TrackingPipeline(RigPoseProfile? profile = null, MacroSettings? settings = null)
    {
        SetProfile(profile);
        UpdateSettings(settings ?? MacroSettings.Default);
    }

    public bool IsUsingFaceRig => _faceRigSolver.HasRig;

    public void SetProfile(RigPoseProfile? profile)
    {
        _faceRigSolver.SetProfile(profile);
    }

    public void UpdateSettings(MacroSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        _settings = settings.Clamp();
    }

    public void BeginCalibration(double durationSeconds = 1.5)
    {
        _calibrator.Begin(durationSeconds);
        _handRigSolver.BeginCalibration();
        _wasCalibrating = _calibrator.IsCalibrating;
        ResetPacketCache();
    }

    public void ResetCalibration()
    {
        _calibrator.Reset();
        _handRigSolver.ResetCalibration();
        _wasCalibrating = false;
        ResetPacketCache();
    }

    public void ResetFilters()
    {
        _signalFilter.Reset();
        _handRigSolver.Reset();
        ResetPacketCache();
        Array.Clear(_prevCalibratedWeights);
        Array.Clear(_prevFilteredWeights);
        _hasPrevFrame = false;
        _wasCalibrating = false;
    }

    private void ResetPacketCache()
    {
        _lastFilteredFrame = null;
        _pendingPacketDeltaSeconds = 0f;
    }

    public TrackingPipelineResult Process(
        FaceTrackingFrame? latestFrame,
        long lastPacketUtcTicks,
        long nowUtcTicks,
        float deltaSeconds,
        float actorHeadScale)
    {
        float safeDelta = float.IsFinite(deltaSeconds) && deltaSeconds > 0f ? deltaSeconds : 0f;

        // 1. Tracking-lost detection and Freeze / FadeToNeutral fallback.
        long timeoutTicks = TimeSpan.FromMilliseconds(_settings.TrackingLostTimeoutMs).Ticks;
        bool isTrackingLost = latestFrame is null
            || lastPacketUtcTicks <= 0L
            || (nowUtcTicks - lastPacketUtcTicks) > timeoutTicks;

        FaceTrackingFrame rawFrame;
        FaceTrackingFrame sourceFrame;

        if (!isTrackingLost)
        {
            _fadeElapsedSeconds = 0f;
            _lastActiveFrame = latestFrame!;
            rawFrame = latestFrame!;
            sourceFrame = latestFrame!;
        }
        else
        {
            FaceTrackingFrame baseFrame = _lastActiveFrame ?? FaceTrackingFrame.Neutral;
            rawFrame = latestFrame ?? baseFrame;

            if (_settings.TrackingLostMode == TrackingLostMode.Freeze || _lastActiveFrame is null)
            {
                _fadeElapsedSeconds = 0f;
                sourceFrame = baseFrame;
            }
            else
            {
                _fadeElapsedSeconds += safeDelta;
                float fadeT = Math.Clamp(_fadeElapsedSeconds / _settings.FadeToNeutralSeconds, 0f, 1f);
                if (fadeT >= 1f)
                {
                    sourceFrame = FaceTrackingFrame.Neutral;
                }
                else
                {
                    float retention = 1f - fadeT;
                    ReadOnlySpan<float> baseWeights = baseFrame.Weights;
                    for (int i = 0; i < BlendShapeNames.Count; i++)
                    {
                        _fadeWeights[i] = baseWeights[i] * retention;
                    }

                    Quaternion fadedHead = Quaternion.Slerp(baseFrame.HeadRotation, Quaternion.Identity, fadeT);
                    Quaternion fadedEyeL = Quaternion.Slerp(baseFrame.LeftEyeRotation, Quaternion.Identity, fadeT);
                    Quaternion fadedEyeR = Quaternion.Slerp(baseFrame.RightEyeRotation, Quaternion.Identity, fadeT);

                    sourceFrame = FaceTrackingFrame.Create(
                        _fadeWeights,
                        fadedHead,
                        fadedEyeL,
                        fadedEyeR,
                        baseFrame.TimestampUtcTicks,
                        baseFrame.Source);
                }
            }
        }

        // 2-3. Neutral baseline calibration + render-rate One Euro smoothing with packet-only velocity derivatives.
        bool canReuseFilteredPacket = !isTrackingLost
            && !_calibrator.IsCalibrating
            && ReferenceEquals(latestFrame, _lastFilteredFrame)
            && _cachedSmoothingSetting == _settings.Smoothing
            && _cachedNeutralDeadzone == _settings.NeutralDeadzone;

        Quaternion rawHead;
        float smoothingIn;
        float smoothingOut;
        Quaternion filteredHead;
        Quaternion filteredEyeL;
        Quaternion filteredEyeR;

        if (canReuseFilteredPacket)
        {
            _pendingPacketDeltaSeconds = MathF.Min(_pendingPacketDeltaSeconds + safeDelta, MaxAccumulatedPacketDeltaSeconds);
            rawHead = _cachedRawHead;
            smoothingIn = _cachedSmoothingIn;
            smoothingOut = _cachedSmoothingOut;
            _signalFilter.Filter(
                _cachedCalibratedWeights,
                _cachedCalibratedHead,
                _cachedRawEyeL,
                _cachedRawEyeR,
                _settings.Smoothing,
                safeDelta,
                _filteredWeights,
                out filteredHead,
                out filteredEyeL,
                out filteredEyeR,
                isNewSample: false);
        }
        else
        {
            bool wasCalibrating = _calibrator.IsCalibrating;
            float filterDelta;
            if (isTrackingLost)
            {
                _lastFilteredFrame = null;
                _pendingPacketDeltaSeconds = 0f;
                filterDelta = safeDelta;
            }
            else
            {
                filterDelta = MathF.Min(safeDelta + _pendingPacketDeltaSeconds, MaxAccumulatedPacketDeltaSeconds);
                _pendingPacketDeltaSeconds = 0f;
            }

            rawHead = sourceFrame.HeadRotation;

            if (_calibrator.IsCalibrating)
            {
                _calibrator.Sample(sourceFrame, safeDelta);
            }

            _calibrator.Apply(
                sourceFrame.Weights,
                sourceFrame.HeadRotation,
                _settings.NeutralDeadzone,
                _calibratedWeights,
                out Quaternion calibratedHead);

            Quaternion rawEyeL = sourceFrame.LeftEyeRotation;
            Quaternion rawEyeR = sourceFrame.RightEyeRotation;

            _signalFilter.Filter(
                _calibratedWeights,
                calibratedHead,
                rawEyeL,
                rawEyeR,
                _settings.Smoothing,
                safeDelta,
                _filteredWeights,
                out filteredHead,
                out filteredEyeL,
                out filteredEyeR,
                isNewSample: true,
                derivativeDeltaSeconds: filterDelta);

            smoothingIn = 0f;
            smoothingOut = 0f;
            if (_hasPrevFrame)
            {
                smoothingIn = ComputeMaxAbsDelta(_calibratedWeights, _prevCalibratedWeights);
                smoothingOut = ComputeMaxAbsDelta(_filteredWeights, _prevFilteredWeights);
            }

            Array.Copy(_calibratedWeights, _prevCalibratedWeights, BlendShapeNames.Count);
            Array.Copy(_filteredWeights, _prevFilteredWeights, BlendShapeNames.Count);
            _hasPrevFrame = true;

            if (!isTrackingLost && !_calibrator.IsCalibrating && !wasCalibrating)
            {
                _lastFilteredFrame = latestFrame;
                _cachedRawHead = rawHead;
                _cachedSmoothingIn = smoothingIn;
                _cachedSmoothingOut = smoothingOut;
                _cachedCalibratedHead = calibratedHead;
                _cachedRawEyeL = rawEyeL;
                _cachedRawEyeR = rawEyeR;
                _cachedSmoothingSetting = _settings.Smoothing;
                _cachedNeutralDeadzone = _settings.NeutralDeadzone;
                Array.Copy(_calibratedWeights, _cachedCalibratedWeights, BlendShapeNames.Count);
            }
            else
            {
                _lastFilteredFrame = null;
            }
        }

        // 4. Eye blink linking, GNM eye-wink rule, and side-face symmetry before Mirror Mode.
        EyeBlinkLinker.Apply(
            _filteredWeights,
            filteredHead,
            _settings.BlinkLinkMode,
            _settings.BlinkLinkYawDegrees,
            out float headYawDegrees);

        GnmEyeWinkPostprocessor.ApplyToBlendShapes(_filteredWeights);

        SideFaceSymmetryFilter.Apply(
            _filteredWeights,
            headYawDegrees,
            _settings.SideFaceSymmetry,
            _settings.SideFaceSymmetryYawDegrees);

        // 5. Macro slider shaping + live IN -> OUT indicators.
        int jawOpenIndex = (int)BlendShapeId.JawOpen;
        float mouthOpenIn = _filteredWeights[jawOpenIndex];
        float mouthOpenOut = ApplyThresholdRemap(mouthOpenIn, _settings.MouthOpenThreshold);
        _filteredWeights[jawOpenIndex] = mouthOpenOut;

        int blinkLeftIndex = (int)BlendShapeId.EyeBlinkLeft;
        int blinkRightIndex = (int)BlendShapeId.EyeBlinkRight;
        float eyeBlinkIn = MathF.Max(_filteredWeights[blinkLeftIndex], _filteredWeights[blinkRightIndex]);
        _filteredWeights[blinkLeftIndex] = Math.Clamp(_filteredWeights[blinkLeftIndex] + _settings.EyeBlinkOffset, 0f, 1f);
        _filteredWeights[blinkRightIndex] = Math.Clamp(_filteredWeights[blinkRightIndex] + _settings.EyeBlinkOffset, 0f, 1f);
        float eyeBlinkOut = MathF.Max(_filteredWeights[blinkLeftIndex], _filteredWeights[blinkRightIndex]);

        float smileBrowIn = 0f;
        float smileBrowOut = 0f;
        float sensitivity = _settings.SmileBrowSensitivity;
        for (int i = 0; i < SmileAndBrowChannels.Length; i++)
        {
            int index = (int)SmileAndBrowChannels[i];
            float before = _filteredWeights[index];
            if (before > smileBrowIn)
            {
                smileBrowIn = before;
            }

            float after = Math.Clamp(before * sensitivity, 0f, 1f);
            _filteredWeights[index] = after;
            if (after > smileBrowOut)
            {
                smileBrowOut = after;
            }
        }

        float headAngleIn = QuaternionMath.QuaternionToRotationVector(filteredHead).Length();
        float headFollowIn = Math.Clamp(headAngleIn / HalfPi, 0f, 1f);
        Quaternion shapedHead = Quaternion.Normalize(
            Quaternion.Slerp(Quaternion.Identity, filteredHead, _settings.HeadBodyFollow));
        float headAngleOut = QuaternionMath.QuaternionToRotationVector(shapedHead).Length();
        float headFollowOut = Math.Clamp(headAngleOut / HalfPi, 0f, 1f);

        // 5b. Conjugate blendshape gaze fallback when explicit eye rotations are near identity.
        if (!_settings.EnableGaze || _settings.GazeGain <= 1e-4f)
        {
            filteredEyeL = Quaternion.Identity;
            filteredEyeR = Quaternion.Identity;
        }
        else
        {
            if (IsNearIdentity(filteredEyeL) && IsNearIdentity(filteredEyeR))
            {
                Quaternion estimatedGaze = FaceRigSolver.ComputeConjugateGaze(
                    _filteredWeights,
                    rawHead,
                    _faceRigSolver.EyeGazeLimitDegrees);

                if (!IsNearIdentity(estimatedGaze))
                {
                    filteredEyeL = estimatedGaze;
                    filteredEyeR = estimatedGaze;
                }
            }

            if (MathF.Abs(_settings.GazeGain - 1.0f) > 1e-4f)
            {
                filteredEyeL = ScaleEyeRotation(filteredEyeL, _settings.GazeGain);
                filteredEyeR = ScaleEyeRotation(filteredEyeR, _settings.GazeGain);
            }
        }

        // 6. Optional horizontal Mirror Mode (after calibration & smoothing so toggling is instant and preserves baseline).
        if (_settings.MirrorMode)
        {
            MirrorBlendShapes(_filteredWeights);
            shapedHead = MirrorQuaternion(shapedHead);
            Quaternion mirroredEyeL = MirrorQuaternion(filteredEyeR);
            Quaternion mirroredEyeR = MirrorQuaternion(filteredEyeL);
            filteredEyeL = mirroredEyeL;
            filteredEyeR = mirroredEyeR;
            headYawDegrees = -headYawDegrees;
        }

        // 7. Optional per-axis head rotation inversion.
        if (_settings.InvertPitch || _settings.InvertYaw || _settings.InvertRoll)
        {
            shapedHead = ApplyAxisInversion(shapedHead, _settings.InvertPitch, _settings.InvertYaw, _settings.InvertRoll);
            if (_settings.InvertYaw)
            {
                headYawDegrees = -headYawDegrees;
            }
        }

        // 8. Build conditioned frame and solve via Posegraph FaceRigSolver.
        FaceTrackingFrame conditionedFrame = FaceTrackingFrame.Create(
            _filteredWeights,
            shapedHead,
            filteredEyeL,
            filteredEyeR,
            sourceFrame.TimestampUtcTicks,
            sourceFrame.Source);

        IReadOnlyList<BoneDelta> boneDeltas = _faceRigSolver.HasRig
            ? _faceRigSolver.SolveFromBlendShapes(_filteredWeights, _settings, actorHeadScale)
            : Array.Empty<BoneDelta>();

        bool isCalibratingNow = _calibrator.IsCalibrating;
        if (_wasCalibrating && !isCalibratingNow)
        {
            _handRigSolver.FinalizeCalibration();
        }

        _wasCalibrating = isCalibratingNow;

        HandPoseOutput handPose = _handRigSolver.Process(
            latestFrame?.Hands,
            _settings,
            safeDelta,
            isTrackingLost,
            isCalibrating: isCalibratingNow);

        return new TrackingPipelineResult(
            RawFrame: rawFrame,
            ConditionedFrame: conditionedFrame,
            BoneDeltas: boneDeltas,
            IsTrackingLost: isTrackingLost,
            IsCalibrating: _calibrator.IsCalibrating,
            CalibrationProgress: _calibrator.Progress,
            MouthOpenIn: mouthOpenIn,
            MouthOpenOut: mouthOpenOut,
            EyeBlinkIn: eyeBlinkIn,
            EyeBlinkOut: eyeBlinkOut,
            SmileBrowIn: smileBrowIn,
            SmileBrowOut: smileBrowOut,
            SmoothingIn: smoothingIn,
            SmoothingOut: smoothingOut,
            HeadFollowIn: headFollowIn,
            HeadFollowOut: headFollowOut,
            HeadYawDegrees: headYawDegrees,
            HandPose: handPose);
    }

    public static (float PitchDegrees, float YawDegrees, float RollDegrees) ExtractPitchYawRollDegrees(Quaternion q)
    {
        (float pitchRad, float yawRad, float rollRad) = ExtractPitchYawRollRadians(q);
        const float radToDeg = 180f / MathF.PI;
        return (pitchRad * radToDeg, yawRad * radToDeg, rollRad * radToDeg);
    }

    public static Quaternion ApplyAxisInversion(Quaternion q, bool invertPitch, bool invertYaw, bool invertRoll)
    {
        if (!invertPitch && !invertYaw && !invertRoll)
        {
            return q;
        }

        (float pitchRad, float yawRad, float rollRad) = ExtractPitchYawRollRadians(q);
        if (invertPitch)
        {
            pitchRad = -pitchRad;
        }

        if (invertYaw)
        {
            yawRad = -yawRad;
        }

        if (invertRoll)
        {
            rollRad = -rollRad;
        }

        return Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(yawRad, pitchRad, rollRad));
    }

    private static (float PitchRad, float YawRad, float RollRad) ExtractPitchYawRollRadians(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return (0f, 0f, 0f);
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < QuaternionMath.QuaternionEpsilonSquared)
        {
            return (0f, 0f, 0f);
        }

        Quaternion u = Quaternion.Normalize(q);
        // Intrinsic YXZ decomposition matching System.Numerics.Quaternion.CreateFromYawPitchRoll(yaw, pitch, roll).
        float sinPitch = Math.Clamp(2f * ((u.W * u.X) - (u.Y * u.Z)), -1f, 1f);
        float pitch = MathF.Asin(sinPitch);

        float yaw;
        float roll;
        if (MathF.Abs(sinPitch) < 0.9999f)
        {
            float r02 = 2f * ((u.X * u.Z) + (u.W * u.Y));
            float r22 = 1f - (2f * ((u.X * u.X) + (u.Y * u.Y)));
            yaw = MathF.Atan2(r02, r22);

            float r10 = 2f * ((u.X * u.Y) + (u.W * u.Z));
            float r11 = 1f - (2f * ((u.X * u.X) + (u.Z * u.Z)));
            roll = MathF.Atan2(r10, r11);
        }
        else
        {
            float negR20 = -2f * ((u.X * u.Z) - (u.W * u.Y));
            float r00 = 1f - (2f * ((u.Y * u.Y) + (u.Z * u.Z)));
            yaw = MathF.Atan2(negR20, r00);
            roll = 0f;
        }

        return (pitch, yaw, roll);
    }

    public static Quaternion MirrorQuaternion(Quaternion q)
    {
        Quaternion unit = QuaternionMath.Sanitize(q);
        // Reflect across YZ plane (X -> -X): preserves pitch (X), negates yaw (Y) and roll (Z).
        return Quaternion.Normalize(new Quaternion(unit.X, -unit.Y, -unit.Z, unit.W));
    }

    public static void MirrorBlendShapes(Span<float> weights)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {weights.Length}.", nameof(weights));
        }

        for (int i = 0; i < LeftRightBlendShapePairs.Length; i++)
        {
            (BlendShapeId leftId, BlendShapeId rightId) = LeftRightBlendShapePairs[i];
            int leftIdx = (int)leftId;
            int rightIdx = (int)rightId;
            (weights[leftIdx], weights[rightIdx]) = (weights[rightIdx], weights[leftIdx]);
        }
    }

    private static float ApplyThresholdRemap(float value, float threshold)
    {
        if (value <= threshold || threshold >= 1f)
        {
            return 0f;
        }

        return Math.Clamp((value - threshold) / (1f - threshold), 0f, 1f);
    }

    private static Quaternion ScaleEyeRotation(Quaternion q, float gain)
    {
        Vector3 rotVec = QuaternionMath.QuaternionToRotationVector(q) * gain;
        float angle = rotVec.Length();
        if (!float.IsFinite(angle) || angle < 1e-6f)
        {
            return Quaternion.Identity;
        }

        if (angle > MaxGazeAngleRadians)
        {
            rotVec *= MaxGazeAngleRadians / angle;
        }

        return QuaternionMath.RotationVectorToQuaternion(rotVec);
    }

    private static float ComputeMaxAbsDelta(ReadOnlySpan<float> current, ReadOnlySpan<float> previous)
    {
        float maxDelta = 0f;
        for (int i = 0; i < current.Length; i++)
        {
            float delta = MathF.Abs(current[i] - previous[i]);
            if (delta > maxDelta)
            {
                maxDelta = delta;
            }
        }

        return float.IsFinite(maxDelta) ? Math.Clamp(maxDelta, 0f, 1f) : 0f;
    }

    private static bool IsNearIdentity(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return true;
        }

        float vecLenSq = (q.X * q.X) + (q.Y * q.Y) + (q.Z * q.Z);
        return vecLenSq < 1e-4f;
    }
}
