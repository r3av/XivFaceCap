using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Full per-tick signal-conditioning and pose-delta pipeline implementing <see cref="ITrackingPipeline"/>.
/// </summary>
public sealed class TrackingPipeline : ITrackingPipeline
{
    private const float HalfPi = MathF.PI * 0.5f;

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

    private const float QuaternionEpsilonSquared = 1e-12f;
    private const float MaxGazeAngleRadians = 35f * (MathF.PI / 180f);
    private const float MaxAccumulatedPacketDeltaSeconds = 0.25f;
    private const float MinPacketIntervalSeconds = 1f / 120f;
    private const float MaxPacketIntervalSeconds = 1f / 15f;
    private const float DefaultPacketIntervalSeconds = 1f / 30f;
    private const float PacketIntervalEmaAlpha = 0.2f;

    private readonly NeutralCalibrator _calibrator = new();
    private readonly FaceSignalFilter _signalFilter = new();
    private readonly LandmarkDisplacementFilter _landmarkFilter = new();
    private readonly FaceRigSolver _faceRigSolver = new();
    private readonly BodyHandRigSolver _bodyHandSolver = new();
    private readonly PoseDeltaSolver _solver = new();

    private readonly float[] _fadeWeights = new float[BlendShapeNames.Count];
    private readonly float[] _calibratedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _filteredWeights = new float[BlendShapeNames.Count];
    private readonly float[] _cachedFilteredWeights = new float[BlendShapeNames.Count];
    private readonly float[] _interpFromWeights = new float[BlendShapeNames.Count];
    private readonly float[] _lastDisplayedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _prevCalibratedWeights = new float[BlendShapeNames.Count];
    private readonly float[] _prevFilteredWeights = new float[BlendShapeNames.Count];
    private readonly float[] _channelMultipliers = new float[BlendShapeNames.Count];
    private readonly Vector3[] _alignedLandmarks = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _rawDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _filteredDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _cachedFilteredDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _interpFromDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _lastDisplayedDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly Vector3[] _mirroredDisplacements = new Vector3[CanonicalFaceData.VertexCount];
    private readonly float[] _mirroredSigmas = new float[CanonicalFaceData.VertexCount];

    private MacroSettings _settings = MacroSettings.Default;
    private FaceTrackingFrame? _lastActiveFrame;
    private FaceTrackingFrame? _lastFilteredFrame;
    private Quaternion _lastEstimatedRawHead = Quaternion.Identity;
    private Quaternion _cachedRawHeadForAlign = Quaternion.Identity;
    private Quaternion _cachedFilteredHead = Quaternion.Identity;
    private Quaternion _cachedFilteredEyeL = Quaternion.Identity;
    private Quaternion _cachedFilteredEyeR = Quaternion.Identity;
    private Quaternion _interpFromHead = Quaternion.Identity;
    private Quaternion _interpFromEyeL = Quaternion.Identity;
    private Quaternion _interpFromEyeR = Quaternion.Identity;
    private Quaternion _lastDisplayedHead = Quaternion.Identity;
    private Quaternion _lastDisplayedEyeL = Quaternion.Identity;
    private Quaternion _lastDisplayedEyeR = Quaternion.Identity;
    private FaceMeasurements _cachedFilteredMeasures = FaceMeasurements.Neutral;
    private FaceMeasurements _interpFromMeasures = FaceMeasurements.Neutral;
    private FaceMeasurements _lastDisplayedMeasures = FaceMeasurements.Neutral;
    private bool _cachedHasAlignedLandmarks;
    private float _cachedSmoothingIn;
    private float _cachedSmoothingOut;
    private float _cachedSmoothingSetting = float.NaN;
    private float _cachedNeutralDeadzone = float.NaN;
    private bool _cachedHasBaselineLandmarks;
    private float _pendingPacketDeltaSeconds;
    private float _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
    private bool _hasPacketInterval;
    private float _interpElapsedSeconds;
    private bool _hasInterpStart;
    private bool _lastDisplayedMatchesTarget = true;
    private float _fadeElapsedSeconds;
    private bool _hasPrevFrame;

    public TrackingPipeline(RigPoseProfile? profile = null, MacroSettings? settings = null)
    {
        SetProfile(profile);
        UpdateSettings(settings ?? MacroSettings.Default);
    }

    public bool IsUsingFaceRig => _faceRigSolver.HasRig;

    public void SetProfile(RigPoseProfile? profile)
    {
        _faceRigSolver.SetProfile(profile);
        _solver.SetProfile(profile);
    }

    public void UpdateSettings(MacroSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        _settings = settings.Clamp();
    }

    public void BeginCalibration(double durationSeconds = 1.5)
    {
        _calibrator.Begin(durationSeconds);
        _bodyHandSolver.BeginCalibration();
        ResetCacheAndInterpolation();
    }

    public void ResetCalibration()
    {
        _calibrator.Reset();
        _bodyHandSolver.ResetCalibration();
        ResetCacheAndInterpolation();
    }

    public void ResetFilters()
    {
        _signalFilter.Reset();
        _landmarkFilter.Reset();
        _bodyHandSolver.ResetFilters();
        _lastEstimatedRawHead = Quaternion.Identity;
        ResetCacheAndInterpolation();
        Array.Clear(_prevCalibratedWeights);
        Array.Clear(_prevFilteredWeights);
        _hasPrevFrame = false;
    }

    private void ResetCacheAndInterpolation()
    {
        _lastFilteredFrame = null;
        _pendingPacketDeltaSeconds = 0f;
        _hasInterpStart = false;
        _hasPacketInterval = false;
        _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
        _interpElapsedSeconds = 0f;
        _lastDisplayedMatchesTarget = true;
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
        float landmarkRetention = 1f;
        FaceTrackingFrame? activeLandmarkFrame = null;

        float fadeT = 0f;
        if (!isTrackingLost)
        {
            _fadeElapsedSeconds = 0f;
            _lastActiveFrame = latestFrame!;
            rawFrame = latestFrame!;
            sourceFrame = latestFrame!;
            if (sourceFrame.HasLandmarks)
            {
                activeLandmarkFrame = sourceFrame;
            }
        }
        else
        {
            FaceTrackingFrame baseFrame = _lastActiveFrame ?? FaceTrackingFrame.Neutral;
            rawFrame = latestFrame ?? baseFrame;

            if (_settings.TrackingLostMode == TrackingLostMode.Freeze || _lastActiveFrame is null)
            {
                _fadeElapsedSeconds = 0f;
                sourceFrame = baseFrame;
                if (baseFrame.HasLandmarks)
                {
                    activeLandmarkFrame = baseFrame;
                }
            }
            else
            {
                _fadeElapsedSeconds += safeDelta;
                fadeT = Math.Clamp(_fadeElapsedSeconds / _settings.FadeToNeutralSeconds, 0f, 1f);
                if (fadeT >= 1f)
                {
                    sourceFrame = FaceTrackingFrame.Neutral;
                    landmarkRetention = 0f;
                }
                else
                {
                    float retention = 1f - fadeT;
                    landmarkRetention = retention;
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
                        baseFrame.Source,
                        hasExplicitHeadRotation: baseFrame.HasExplicitHeadRotation);
                    if (baseFrame.HasLandmarks)
                    {
                        activeLandmarkFrame = baseFrame;
                    }
                }
            }
        }

        // 1b-3b. Deduplicate head-pose estimation, 2D alignment, and One Euro filtering across
        // repeated game ticks reading the same FaceTrackingFrame reference so duplicate frames
        // do not dilute One Euro velocity derivatives during rapid speech.
        bool canReuseFilteredPacket = !isTrackingLost
            && !_calibrator.IsCalibrating
            && ReferenceEquals(latestFrame, _lastFilteredFrame)
            && _cachedSmoothingSetting == _settings.Smoothing
            && _cachedNeutralDeadzone == _settings.NeutralDeadzone
            && _cachedHasBaselineLandmarks == _calibrator.HasBaselineLandmarks;

        Quaternion rawHeadForAlign;
        bool hasAlignedLandmarks;
        float smoothingIn;
        float smoothingOut;
        float filterDelta = 0f;
        Quaternion filteredHead;
        Quaternion filteredEyeL;
        Quaternion filteredEyeR;
        FaceMeasurements filteredMeasures;

        if (canReuseFilteredPacket)
        {
            _pendingPacketDeltaSeconds = MathF.Min(_pendingPacketDeltaSeconds + safeDelta, MaxAccumulatedPacketDeltaSeconds);
            _interpElapsedSeconds += safeDelta;
            rawHeadForAlign = _cachedRawHeadForAlign;
            hasAlignedLandmarks = _cachedHasAlignedLandmarks;
            smoothingIn = _cachedSmoothingIn;
            smoothingOut = _cachedSmoothingOut;
            filteredHead = _cachedFilteredHead;
            filteredEyeL = _cachedFilteredEyeL;
            filteredEyeR = _cachedFilteredEyeR;
            filteredMeasures = _cachedFilteredMeasures;
            Array.Copy(_cachedFilteredWeights, _filteredWeights, BlendShapeNames.Count);
            if (hasAlignedLandmarks)
            {
                Array.Copy(_cachedFilteredDisplacements, _filteredDisplacements, CanonicalFaceData.VertexCount);
            }

            if (activeLandmarkFrame is not null && !activeLandmarkFrame.HasExplicitHeadRotation)
            {
                sourceFrame = FaceTrackingFrame.Create(
                    sourceFrame.Weights,
                    rawHeadForAlign,
                    sourceFrame.LeftEyeRotation,
                    sourceFrame.RightEyeRotation,
                    sourceFrame.TimestampUtcTicks,
                    sourceFrame.Source,
                    hasExplicitHeadRotation: true);
            }
        }
        else
        {
            bool wasCalibrating = _calibrator.IsCalibrating;
            bool hadCachedLandmarksBefore = _cachedHasAlignedLandmarks;
            if (isTrackingLost)
            {
                _lastFilteredFrame = null;
                _pendingPacketDeltaSeconds = 0f;
                _hasInterpStart = false;
                _hasPacketInterval = false;
                _lastDisplayedMatchesTarget = true;
                filterDelta = safeDelta;
            }
            else
            {
                filterDelta = MathF.Min(safeDelta + _pendingPacketDeltaSeconds, MaxAccumulatedPacketDeltaSeconds);
                _pendingPacketDeltaSeconds = 0f;
            }

            bool canStartNewInterpolation = !isTrackingLost
                && !wasCalibrating
                && !_calibrator.IsCalibrating
                && _hasInterpStart
                && _settings.Smoothing > 0f;
            if (canStartNewInterpolation)
            {
                if (_lastDisplayedMatchesTarget)
                {
                    Array.Copy(_cachedFilteredWeights, _interpFromWeights, BlendShapeNames.Count);
                    _interpFromHead = _cachedFilteredHead;
                    _interpFromEyeL = _cachedFilteredEyeL;
                    _interpFromEyeR = _cachedFilteredEyeR;
                    _interpFromMeasures = _cachedFilteredMeasures;
                    if (hadCachedLandmarksBefore)
                    {
                        Array.Copy(_cachedFilteredDisplacements, _interpFromDisplacements, CanonicalFaceData.VertexCount);
                    }
                }
                else
                {
                    Array.Copy(_lastDisplayedWeights, _interpFromWeights, BlendShapeNames.Count);
                    _interpFromHead = _lastDisplayedHead;
                    _interpFromEyeL = _lastDisplayedEyeL;
                    _interpFromEyeR = _lastDisplayedEyeR;
                    _interpFromMeasures = _lastDisplayedMeasures;
                    if (hadCachedLandmarksBefore)
                    {
                        Array.Copy(_lastDisplayedDisplacements, _interpFromDisplacements, CanonicalFaceData.VertexCount);
                    }
                }

                float measuredInterval = Math.Clamp(filterDelta, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
                _estimatedPacketIntervalSeconds = _hasPacketInterval
                    ? (_estimatedPacketIntervalSeconds * (1f - PacketIntervalEmaAlpha)) + (measuredInterval * PacketIntervalEmaAlpha)
                    : measuredInterval;
                _hasPacketInterval = true;
                _interpElapsedSeconds = safeDelta;
            }

            // 1b. Resolve raw head rotation (explicit from provider, or weighted LM-PnP from GNM GLR landmarks)
            // and align 2D landmarks onto the canonical face plane.
            rawHeadForAlign = sourceFrame.HeadRotation;
            if (activeLandmarkFrame is not null)
            {
                if (activeLandmarkFrame.HasExplicitHeadRotation)
                {
                    rawHeadForAlign = activeLandmarkFrame.HeadRotation;
                    _lastEstimatedRawHead = rawHeadForAlign;
                }
                else if (FaceGeometry.EstimateHeadPose(
                    activeLandmarkFrame.Landmarks2D,
                    activeLandmarkFrame.LandmarkSigmas,
                    activeLandmarkFrame.ImageWidth,
                    activeLandmarkFrame.ImageHeight,
                    _lastEstimatedRawHead,
                    out Quaternion estimatedHead))
                {
                    rawHeadForAlign = estimatedHead;
                    _lastEstimatedRawHead = estimatedHead;
                }
                else
                {
                    rawHeadForAlign = _lastEstimatedRawHead;
                }

                Quaternion effectiveSourceHead = isTrackingLost && _settings.TrackingLostMode == TrackingLostMode.FadeToNeutral
                    ? Quaternion.Slerp(rawHeadForAlign, Quaternion.Identity, fadeT)
                    : rawHeadForAlign;

                if (!activeLandmarkFrame.HasExplicitHeadRotation)
                {
                    sourceFrame = FaceTrackingFrame.Create(
                        sourceFrame.Weights,
                        effectiveSourceHead,
                        sourceFrame.LeftEyeRotation,
                        sourceFrame.RightEyeRotation,
                        sourceFrame.TimestampUtcTicks,
                        sourceFrame.Source,
                        hasExplicitHeadRotation: true);
                }
            }

            hasAlignedLandmarks = activeLandmarkFrame is not null
                && FaceGeometry.Align2D(
                    activeLandmarkFrame.Landmarks2D,
                    rawHeadForAlign,
                    _alignedLandmarks,
                    sigmas: activeLandmarkFrame.LandmarkSigmas);

            // 2. Neutral baseline calibration (blendshapes, head rotation, and optional aligned landmarks) + deadzone.
            if (_calibrator.IsCalibrating)
            {
                _calibrator.Sample(
                    sourceFrame,
                    safeDelta,
                    hasAlignedLandmarks && !isTrackingLost ? _alignedLandmarks : default);
            }

            _calibrator.Apply(
                sourceFrame.Weights,
                sourceFrame.HeadRotation,
                _settings.NeutralDeadzone,
                _calibratedWeights,
                out Quaternion calibratedHead);

            // 3b. Smooth canonical landmark displacements & measurements before signal filtering so iris gaze
            // also runs through One Euro smoothing and inter-packet Slerp.
            filteredMeasures = FaceMeasurements.Neutral;
            Quaternion rawEyeL = sourceFrame.LeftEyeRotation;
            Quaternion rawEyeR = sourceFrame.RightEyeRotation;
            if (hasAlignedLandmarks)
            {
                ReadOnlySpan<Vector3> refNeutral = _calibrator.HasBaselineLandmarks
                    ? _calibrator.BaselineAlignedLandmarks
                    : CanonicalFaceData.NeutralVertices;

                for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
                {
                    _rawDisplacements[i] = (_alignedLandmarks[i] - refNeutral[i]) * landmarkRetention;
                }

                FaceMeasurements rawMeasures = FaceGeometry.Measure(
                    _alignedLandmarks,
                    refNeutral,
                    activeLandmarkFrame!.LandmarkSigmas);
                if (landmarkRetention < 1f)
                {
                    rawMeasures = ScaleMeasurements(rawMeasures, landmarkRetention);
                }

                _landmarkFilter.Filter(
                    rawMeasures,
                    _rawDisplacements,
                    _settings.Smoothing,
                    filterDelta,
                    out filteredMeasures,
                    _filteredDisplacements);

                if (IsNearIdentity(rawEyeL) && IsNearIdentity(rawEyeR))
                {
                    Quaternion estimatedGaze = FaceGeometry.EstimateIrisGaze(
                        _alignedLandmarks,
                        refNeutral,
                        activeLandmarkFrame.LandmarkSigmas,
                        rawHeadForAlign,
                        filteredMeasures.EyeOpenLeft,
                        filteredMeasures.EyeOpenRight,
                        _faceRigSolver.EyeGazeLimitDegrees);

                    if (!IsNearIdentity(estimatedGaze))
                    {
                        if (isTrackingLost && _settings.TrackingLostMode == TrackingLostMode.FadeToNeutral)
                        {
                            estimatedGaze = Quaternion.Slerp(estimatedGaze, Quaternion.Identity, fadeT);
                        }

                        rawEyeL = estimatedGaze;
                        rawEyeR = estimatedGaze;
                    }
                }
            }

            // 3. Adaptive One Euro smoothing.
            _signalFilter.Filter(
                _calibratedWeights,
                calibratedHead,
                rawEyeL,
                rawEyeR,
                _settings.Smoothing,
                filterDelta,
                _filteredWeights,
                out filteredHead,
                out filteredEyeL,
                out filteredEyeR);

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
                _cachedRawHeadForAlign = rawHeadForAlign;
                _cachedHasAlignedLandmarks = hasAlignedLandmarks;
                _cachedSmoothingIn = smoothingIn;
                _cachedSmoothingOut = smoothingOut;
                _cachedFilteredHead = filteredHead;
                _cachedFilteredEyeL = filteredEyeL;
                _cachedFilteredEyeR = filteredEyeR;
                _cachedFilteredMeasures = filteredMeasures;
                _cachedSmoothingSetting = _settings.Smoothing;
                _cachedNeutralDeadzone = _settings.NeutralDeadzone;
                _cachedHasBaselineLandmarks = _calibrator.HasBaselineLandmarks;
                Array.Copy(_filteredWeights, _cachedFilteredWeights, BlendShapeNames.Count);
                if (hasAlignedLandmarks)
                {
                    Array.Copy(_filteredDisplacements, _cachedFilteredDisplacements, CanonicalFaceData.VertexCount);
                    if (!hadCachedLandmarksBefore)
                    {
                        Array.Copy(_cachedFilteredDisplacements, _interpFromDisplacements, CanonicalFaceData.VertexCount);
                    }
                }

                if (_settings.Smoothing <= 0f)
                {
                    _hasInterpStart = false;
                    _lastDisplayedMatchesTarget = true;
                }
                else if (!_hasInterpStart)
                {
                    Array.Copy(_cachedFilteredWeights, _interpFromWeights, BlendShapeNames.Count);
                    _interpFromHead = _cachedFilteredHead;
                    _interpFromEyeL = _cachedFilteredEyeL;
                    _interpFromEyeR = _cachedFilteredEyeR;
                    _interpFromMeasures = _cachedFilteredMeasures;
                    if (hasAlignedLandmarks)
                    {
                        Array.Copy(_cachedFilteredDisplacements, _interpFromDisplacements, CanonicalFaceData.VertexCount);
                    }

                    _hasInterpStart = true;
                    _interpElapsedSeconds = _estimatedPacketIntervalSeconds;
                    _lastDisplayedMatchesTarget = true;
                }
            }
            else
            {
                _lastFilteredFrame = null;
                _hasInterpStart = false;
                _hasPacketInterval = false;
                _lastDisplayedMatchesTarget = true;
            }
        }

        // 3c. Render-rate inter-packet interpolation so 30-40 Hz webcam packets animate smoothly at 60-144 FPS.
        if (!isTrackingLost && _hasInterpStart && _settings.Smoothing > 0f)
        {
            float interval = Math.Clamp(_estimatedPacketIntervalSeconds, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
            float interpT = Math.Clamp(_interpElapsedSeconds / interval, 0f, 1f);
            if (interpT < 0.9999f)
            {
                for (int i = 0; i < BlendShapeNames.Count; i++)
                {
                    float w = Lerp(_interpFromWeights[i], _cachedFilteredWeights[i], interpT);
                    _filteredWeights[i] = w;
                    _lastDisplayedWeights[i] = w;
                }

                filteredHead = SlerpShortest(_interpFromHead, _cachedFilteredHead, interpT);
                filteredEyeL = SlerpShortest(_interpFromEyeL, _cachedFilteredEyeL, interpT);
                filteredEyeR = SlerpShortest(_interpFromEyeR, _cachedFilteredEyeR, interpT);
                _lastDisplayedHead = filteredHead;
                _lastDisplayedEyeL = filteredEyeL;
                _lastDisplayedEyeR = filteredEyeR;

                filteredMeasures = LerpMeasurements(_interpFromMeasures, _cachedFilteredMeasures, interpT);
                _lastDisplayedMeasures = filteredMeasures;

                if (hasAlignedLandmarks)
                {
                    Array.Copy(_cachedFilteredDisplacements, _filteredDisplacements, CanonicalFaceData.VertexCount);
                    ReadOnlySpan<int> tracked = CanonicalFaceData.TrackedLandmarkIndices;
                    for (int i = 0; i < tracked.Length; i++)
                    {
                        int vid = tracked[i];
                        Vector3 v = Vector3.Lerp(_interpFromDisplacements[vid], _cachedFilteredDisplacements[vid], interpT);
                        _filteredDisplacements[vid] = v;
                        _lastDisplayedDisplacements[vid] = v;
                    }
                }

                _lastDisplayedMatchesTarget = false;
            }
            else
            {
                _lastDisplayedMatchesTarget = true;
            }
        }

        // 4. Eye blink linking, GNM eye-wink rule, and side-face / sigma occlusion symmetry before Mirror Mode.
        EyeBlinkLinker.Apply(
            _filteredWeights,
            filteredHead,
            _settings.BlinkLinkMode,
            _settings.BlinkLinkYawDegrees,
            out float headYawDegrees);

        GnmEyeWinkPostprocessor.ApplyToBlendShapes(_filteredWeights);

        float symmetryBlend = SideFaceSymmetryFilter.Apply(
            _filteredWeights,
            headYawDegrees,
            _settings.SideFaceSymmetry,
            _settings.SideFaceSymmetryYawDegrees);

        if (hasAlignedLandmarks && _settings.SideFaceSymmetry)
        {
            (float visL, float visR) = FaceGeometry.ComputeEyeVisibility(rawHeadForAlign);
            bool hideLeft = visL < visR;
            float effectiveBlend = symmetryBlend;

            float sigmaBlend = FaceGeometry.ComputeSigmaOcclusionBlend(activeLandmarkFrame!.LandmarkSigmas, out bool sigmaHideLeft);
            if (sigmaBlend > effectiveBlend)
            {
                effectiveBlend = sigmaBlend;
                hideLeft = sigmaHideLeft;
            }

            if (effectiveBlend > 0f)
            {
                FaceGeometry.FillHalfDisplacements(_filteredDisplacements, hideLeft, effectiveBlend);
                filteredMeasures = hideLeft
                    ? filteredMeasures with
                    {
                        EyeOpenLeft = Lerp(filteredMeasures.EyeOpenLeft, filteredMeasures.EyeOpenRight, effectiveBlend),
                        LowerLidLeft = Lerp(filteredMeasures.LowerLidLeft, filteredMeasures.LowerLidRight, effectiveBlend),
                    }
                    : filteredMeasures with
                    {
                        EyeOpenRight = Lerp(filteredMeasures.EyeOpenRight, filteredMeasures.EyeOpenLeft, effectiveBlend),
                        LowerLidRight = Lerp(filteredMeasures.LowerLidRight, filteredMeasures.LowerLidLeft, effectiveBlend),
                    };
            }
        }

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

        float headAngleIn = PoseDeltaSolver.QuaternionToRotationVector(filteredHead).Length();
        float headFollowIn = Math.Clamp(headAngleIn / HalfPi, 0f, 1f);
        Quaternion shapedHead = Quaternion.Normalize(
            Quaternion.Slerp(Quaternion.Identity, filteredHead, _settings.HeadBodyFollow));
        float headAngleOut = PoseDeltaSolver.QuaternionToRotationVector(shapedHead).Length();
        float headFollowOut = Math.Clamp(headAngleOut / HalfPi, 0f, 1f);

        // 5b. Iris-ring gaze was already filtered/interpolated in Step 3b/3c; fall back to conjugate
        // blendshape gaze when neither explicit eye quaternions nor iris rings produced rotation.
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
                    rawHeadForAlign,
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
        ReadOnlySpan<Vector3> solveDisplacements = _filteredDisplacements;
        if (_settings.MirrorMode)
        {
            MirrorBlendShapes(_filteredWeights);
            shapedHead = MirrorQuaternion(shapedHead);
            Quaternion mirroredEyeL = MirrorQuaternion(filteredEyeR);
            Quaternion mirroredEyeR = MirrorQuaternion(filteredEyeL);
            filteredEyeL = mirroredEyeL;
            filteredEyeR = mirroredEyeR;
            headYawDegrees = -headYawDegrees;

            if (hasAlignedLandmarks)
            {
                FaceGeometry.MirrorDisplacements(_filteredDisplacements, _mirroredDisplacements);
                solveDisplacements = _mirroredDisplacements;
                filteredMeasures = filteredMeasures with
                {
                    EyeOpenLeft = filteredMeasures.EyeOpenRight,
                    EyeOpenRight = filteredMeasures.EyeOpenLeft,
                    LowerLidLeft = filteredMeasures.LowerLidRight,
                    LowerLidRight = filteredMeasures.LowerLidLeft,
                    CornerUpLeft = filteredMeasures.CornerUpRight,
                    CornerUpRight = filteredMeasures.CornerUpLeft,
                    CornerOutLeft = filteredMeasures.CornerOutRight,
                    CornerOutRight = filteredMeasures.CornerOutLeft,
                    BrowInnerLeft = filteredMeasures.BrowInnerRight,
                    BrowInnerRight = filteredMeasures.BrowInnerLeft,
                    MouthSide = -filteredMeasures.MouthSide,
                };
            }
        }

        // 6b. Solve MediaPipe upper-body, arm, wrist, and finger targets, then decouple head from torso rotation.
        BodyPoseOutput bodyPose = _bodyHandSolver.Process(
            isTrackingLost ? null : rawFrame.BodyPose,
            isTrackingLost ? null : rawFrame.LeftHand,
            isTrackingLost ? null : rawFrame.RightHand,
            _settings,
            isNewPacket: !canReuseFilteredPacket,
            filterDeltaSeconds: filterDelta,
            renderDeltaSeconds: safeDelta,
            isTrackingLost: isTrackingLost,
            fadeT: fadeT,
            isCalibrating: _calibrator.IsCalibrating);

        if (bodyPose.SpineWeight > 1e-4f && !IsNearIdentity(bodyPose.SpineRotationDelta))
        {
            Quaternion appliedSpine = SlerpShortest(Quaternion.Identity, bodyPose.SpineRotationDelta, bodyPose.SpineWeight);
            shapedHead = Quaternion.Normalize(Quaternion.Conjugate(appliedSpine) * shapedHead);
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

        // 8. Build conditioned frame and solve via Posegraph FaceRigSolver (preferred) or legacy PoseDeltaSolver.
        FaceTrackingFrame conditionedFrame = FaceTrackingFrame.Create(
            _filteredWeights,
            shapedHead,
            filteredEyeL,
            filteredEyeR,
            sourceFrame.TimestampUtcTicks,
            sourceFrame.Source);

        IReadOnlyList<BoneDelta> boneDeltas;
        if (_faceRigSolver.HasRig)
        {
            if (hasAlignedLandmarks)
            {
                float rawJawNorm = _faceRigSolver.ComputeRawJawNormalized(filteredMeasures);
                ReadOnlySpan<float> solveSigmas = activeLandmarkFrame!.LandmarkSigmas;
                if (_settings.MirrorMode && solveSigmas.Length >= CanonicalFaceData.VertexCount)
                {
                    ReadOnlySpan<ushort> mirror = CanonicalFaceData.MirrorIndex;
                    for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
                    {
                        _mirroredSigmas[i] = solveSigmas[mirror[i]];
                    }

                    solveSigmas = _mirroredSigmas;
                }

                boneDeltas = _faceRigSolver.SolveFromLandmarks(
                    filteredMeasures,
                    solveDisplacements,
                    _filteredWeights,
                    _settings,
                    actorHeadScale,
                    _calibrator.HasBaselineLandmarks,
                    rawJawNorm,
                    solveSigmas);

                float geomJawOut = ApplyThresholdRemap(rawJawNorm, _settings.MouthOpenThreshold);
                if (mouthOpenIn <= 1e-4f)
                {
                    mouthOpenIn = rawJawNorm;
                    mouthOpenOut = geomJawOut;
                }

                float squintL = Math.Clamp(filteredMeasures.LowerLidLeft / FaceRigSolver.LowerLidFullCm, 0f, 1f);
                float squintR = Math.Clamp(filteredMeasures.LowerLidRight / FaceRigSolver.LowerLidFullCm, 0f, 1f);
                float geomCloseL = Math.Clamp((1f - filteredMeasures.EyeOpenLeft) / (1f - FaceRigSolver.EyeClosedRatio), 0f, 1f);
                float geomCloseR = Math.Clamp((1f - filteredMeasures.EyeOpenRight) / (1f - FaceRigSolver.EyeClosedRatio), 0f, 1f);
                float geomCloseIn = MathF.Max(geomCloseL, geomCloseR);
                float geomCloseOut = MathF.Max(
                    GnmEyeWinkPostprocessor.ApplyEyeCloseRule(Math.Clamp(geomCloseL + _settings.EyeBlinkOffset, 0f, 1f), squintL),
                    GnmEyeWinkPostprocessor.ApplyEyeCloseRule(Math.Clamp(geomCloseR + _settings.EyeBlinkOffset, 0f, 1f), squintR));
                if (eyeBlinkIn <= 1e-4f)
                {
                    eyeBlinkIn = geomCloseIn;
                }

                eyeBlinkOut = Math.Clamp(MathF.Max(eyeBlinkOut, geomCloseOut), 0f, 1f);

                if (smileBrowIn <= 1e-4f)
                {
                    float smileGeom = Math.Clamp(MathF.Max(filteredMeasures.CornerUpLeft, filteredMeasures.CornerUpRight) / 1.0f, 0f, 1f);
                    float browGeom = Math.Clamp(MathF.Max(MathF.Abs(filteredMeasures.BrowInnerLeft), MathF.Abs(filteredMeasures.BrowInnerRight)) / 0.8f, 0f, 1f);
                    smileBrowIn = MathF.Max(smileGeom, browGeom);
                    smileBrowOut = Math.Clamp(smileBrowIn * sensitivity, 0f, 1f);
                }
            }
            else
            {
                boneDeltas = _faceRigSolver.SolveFromBlendShapes(_filteredWeights, _settings, actorHeadScale);
            }
        }
        else
        {
            BuildChannelMultipliers(_settings, _channelMultipliers);
            boneDeltas = _solver.Solve(_filteredWeights, actorHeadScale, _channelMultipliers);
        }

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
            BodyPose: bodyPose);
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
        if (!float.IsFinite(lenSq) || lenSq < QuaternionEpsilonSquared)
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
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < QuaternionEpsilonSquared)
        {
            return Quaternion.Identity;
        }

        Quaternion unit = Quaternion.Normalize(q);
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
        Vector3 rotVec = PoseDeltaSolver.QuaternionToRotationVector(q) * gain;
        float angle = rotVec.Length();
        if (!float.IsFinite(angle) || angle < 1e-6f)
        {
            return Quaternion.Identity;
        }

        if (angle > MaxGazeAngleRadians)
        {
            rotVec *= MaxGazeAngleRadians / angle;
        }

        return PoseDeltaSolver.RotationVectorToQuaternion(rotVec);
    }

    private static void BuildChannelMultipliers(MacroSettings settings, Span<float> multipliers)
    {
        float strength = settings.ExpressionStrength;
        float eyesMult = settings.EnableEyes ? strength * settings.EyesGain : 0f;
        float browsMult = settings.EnableBrows ? strength * settings.BrowsGain : 0f;
        float jawMult = settings.EnableJaw ? strength * settings.JawGain : 0f;
        float mouthMult = settings.EnableMouth ? strength * settings.MouthGain : 0f;

        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            multipliers[i] = (BlendShapeId)i switch
            {
                BlendShapeId.EyeBlinkLeft or BlendShapeId.EyeBlinkRight
                    or BlendShapeId.EyeWideLeft or BlendShapeId.EyeWideRight
                    or BlendShapeId.EyeSquintLeft or BlendShapeId.EyeSquintRight
                    or BlendShapeId.EyeLookUpLeft or BlendShapeId.EyeLookUpRight
                    or BlendShapeId.EyeLookDownLeft or BlendShapeId.EyeLookDownRight
                    or BlendShapeId.EyeLookInLeft or BlendShapeId.EyeLookInRight
                    or BlendShapeId.EyeLookOutLeft or BlendShapeId.EyeLookOutRight => eyesMult,
                BlendShapeId.BrowDownLeft or BlendShapeId.BrowDownRight
                    or BlendShapeId.BrowInnerUp
                    or BlendShapeId.BrowOuterUpLeft or BlendShapeId.BrowOuterUpRight => browsMult,
                BlendShapeId.JawOpen or BlendShapeId.JawForward
                    or BlendShapeId.JawLeft or BlendShapeId.JawRight => jawMult,
                _ => mouthMult,
            };
        }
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

    private static FaceMeasurements ScaleMeasurements(in FaceMeasurements m, float retention)
    {
        return new FaceMeasurements(
            EyeOpenLeft: 1f + ((m.EyeOpenLeft - 1f) * retention),
            EyeOpenRight: 1f + ((m.EyeOpenRight - 1f) * retention),
            LowerLidLeft: m.LowerLidLeft * retention,
            LowerLidRight: m.LowerLidRight * retention,
            JawOpen: m.JawOpen * retention,
            LipsApart: m.LipsApart * retention,
            UpperLipUp: m.UpperLipUp * retention,
            LowerLipDown: m.LowerLipDown * retention,
            MouthSide: m.MouthSide * retention,
            CornerUpLeft: m.CornerUpLeft * retention,
            CornerUpRight: m.CornerUpRight * retention,
            CornerOutLeft: m.CornerOutLeft * retention,
            CornerOutRight: m.CornerOutRight * retention,
            BrowInnerLeft: m.BrowInnerLeft * retention,
            BrowInnerRight: m.BrowInnerRight * retention);
    }

    private static float Lerp(float a, float b, float t)
    {
        return a + ((b - a) * t);
    }

    private static Quaternion SlerpShortest(Quaternion a, Quaternion b, float t)
    {
        Quaternion target = Quaternion.Dot(a, b) < 0f
            ? new Quaternion(-b.X, -b.Y, -b.Z, -b.W)
            : b;
        return Quaternion.Normalize(Quaternion.Slerp(a, target, t));
    }

    private static FaceMeasurements LerpMeasurements(in FaceMeasurements a, in FaceMeasurements b, float t)
    {
        return new FaceMeasurements(
            EyeOpenLeft: Lerp(a.EyeOpenLeft, b.EyeOpenLeft, t),
            EyeOpenRight: Lerp(a.EyeOpenRight, b.EyeOpenRight, t),
            LowerLidLeft: Lerp(a.LowerLidLeft, b.LowerLidLeft, t),
            LowerLidRight: Lerp(a.LowerLidRight, b.LowerLidRight, t),
            JawOpen: Lerp(a.JawOpen, b.JawOpen, t),
            LipsApart: Lerp(a.LipsApart, b.LipsApart, t),
            UpperLipUp: Lerp(a.UpperLipUp, b.UpperLipUp, t),
            LowerLipDown: Lerp(a.LowerLipDown, b.LowerLipDown, t),
            MouthSide: Lerp(a.MouthSide, b.MouthSide, t),
            CornerUpLeft: Lerp(a.CornerUpLeft, b.CornerUpLeft, t),
            CornerUpRight: Lerp(a.CornerUpRight, b.CornerUpRight, t),
            CornerOutLeft: Lerp(a.CornerOutLeft, b.CornerOutLeft, t),
            CornerOutRight: Lerp(a.CornerOutRight, b.CornerOutRight, t),
            BrowInnerLeft: Lerp(a.BrowInnerLeft, b.BrowInnerLeft, t),
            BrowInnerRight: Lerp(a.BrowInnerRight, b.BrowInnerRight, t));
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
