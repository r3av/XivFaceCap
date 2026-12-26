using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Adaptive scalar low-pass filter implementing the Casiez et al. One Euro Filter algorithm.
/// </summary>
public sealed class OneEuroFilter
{
    private const float MinCutoffFloor = 1e-4f;

    private bool _hasValue;
    private float _prevValue;
    private float _prevFilteredValue;
    private float _prevDerivative;

    public OneEuroFilter(float minCutoff = 1.0f, float beta = 0.5f, float dCutoff = 1.0f)
    {
        MinCutoff = minCutoff;
        Beta = beta;
        DCutoff = dCutoff;
    }

    public float MinCutoff { get; set; }

    public float Beta { get; set; }

    public float DCutoff { get; set; }

    public float Filter(float value, float deltaSeconds, bool isNewSample = true, float derivativeDeltaSeconds = -1f)
    {
        if (!float.IsFinite(value))
        {
            return _hasValue ? _prevFilteredValue : 0f;
        }

        if (!_hasValue)
        {
            Seed(value);
            return value;
        }

        if (!float.IsFinite(deltaSeconds) || deltaSeconds <= 0f)
        {
            return _prevFilteredValue;
        }

        if (isNewSample)
        {
            float dDelta = float.IsFinite(derivativeDeltaSeconds) && derivativeDeltaSeconds > 0f
                ? derivativeDeltaSeconds
                : deltaSeconds;
            float rawDerivative = (value - _prevValue) / dDelta;
            float derivative = float.IsFinite(rawDerivative) ? rawDerivative : 0f;
            _prevValue = value;

            float safeDCutoff = SanitizeCutoff(DCutoff, 1.0f);
            float alphaD = ComputeAlpha(safeDCutoff, dDelta);
            float filteredDerivative = (alphaD * derivative) + ((1f - alphaD) * _prevDerivative);
            _prevDerivative = float.IsFinite(filteredDerivative) ? filteredDerivative : 0f;
        }

        float safeMinCutoff = SanitizeCutoff(MinCutoff, 1.0f);
        float safeBeta = float.IsFinite(Beta) && Beta > 0f ? Beta : 0f;
        float cutoff = safeMinCutoff + (safeBeta * MathF.Abs(_prevDerivative));
        float alpha = ComputeAlpha(cutoff, deltaSeconds);

        float filtered = (alpha * value) + ((1f - alpha) * _prevFilteredValue);
        _prevFilteredValue = float.IsFinite(filtered) ? filtered : value;
        return _prevFilteredValue;
    }

    public void Reset()
    {
        _hasValue = false;
        _prevValue = 0f;
        _prevFilteredValue = 0f;
        _prevDerivative = 0f;
    }

    internal void Seed(float value)
    {
        float safeValue = float.IsFinite(value) ? value : 0f;
        _hasValue = true;
        _prevValue = safeValue;
        _prevFilteredValue = safeValue;
        _prevDerivative = 0f;
    }

    private static float SanitizeCutoff(float cutoff, float fallback)
    {
        if (!float.IsFinite(cutoff) || cutoff <= 0f)
        {
            return fallback;
        }

        return MathF.Max(cutoff, MinCutoffFloor);
    }

    private static float ComputeAlpha(float cutoffHz, float deltaSeconds)
    {
        if (!float.IsFinite(cutoffHz) || cutoffHz <= 0f)
        {
            return 1f;
        }

        float tau = 1f / (2f * MathF.PI * cutoffHz);
        float ratio = tau / deltaSeconds;
        if (!float.IsFinite(ratio) || ratio < 0f)
        {
            return ratio < 0f ? 1f : 0f;
        }

        return 1f / (1f + ratio);
    }
}

/// <summary>
/// Bundles 52 scalar One Euro filters for blendshape weights and 3 hemisphere-consistent
/// quaternion filters for head and eye orientations.
/// </summary>
public sealed class FaceSignalFilter
{
    private const float MaxMinCutoff = 6.0f;
    private const float MinMinCutoff = 0.5f;
    private const float SpeechMinCutoffMultiplier = 2.0f;
    private const float SpeechMinCutoffFloor = 1.8f;
    private const float MaxBeta = 1.5f;
    private const float MinBeta = 0.05f;
    private const float SpeechBetaMultiplier = 2.5f;
    private const float DefaultDCutoff = 1.0f;
    private const float QuaternionEpsilonSquared = 1e-12f;

    private readonly OneEuroFilter[] _weightFilters;
    private readonly QuaternionOneEuroFilter _headFilter = new();
    private readonly QuaternionOneEuroFilter _leftEyeFilter = new();
    private readonly QuaternionOneEuroFilter _rightEyeFilter = new();

    public FaceSignalFilter()
    {
        _weightFilters = new OneEuroFilter[BlendShapeNames.Count];
        for (int i = 0; i < _weightFilters.Length; i++)
        {
            _weightFilters[i] = new OneEuroFilter(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        }
    }

    public void Filter(
        ReadOnlySpan<float> inputWeights,
        Quaternion head,
        Quaternion eyeL,
        Quaternion eyeR,
        float smoothing,
        float deltaSeconds,
        Span<float> outputWeights,
        out Quaternion outHead,
        out Quaternion outEyeL,
        out Quaternion outEyeR,
        bool isNewSample = true,
        float derivativeDeltaSeconds = -1f)
    {
        if (inputWeights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} input weights, got {inputWeights.Length}.", nameof(inputWeights));
        }

        if (outputWeights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} output weights, got {outputWeights.Length}.", nameof(outputWeights));
        }

        float safeSmoothing = float.IsFinite(smoothing) ? Math.Clamp(smoothing, 0f, 1f) : 0f;
        if (safeSmoothing <= 0f)
        {
            for (int i = 0; i < BlendShapeNames.Count; i++)
            {
                float value = float.IsFinite(inputWeights[i]) ? Math.Clamp(inputWeights[i], 0f, 1f) : 0f;
                outputWeights[i] = value;
                _weightFilters[i].Seed(value);
            }

            outHead = _headFilter.Bypass(head);
            outEyeL = _leftEyeFilter.Bypass(eyeL);
            outEyeR = _rightEyeFilter.Bypass(eyeR);
            return;
        }

        float minCutoff = MaxMinCutoff * MathF.Pow(MinMinCutoff / MaxMinCutoff, safeSmoothing);
        float beta = MaxBeta * MathF.Pow(MinBeta / MaxBeta, safeSmoothing);
        float speechMinCutoff = MathF.Max(minCutoff * SpeechMinCutoffMultiplier, SpeechMinCutoffFloor);
        float speechBeta = beta * SpeechBetaMultiplier;

        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            OneEuroFilter filter = _weightFilters[i];
            if (IsFastSpeechOrBlinkChannel(i))
            {
                filter.MinCutoff = speechMinCutoff;
                filter.Beta = speechBeta;
            }
            else
            {
                filter.MinCutoff = minCutoff;
                filter.Beta = beta;
            }

            filter.DCutoff = DefaultDCutoff;

            float input = float.IsFinite(inputWeights[i]) ? Math.Clamp(inputWeights[i], 0f, 1f) : 0f;
            float filtered = filter.Filter(input, deltaSeconds, isNewSample, derivativeDeltaSeconds);
            outputWeights[i] = float.IsFinite(filtered) ? Math.Clamp(filtered, 0f, 1f) : 0f;
        }

        outHead = _headFilter.Filter(head, minCutoff, beta, DefaultDCutoff, deltaSeconds, isNewSample, derivativeDeltaSeconds);
        outEyeL = _leftEyeFilter.Filter(eyeL, minCutoff, beta, DefaultDCutoff, deltaSeconds, isNewSample, derivativeDeltaSeconds);
        outEyeR = _rightEyeFilter.Filter(eyeR, minCutoff, beta, DefaultDCutoff, deltaSeconds, isNewSample, derivativeDeltaSeconds);
    }

    private static bool IsFastSpeechOrBlinkChannel(int index)
    {
        return (BlendShapeId)index switch
        {
            BlendShapeId.EyeBlinkLeft
            or BlendShapeId.EyeBlinkRight
            or BlendShapeId.JawForward
            or BlendShapeId.JawLeft
            or BlendShapeId.JawOpen
            or BlendShapeId.JawRight
            or BlendShapeId.MouthClose
            or BlendShapeId.MouthDimpleLeft
            or BlendShapeId.MouthDimpleRight
            or BlendShapeId.MouthFrownLeft
            or BlendShapeId.MouthFrownRight
            or BlendShapeId.MouthFunnel
            or BlendShapeId.MouthLeft
            or BlendShapeId.MouthLowerDownLeft
            or BlendShapeId.MouthLowerDownRight
            or BlendShapeId.MouthPressLeft
            or BlendShapeId.MouthPressRight
            or BlendShapeId.MouthPucker
            or BlendShapeId.MouthRight
            or BlendShapeId.MouthRollLower
            or BlendShapeId.MouthRollUpper
            or BlendShapeId.MouthShrugLower
            or BlendShapeId.MouthShrugUpper
            or BlendShapeId.MouthSmileLeft
            or BlendShapeId.MouthSmileRight
            or BlendShapeId.MouthStretchLeft
            or BlendShapeId.MouthStretchRight
            or BlendShapeId.MouthUpperUpLeft
            or BlendShapeId.MouthUpperUpRight => true,
            _ => false,
        };
    }

    public void Reset()
    {
        for (int i = 0; i < _weightFilters.Length; i++)
        {
            _weightFilters[i].Reset();
        }

        _headFilter.Reset();
        _leftEyeFilter.Reset();
        _rightEyeFilter.Reset();
    }

    private sealed class QuaternionOneEuroFilter
    {
        private readonly OneEuroFilter _x = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _y = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _z = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _w = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);

        private bool _hasPrev;
        private Quaternion _prev = Quaternion.Identity;

        public Quaternion Bypass(Quaternion value)
        {
            Quaternion q = SanitizeQuaternion(value);
            _x.Seed(q.X);
            _y.Seed(q.Y);
            _z.Seed(q.Z);
            _w.Seed(q.W);
            _prev = q;
            _hasPrev = true;
            return q;
        }

        public Quaternion Filter(Quaternion value, float minCutoff, float beta, float dCutoff, float deltaSeconds, bool isNewSample = true, float derivativeDeltaSeconds = -1f)
        {
            Quaternion q = SanitizeQuaternion(value);
            if (_hasPrev && Quaternion.Dot(q, _prev) < 0f)
            {
                q = new Quaternion(-q.X, -q.Y, -q.Z, -q.W);
            }

            SetParameters(_x, minCutoff, beta, dCutoff);
            SetParameters(_y, minCutoff, beta, dCutoff);
            SetParameters(_z, minCutoff, beta, dCutoff);
            SetParameters(_w, minCutoff, beta, dCutoff);

            Quaternion filtered = new(
                _x.Filter(q.X, deltaSeconds, isNewSample, derivativeDeltaSeconds),
                _y.Filter(q.Y, deltaSeconds, isNewSample, derivativeDeltaSeconds),
                _z.Filter(q.Z, deltaSeconds, isNewSample, derivativeDeltaSeconds),
                _w.Filter(q.W, deltaSeconds, isNewSample, derivativeDeltaSeconds));

            Quaternion result = SanitizeQuaternion(filtered, _hasPrev ? _prev : Quaternion.Identity);
            _prev = result;
            _hasPrev = true;
            return result;
        }

        public void Reset()
        {
            _x.Reset();
            _y.Reset();
            _z.Reset();
            _w.Reset();
            _hasPrev = false;
            _prev = Quaternion.Identity;
        }

        private static void SetParameters(OneEuroFilter filter, float minCutoff, float beta, float dCutoff)
        {
            filter.MinCutoff = minCutoff;
            filter.Beta = beta;
            filter.DCutoff = dCutoff;
        }

        private static Quaternion SanitizeQuaternion(Quaternion q)
        {
            return SanitizeQuaternion(q, Quaternion.Identity);
        }

        private static Quaternion SanitizeQuaternion(Quaternion q, Quaternion fallback)
        {
            if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
            {
                return fallback;
            }

            float lengthSquared = q.LengthSquared();
            if (lengthSquared < QuaternionEpsilonSquared || !float.IsFinite(lengthSquared))
            {
                return fallback;
            }

            return Quaternion.Normalize(q);
        }
    }
}

/// <summary>
/// Applies adaptive One Euro smoothing to Posegraph geometric measurements and only the
/// subset of canonical 729 landmarks used by follow bones, measurement, iris gaze, and mirroring.
/// </summary>
public sealed class LandmarkDisplacementFilter
{
    private const float MaxMinCutoff = 6.0f;
    private const float MinMinCutoff = 0.5f;
    private const float MaxBeta = 1.5f;
    private const float MinBeta = 0.05f;
    private const float DefaultDCutoff = 1.0f;

    private const float SpeechMaxMinCutoff = 12.0f;
    private const float SpeechMinMinCutoff = 1.8f;
    private const float SpeechMaxBeta = 3.5f;
    private const float SpeechMinBeta = 0.25f;
    private const float SpeechDCutoff = 2.0f;

    private readonly OneEuroFilter _eyeOpenLeft = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
    private readonly OneEuroFilter _eyeOpenRight = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
    private readonly OneEuroFilter _lowerLidLeft = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
    private readonly OneEuroFilter _lowerLidRight = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
    private readonly OneEuroFilter _jawOpen = new(SpeechMaxMinCutoff, SpeechMaxBeta, SpeechDCutoff);
    private readonly OneEuroFilter _lipsApart = new(SpeechMaxMinCutoff, SpeechMaxBeta, SpeechDCutoff);

    private readonly OneEuroFilter[] _trackedX;
    private readonly OneEuroFilter[] _trackedY;
    private readonly bool[] _trackedIsSpeech;

    public LandmarkDisplacementFilter()
    {
        ReadOnlySpan<int> tracked = CanonicalFaceData.TrackedLandmarkIndices;
        int count = tracked.Length;
        _trackedX = new OneEuroFilter[count];
        _trackedY = new OneEuroFilter[count];
        _trackedIsSpeech = new bool[count];
        for (int i = 0; i < count; i++)
        {
            bool isSpeech = CanonicalFaceData.IsSpeechLandmark(tracked[i]);
            _trackedIsSpeech[i] = isSpeech;
            float mc = isSpeech ? SpeechMaxMinCutoff : MaxMinCutoff;
            float beta = isSpeech ? SpeechMaxBeta : MaxBeta;
            float dc = isSpeech ? SpeechDCutoff : DefaultDCutoff;
            _trackedX[i] = new OneEuroFilter(mc, beta, dc);
            _trackedY[i] = new OneEuroFilter(mc, beta, dc);
        }
    }

    public void Filter(
        in FaceMeasurements inputMeasures,
        ReadOnlySpan<Vector3> inputDisplacements,
        float smoothing,
        float deltaSeconds,
        out FaceMeasurements outputMeasures,
        Span<Vector3> outputDisplacements)
    {
        ReadOnlySpan<int> tracked = CanonicalFaceData.TrackedLandmarkIndices;
        float safeSmoothing = float.IsFinite(smoothing) ? Math.Clamp(smoothing, 0f, 1f) : 0f;

        if (safeSmoothing <= 0f)
        {
            _eyeOpenLeft.Seed(inputMeasures.EyeOpenLeft);
            _eyeOpenRight.Seed(inputMeasures.EyeOpenRight);
            _lowerLidLeft.Seed(inputMeasures.LowerLidLeft);
            _lowerLidRight.Seed(inputMeasures.LowerLidRight);
            _jawOpen.Seed(inputMeasures.JawOpen);
            _lipsApart.Seed(inputMeasures.LipsApart);
            outputMeasures = inputMeasures;

            inputDisplacements[..CanonicalFaceData.VertexCount].CopyTo(outputDisplacements);
            for (int i = 0; i < tracked.Length; i++)
            {
                Vector3 d = inputDisplacements[tracked[i]];
                _trackedX[i].Seed(d.X);
                _trackedY[i].Seed(d.Y);
            }

            return;
        }

        float minCutoff = MaxMinCutoff * MathF.Pow(MinMinCutoff / MaxMinCutoff, safeSmoothing);
        float beta = MaxBeta * MathF.Pow(MinBeta / MaxBeta, safeSmoothing);
        float speechMinCutoff = SpeechMaxMinCutoff * MathF.Pow(SpeechMinMinCutoff / SpeechMaxMinCutoff, safeSmoothing);
        float speechBeta = SpeechMaxBeta * MathF.Pow(SpeechMinBeta / SpeechMaxBeta, safeSmoothing);

        Configure(_eyeOpenLeft, minCutoff, beta);
        Configure(_eyeOpenRight, minCutoff, beta);
        Configure(_lowerLidLeft, minCutoff, beta);
        Configure(_lowerLidRight, minCutoff, beta);
        Configure(_jawOpen, speechMinCutoff, speechBeta, SpeechDCutoff);
        Configure(_lipsApart, speechMinCutoff, speechBeta, SpeechDCutoff);

        outputMeasures = inputMeasures with
        {
            EyeOpenLeft = _eyeOpenLeft.Filter(inputMeasures.EyeOpenLeft, deltaSeconds),
            EyeOpenRight = _eyeOpenRight.Filter(inputMeasures.EyeOpenRight, deltaSeconds),
            LowerLidLeft = _lowerLidLeft.Filter(inputMeasures.LowerLidLeft, deltaSeconds),
            LowerLidRight = _lowerLidRight.Filter(inputMeasures.LowerLidRight, deltaSeconds),
            JawOpen = _jawOpen.Filter(inputMeasures.JawOpen, deltaSeconds),
            LipsApart = _lipsApart.Filter(inputMeasures.LipsApart, deltaSeconds),
        };

        inputDisplacements[..CanonicalFaceData.VertexCount].CopyTo(outputDisplacements);
        for (int i = 0; i < tracked.Length; i++)
        {
            int vid = tracked[i];
            Vector3 d = inputDisplacements[vid];
            if (_trackedIsSpeech[i])
            {
                Configure(_trackedX[i], speechMinCutoff, speechBeta, SpeechDCutoff);
                Configure(_trackedY[i], speechMinCutoff, speechBeta, SpeechDCutoff);
            }
            else
            {
                Configure(_trackedX[i], minCutoff, beta);
                Configure(_trackedY[i], minCutoff, beta);
            }

            outputDisplacements[vid] = new Vector3(
                _trackedX[i].Filter(d.X, deltaSeconds),
                _trackedY[i].Filter(d.Y, deltaSeconds),
                d.Z);
        }
    }

    public void Reset()
    {
        _eyeOpenLeft.Reset();
        _eyeOpenRight.Reset();
        _lowerLidLeft.Reset();
        _lowerLidRight.Reset();
        _jawOpen.Reset();
        _lipsApart.Reset();

        for (int i = 0; i < _trackedX.Length; i++)
        {
            _trackedX[i].Reset();
            _trackedY[i].Reset();
        }
    }

    private static void Configure(OneEuroFilter filter, float minCutoff, float beta, float dCutoff = DefaultDCutoff)
    {
        filter.MinCutoff = minCutoff;
        filter.Beta = beta;
        filter.DCutoff = dCutoff;
    }
}
