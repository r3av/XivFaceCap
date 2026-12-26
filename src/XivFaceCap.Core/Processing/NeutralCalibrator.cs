using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Captures a resting neutral baseline for the 52 blendshape weights and head orientation,
/// then subtracts that baseline and applies a configurable deadzone.
/// </summary>
public sealed class NeutralCalibrator
{
    private const double DefaultDurationSeconds = 1.5;
    private const double MinDurationSeconds = 0.1;
    private const double MaxDurationSeconds = 10.0;

    private readonly float[] _baselineWeights = new float[BlendShapeNames.Count];
    private readonly double[] _weightSums = new double[BlendShapeNames.Count];

    private double _headSumX;
    private double _headSumY;
    private double _headSumZ;
    private double _headSumW;
    private Quaternion _referenceHead = Quaternion.Identity;
    private bool _hasReferenceHead;
    private int _sampleCount;
    private double _durationSeconds = DefaultDurationSeconds;
    private double _elapsedSeconds;

    public bool IsCalibrating { get; private set; }

    public bool IsCalibrated { get; private set; }

    public float Progress { get; private set; }

    public ReadOnlySpan<float> BaselineWeights => _baselineWeights;

    public Quaternion BaselineHeadRotation { get; private set; } = Quaternion.Identity;

    public void Begin(double durationSeconds = DefaultDurationSeconds)
    {
        _durationSeconds = double.IsFinite(durationSeconds)
            ? Math.Clamp(durationSeconds, MinDurationSeconds, MaxDurationSeconds)
            : DefaultDurationSeconds;

        ClearAccumulators();
        IsCalibrating = true;
        Progress = 0f;
    }

    public void Sample(FaceTrackingFrame raw, float deltaSeconds)
    {
        ArgumentNullException.ThrowIfNull(raw);

        if (!IsCalibrating)
        {
            return;
        }

        ReadOnlySpan<float> weights = raw.Weights;
        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            float value = weights[i];
            _weightSums[i] += float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
        }

        Quaternion head = QuaternionMath.Sanitize(raw.HeadRotation);
        if (!_hasReferenceHead)
        {
            _referenceHead = QuaternionMath.NormalizeHemisphere(head);
            _hasReferenceHead = true;
        }

        if (Quaternion.Dot(head, _referenceHead) < 0f)
        {
            head = new Quaternion(-head.X, -head.Y, -head.Z, -head.W);
        }

        _headSumX += head.X;
        _headSumY += head.Y;
        _headSumZ += head.Z;
        _headSumW += head.W;
        _sampleCount++;

        if (float.IsFinite(deltaSeconds) && deltaSeconds > 0f)
        {
            _elapsedSeconds += deltaSeconds;
        }

        Progress = (float)Math.Clamp(_elapsedSeconds / _durationSeconds, 0.0, 1.0);

        if (_elapsedSeconds >= _durationSeconds)
        {
            FinalizeCalibration();
        }
    }

    public void Apply(
        ReadOnlySpan<float> rawWeights,
        Quaternion rawHeadRotation,
        float deadzone,
        Span<float> outputWeights,
        out Quaternion calibratedHeadRotation)
    {
        if (rawWeights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {rawWeights.Length}.", nameof(rawWeights));
        }

        if (outputWeights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} output weights, got {outputWeights.Length}.", nameof(outputWeights));
        }

        float safeDeadzone = float.IsFinite(deadzone) ? Math.Clamp(deadzone, 0f, 1f) : 0f;
        Quaternion safeRawHead = QuaternionMath.Sanitize(rawHeadRotation);

        if (IsCalibrated)
        {
            for (int i = 0; i < BlendShapeNames.Count; i++)
            {
                float rawValue = float.IsFinite(rawWeights[i]) ? Math.Clamp(rawWeights[i], 0f, 1f) : 0f;
                float adjusted = rawValue - _baselineWeights[i];
                outputWeights[i] = ApplyDeadzone(adjusted, safeDeadzone);
            }

            calibratedHeadRotation = QuaternionMath.Sanitize(Quaternion.Inverse(BaselineHeadRotation) * safeRawHead);
        }
        else
        {
            for (int i = 0; i < BlendShapeNames.Count; i++)
            {
                float rawValue = float.IsFinite(rawWeights[i]) ? Math.Clamp(rawWeights[i], 0f, 1f) : 0f;
                outputWeights[i] = ApplyDeadzone(rawValue, safeDeadzone);
            }

            calibratedHeadRotation = safeRawHead;
        }
    }

    public void Reset()
    {
        Array.Clear(_baselineWeights);
        ClearAccumulators();
        BaselineHeadRotation = Quaternion.Identity;
        IsCalibrating = false;
        IsCalibrated = false;
        Progress = 0f;
    }

    private void ClearAccumulators()
    {
        Array.Clear(_weightSums);
        _headSumX = 0.0;
        _headSumY = 0.0;
        _headSumZ = 0.0;
        _headSumW = 0.0;
        _referenceHead = Quaternion.Identity;
        _hasReferenceHead = false;
        _sampleCount = 0;
        _elapsedSeconds = 0.0;
    }

    private void FinalizeCalibration()
    {
        if (_sampleCount > 0)
        {
            double invCount = 1.0 / _sampleCount;
            for (int i = 0; i < BlendShapeNames.Count; i++)
            {
                float mean = (float)(_weightSums[i] * invCount);
                _baselineWeights[i] = float.IsFinite(mean) ? Math.Clamp(mean, 0f, 1f) : 0f;
            }

            Quaternion meanHead = new(
                (float)(_headSumX * invCount),
                (float)(_headSumY * invCount),
                (float)(_headSumZ * invCount),
                (float)(_headSumW * invCount));

            BaselineHeadRotation = QuaternionMath.NormalizeHemisphere(meanHead);
            IsCalibrated = true;
        }

        IsCalibrating = false;
        Progress = 1f;
    }

    private static float ApplyDeadzone(float value, float deadzone)
    {
        if (value <= deadzone || deadzone >= 1f)
        {
            return 0f;
        }

        return Math.Clamp((value - deadzone) / (1f - deadzone), 0f, 1f);
    }
}
