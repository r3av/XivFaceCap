namespace XivFaceCap.Core.Processing;

/// <summary>
/// Pure .NET port of Google GNM v4.0 OpenXR eye-wink postprocessing
/// (<c>EyeWinkPostprocessor</c> from <c>google/GNM</c>, Apache-2.0 License).
/// Smoothly snaps partially closed winking/blinking eyes to full closure while accounting for lid tightening.
/// </summary>
public static class GnmEyeWinkPostprocessor
{
    public const float DefaultEyeCloseThreshold = 0.80f;
    public const float DefaultEyeStartClosingThreshold = 0.70f;

    public static float ApplyEyeCloseRule(
        float eyeClosed,
        float lidTightener,
        float eyeCloseThreshold = DefaultEyeCloseThreshold,
        float eyeStartClosingThreshold = DefaultEyeStartClosingThreshold)
    {
        float closed = SanitizeUnit(eyeClosed);
        float tight = SanitizeUnit(lidTightener);

        if (!float.IsFinite(eyeCloseThreshold) || !float.IsFinite(eyeStartClosingThreshold) || eyeCloseThreshold <= eyeStartClosingThreshold)
        {
            eyeCloseThreshold = DefaultEyeCloseThreshold;
            eyeStartClosingThreshold = DefaultEyeStartClosingThreshold;
        }

        float eyeWink = MathF.Min(1f, closed + (tight * 0.5f));
        float fullyClosed = Math.Clamp(1f - (tight * 0.5f), 0f, 1f);

        if (eyeWink > eyeCloseThreshold)
        {
            return fullyClosed;
        }

        if (eyeWink > eyeStartClosingThreshold)
        {
            float interpolatingFactor = (eyeWink - eyeStartClosingThreshold) / (eyeCloseThreshold - eyeStartClosingThreshold);
            return Math.Clamp((closed * (1f - interpolatingFactor)) + (fullyClosed * interpolatingFactor), 0f, 1f);
        }

        return closed;
    }

    public static void ApplyToBlendShapes(
        Span<float> weights,
        float eyeCloseThreshold = DefaultEyeCloseThreshold,
        float eyeStartClosingThreshold = DefaultEyeStartClosingThreshold)
    {
        if (weights.Length != Model.BlendShapeNames.Count)
        {
            return;
        }

        int blinkL = (int)Model.BlendShapeId.EyeBlinkLeft;
        int blinkR = (int)Model.BlendShapeId.EyeBlinkRight;
        int squintL = (int)Model.BlendShapeId.EyeSquintLeft;
        int squintR = (int)Model.BlendShapeId.EyeSquintRight;

        weights[blinkL] = ApplyEyeCloseRule(weights[blinkL], weights[squintL], eyeCloseThreshold, eyeStartClosingThreshold);
        weights[blinkR] = ApplyEyeCloseRule(weights[blinkR], weights[squintR], eyeCloseThreshold, eyeStartClosingThreshold);
    }

    private static float SanitizeUnit(float value)
    {
        return float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
    }
}

/// <summary>
/// Pure .NET port of Google GNM v4.0 mid-range selective smoothing
/// (<c>SelectiveSmoothingPostprocessor</c> from <c>google/GNM</c>, Apache-2.0 License).
/// Strongly damps chatter around 0.5 while preserving crisp endpoints near 0.0 and 1.0.
/// </summary>
public sealed class GnmSelectiveSmoothingPostprocessor
{
    public const float DefaultMaxSmoothingFactor = 0.80f;
    public const float DefaultMomentumFactor = 0.75f;

    private bool _initialized;
    private float _previous;

    public float FilterMidRange(float current)
    {
        float curr = float.IsFinite(current) ? Math.Clamp(current, 0f, 1f) : 0f;
        if (!_initialized)
        {
            _previous = curr;
            _initialized = true;
            return curr;
        }

        float term1 = MathF.Abs(0.5f - curr);
        float term2 = MathF.Abs(0.5f - _previous);
        float term3 = DefaultMomentumFactor * MathF.Abs(0.5f - (0.5f * (_previous + curr)));

        float innerMax = MathF.Max(term1, MathF.Max(term2, term3));
        float clamped = Math.Clamp(2f * innerMax, 0f, 1f);
        float weight = (1f - clamped) * (1f - clamped);

        float smoothFactor = weight * DefaultMaxSmoothingFactor;
        float output = (_previous * smoothFactor) + (curr * (1f - smoothFactor));
        _previous = output;
        return output;
    }

    public void Reset()
    {
        _initialized = false;
        _previous = 0f;
    }
}
