using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class GnmSignalPostprocessorTests
{
    [Fact]
    public void EyeWinkPostprocessor_MatchesGoogleGnmThresholds()
    {
        // Below 0.70 start threshold: unchanged.
        Assert.Equal(0.50f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.50f, 0.0f), 4);
        Assert.Equal(0.60f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.60f, 0.10f), 4);

        // Inside 0.70..0.80 ramp: blends smoothly toward full close (1 - 0.5 * tight).
        float ramped = GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.75f, 0.0f);
        Assert.InRange(ramped, 0.85f, 0.90f);

        // Above 0.80: snaps cleanly to 1 - 0.5 * tight.
        Assert.Equal(1.0f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.85f, 0.0f), 4);
        Assert.Equal(0.80f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.70f, 0.40f), 4);

        // Non-finite and out-of-range inputs are sanitized safely.
        Assert.Equal(0.0f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(float.NaN, 0.0f), 4);
        Assert.Equal(1.0f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(1.5f, float.NaN), 4);
        // Invalid thresholds fall back to defaults (0.80 / 0.70), so 0.85 snaps to 1.0.
        Assert.Equal(1.0f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.85f, 0.0f, 0.5f, 0.9f), 4);
        Assert.Equal(0.50f, GnmEyeWinkPostprocessor.ApplyEyeCloseRule(0.50f, 0.0f, 0.5f, 0.9f), 4);

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.EyeBlinkLeft] = 0.85f;
        weights[(int)BlendShapeId.EyeSquintLeft] = 0.2f;
        weights[(int)BlendShapeId.EyeBlinkRight] = 0.30f;
        GnmEyeWinkPostprocessor.ApplyToBlendShapes(weights);
        Assert.Equal(0.90f, weights[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.30f, weights[(int)BlendShapeId.EyeBlinkRight], 4);
    }

    [Fact]
    public void SelectiveSmoothingPostprocessor_DampsMidRangeMoreThanEndpoints()
    {
        var mid = new GnmSelectiveSmoothingPostprocessor();
        Assert.Equal(0.50f, mid.FilterMidRange(0.50f), 4);
        float midStep = mid.FilterMidRange(0.60f);
        // High smoothing around 0.5 moves much less than raw +0.10 jump.
        Assert.True(midStep - 0.50f < 0.05f, $"Expected strong mid-range smoothing, got {midStep}.");

        var edge = new GnmSelectiveSmoothingPostprocessor();
        Assert.Equal(0.0f, edge.FilterMidRange(0.0f), 4);
        float edgeStep = edge.FilterMidRange(0.10f);
        // Near 0.0 endpoint, smoothing factor is very small so response stays crisp.
        Assert.True(edgeStep > 0.08f, $"Expected crisp endpoint response near 0, got {edgeStep}.");

        edge.Reset();
        Assert.Equal(0.95f, edge.FilterMidRange(0.95f), 4);
        Assert.Equal(0.0f, edge.FilterMidRange(float.NaN), 4);
    }
}
