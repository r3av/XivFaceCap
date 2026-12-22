using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class SideFaceSymmetryFilterTests
{
    [Fact]
    public void Apply_BelowThresholdOrDisabled_IsNoOp()
    {
        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.2f;
        weights[(int)BlendShapeId.MouthSmileRight] = 0.8f;

        Assert.Equal(0f, SideFaceSymmetryFilter.Apply(weights, 25f, enabled: true, yawThresholdDegrees: 25f));
        Assert.Equal(0.2f, weights[(int)BlendShapeId.MouthSmileLeft], 5);
        Assert.Equal(0.8f, weights[(int)BlendShapeId.MouthSmileRight], 5);

        Assert.Equal(0f, SideFaceSymmetryFilter.Apply(weights, 45f, enabled: false, yawThresholdDegrees: 25f));
        Assert.Equal(0.2f, weights[(int)BlendShapeId.MouthSmileLeft], 5);
        Assert.Equal(0.8f, weights[(int)BlendShapeId.MouthSmileRight], 5);
    }

    [Fact]
    public void Apply_PositiveYaw_MirrorsRightNearSideToLeftFarSide()
    {
        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.1f;
        weights[(int)BlendShapeId.MouthSmileRight] = 0.9f;
        weights[(int)BlendShapeId.BrowOuterUpLeft] = 0.0f;
        weights[(int)BlendShapeId.BrowOuterUpRight] = 0.6f;

        // Full ramp: threshold 25 + 15 = 40 deg.
        float t = SideFaceSymmetryFilter.Apply(weights, 45f, enabled: true, yawThresholdDegrees: 25f);
        Assert.Equal(1.0f, t, 5);
        Assert.Equal(0.9f, weights[(int)BlendShapeId.MouthSmileLeft], 5);
        Assert.Equal(0.9f, weights[(int)BlendShapeId.MouthSmileRight], 5);
        Assert.Equal(0.6f, weights[(int)BlendShapeId.BrowOuterUpLeft], 5);
    }

    [Fact]
    public void Apply_NegativeYaw_MirrorsLeftNearSideToRightFarSideWithSmoothRamp()
    {
        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.8f;
        weights[(int)BlendShapeId.MouthSmileRight] = 0.0f;

        // Halfway through ramp: 25 + 7.5 = 32.5 -> u = 0.5, smoothstep(0.5) = 0.5.
        float t = SideFaceSymmetryFilter.Apply(weights, -32.5f, enabled: true, yawThresholdDegrees: 25f);
        Assert.Equal(0.5f, t, 5);
        Assert.Equal(0.8f, weights[(int)BlendShapeId.MouthSmileLeft], 5);
        Assert.Equal(0.4f, weights[(int)BlendShapeId.MouthSmileRight], 5);
    }
}
