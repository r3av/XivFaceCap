using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class OneEuroFilterTests
{
    [Fact]
    public void OneEuroFilter_HandlesFirstSampleNonFiniteAndZeroDeltaSafely()
    {
        var filter = new OneEuroFilter(minCutoff: 1.0f, beta: 0.2f, dCutoff: 1.0f);

        Assert.Equal(0f, filter.Filter(float.NaN, 1f / 60f));
        Assert.Equal(0.4f, filter.Filter(0.4f, 1f / 60f), 5);
        Assert.Equal(0.4f, filter.Filter(float.PositiveInfinity, 1f / 60f), 5);
        Assert.Equal(0.4f, filter.Filter(0.9f, 0f), 5);
        Assert.Equal(0.4f, filter.Filter(0.9f, -0.5f), 5);
        Assert.Equal(0.4f, filter.Filter(0.9f, float.NaN), 5);

        filter.Reset();
        Assert.Equal(0.8f, filter.Filter(0.8f, 1f / 60f), 5);
    }

    [Fact]
    public void OneEuroFilter_DampsHighFrequencyJitterWhileTrackingStepChanges()
    {
        var filter = new OneEuroFilter(minCutoff: 0.8f, beta: 0.3f, dCutoff: 1.0f);
        const float dt = 1f / 60f;
        const float center = 0.5f;

        float maxDeviation = 0f;
        for (int i = 0; i < 60; i++)
        {
            float noisy = center + (i % 2 == 0 ? 0.05f : -0.05f);
            float filtered = filter.Filter(noisy, dt);
            if (i >= 10)
            {
                maxDeviation = MathF.Max(maxDeviation, MathF.Abs(filtered - center));
            }
        }

        Assert.True(maxDeviation < 0.025f, $"Expected jitter amplitude to be damped below 0.025, got {maxDeviation}.");

        float afterStep = 0f;
        for (int i = 0; i < 15; i++)
        {
            afterStep = filter.Filter(1.0f, dt);
        }

        Assert.True(afterStep > 0.85f, $"Expected fast response to step change, got {afterStep}.");
    }

    [Fact]
    public void FaceSignalFilter_ZeroSmoothing_BypassesCleanlyAndNormalizesQuaternions()
    {
        var signalFilter = new FaceSignalFilter();
        float[] input = new float[BlendShapeNames.Count];
        input[(int)BlendShapeId.JawOpen] = 0.72f;
        input[(int)BlendShapeId.TongueOut] = 1.5f;
        float[] output = new float[BlendShapeNames.Count];

        Quaternion rawHead = new(0f, 3f, 0f, 4f);
        signalFilter.Filter(
            input,
            rawHead,
            new Quaternion(0f, 0f, 0f, 0f),
            new Quaternion(float.NaN, 0f, 0f, 1f),
            smoothing: 0f,
            deltaSeconds: 1f / 60f,
            output,
            out Quaternion outHead,
            out Quaternion outEyeL,
            out Quaternion outEyeR);

        Assert.Equal(0.72f, output[(int)BlendShapeId.JawOpen], 5);
        Assert.Equal(1.0f, output[(int)BlendShapeId.TongueOut], 5);
        Assert.Equal(1.0f, outHead.Length(), 4);
        Assert.True(MathF.Abs(Quaternion.Dot(outHead, Quaternion.Normalize(rawHead))) > 0.9999f);
        Assert.Equal(Quaternion.Identity, outEyeL);
        Assert.Equal(Quaternion.Identity, outEyeR);
    }

    [Fact]
    public void FaceSignalFilter_HandlesAntipodalQuaternionSignFlipSmoothly()
    {
        var signalFilter = new FaceSignalFilter();
        float[] input = new float[BlendShapeNames.Count];
        float[] output = new float[BlendShapeNames.Count];

        Quaternion q = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.4f));
        Quaternion flipped = new(-q.X, -q.Y, -q.Z, -q.W);

        signalFilter.Filter(input, q, Quaternion.Identity, Quaternion.Identity, 0.8f, 1f / 60f, output, out Quaternion out1, out _, out _);
        signalFilter.Filter(input, flipped, Quaternion.Identity, Quaternion.Identity, 0.8f, 1f / 60f, output, out Quaternion out2, out _, out _);

        Assert.Equal(1.0f, out1.Length(), 4);
        Assert.Equal(1.0f, out2.Length(), 4);
        Assert.True(MathF.Abs(Quaternion.Dot(out1, out2)) > 0.9999f);
    }

    [Fact]
    public void FaceSignalFilter_HigherSmoothingProducesStrongerLagOnStep()
    {
        var lowSmooth = new FaceSignalFilter();
        var highSmooth = new FaceSignalFilter();

        float[] zero = new float[BlendShapeNames.Count];
        float[] one = new float[BlendShapeNames.Count];
        one[(int)BlendShapeId.EyeBlinkLeft] = 1.0f;

        float[] outLow = new float[BlendShapeNames.Count];
        float[] outHigh = new float[BlendShapeNames.Count];

        lowSmooth.Filter(zero, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 0.1f, 1f / 60f, outLow, out _, out _, out _);
        highSmooth.Filter(zero, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 1.0f, 1f / 60f, outHigh, out _, out _, out _);

        lowSmooth.Filter(one, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 0.1f, 1f / 60f, outLow, out _, out _, out _);
        highSmooth.Filter(one, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 1.0f, 1f / 60f, outHigh, out _, out _, out _);

        Assert.True(outLow[(int)BlendShapeId.EyeBlinkLeft] > outHigh[(int)BlendShapeId.EyeBlinkLeft]);
    }
}
