using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class NeutralCalibratorTests
{
    [Fact]
    public void Calibration_AveragesWeightsAndHemisphereAlignedHeadRotation()
    {
        var calibrator = new NeutralCalibrator();
        calibrator.Begin(1.0);

        Assert.True(calibrator.IsCalibrating);
        Assert.False(calibrator.IsCalibrated);
        Assert.Equal(0f, calibrator.Progress, 5);

        Quaternion baseHead = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.25f));
        Quaternion flippedHead = new(-baseHead.X, -baseHead.Y, -baseHead.Z, -baseHead.W);

        float[] w1 = new float[BlendShapeNames.Count];
        w1[(int)BlendShapeId.JawOpen] = 0.10f;
        w1[(int)BlendShapeId.EyeBlinkLeft] = 0.20f;
        FaceTrackingFrame f1 = FaceTrackingFrame.Create(w1, baseHead, Quaternion.Identity, Quaternion.Identity, 1, TrackingSourceKind.BrowserWebcam);

        float[] w2 = new float[BlendShapeNames.Count];
        w2[(int)BlendShapeId.JawOpen] = 0.30f;
        w2[(int)BlendShapeId.EyeBlinkLeft] = 0.00f;
        FaceTrackingFrame f2 = FaceTrackingFrame.Create(w2, flippedHead, Quaternion.Identity, Quaternion.Identity, 2, TrackingSourceKind.BrowserWebcam);

        calibrator.Sample(f1, 0.5f);
        Assert.True(calibrator.IsCalibrating);
        Assert.Equal(0.5f, calibrator.Progress, 4);

        calibrator.Sample(f2, 0.5f);
        Assert.False(calibrator.IsCalibrating);
        Assert.True(calibrator.IsCalibrated);
        Assert.Equal(1.0f, calibrator.Progress, 4);

        Assert.Equal(0.20f, calibrator.BaselineWeights[(int)BlendShapeId.JawOpen], 4);
        Assert.Equal(0.10f, calibrator.BaselineWeights[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.True(MathF.Abs(Quaternion.Dot(calibrator.BaselineHeadRotation, baseHead)) > 0.9999f);
    }

    [Fact]
    public void Apply_WhenCalibrated_SubtractsBaselineAppliesDeadzoneAndRelativeHead()
    {
        var calibrator = new NeutralCalibrator();
        calibrator.Begin(0.5);

        Quaternion baselineHead = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.3f);
        float[] baselineWeights = new float[BlendShapeNames.Count];
        baselineWeights[(int)BlendShapeId.JawOpen] = 0.2f;
        baselineWeights[(int)BlendShapeId.MouthSmileLeft] = 0.1f;

        FaceTrackingFrame restFrame = FaceTrackingFrame.Create(
            baselineWeights,
            baselineHead,
            Quaternion.Identity,
            Quaternion.Identity,
            100,
            TrackingSourceKind.IFacialMocap);

        calibrator.Sample(restFrame, 0.5f);
        Assert.True(calibrator.IsCalibrated);

        Quaternion deltaHead = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 0.4f);
        Quaternion currentHead = Quaternion.Normalize(baselineHead * deltaHead);

        float[] raw = new float[BlendShapeNames.Count];
        raw[(int)BlendShapeId.JawOpen] = 0.6f; // 0.6 - 0.2 = 0.4, deadzone 0.2 -> (0.4 - 0.2) / 0.8 = 0.25
        raw[(int)BlendShapeId.MouthSmileLeft] = 0.25f; // 0.25 - 0.1 = 0.15 <= 0.2 -> 0.0
        raw[(int)BlendShapeId.EyeBlinkRight] = 0.1f; // below deadzone -> 0.0

        float[] output = new float[BlendShapeNames.Count];
        calibrator.Apply(raw, currentHead, 0.2f, output, out Quaternion calibratedHead);

        Assert.Equal(0.25f, output[(int)BlendShapeId.JawOpen], 4);
        Assert.Equal(0.0f, output[(int)BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(0.0f, output[(int)BlendShapeId.EyeBlinkRight], 4);
        Assert.True(MathF.Abs(Quaternion.Dot(calibratedHead, deltaHead)) > 0.9999f);
    }

    [Fact]
    public void Apply_WhenNotCalibrated_AppliesDeadzoneOnlyAndPassesNormalizedHead()
    {
        var calibrator = new NeutralCalibrator();
        float[] raw = new float[BlendShapeNames.Count];
        raw[(int)BlendShapeId.JawOpen] = 0.5f; // (0.5 - 0.1) / 0.9 = 0.4444...
        raw[(int)BlendShapeId.EyeBlinkLeft] = 0.05f; // <= 0.1 -> 0

        Quaternion unnormalized = new(0f, 2f, 0f, 2f);
        float[] output = new float[BlendShapeNames.Count];
        calibrator.Apply(raw, unnormalized, 0.1f, output, out Quaternion calibratedHead);

        Assert.Equal((0.5f - 0.1f) / 0.9f, output[(int)BlendShapeId.JawOpen], 4);
        Assert.Equal(0.0f, output[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(1.0f, calibratedHead.Length(), 4);
        Assert.True(MathF.Abs(Quaternion.Dot(calibratedHead, Quaternion.Normalize(unnormalized))) > 0.9999f);
    }

    [Fact]
    public void Begin_ClampsDurationAndResetClearsState()
    {
        var calibrator = new NeutralCalibrator();
        calibrator.Begin(0.01); // clamped to 0.1s

        FaceTrackingFrame frame = FaceTrackingFrame.Neutral;
        calibrator.Sample(frame, 0.05f);
        Assert.True(calibrator.IsCalibrating);
        Assert.Equal(0.5f, calibrator.Progress, 4);

        calibrator.Sample(frame, 0.06f);
        Assert.False(calibrator.IsCalibrating);
        Assert.True(calibrator.IsCalibrated);

        calibrator.Reset();
        Assert.False(calibrator.IsCalibrating);
        Assert.False(calibrator.IsCalibrated);
        Assert.Equal(0f, calibrator.Progress, 5);
        Assert.Equal(Quaternion.Identity, calibrator.BaselineHeadRotation);
    }

    [Fact]
    public void Sample_WithZeroCountAtCompletion_DoesNotMarkCalibrated()
    {
        var calibrator = new NeutralCalibrator();
        calibrator.Begin(0.5);
        calibrator.Reset();

        calibrator.Sample(FaceTrackingFrame.Neutral, 1.0f);
        Assert.False(calibrator.IsCalibrated);
        Assert.False(calibrator.IsCalibrating);
    }

    [Fact]
    public void Apply_WithInvalidLength_ThrowsArgumentException()
    {
        var calibrator = new NeutralCalibrator();
        float[] shortArray = new float[10];
        float[] validArray = new float[BlendShapeNames.Count];

        Assert.Throws<ArgumentException>(() => calibrator.Apply(shortArray, Quaternion.Identity, 0f, validArray, out _));
        Assert.Throws<ArgumentException>(() => calibrator.Apply(validArray, Quaternion.Identity, 0f, shortArray, out _));
    }
}
