using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class TrackingPipelineTests
{
    [Fact]
    public void Process_AppliesMacroSlidersAndReportsInOutIndicators()
    {
        var profile = new RigPoseProfile
        {
            Id = "pipeline_test",
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry { BoneName = "j_f_ago", Translation = [0f, -0.02f, 0f] },
                ],
            },
        };

        var settings = new MacroSettings(
            MouthOpenThreshold: 0.2f,
            EyeBlinkOffset: 0.1f,
            SmileBrowSensitivity: 1.5f,
            Smoothing: 0.0f,
            HeadBodyFollow: 0.5f,
            BlinkLinkMode: BlinkLinkMode.Off,
            NeutralDeadzone: 0.0f);

        var pipeline = new TrackingPipeline(profile, settings);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.6f; // (0.6 - 0.2) / 0.8 = 0.5
        weights[(int)BlendShapeId.EyeBlinkLeft] = 0.4f; // + 0.1 = 0.5
        weights[(int)BlendShapeId.EyeBlinkRight] = 0.1f; // + 0.1 = 0.2
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.5f; // * 1.5 = 0.75

        Quaternion head = Quaternion.CreateFromAxisAngle(Vector3.UnitY, MathF.PI * 0.25f); // 45 deg -> follow 0.5 -> 22.5 deg
        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(weights, head, Quaternion.Identity, Quaternion.Identity, now, TrackingSourceKind.BrowserWebcam);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);

        Assert.False(result.IsTrackingLost);
        Assert.Equal(0.6f, result.MouthOpenIn, 4);
        Assert.Equal(0.5f, result.MouthOpenOut, 4);
        Assert.Equal(0.5f, result.ConditionedFrame[BlendShapeId.JawOpen], 4);

        Assert.Equal(0.4f, result.EyeBlinkIn, 4);
        Assert.Equal(0.5f, result.EyeBlinkOut, 4);
        Assert.Equal(0.5f, result.ConditionedFrame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.2f, result.ConditionedFrame[BlendShapeId.EyeBlinkRight], 4);

        Assert.Equal(0.5f, result.SmileBrowIn, 4);
        Assert.Equal(0.75f, result.SmileBrowOut, 4);
        Assert.Equal(0.75f, result.ConditionedFrame[BlendShapeId.MouthSmileLeft], 4);

        Assert.Equal(0.5f, result.HeadFollowIn, 3);
        Assert.Equal(0.25f, result.HeadFollowOut, 3);
        Assert.Equal(45f, result.HeadYawDegrees, 2);

        BoneDelta jaw = Assert.Single(result.BoneDeltas);
        Assert.Equal("j_f_ago", jaw.BoneName);
        Assert.Equal(-0.01f, jaw.TranslationDelta.Y, 4);
    }

    [Fact]
    public void Process_TrackingLost_FreezeHoldsLastActiveFrame()
    {
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            TrackingLostMode: TrackingLostMode.Freeze,
            TrackingLostTimeoutMs: 500);

        var pipeline = new TrackingPipeline(settings: settings);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.8f;
        long packetTicks = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame active = FaceTrackingFrame.Create(weights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, packetTicks, TrackingSourceKind.IFacialMocap);

        TrackingPipelineResult first = pipeline.Process(active, packetTicks, packetTicks, 1f / 60f, 1.0f);
        Assert.False(first.IsTrackingLost);
        Assert.Equal(0.8f, first.ConditionedFrame[BlendShapeId.JawOpen], 4);

        long timedOutTicks = packetTicks + TimeSpan.FromMilliseconds(600).Ticks;
        TrackingPipelineResult frozen = pipeline.Process(active, packetTicks, timedOutTicks, 0.5f, 1.0f);
        Assert.True(frozen.IsTrackingLost);
        Assert.Equal(0.8f, frozen.ConditionedFrame[BlendShapeId.JawOpen], 4);
    }

    [Fact]
    public void Process_TrackingLost_FadeToNeutralLinearlyDecaysToNeutral()
    {
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            TrackingLostMode: TrackingLostMode.FadeToNeutral,
            TrackingLostTimeoutMs: 500,
            FadeToNeutralSeconds: 0.5f);

        var pipeline = new TrackingPipeline(settings: settings);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.8f;
        Quaternion head = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.6f);
        long packetTicks = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame active = FaceTrackingFrame.Create(weights, head, Quaternion.Identity, Quaternion.Identity, packetTicks, TrackingSourceKind.VmcOsc);

        pipeline.Process(active, packetTicks, packetTicks, 1f / 60f, 1.0f);

        long timedOutTicks = packetTicks + TimeSpan.FromMilliseconds(600).Ticks;
        TrackingPipelineResult halfway = pipeline.Process(active, packetTicks, timedOutTicks, 0.25f, 1.0f);
        Assert.True(halfway.IsTrackingLost);
        Assert.Equal(0.4f, halfway.ConditionedFrame[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.3f, PoseDeltaSolver.QuaternionToRotationVector(halfway.ConditionedFrame.HeadRotation).Length(), 3);

        TrackingPipelineResult faded = pipeline.Process(active, packetTicks, timedOutTicks + TimeSpan.FromMilliseconds(250).Ticks, 0.25f, 1.0f);
        Assert.True(faded.IsTrackingLost);
        Assert.Equal(0.0f, faded.ConditionedFrame[BlendShapeId.JawOpen], 4);
        Assert.True(MathF.Abs(Quaternion.Dot(faded.ConditionedFrame.HeadRotation, Quaternion.Identity)) > 0.9999f);
    }

    [Fact]
    public void Process_CalibrationFlow_SubtractsRestBaselineAndReportsProgress()
    {
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f);

        var pipeline = new TrackingPipeline(settings: settings);
        pipeline.BeginCalibration(0.5);

        float[] restWeights = new float[BlendShapeNames.Count];
        restWeights[(int)BlendShapeId.JawOpen] = 0.2f;
        long t0 = TimeSpan.TicksPerSecond;
        FaceTrackingFrame restFrame = FaceTrackingFrame.Create(restWeights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam);

        TrackingPipelineResult step1 = pipeline.Process(restFrame, t0, t0, 0.25f, 1.0f);
        Assert.True(step1.IsCalibrating);
        Assert.Equal(0.5f, step1.CalibrationProgress, 4);

        TrackingPipelineResult step2 = pipeline.Process(restFrame, t0, t0, 0.25f, 1.0f);
        Assert.False(step2.IsCalibrating);
        Assert.Equal(1.0f, step2.CalibrationProgress, 4);
        Assert.Equal(0.0f, step2.ConditionedFrame[BlendShapeId.JawOpen], 4);

        float[] openWeights = new float[BlendShapeNames.Count];
        openWeights[(int)BlendShapeId.JawOpen] = 0.65f;
        FaceTrackingFrame openFrame = FaceTrackingFrame.Create(openWeights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam);

        TrackingPipelineResult after = pipeline.Process(openFrame, t0, t0, 1f / 60f, 1.0f);
        Assert.Equal(0.45f, after.ConditionedFrame[BlendShapeId.JawOpen], 4);
    }
}
