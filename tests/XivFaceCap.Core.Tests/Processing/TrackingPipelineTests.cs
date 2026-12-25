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
            NeutralDeadzone: 0.0f,
            SideFaceSymmetry: false);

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

    [Fact]
    public void MacroSettings_Clamp_PreservesMirrorMode()
    {
        Assert.False(MacroSettings.Default.MirrorMode);
        Assert.True((MacroSettings.Default with { MirrorMode = true }).Clamp().MirrorMode);
        Assert.False((MacroSettings.Default with { MirrorMode = false }).Clamp().MirrorMode);
    }

    [Fact]
    public void Process_MirrorModeOff_PassesThroughAsymmetricChannelsAndRotations()
    {
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            BlinkLinkMode: BlinkLinkMode.Off,
            MirrorMode: false);

        var pipeline = new TrackingPipeline(settings: settings);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.EyeBlinkLeft] = 0.7f;
        weights[(int)BlendShapeId.EyeBlinkRight] = 0.1f;
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.8f;
        weights[(int)BlendShapeId.JawLeft] = 0.6f;

        Quaternion head = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.4f);
        Quaternion eyeL = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.2f);
        Quaternion eyeR = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -0.3f);
        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(weights, head, eyeL, eyeR, now, TrackingSourceKind.BrowserWebcam);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);

        Assert.Equal(0.7f, result.ConditionedFrame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.1f, result.ConditionedFrame[BlendShapeId.EyeBlinkRight], 4);
        Assert.Equal(0.8f, result.ConditionedFrame[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(0.0f, result.ConditionedFrame[BlendShapeId.MouthSmileRight], 4);
        Assert.Equal(0.6f, result.ConditionedFrame[BlendShapeId.JawLeft], 4);
        Assert.Equal(0.0f, result.ConditionedFrame[BlendShapeId.JawRight], 4);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.HeadRotation, head)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.LeftEyeRotation, eyeL)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.RightEyeRotation, eyeR)) > 0.9999f);
        Assert.True(result.HeadYawDegrees > 0f);
    }

    [Fact]
    public void Process_MirrorModeOn_MirrorsHeadEyesAndAllLeftRightBlendShapePairs()
    {
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            BlinkLinkMode: BlinkLinkMode.Off,
            MirrorMode: true,
            SideFaceSymmetry: false);

        var pipeline = new TrackingPipeline(settings: settings);

        (BlendShapeId Left, BlendShapeId Right)[] pairs =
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

        BlendShapeId[] midline =
        [
            BlendShapeId.BrowInnerUp,
            BlendShapeId.CheekPuff,
            BlendShapeId.JawForward,
            BlendShapeId.JawOpen,
            BlendShapeId.MouthClose,
            BlendShapeId.MouthFunnel,
            BlendShapeId.MouthPucker,
            BlendShapeId.MouthRollLower,
            BlendShapeId.MouthRollUpper,
            BlendShapeId.MouthShrugLower,
            BlendShapeId.MouthShrugUpper,
            BlendShapeId.TongueOut,
        ];

        float[] weights = new float[BlendShapeNames.Count];
        for (int i = 0; i < pairs.Length; i++)
        {
            weights[(int)pairs[i].Left] = 0.1f + (i * 0.01f);
            weights[(int)pairs[i].Right] = 0.5f - (i * 0.01f);
        }

        for (int i = 0; i < midline.Length; i++)
        {
            weights[(int)midline[i]] = 0.3f + (i * 0.02f);
        }

        Quaternion eyeL = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.25f);
        Quaternion eyeR = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -0.35f);
        Quaternion headYaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.5f);
        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(weights, headYaw, eyeL, eyeR, now, TrackingSourceKind.BrowserWebcam);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);

        for (int i = 0; i < pairs.Length; i++)
        {
            Assert.Equal(weights[(int)pairs[i].Right], result.ConditionedFrame[pairs[i].Left], 4);
            Assert.Equal(weights[(int)pairs[i].Left], result.ConditionedFrame[pairs[i].Right], 4);
        }

        for (int i = 0; i < midline.Length; i++)
        {
            Assert.Equal(weights[(int)midline[i]], result.ConditionedFrame[midline[i]], 4);
        }

        Quaternion expectedHead = Quaternion.CreateFromAxisAngle(Vector3.UnitY, -0.5f);
        Quaternion expectedEyeL = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, 0.35f);
        Quaternion expectedEyeR = Quaternion.CreateFromAxisAngle(Vector3.UnitY, -0.25f);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.HeadRotation, expectedHead)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.LeftEyeRotation, expectedEyeL)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(result.ConditionedFrame.RightEyeRotation, expectedEyeR)) > 0.9999f);
        Assert.Equal(-EyeBlinkLinker.ExtractYawDegrees(headYaw), result.HeadYawDegrees, 2);
    }

    [Fact]
    public void MirrorQuaternion_PreservesPitchAndNegatesYawAndRoll()
    {
        Quaternion pitch = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 0.35f);
        Quaternion yaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.45f);
        Quaternion roll = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, 0.55f);

        Assert.True(MathF.Abs(Quaternion.Dot(TrackingPipeline.MirrorQuaternion(pitch), pitch)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(TrackingPipeline.MirrorQuaternion(yaw), Quaternion.CreateFromAxisAngle(Vector3.UnitY, -0.45f))) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(TrackingPipeline.MirrorQuaternion(roll), Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -0.55f))) > 0.9999f);
    }

    [Fact]
    public void Process_TogglingMirrorModeAfterCalibration_PreservesCalibrationBaseline()
    {
        var baseSettings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            BlinkLinkMode: BlinkLinkMode.Off,
            MirrorMode: false);

        var pipeline = new TrackingPipeline(settings: baseSettings);
        pipeline.BeginCalibration(0.5);

        float[] restWeights = new float[BlendShapeNames.Count];
        restWeights[(int)BlendShapeId.MouthSmileLeft] = 0.2f;
        long t0 = TimeSpan.TicksPerSecond;
        FaceTrackingFrame restFrame = FaceTrackingFrame.Create(restWeights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam);

        pipeline.Process(restFrame, t0, t0, 0.5f, 1.0f);

        float[] activeWeights = new float[BlendShapeNames.Count];
        activeWeights[(int)BlendShapeId.MouthSmileLeft] = 0.6f; // calibrated = 0.4
        activeWeights[(int)BlendShapeId.MouthSmileRight] = 0.1f; // calibrated = 0.1
        FaceTrackingFrame activeFrame = FaceTrackingFrame.Create(activeWeights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam);

        pipeline.UpdateSettings(baseSettings with { MirrorMode = true });
        TrackingPipelineResult mirrored = pipeline.Process(activeFrame, t0, t0, 1f / 60f, 1.0f);

        Assert.Equal(0.1f, mirrored.ConditionedFrame[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(0.4f, mirrored.ConditionedFrame[BlendShapeId.MouthSmileRight], 4);
    }

    [Fact]
    public void ExtractPitchYawRollDegrees_RoundTripsCreateFromYawPitchRoll()
    {
        const float degToRad = MathF.PI / 180f;
        Quaternion q = Quaternion.CreateFromYawPitchRoll(25f * degToRad, -18f * degToRad, 12f * degToRad);

        (float pitch, float yaw, float roll) = TrackingPipeline.ExtractPitchYawRollDegrees(q);

        Assert.Equal(-18f, pitch, 2);
        Assert.Equal(25f, yaw, 2);
        Assert.Equal(12f, roll, 2);

        // Gimbal lock edge case (+90 deg pitch).
        Quaternion gimbal = Quaternion.CreateFromYawPitchRoll(0f, 90f * degToRad, 0f);
        (float gPitch, _, _) = TrackingPipeline.ExtractPitchYawRollDegrees(gimbal);
        Assert.Equal(90f, gPitch, 2);
    }

    [Fact]
    public void Process_AxisInversionFlags_InvertSelectedAxesOnly()
    {
        const float degToRad = MathF.PI / 180f;
        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            BlinkLinkMode: BlinkLinkMode.Off,
            MirrorMode: false,
            InvertPitch: true,
            InvertYaw: true,
            InvertRoll: false);

        MacroSettings clamped = settings.Clamp();
        Assert.True(clamped.InvertPitch);
        Assert.True(clamped.InvertYaw);
        Assert.False(clamped.InvertRoll);

        var pipeline = new TrackingPipeline(settings: clamped);
        Quaternion head = Quaternion.CreateFromYawPitchRoll(20f * degToRad, 15f * degToRad, 10f * degToRad);
        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(
            new float[BlendShapeNames.Count],
            head,
            Quaternion.Identity,
            Quaternion.Identity,
            now,
            TrackingSourceKind.VTubeStudioIos);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);
        (float pitch, float yaw, float roll) = TrackingPipeline.ExtractPitchYawRollDegrees(result.ConditionedFrame.HeadRotation);

        Assert.Equal(-15f, pitch, 2);
        Assert.Equal(-20f, yaw, 2);
        Assert.Equal(10f, roll, 2);
        Assert.Equal(-20f, result.HeadYawDegrees, 2);
    }

    [Fact]
    public void Process_ExpressionStrengthAndPerGroupGainsAndToggles_ScaleAndSuppressExpectedChannels()
    {
        var profile = new RigPoseProfile
        {
            Id = "gains_test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Translation = [0f, -0.01f, 0f] }],
                ["mouthSmileLeft"] = [new BoneDeltaEntry { BoneName = "j_f_ulip_01_l", Translation = [0f, 0.01f, 0f] }],
                ["mouthSmileRight"] = [new BoneDeltaEntry { BoneName = "j_f_ulip_01_r", Translation = [0f, 0.01f, 0f] }],
                ["eyeBlinkLeft"] = [new BoneDeltaEntry { BoneName = "j_f_mabup_01_l", Translation = [0f, -0.005f, 0f] }],
            },
        };

        var settings = new MacroSettings(
            MouthOpenThreshold: 0f,
            Smoothing: 0f,
            NeutralDeadzone: 0f,
            BlinkLinkMode: BlinkLinkMode.Off,
            MirrorMode: false,
            ExpressionStrength: 1.0f,
            EyesGain: 1.0f,
            MouthGain: 1.5f,
            JawGain: 1.0f,
            GazeGain: 1.0f,
            EnableEyes: true,
            EnableBrows: true,
            EnableMouth: true,
            EnableJaw: false,
            EnableGaze: false,
            SideFaceSymmetry: true,
            SideFaceSymmetryYawDegrees: 25f);

        var pipeline = new TrackingPipeline(profile, settings);
        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.8f;
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.1f;
        weights[(int)BlendShapeId.MouthSmileRight] = 0.5f;
        weights[(int)BlendShapeId.EyeBlinkLeft] = 0.6f;

        // +45 deg yaw -> right side faces camera (near), left mirrors right (0.5) via SideFaceSymmetry.
        Quaternion headYaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 45f * (MathF.PI / 180f));
        Quaternion eyeL = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.25f);
        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(weights, headYaw, eyeL, eyeL, now, TrackingSourceKind.VTubeStudioIos);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);

        Assert.Equal(Quaternion.Identity, result.ConditionedFrame.LeftEyeRotation);
        Assert.Equal(Quaternion.Identity, result.ConditionedFrame.RightEyeRotation);
        Assert.DoesNotContain(result.BoneDeltas, static d => d.BoneName == "j_f_ago");

        BoneDelta leftLip = Assert.Single(result.BoneDeltas, static d => d.BoneName == "j_f_ulip_01_l");
        BoneDelta rightLip = Assert.Single(result.BoneDeltas, static d => d.BoneName == "j_f_ulip_01_r");
        // 0.5 * MouthGain(1.5) * 0.01 = 0.0075 on both sides thanks to SideFaceSymmetry.
        Assert.Equal(0.0075f, leftLip.TranslationDelta.Y, 4);
        Assert.Equal(0.0075f, rightLip.TranslationDelta.Y, 4);
    }

    [Fact]
    public void Process_FaceRigWithWebcamLandmarks_SupportsCalibrationSymmetryMirrorAndConjugateGaze()
    {
        RigPoseProfile profile = FaceRigSolverTests.BuildSyntheticProfile();
        MacroSettings settings = MacroSettings.Default with
        {
            Smoothing = 0f,
            NeutralDeadzone = 0f,
            HeadBodyFollow = 1f,
            BlinkLinkMode = BlinkLinkMode.Off,
            SideFaceSymmetry = true,
            SideFaceSymmetryYawDegrees = 25f,
            MirrorMode = false,
            EnableGaze = true,
        };

        var rigProbe = new FaceRigSolver();
        rigProbe.SetProfile(profile);
        Assert.True(rigProbe.TryGetMappedLandmark("j_f_uslip_l", out int vl));
        Assert.True(rigProbe.TryGetMappedLandmark("j_f_uslip_r", out int vr));

        var pipeline = new TrackingPipeline(profile, settings);
        Assert.True(pipeline.IsUsingFaceRig);

        static Vector2[] Project(ReadOnlySpan<Vector3> pts, Quaternion rot, float scale = 24f)
        {
            var lm = new Vector2[CanonicalFaceData.VertexCount];
            for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
            {
                Vector3 r = Vector3.Transform(pts[i], rot);
                lm[i] = new Vector2((r.X * scale) + 320f, (-r.Y * scale) + 240f);
            }

            return lm;
        }

        // Personal resting baseline has a slight resting smile offset of +0.25 cm on left corner.
        var restingPts = CanonicalFaceData.NeutralVertices.ToArray();
        restingPts[vl] += new Vector3(0f, 0.25f, 0f);
        Vector2[] restingLm = Project(restingPts, Quaternion.Identity);

        var weights = new float[BlendShapeNames.Count];
        long t0 = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame restFrame = FaceTrackingFrame.Create(
            weights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam, restingLm);

        pipeline.BeginCalibration(0.2);
        pipeline.Process(restFrame, t0, t0, 0.25f, 1.0f);

        // Resting frame after personal calibration should emit zero corner delta.
        TrackingPipelineResult afterCal = pipeline.Process(restFrame, t0, t0, 1f / 60f, 1.0f);
        Assert.DoesNotContain(afterCal.BoneDeltas, static d => d.BoneName == "j_f_uslip_l");

        // Now turn head +45° left (right eye faces camera, left occluded) with right corner raised and looking left.
        Quaternion yaw45 = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, 45f * (MathF.PI / 180f)));
        var smilePts = (Vector3[])restingPts.Clone();
        smilePts[vr] += new Vector3(0f, 0.45f, 0f);
        Vector2[] smileLm = Project(smilePts, yaw45);
        weights[(int)BlendShapeId.EyeLookInRight] = 0.7f;
        FaceTrackingFrame smileFrame = FaceTrackingFrame.Create(
            weights, yaw45, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam, smileLm);

        TrackingPipelineResult symResult = pipeline.Process(smileFrame, t0, t0, 1f / 60f, 1.0f);
        Assert.Contains(symResult.BoneDeltas, static d => d.BoneName == "j_f_uslip_r" && d.TranslationDelta.Y > 0.001f);
        Assert.Contains(symResult.BoneDeltas, static d => d.BoneName == "j_f_uslip_l" && d.TranslationDelta.Y > 0.001f);
        (_, float gazeYawDeg, _) = TrackingPipeline.ExtractPitchYawRollDegrees(symResult.ConditionedFrame.LeftEyeRotation);
        Assert.True(gazeYawDeg > 5f, $"Expected synthesized conjugate gaze yaw > 5°, got {gazeYawDeg}.");

        // MirrorMode swaps asymmetric displacements cleanly when SideFaceSymmetry is off.
        pipeline.UpdateSettings(settings with { SideFaceSymmetry = false, MirrorMode = true });
        var asymPts = (Vector3[])restingPts.Clone();
        asymPts[vl] += new Vector3(0f, 0.5f, 0f);
        Vector2[] asymLm = Project(asymPts, Quaternion.Identity);
        FaceTrackingFrame asymFrame = FaceTrackingFrame.Create(
            new float[BlendShapeNames.Count], Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t0, TrackingSourceKind.BrowserWebcam, asymLm);

        TrackingPipelineResult mirrored = pipeline.Process(asymFrame, t0, t0, 1f / 60f, 1.0f);
        Assert.Contains(mirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_r" && d.TranslationDelta.Y > 0.001f);
        Assert.DoesNotContain(mirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_l");
    }

    [Fact]
    public void Process_FaceRigWithBlendShapeOnlyProvider_DrivesSynthesizedRig()
    {
        var pipeline = new TrackingPipeline(
            FaceRigSolverTests.BuildSyntheticProfile(),
            MacroSettings.Default with { Smoothing = 0f, NeutralDeadzone = 0f, SideFaceSymmetry = false, MirrorMode = false });

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.5f;
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.7f;
        weights[(int)BlendShapeId.EyeBlinkRight] = 1.0f;

        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame frame = FaceTrackingFrame.Create(
            weights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, now, TrackingSourceKind.VTubeStudioIos);

        TrackingPipelineResult result = pipeline.Process(frame, now, now, 1f / 60f, 1.0f);
        Assert.Contains(result.BoneDeltas, static d => d.BoneName == "j_f_ago");
        Assert.Contains(result.BoneDeltas, static d => d.BoneName == "j_f_uslip_l" && d.TranslationDelta.Y > 0.001f);
        Assert.Contains(result.BoneDeltas, static d => d.BoneName == "j_f_mabup_01_r");
        Assert.DoesNotContain(result.BoneDeltas, static d => d.BoneName == "j_f_uslip_r");
    }

    [Fact]
    public void Process_GlrPureLandmarkFrame_EstimatesHeadPoseAndIrisGazeWithoutBlendShapes()
    {
        RigPoseProfile profile = FaceRigSolverTests.BuildSyntheticProfile();
        var pipeline = new TrackingPipeline(
            profile,
            MacroSettings.Default with
            {
                Smoothing = 0f,
                NeutralDeadzone = 0f,
                HeadBodyFollow = 1f,
                BlinkLinkMode = BlinkLinkMode.Off,
                SideFaceSymmetry = false,
                MirrorMode = false,
                EnableGaze = true,
            });

        const float degToRad = MathF.PI / 180f;
        Quaternion headGt = Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(20f * degToRad, -10f * degToRad, 5f * degToRad));
        var pts = CanonicalFaceData.NeutralVertices.ToArray();
        // Open mouth (drop chin) and look left (+X iris shift).
        pts[CanonicalFaceData.Chin] += new Vector3(0f, -1.8f, 0f);
        foreach (int idx in CanonicalFaceData.LeftIrisIndices)
        {
            pts[idx] += new Vector3(0.32f, 0f, 0f);
        }

        foreach (int idx in CanonicalFaceData.RightIrisIndices)
        {
            pts[idx] += new Vector3(0.32f, 0f, 0f);
        }

        const float focal = 640f;
        const float tz = 55f;
        var lm = new Vector2[CanonicalFaceData.VertexCount];
        var sigmas = new float[CanonicalFaceData.VertexCount];
        Array.Fill(sigmas, 0.005f);
        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector3 r = Vector3.Transform(pts[i], headGt);
            lm[i] = new Vector2(320f + (focal * r.X / (tz - r.Z)), 240f + (focal * -r.Y / (tz - r.Z)));
        }

        long now = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame glrFrame = FaceTrackingFrame.Create(
            new float[BlendShapeNames.Count],
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            now,
            TrackingSourceKind.BrowserWebcam,
            lm,
            sigmas,
            640f,
            480f,
            hasExplicitHeadRotation: false);

        TrackingPipelineResult result = pipeline.Process(glrFrame, now, now, 1f / 60f, 1.0f);

        (float pitchDeg, float yawDeg, float rollDeg) = TrackingPipeline.ExtractPitchYawRollDegrees(result.ConditionedFrame.HeadRotation);
        Assert.InRange(yawDeg, 18f, 22f);
        Assert.InRange(pitchDeg, -12f, -8f);
        Assert.InRange(rollDeg, 3f, 7f);

        (_, float gazeYawDeg, _) = TrackingPipeline.ExtractPitchYawRollDegrees(result.ConditionedFrame.LeftEyeRotation);
        Assert.True(gazeYawDeg > 6f, $"Expected positive iris gaze yaw > 6°, got {gazeYawDeg}.");
        Assert.Contains(result.BoneDeltas, static d => d.BoneName == "j_f_ago");
        Assert.True(result.MouthOpenIn > 0.2f);
    }

    [Fact]
    public void Process_DuplicateFramesAt120Fps_MatchUnique30FpsSpeechSpeedAndRespectInstantMirrorToggle()
    {
        RigPoseProfile profile = FaceRigSolverTests.BuildSyntheticProfile();
        MacroSettings settings = MacroSettings.Default with
        {
            Smoothing = 0.5f,
            NeutralDeadzone = 0f,
            MouthOpenThreshold = 0f,
            SideFaceSymmetry = false,
            MirrorMode = false,
            BlinkLinkMode = BlinkLinkMode.Off,
        };

        var rigProbe = new FaceRigSolver();
        rigProbe.SetProfile(profile);
        Assert.True(rigProbe.TryGetMappedLandmark("j_f_uslip_l", out int cornerL));

        static FaceTrackingFrame MakeLandmarkFrame(Vector3[] pts, long ticks)
        {
            var lm = new Vector2[CanonicalFaceData.VertexCount];
            for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
            {
                lm[i] = new Vector2((pts[i].X * 24f) + 320f, (-pts[i].Y * 24f) + 240f);
            }

            return FaceTrackingFrame.Create(
                new float[BlendShapeNames.Count],
                Quaternion.Identity,
                Quaternion.Identity,
                Quaternion.Identity,
                ticks,
                TrackingSourceKind.BrowserWebcam,
                lm);
        }

        var neutralPts = CanonicalFaceData.NeutralVertices.ToArray();
        var speakPts = (Vector3[])neutralPts.Clone();
        speakPts[CanonicalFaceData.FrontChin] += new Vector3(0f, -1.6f, 0f);
        speakPts[CanonicalFaceData.Chin] += new Vector3(0f, -1.6f, 0f);
        speakPts[CanonicalFaceData.LowerLipIn] += new Vector3(0f, -1.6f, 0f);
        speakPts[CanonicalFaceData.LowerLipInLeft] += new Vector3(0f, -1.6f, 0f);
        speakPts[CanonicalFaceData.LowerLipInRight] += new Vector3(0f, -1.6f, 0f);
        speakPts[cornerL] += new Vector3(0f, 0.5f, 0f);

        long t0 = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame[] packets =
        [
            MakeLandmarkFrame(neutralPts, t0),
            MakeLandmarkFrame(speakPts, t0 + TimeSpan.FromMilliseconds(33).Ticks),
            MakeLandmarkFrame(speakPts, t0 + TimeSpan.FromMilliseconds(66).Ticks),
            MakeLandmarkFrame(speakPts, t0 + TimeSpan.FromMilliseconds(100).Ticks),
            MakeLandmarkFrame(speakPts, t0 + TimeSpan.FromMilliseconds(133).Ticks),
        ];

        var pipe30 = new TrackingPipeline(profile, settings);
        var pipe120 = new TrackingPipeline(profile, settings);

        // Compute steady-state target mouth opening on an unsmoothed reference pipeline.
        var pipeTarget = new TrackingPipeline(profile, settings with { Smoothing = 0f });
        TrackingPipelineResult targetResult = pipeTarget.Process(packets[1], packets[1].TimestampUtcTicks, packets[1].TimestampUtcTicks, 1f / 30f, 1.0f);

        TrackingPipelineResult r30 = default!;
        TrackingPipelineResult r120 = default!;
        for (int p = 0; p < 4; p++)
        {
            FaceTrackingFrame pkt = packets[p];
            r30 = pipe30.Process(pkt, pkt.TimestampUtcTicks, pkt.TimestampUtcTicks, 1f / 30f, 1.0f);
            for (int sub = 0; sub < 4; sub++)
            {
                r120 = pipe120.Process(pkt, pkt.TimestampUtcTicks, pkt.TimestampUtcTicks, 1f / 120f, 1.0f);
            }
        }

        Assert.True(
            r120.MouthOpenOut > targetResult.MouthOpenOut * 0.80f,
            $"Expected speech jaw opening >80% of target ({targetResult.MouthOpenOut:0.000}) within 100ms, got {r120.MouthOpenOut:0.000}.");
        Assert.InRange(r120.MouthOpenOut, r30.MouthOpenOut - 0.02f, r30.MouthOpenOut + 0.02f);

        BoneDelta jaw30 = Assert.Single(r30.BoneDeltas, static d => d.BoneName == "j_f_ago");
        BoneDelta jaw120 = Assert.Single(r120.BoneDeltas, static d => d.BoneName == "j_f_ago");
        float angleDiffDeg = MathF.Abs(
            PoseDeltaSolver.QuaternionToRotationVector(jaw120.RotationDelta).Length()
            - PoseDeltaSolver.QuaternionToRotationVector(jaw30.RotationDelta).Length()) * (180f / MathF.PI);
        Assert.True(angleDiffDeg < 0.5f, $"Expected 120 FPS duplicate ticks to match 30 FPS jaw angle (<0.5°), diff={angleDiffDeg:0.000}°.");

        // Toggle MirrorMode between duplicate ticks of packet 4 and verify cached pre-Step-4 state stays clean.
        FaceTrackingFrame pkt4 = packets[4];
        pipe120.UpdateSettings(settings with { MirrorMode = true });
        TrackingPipelineResult mirrored = pipe120.Process(pkt4, pkt4.TimestampUtcTicks, pkt4.TimestampUtcTicks, 1f / 120f, 1.0f);
        Assert.Contains(mirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_r" && d.TranslationDelta.Y > 0.001f);
        Assert.DoesNotContain(mirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_l" && d.TranslationDelta.Y > 0.001f);

        pipe120.UpdateSettings(settings with { MirrorMode = false });
        TrackingPipelineResult unmirrored = pipe120.Process(pkt4, pkt4.TimestampUtcTicks, pkt4.TimestampUtcTicks, 1f / 120f, 1.0f);
        Assert.Contains(unmirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_l" && d.TranslationDelta.Y > 0.001f);
        Assert.DoesNotContain(unmirrored.BoneDeltas, static d => d.BoneName == "j_f_uslip_r" && d.TranslationDelta.Y > 0.001f);
    }

    [Fact]
    public void Process_DuplicateFramesAt120Fps_InterpolatesSmoothlyWithoutStairSteppingAndMatches30FpsTarget()
    {
        const float degToRad = MathF.PI / 180f;
        RigPoseProfile profile = FaceRigSolverTests.BuildSyntheticProfile();
        MacroSettings settings = MacroSettings.Default with
        {
            Smoothing = 0.5f,
            NeutralDeadzone = 0f,
            MouthOpenThreshold = 0f,
            HeadBodyFollow = 1f,
            SideFaceSymmetry = false,
            MirrorMode = false,
            BlinkLinkMode = BlinkLinkMode.Off,
            EnableGaze = true,
        };

        static FaceTrackingFrame MakeFrame(Vector3[] pts, float headYawDeg, long ticks)
        {
            Quaternion rot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, headYawDeg * degToRad));
            var lm = new Vector2[CanonicalFaceData.VertexCount];
            for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
            {
                Vector3 r = Vector3.Transform(pts[i], rot);
                lm[i] = new Vector2((r.X * 24f) + 320f, (-r.Y * 24f) + 240f);
            }

            return FaceTrackingFrame.Create(
                new float[BlendShapeNames.Count],
                rot,
                Quaternion.Identity,
                Quaternion.Identity,
                ticks,
                TrackingSourceKind.BrowserWebcam,
                lm,
                hasExplicitHeadRotation: true);
        }

        static Vector3[] BuildPose(float jawDropCm, float irisShiftCm)
        {
            var pts = CanonicalFaceData.NeutralVertices.ToArray();
            if (jawDropCm != 0f)
            {
                pts[CanonicalFaceData.FrontChin] += new Vector3(0f, -jawDropCm, 0f);
                pts[CanonicalFaceData.Chin] += new Vector3(0f, -jawDropCm, 0f);
                pts[CanonicalFaceData.LowerLipIn] += new Vector3(0f, -jawDropCm, 0f);
                pts[CanonicalFaceData.LowerLipInLeft] += new Vector3(0f, -jawDropCm, 0f);
                pts[CanonicalFaceData.LowerLipInRight] += new Vector3(0f, -jawDropCm, 0f);
            }

            if (irisShiftCm != 0f)
            {
                foreach (int idx in CanonicalFaceData.LeftIrisIndices)
                {
                    pts[idx] += new Vector3(irisShiftCm, 0f, 0f);
                }

                foreach (int idx in CanonicalFaceData.RightIrisIndices)
                {
                    pts[idx] += new Vector3(irisShiftCm, 0f, 0f);
                }
            }

            return pts;
        }

        static float JawDeg(TrackingPipelineResult r)
        {
            BoneDelta? jaw = r.BoneDeltas.FirstOrDefault(static d => d.BoneName == "j_f_ago");
            return jaw is null ? 0f : PoseDeltaSolver.QuaternionToRotationVector(jaw.Value.RotationDelta).Length() * (180f / MathF.PI);
        }

        static float GazeYawDeg(TrackingPipelineResult r) =>
            TrackingPipeline.ExtractPitchYawRollDegrees(r.ConditionedFrame.LeftEyeRotation).YawDegrees;

        long t0 = TimeSpan.TicksPerSecond * 10;
        FaceTrackingFrame pkt0 = MakeFrame(BuildPose(0f, 0f), 0f, t0);
        FaceTrackingFrame pkt1 = MakeFrame(BuildPose(1.6f, 0.30f), 20f, t0 + TimeSpan.FromMilliseconds(33).Ticks);
        FaceTrackingFrame pkt2 = MakeFrame(BuildPose(2.4f, 0.40f), 35f, t0 + TimeSpan.FromMilliseconds(50).Ticks);

        var pipe30 = new TrackingPipeline(profile, settings);
        var pipe120 = new TrackingPipeline(profile, settings);

        // Seed packet 0 (snaps cleanly to neutral on both pipelines).
        pipe30.Process(pkt0, pkt0.TimestampUtcTicks, pkt0.TimestampUtcTicks, 1f / 30f, 1.0f);
        for (int sub = 0; sub < 4; sub++)
        {
            pipe120.Process(pkt0, pkt0.TimestampUtcTicks, pkt0.TimestampUtcTicks, 1f / 120f, 1.0f);
        }

        // Packet 1 across 4x 120 FPS sub-ticks must interpolate strictly monotonically without stair-stepping.
        TrackingPipelineResult r30 = pipe30.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 30f, 1.0f);
        var subs = new TrackingPipelineResult[4];
        for (int sub = 0; sub < 4; sub++)
        {
            subs[sub] = pipe120.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 120f, 1.0f);
        }

        for (int sub = 1; sub < 4; sub++)
        {
            Assert.True(JawDeg(subs[sub]) > JawDeg(subs[sub - 1]), $"Expected jaw angle monotonic at sub {sub}: {JawDeg(subs[sub - 1])} -> {JawDeg(subs[sub])}");
            Assert.True(subs[sub].HeadYawDegrees > subs[sub - 1].HeadYawDegrees, $"Expected head yaw monotonic at sub {sub}: {subs[sub - 1].HeadYawDegrees} -> {subs[sub].HeadYawDegrees}");
            Assert.True(GazeYawDeg(subs[sub]) > GazeYawDeg(subs[sub - 1]), $"Expected iris gaze yaw monotonic at sub {sub}: {GazeYawDeg(subs[sub - 1])} -> {GazeYawDeg(subs[sub])}");
        }

        Assert.InRange(JawDeg(subs[3]), JawDeg(r30) - 0.5f, JawDeg(r30) + 0.5f);
        Assert.InRange(subs[3].HeadYawDegrees, r30.HeadYawDegrees - 0.5f, r30.HeadYawDegrees + 0.5f);
        Assert.InRange(GazeYawDeg(subs[3]), GazeYawDeg(r30) - 0.5f, GazeYawDeg(r30) + 0.5f);

        // Early packet arrival after 2 sub-ticks must continue smoothly with zero backward jump.
        var pipeEarly = new TrackingPipeline(profile, settings);
        pipeEarly.Process(pkt0, pkt0.TimestampUtcTicks, pkt0.TimestampUtcTicks, 1f / 120f, 1.0f);
        pipeEarly.Process(pkt0, pkt0.TimestampUtcTicks, pkt0.TimestampUtcTicks, 1f / 120f, 1.0f);
        pipeEarly.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 120f, 1.0f);
        TrackingPipelineResult beforeEarly = pipeEarly.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 120f, 1.0f);
        TrackingPipelineResult onEarly = pipeEarly.Process(pkt2, pkt2.TimestampUtcTicks, pkt2.TimestampUtcTicks, 1f / 120f, 1.0f);
        Assert.True(JawDeg(onEarly) >= JawDeg(beforeEarly) - 0.05f, $"Expected no backward jaw jump on early packet: {JawDeg(beforeEarly)} -> {JawDeg(onEarly)}");
        Assert.True(onEarly.HeadYawDegrees >= beforeEarly.HeadYawDegrees - 0.05f, $"Expected no backward head jump on early packet: {beforeEarly.HeadYawDegrees} -> {onEarly.HeadYawDegrees}");

        // Smoothing = 0 bypasses inter-packet interpolation (immediate full step on sub0).
        var pipeZero = new TrackingPipeline(profile, settings with { Smoothing = 0f });
        pipeZero.Process(pkt0, pkt0.TimestampUtcTicks, pkt0.TimestampUtcTicks, 1f / 120f, 1.0f);
        TrackingPipelineResult z0 = pipeZero.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 120f, 1.0f);
        TrackingPipelineResult z3 = pipeZero.Process(pkt1, pkt1.TimestampUtcTicks, pkt1.TimestampUtcTicks, 1f / 120f, 1.0f);
        Assert.Equal(JawDeg(z3), JawDeg(z0), 3);
        Assert.Equal(z3.HeadYawDegrees, z0.HeadYawDegrees, 3);
    }

    [Fact]
    public void Process_DecouplesHeadRotationFromSpineRotation()
    {
        var settings = new MacroSettings(
            Smoothing: 0f,
            MirrorMode: false,
            NeutralDeadzone: 0f,
            EnableBody: true,
            EnableSpineTracking: true,
            EnableArmTracking: false,
            EnableHands: false,
            BodyGain: 1.0f);

        float spineYawRad = 20f * (MathF.PI / 180f);
        var pts = new PoseLandmark3D[BodyPoseFrame.LandmarkCount];
        static PoseLandmark3D ToMp(Vector3 ffxiv) => new(new Vector3(ffxiv.X, -ffxiv.Y, -ffxiv.Z), 0.95f);
        pts[11] = ToMp(new Vector3(0.2f * MathF.Cos(spineYawRad), 0.5f, -0.2f * MathF.Sin(spineYawRad)));
        pts[12] = ToMp(new Vector3(-0.2f * MathF.Cos(spineYawRad), 0.5f, 0.2f * MathF.Sin(spineYawRad)));
        pts[23] = ToMp(new Vector3(0.15f, 0f, 0f));
        pts[24] = ToMp(new Vector3(-0.15f, 0f, 0f));
        Assert.True(BodyPoseFrame.TryCreate(pts, out BodyPoseFrame? twistedPose));

        long t0 = TimeSpan.TicksPerSecond * 20;
        var weights = new float[BlendShapeNames.Count];
        Quaternion headSameAsSpine = Quaternion.CreateFromYawPitchRoll(spineYawRad, 0f, 0f);

        var pipeSame = new TrackingPipeline(settings: settings);
        TrackingPipelineResult sameResult = default!;
        for (int i = 0; i < 10; i++)
        {
            long t = t0 + (i * TimeSpan.FromMilliseconds(33).Ticks);
            FaceTrackingFrame sameFrame = FaceTrackingFrame.Create(
                weights, headSameAsSpine, Quaternion.Identity, Quaternion.Identity, t, TrackingSourceKind.BrowserWebcam, bodyPose: twistedPose);
            sameResult = pipeSame.Process(sameFrame, t, t, 1f / 30f, 1.0f);
        }

        Assert.NotNull(sameResult.BodyPose);
        Assert.True(sameResult.BodyPose!.SpineWeight > 0.99f);
        (_, float sameHeadYaw, _) = TrackingPipeline.ExtractPitchYawRollDegrees(sameResult.ConditionedFrame.HeadRotation);
        Assert.InRange(sameHeadYaw, -1.5f, 1.5f);

        var pipeForward = new TrackingPipeline(settings: settings);
        TrackingPipelineResult fwdResult = default!;
        for (int i = 0; i < 10; i++)
        {
            long t = t0 + (i * TimeSpan.FromMilliseconds(33).Ticks);
            FaceTrackingFrame forwardFrame = FaceTrackingFrame.Create(
                weights, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, t, TrackingSourceKind.BrowserWebcam, bodyPose: twistedPose);
            fwdResult = pipeForward.Process(forwardFrame, t, t, 1f / 30f, 1.0f);
        }

        (_, float fwdHeadYaw, _) = TrackingPipeline.ExtractPitchYawRollDegrees(fwdResult.ConditionedFrame.HeadRotation);
        Assert.InRange(fwdHeadYaw, -21.5f, -18.5f);
    }
}
