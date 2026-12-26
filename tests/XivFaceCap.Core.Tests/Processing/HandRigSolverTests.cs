using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class HandRigSolverTests
{
    private const float DegToRad = MathF.PI / 180f;
    private const float RadToDeg = 180f / MathF.PI;

    [Fact]
    public void Process_EnableHandsFalse_ReturnsEmptyOutput()
    {
        var solver = new HandRigSolver();
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.75f, 0.5f), 0.4f, TimeSpan.TicksPerSecond);
        MacroSettings settings = MacroSettings.Default with { EnableHands = false, HandSmoothing = 0f };

        HandPoseOutput output = solver.Process(snap, settings, 1f / 60f, isFaceTrackingLost: false);
        Assert.False(output.HasAnyActive);
        Assert.Equal(0f, output.LeftHand.Weight);
        Assert.Equal(0f, output.LeftArm.ArmWeight);
    }

    [Fact]
    public void Process_MediaPipeOpenHandVsClosedFist_ProducesExpectedCurlAngles()
    {
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            HandsGain = 1.0f,
        };

        var openSolver = new HandRigSolver();
        HandTrackingSnapshot openSnap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.7f, 0.5f), 0.40f, TimeSpan.TicksPerSecond);
        HandPoseOutput openOut = StepUntilRamped(openSolver, openSnap, settings);

        Assert.True(openOut.HasAnyActive);
        Assert.True(openOut.LeftHand.Weight > 0.99f);
        Assert.InRange(openOut.LeftHand.Index.McpCurlRad * RadToDeg, -12f, 10f);
        Assert.InRange(openOut.LeftHand.Index.PipCurlRad * RadToDeg, 0f, 10f);
        Assert.InRange(openOut.LeftHand.Index.DipCurlRad * RadToDeg, 0f, 10f);

        var fistSolver = new HandRigSolver();
        HandTrackingSnapshot fistSnap = BuildMediaPipeSnapshot(openHand: false, new Vector2(0.7f, 0.5f), 0.40f, TimeSpan.TicksPerSecond);
        HandPoseOutput fistOut = StepUntilRamped(fistSolver, fistSnap, settings);

        Assert.True(fistOut.LeftHand.Index.McpCurlRad * RadToDeg > 60f);
        Assert.True(fistOut.LeftHand.Index.PipCurlRad * RadToDeg > 70f);
        Assert.True(fistOut.LeftHand.Index.DipCurlRad * RadToDeg > 45f);

        // Verify strict anatomical clamps hold across all fingers.
        Assert.InRange(fistOut.LeftHand.Middle.McpCurlRad * RadToDeg, -12f, 95.1f);
        Assert.InRange(fistOut.LeftHand.Middle.PipCurlRad * RadToDeg, 0f, 110.1f);
        Assert.InRange(fistOut.LeftHand.Middle.DipCurlRad * RadToDeg, 0f, 85.1f);
    }

    [Fact]
    public void Process_MediaPipeWristOrientationAndHeadRelativeOffset_ClampsAndTracksPosition()
    {
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            EnableArmFollow = true,
            EnableWristRotation = true,
            HandSmoothing = 0f,
        };

        // Hand positioned viewer-right (X=0.8 -> subject left +X), higher than center (Y=0.25 -> +Y), closer than head (0.35 < 0.55 -> +Z).
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.80f, 0.25f), 0.35f, TimeSpan.TicksPerSecond);
        HandPoseOutput output = StepUntilRamped(solver, snap, settings);

        Assert.True(output.LeftArm.ArmWeight > 0.99f);
        Assert.True(output.LeftArm.WristWeight > 0.99f);
        Assert.True(output.LeftArm.WristOffsetFromHeadMeters.X > 0f);
        Assert.True(output.LeftArm.WristOffsetFromHeadMeters.Y > 0f);
        Assert.True(output.LeftArm.WristOffsetFromHeadMeters.Z > 0f);
        Assert.True(IsUnitFinite(output.LeftArm.WristModelRotation));

        // Extreme coordinates must clamp strictly inside the safe box.
        HandTrackingSnapshot extreme = BuildMediaPipeSnapshot(openHand: true, new Vector2(10.0f, -10.0f), 0.05f, TimeSpan.TicksPerSecond * 2);
        HandPoseOutput extremeOut = solver.Process(extreme, settings, 1f / 60f, isFaceTrackingLost: false);
        Assert.InRange(extremeOut.LeftArm.WristOffsetFromHeadMeters.X, -0.65f, 0.65f);
        Assert.InRange(extremeOut.LeftArm.WristOffsetFromHeadMeters.Y, -0.75f, 0.45f);
        Assert.InRange(extremeOut.LeftArm.WristOffsetFromHeadMeters.Z, 0.06f, 0.48f);
    }

    [Theory]
    [InlineData(0.14f, 0.14f)] // Lalafell (0.28m)
    [InlineData(0.38f, 0.34f)] // Roegadyn (0.72m)
    public void SolveTwoBoneArmIk_ReachesTargetsAcrossLalafellAndRoegadynArmLengths(float upperLen, float forearmLen)
    {
        Vector3 shoulder = new(0.15f, 1.0f, 0f);
        Vector3 anchor = new(0f, 1.15f, 0f);
        Vector3 offset = new(0.20f, -0.10f, 0.30f);

        HandRigSolver.SolveTwoBoneArmIk(
            shoulder,
            anchor,
            upperLen,
            forearmLen,
            Quaternion.Identity,
            offset,
            Quaternion.Identity,
            isLeft: true,
            armGain: 1.0f,
            out Quaternion clav,
            out Quaternion upper,
            out Quaternion forearm,
            out Quaternion wrist);

        Assert.True(IsUnitFinite(clav));
        Assert.True(IsUnitFinite(upper));
        Assert.True(IsUnitFinite(forearm));
        Assert.True(IsUnitFinite(wrist));

        // Elbow bends downward relative to shoulder-to-wrist line (Y component of upper arm dir is negative).
        Vector3 upperDir = Vector3.Transform(Vector3.UnitX, upper);
        Assert.True(upperDir.Y < 0f, $"Expected downward elbow bend, got upperDir={upperDir}");

        // Far unreachable target clamps smoothly without NaN.
        HandRigSolver.SolveTwoBoneArmIk(
            shoulder,
            anchor,
            upperLen,
            forearmLen,
            Quaternion.Identity,
            new Vector3(5f, 5f, 5f),
            Quaternion.Identity,
            isLeft: false,
            armGain: 1.0f,
            out Quaternion clavFar,
            out Quaternion upperFar,
            out Quaternion forearmFar,
            out Quaternion wristFar);

        Assert.True(IsUnitFinite(clavFar));
        Assert.True(IsUnitFinite(upperFar));
        Assert.True(IsUnitFinite(forearmFar));
        Assert.True(IsUnitFinite(wristFar));

        // Degenerate zero/NaN inputs remain finite.
        HandRigSolver.SolveTwoBoneArmIk(
            shoulder,
            shoulder,
            upperLen,
            forearmLen,
            Quaternion.Identity,
            new Vector3(float.NaN, 0f, 0f),
            Quaternion.Identity,
            isLeft: true,
            armGain: float.NaN,
            out Quaternion clavBad,
            out Quaternion upperBad,
            out Quaternion forearmBad,
            out Quaternion wristBad);

        Assert.True(IsUnitFinite(clavBad));
        Assert.True(IsUnitFinite(upperBad));
        Assert.True(IsUnitFinite(forearmBad));
        Assert.True(IsUnitFinite(wristBad));
    }

    [Fact]
    public void Process_VmcHandAndArmData_ConvertsUnityLhToFfxivRhAndSetsDirectArmMode()
    {
        Quaternion unityQ = Quaternion.Normalize(new Quaternion(0.1f, 0.2f, 0.3f, 0.9f));
        Quaternion converted = HandRigSolver.UnityToFfxiv(unityQ);
        Assert.Equal(unityQ.X, converted.X, 4);
        Assert.Equal(-unityQ.Y, converted.Y, 4);
        Assert.Equal(-unityQ.Z, converted.Z, 4);
        Assert.Equal(unityQ.W, converted.W, 4);

        // Positive curl around Z (tilting +X down toward -Y) for left finger.
        Quaternion curl45 = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -45f * DegToRad);
        var vmcLeft = new VmcHandSideData(
            UpperArm: Quaternion.CreateFromAxisAngle(Vector3.UnitY, 20f * DegToRad),
            LowerArm: Quaternion.CreateFromAxisAngle(Vector3.UnitY, 30f * DegToRad),
            Hand: Quaternion.Identity,
            IndexProximal: curl45,
            IndexIntermediate: curl45,
            IndexDistal: curl45);

        var snap = new HandTrackingSnapshot(null, null, vmcLeft, null, FaceAnchorMetadata.Invalid, TimeSpan.TicksPerSecond);
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with { EnableHands = true, HandSmoothing = 0f, EnableArmFollow = true };
        HandPoseOutput output = StepUntilRamped(solver, snap, settings);

        Assert.True(output.LeftArm.UseDirectArmRotations);
        Assert.True(output.LeftArm.ArmWeight > 0.99f);
        Assert.InRange(output.LeftHand.Index.McpCurlRad * RadToDeg, 40f, 50f);
        Assert.InRange(output.LeftHand.Index.PipCurlRad * RadToDeg, 40f, 50f);
        Assert.InRange(output.LeftHand.Index.DipCurlRad * RadToDeg, 40f, 50f);
    }

    [Fact]
    public void Process_ArmFollowDisabled_ZeroesArmWeightWhilePreservingFingersAndWrist()
    {
        var solver = new HandRigSolver();
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.75f, 0.5f), 0.4f, TimeSpan.TicksPerSecond);
        MacroSettings noArm = MacroSettings.Default with
        {
            EnableHands = true,
            EnableArmFollow = false,
            EnableWristRotation = true,
            HandSmoothing = 0f,
        };

        HandPoseOutput outNoArm = StepUntilRamped(solver, snap, noArm);
        Assert.Equal(0f, outNoArm.LeftArm.ArmWeight);
        Assert.True(outNoArm.LeftArm.WristWeight > 0.99f);
        Assert.True(outNoArm.LeftHand.Weight > 0.99f);

        MacroSettings noWrist = noArm with { EnableWristRotation = false };
        HandPoseOutput outNoWrist = solver.Process(snap, noWrist, 1f / 60f, isFaceTrackingLost: false);
        Assert.Equal(0f, outNoWrist.LeftArm.ArmWeight);
        Assert.Equal(0f, outNoWrist.LeftArm.WristWeight);
        Assert.True(outNoWrist.LeftHand.Weight > 0.99f);
    }

    [Fact]
    public void Process_PresenceRampInGraceHoldAndFadeOut_BehavesSmoothly()
    {
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            HandDropMode = HandDropMode.SmoothReturn,
            HandDropFadeSeconds = 1.0f,
        };
        long t = TimeSpan.TicksPerSecond;
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.7f, 0.5f), 0.4f, t);

        // RampUpSeconds = 0.25s with SmoothStep: at 0.125s -> progress 0.5 -> SmoothStep(0.5)=0.5.
        HandPoseOutput half = solver.Process(snap, settings, 0.125f, isFaceTrackingLost: false);
        Assert.Equal(0.5f, half.LeftHand.Weight, 2);

        t += TimeSpan.FromMilliseconds(125).Ticks;
        snap = snap with { TimestampUtcTicks = t };
        HandPoseOutput full = solver.Process(snap, settings, 0.125f, isFaceTrackingLost: false);
        Assert.Equal(1f, full.LeftHand.Weight, 3);

        // GraceHoldSeconds = 0.55s: missing hand holds at 1.0.
        HandPoseOutput held = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        held = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        Assert.Equal(1f, held.LeftHand.Weight, 3);

        // Cross grace (0.55s) by 0.20s into 1.0s fade -> progress=0.80 -> SmoothStep(0.80)=0.896 (slow smooth departure).
        HandPoseOutput earlyFade = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        Assert.InRange(earlyFade.LeftHand.Weight, 0.85f, 0.94f);

        // Step another 0.30s -> progress=0.50 -> SmoothStep(0.50)=0.50.
        HandPoseOutput midFade = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        midFade = solver.Process(null, settings, 0.05f, isFaceTrackingLost: false);
        Assert.Equal(0.50f, midFade.LeftHand.Weight, 2);

        // Complete fade.
        HandPoseOutput gone = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        gone = solver.Process(null, settings, 0.25f, isFaceTrackingLost: false);
        Assert.Equal(0f, gone.LeftHand.Weight, 4);
        Assert.False(gone.HasAnyActive);
    }

    [Fact]
    public void Process_FaceTrackingLost_FreezeHoldsAndFadeToNeutralFadesDown()
    {
        HandTrackingSnapshot staleSnap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.7f, 0.5f), 0.4f, TimeSpan.TicksPerSecond);

        // Freeze mode holds weights even when face tracking is lost with stale snapshot attached.
        var freezeSolver = new HandRigSolver();
        MacroSettings freezeSettings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            TrackingLostMode = TrackingLostMode.Freeze,
        };
        HandPoseOutput activeFreeze = StepUntilRamped(freezeSolver, staleSnap, freezeSettings);
        Assert.Equal(1f, activeFreeze.LeftHand.Weight, 3);

        HandPoseOutput frozen = freezeSolver.Process(staleSnap, freezeSettings, 0.25f, isFaceTrackingLost: true);
        Assert.Equal(1f, frozen.LeftHand.Weight, 3);
        Assert.Equal(1f, frozen.LeftArm.ArmWeight, 3);

        // FadeToNeutral MUST ignore stale snapshot reference when isFaceTrackingLost is true and fade to 0
        // (even if HandDropMode is HoldLastPose).
        var fadeSolver = new HandRigSolver();
        MacroSettings fadeSettings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            TrackingLostMode = TrackingLostMode.FadeToNeutral,
            HandDropMode = HandDropMode.HoldLastPose,
            HandDropFadeSeconds = 0.6f,
        };
        HandPoseOutput activeFade = StepUntilRamped(fadeSolver, staleSnap, fadeSettings);
        Assert.Equal(1f, activeFade.LeftHand.Weight, 3);

        HandPoseOutput fading = HandPoseOutput.Empty;
        for (int i = 0; i < 4; i++)
        {
            fading = fadeSolver.Process(staleSnap, fadeSettings, 0.2125f, isFaceTrackingLost: true);
        }

        Assert.InRange(fading.LeftHand.Weight, 0.2f, 0.8f);

        for (int i = 0; i < 4; i++)
        {
            fading = fadeSolver.Process(staleSnap, fadeSettings, 0.20f, isFaceTrackingLost: true);
        }

        Assert.Equal(0f, fading.LeftHand.Weight, 4);
        Assert.Equal(0f, fading.LeftArm.ArmWeight, 4);
        Assert.False(fading.HasAnyActive);
    }

    [Fact]
    public void Process_MirrorMode_SwapsLeftRightSidesAndReflectsOffsetAndRotations()
    {
        var solver = new HandRigSolver();
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.8f, 0.35f), 0.35f, TimeSpan.TicksPerSecond);

        MacroSettings unmirroredSettings = MacroSettings.Default with
        {
            EnableHands = true,
            EnableArmFollow = true,
            EnableWristRotation = true,
            HandSmoothing = 0f,
            MirrorMode = false,
        };
        HandPoseOutput unmirrored = StepUntilRamped(solver, snap, unmirroredSettings);

        MacroSettings mirroredSettings = unmirroredSettings with { MirrorMode = true };
        HandPoseOutput mirrored = solver.Process(snap, mirroredSettings, 1f / 60f, isFaceTrackingLost: false);

        Assert.Equal(unmirrored.LeftHand.Weight, mirrored.RightHand.Weight, 4);
        Assert.Equal(0f, mirrored.LeftHand.Weight, 4);
        Assert.Equal(-unmirrored.LeftArm.WristOffsetFromHeadMeters.X, mirrored.RightArm.WristOffsetFromHeadMeters.X, 4);
        Assert.Equal(unmirrored.LeftArm.WristOffsetFromHeadMeters.Y, mirrored.RightArm.WristOffsetFromHeadMeters.Y, 4);
        Assert.Equal(unmirrored.LeftArm.WristOffsetFromHeadMeters.Z, mirrored.RightArm.WristOffsetFromHeadMeters.Z, 4);

        Quaternion expectedWrist = TrackingPipeline.MirrorQuaternion(unmirrored.LeftArm.WristModelRotation);
        Assert.True(MathF.Abs(Quaternion.Dot(expectedWrist, mirrored.RightArm.WristModelRotation)) > 0.9999f);
    }

    [Fact]
    public void Process_HolisticPoseDrivesDirectArmsAndKeepsArmLiveWhenFingersDrop()
    {
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            EnableHolisticPose = true,
            EnableArmFollow = true,
            EnableWristRotation = true,
            HandSmoothing = 0f,
        };

        long t = TimeSpan.TicksPerSecond;
        PoseTrackingFrame pose = BuildPoseFrame(leftArmRaised: true, spineRollRad: 0f, spineYawRad: 0f, spinePitchRad: 0f);
        HandTrackingSnapshot withHand = BuildMediaPipeSnapshot(openHand: false, new Vector2(0.75f, 0.4f), 0.4f, t) with { Pose = pose };

        HandPoseOutput tracked = StepUntilRamped(solver, withHand, settings);
        Assert.True(tracked.LeftArm.UseDirectArmRotations);
        Assert.Equal(1f, tracked.LeftArm.ArmWeight, 3);
        Assert.Equal(1f, tracked.LeftArm.WristWeight, 3);
        Assert.Equal(1f, tracked.LeftHand.Weight, 3);
        Assert.True(tracked.LeftHand.Index.McpCurlRad > 0.8f);

        // Drop fine hand landmarks while Pose still tracks the raised arm.
        HandPoseOutput poseOnly = HandPoseOutput.Empty;
        for (int i = 0; i < 6; i++)
        {
            t += TimeSpan.FromMilliseconds(200).Ticks;
            var snapPoseOnly = new HandTrackingSnapshot(null, null, null, null, FaceAnchorMetadata.Invalid, t, pose);
            poseOnly = solver.Process(snapPoseOnly, settings, 0.20f, isFaceTrackingLost: false);
        }

        Assert.Equal(1f, poseOnly.LeftArm.ArmWeight, 3);
        Assert.Equal(1f, poseOnly.LeftArm.WristWeight, 3);
        Assert.Equal(1f, poseOnly.LeftHand.Weight, 3);
        Assert.Equal(HandPoseTarget.RelaxedRest.Index.McpCurlRad, poseOnly.LeftHand.Index.McpCurlRad, 2);
        Assert.Equal(HandPoseTarget.RelaxedRest.Middle.PipCurlRad, poseOnly.LeftHand.Middle.PipCurlRad, 2);
    }

    [Fact]
    public void Process_HoldLastPoseAndRelaxAtSides_AvoidResettingToZeroWhileFaceActive()
    {
        long t = TimeSpan.TicksPerSecond;
        PoseTrackingFrame pose = BuildPoseFrame(leftArmRaised: true, spineRollRad: 0f, spineYawRad: 0f, spinePitchRad: 0f);
        HandTrackingSnapshot snap = BuildMediaPipeSnapshot(openHand: false, new Vector2(0.75f, 0.4f), 0.4f, t) with { Pose = pose };

        var holdSolver = new HandRigSolver();
        MacroSettings holdSettings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            HandDropMode = HandDropMode.HoldLastPose,
            HandDropFadeSeconds = 0.8f,
        };
        HandPoseOutput trackedHold = StepUntilRamped(holdSolver, snap, holdSettings);
        Assert.Equal(1f, trackedHold.LeftArm.ArmWeight, 3);

        HandPoseOutput held = HandPoseOutput.Empty;
        for (int i = 0; i < 10; i++)
        {
            held = holdSolver.Process(null, holdSettings, 0.20f, isFaceTrackingLost: false);
        }

        Assert.Equal(1f, held.LeftArm.ArmWeight, 3);
        Assert.Equal(1f, held.LeftArm.WristWeight, 3);
        Assert.Equal(1f, held.LeftHand.Weight, 3);
        Assert.Equal(HandPoseTarget.RelaxedRest.Index.McpCurlRad, held.LeftHand.Index.McpCurlRad, 2);
        Assert.True(MathF.Abs(Quaternion.Dot(trackedHold.LeftArm.UpperArmModelRotation, held.LeftArm.UpperArmModelRotation)) > 0.999f);

        var relaxSolver = new HandRigSolver();
        MacroSettings relaxSettings = holdSettings with { HandDropMode = HandDropMode.RelaxAtSides, HandDropFadeSeconds = 0.6f };
        HandPoseOutput trackedRelax = StepUntilRamped(relaxSolver, snap, relaxSettings);

        HandPoseOutput relaxed = HandPoseOutput.Empty;
        for (int i = 0; i < 10; i++)
        {
            relaxed = relaxSolver.Process(null, relaxSettings, 0.20f, isFaceTrackingLost: false);
        }

        Assert.Equal(1f, relaxed.LeftArm.ArmWeight, 3);
        Assert.Equal(1f, relaxed.LeftHand.Weight, 3);
        Assert.Equal(HandPoseTarget.RelaxedRest.Index.McpCurlRad, relaxed.LeftHand.Index.McpCurlRad, 2);
        Assert.True(MathF.Abs(Quaternion.Dot(trackedRelax.LeftArm.UpperArmModelRotation, relaxed.LeftArm.UpperArmModelRotation)) < 0.95f);
    }

    [Fact]
    public void Process_ReacquireAfterDrop_BlendsSmoothlyInsteadOfTeleporting()
    {
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            HandSmoothing = 0f,
            HandDropMode = HandDropMode.SmoothReturn,
            HandDropFadeSeconds = 1.0f,
        };

        long t = TimeSpan.TicksPerSecond;
        HandTrackingSnapshot fist = BuildMediaPipeSnapshot(openHand: false, new Vector2(0.7f, 0.5f), 0.4f, t);
        HandPoseOutput fistOut = StepUntilRamped(solver, fist, settings);
        Assert.True(fistOut.LeftHand.Index.McpCurlRad > 0.8f);

        solver.Process(null, settings, 0.20f, isFaceTrackingLost: false);

        t += TimeSpan.FromMilliseconds(300).Ticks;
        HandTrackingSnapshot open = BuildMediaPipeSnapshot(openHand: true, new Vector2(0.7f, 0.5f), 0.4f, t);
        HandPoseOutput reentered = solver.Process(open, settings, 0.05f, isFaceTrackingLost: false);
        Assert.InRange(reentered.LeftHand.Index.McpCurlRad, 0.5f, fistOut.LeftHand.Index.McpCurlRad);

        for (int i = 0; i < 6; i++)
        {
            t += TimeSpan.FromMilliseconds(50).Ticks;
            reentered = solver.Process(open with { TimestampUtcTicks = t }, settings, 0.05f, isFaceTrackingLost: false);
        }

        Assert.True(reentered.LeftHand.Index.McpCurlRad < 0.15f);
    }

    [Fact]
    public void Process_SpineLean_CalibratesNeutralAndMirrors()
    {
        var solver = new HandRigSolver();
        MacroSettings settings = MacroSettings.Default with
        {
            EnableHands = true,
            EnableHolisticPose = true,
            EnableUpperBodyLean = true,
            HandSmoothing = 0f,
            MirrorMode = false,
        };

        long t = TimeSpan.TicksPerSecond;
        PoseTrackingFrame neutralTilted = BuildPoseFrame(leftArmRaised: false, spineRollRad: 0.12f, spineYawRad: 0f, spinePitchRad: 0f);
        var neutralSnap = new HandTrackingSnapshot(null, null, null, null, FaceAnchorMetadata.Invalid, t, neutralTilted);

        solver.BeginCalibration();
        for (int i = 0; i < 6; i++)
        {
            t += TimeSpan.FromMilliseconds(50).Ticks;
            solver.Process(neutralSnap with { TimestampUtcTicks = t }, settings, 0.05f, isFaceTrackingLost: false, isCalibrating: true);
        }

        solver.FinalizeCalibration();

        HandPoseOutput afterCalib = solver.Process(neutralSnap with { TimestampUtcTicks = t + 500_000 }, settings, 0.05f, isFaceTrackingLost: false);
        Assert.True(afterCalib.SpineWeight > 0.99f);
        (_, _, float rollAfterCalib) = TrackingPipeline.ExtractPitchYawRollDegrees(afterCalib.SpineRotationDelta);
        Assert.InRange(rollAfterCalib, -1.0f, 1.0f);

        PoseTrackingFrame leaned = BuildPoseFrame(leftArmRaised: false, spineRollRad: 0.27f, spineYawRad: 0f, spinePitchRad: 0f);
        var leanedSnap = new HandTrackingSnapshot(null, null, null, null, FaceAnchorMetadata.Invalid, t + 1_000_000, leaned);
        HandPoseOutput unmirrored = solver.Process(leanedSnap, settings, 0.05f, isFaceTrackingLost: false);
        HandPoseOutput mirrored = solver.Process(leanedSnap, settings with { MirrorMode = true }, 0.05f, isFaceTrackingLost: false);

        (_, _, float rollU) = TrackingPipeline.ExtractPitchYawRollDegrees(unmirrored.SpineRotationDelta);
        (_, _, float rollM) = TrackingPipeline.ExtractPitchYawRollDegrees(mirrored.SpineRotationDelta);
        Assert.True(MathF.Abs(rollU) > 5f, $"Expected non-trivial spine roll, got {rollU}");
        Assert.Equal(-rollU, rollM, 2);
    }

    private static HandPoseOutput StepUntilRamped(HandRigSolver solver, HandTrackingSnapshot snap, MacroSettings settings)
    {
        HandPoseOutput output = HandPoseOutput.Empty;
        long ticks = snap.TimestampUtcTicks;
        for (int i = 0; i < 8; i++)
        {
            output = solver.Process(snap with { TimestampUtcTicks = ticks + (i * TimeSpan.FromMilliseconds(40).Ticks) }, settings, 0.05f, isFaceTrackingLost: false);
        }

        return output;
    }

    private static PoseTrackingFrame BuildPoseFrame(bool leftArmRaised, float spineRollRad, float spineYawRad, float spinePitchRad)
    {
        var lm = new PoseLandmark3D[PoseTrackingFrame.LandmarkCount];
        for (int i = 0; i < lm.Length; i++)
        {
            lm[i] = new PoseLandmark3D(Vector3.Zero, 0.9f, 0.9f);
        }

        Quaternion spineRotFfxiv = Quaternion.CreateFromYawPitchRoll(spineYawRad, spinePitchRad, spineRollRad);
        Vector3 shL = Vector3.Transform(new Vector3(0.20f, 0.50f, 0f), spineRotFfxiv);
        Vector3 shR = Vector3.Transform(new Vector3(-0.20f, 0.50f, 0f), spineRotFfxiv);
        Vector3 hipL = new(0.12f, 0f, 0f);
        Vector3 hipR = new(-0.12f, 0f, 0f);

        static Vector3 FfxivToMp(Vector3 v) => new(v.X, -v.Y, -v.Z);

        lm[11] = new PoseLandmark3D(FfxivToMp(shL), 0.95f, 0.95f);
        lm[12] = new PoseLandmark3D(FfxivToMp(shR), 0.95f, 0.95f);
        lm[23] = new PoseLandmark3D(FfxivToMp(hipL), 0.95f, 0.95f);
        lm[24] = new PoseLandmark3D(FfxivToMp(hipR), 0.95f, 0.95f);

        if (leftArmRaised)
        {
            lm[13] = new PoseLandmark3D(FfxivToMp(shL + new Vector3(0.25f, 0.10f, 0.10f)), 0.95f, 0.95f);
            lm[15] = new PoseLandmark3D(FfxivToMp(shL + new Vector3(0.30f, 0.32f, 0.25f)), 0.95f, 0.95f);
        }
        else
        {
            lm[13] = new PoseLandmark3D(FfxivToMp(shL + new Vector3(0.05f, -0.28f, 0.02f)), 0.95f, 0.95f);
            lm[15] = new PoseLandmark3D(FfxivToMp(shL + new Vector3(0.08f, -0.52f, 0.08f)), 0.95f, 0.95f);
        }

        lm[14] = new PoseLandmark3D(FfxivToMp(shR + new Vector3(-0.05f, -0.28f, 0.02f)), 0.95f, 0.95f);
        lm[16] = new PoseLandmark3D(FfxivToMp(shR + new Vector3(-0.08f, -0.52f, 0.08f)), 0.95f, 0.95f);

        Assert.True(PoseTrackingFrame.TryCreate(lm, 0.95f, out PoseTrackingFrame? frame));
        return frame!;
    }

    private static HandTrackingSnapshot BuildMediaPipeSnapshot(bool openHand, Vector2 wristNorm, float depthMeters, long ticks)
    {
        // Build a synthetic left hand in MediaPipe world coordinates (+X left, +Y down, +Z away).
        // In FFXIV (+X left, +Y up, +Z forward): palm flat pointing +X, palm down (back = +Y), thumb forward (+Z).
        // Therefore MediaPipe Y is negated (back = -Y) and MediaPipe Z is negated (thumb = -Z).
        var lm = new Vector3[21];
        lm[0] = Vector3.Zero;

        // Thumb chain
        lm[1] = new Vector3(0.02f, -0.005f, -0.02f);
        lm[2] = new Vector3(0.04f, 0.005f, -0.04f);
        lm[3] = new Vector3(0.06f, 0.015f, -0.05f);
        lm[4] = new Vector3(0.08f, 0.020f, -0.055f);

        SetFinger(lm, 5, new Vector3(0.08f, 0f, -0.03f), openHand);
        SetFinger(lm, 9, new Vector3(0.085f, 0f, -0.01f), openHand);
        SetFinger(lm, 13, new Vector3(0.08f, 0f, 0.01f), openHand);
        SetFinger(lm, 17, new Vector3(0.072f, 0f, 0.03f), openHand);

        Assert.True(SingleHandFrame.TryCreate(lm, wristNorm, depthMeters, 0.95f, out SingleHandFrame? left));
        var anchor = new FaceAnchorMetadata(
            IsValid: true,
            HeadPositionMeters: new Vector3(0f, 0f, 0.55f),
            FocalLengthPixels: 640f,
            ImageWidth: 640,
            ImageHeight: 480);
        return new HandTrackingSnapshot(left, null, null, null, anchor, ticks);
    }

    private static void SetFinger(Vector3[] lm, int mcpIdx, Vector3 mcp, bool open)
    {
        lm[mcpIdx] = mcp;
        if (open)
        {
            lm[mcpIdx + 1] = mcp + new Vector3(0.035f, 0f, 0f);
            lm[mcpIdx + 2] = mcp + new Vector3(0.060f, 0f, 0f);
            lm[mcpIdx + 3] = mcp + new Vector3(0.082f, 0f, 0f);
        }
        else
        {
            // Curled downward in FFXIV (-Y) => +Y in MediaPipe world coordinates.
            lm[mcpIdx + 1] = mcp + new Vector3(0.004f, 0.035f, 0f);
            lm[mcpIdx + 2] = mcp + new Vector3(-0.020f, 0.035f, 0f);
            lm[mcpIdx + 3] = mcp + new Vector3(-0.020f, 0.012f, 0f);
        }
    }

    private static bool IsUnitFinite(Quaternion q)
    {
        return float.IsFinite(q.X) && float.IsFinite(q.Y) && float.IsFinite(q.Z) && float.IsFinite(q.W)
            && MathF.Abs(q.Length() - 1f) < 1e-3f;
    }
}
