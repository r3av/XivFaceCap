using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class BodyHandRigSolverTests
{
    private const float DegToRad = MathF.PI / 180f;

    [Fact]
    public void NeutralTPose_ProducesIdentitySpineAndArms()
    {
        var solver = new BodyHandRigSolver();
        BodyPoseFrame pose = MakeTPose();
        var settings = MacroSettings.Default with { Smoothing = 0f, MirrorMode = false };

        BodyPoseOutput output = StepToFullPresence(solver, pose, null, null, settings);

        Assert.True(output.HasAnyActive);
        Assert.True(output.SpineWeight > 0.99f);
        Assert.True(AngleDegrees(output.SpineRotationDelta) < 0.5f);
        Assert.True(AngleDegrees(output.LeftArm.UpperArmModelRotation) < 0.5f);
        Assert.True(AngleDegrees(output.LeftArm.ForearmModelRotation) < 0.5f);
        Assert.True(AngleDegrees(output.RightArm.UpperArmModelRotation) < 0.5f);
        Assert.True(AngleDegrees(output.RightArm.ForearmModelRotation) < 0.5f);
    }

    [Theory]
    [InlineData(true, 0f, 1f, 0f)]
    [InlineData(true, 0f, 0f, 1f)]
    [InlineData(true, 0f, -1f, 0f)]
    [InlineData(false, 0f, 1f, 0f)]
    [InlineData(false, 0f, 0f, 1f)]
    [InlineData(false, 0f, -1f, 0f)]
    public void ArmDirections_RotateCanonicalLimbAxisOntoTarget(bool isLeft, float tx, float ty, float tz)
    {
        var solver = new BodyHandRigSolver();
        Vector3 targetFfxiv = Vector3.Normalize(new Vector3(tx, ty, tz));
        BodyPoseFrame pose = MakeCustomArmPose(isLeft, targetFfxiv, targetFfxiv);
        var settings = MacroSettings.Default with { Smoothing = 0f, MirrorMode = false };

        BodyPoseOutput output = StepToFullPresence(solver, pose, null, null, settings);
        ArmPoseTarget arm = isLeft ? output.LeftArm : output.RightArm;
        Vector3 canonAxis = isLeft ? Vector3.UnitX : -Vector3.UnitX;

        Vector3 rotatedUpper = Vector3.Transform(canonAxis, arm.UpperArmModelRotation);
        Vector3 rotatedFore = Vector3.Transform(canonAxis, arm.ForearmModelRotation);

        Assert.True(Vector3.Dot(rotatedUpper, targetFfxiv) > 0.99f, $"Upper arm dot was {Vector3.Dot(rotatedUpper, targetFfxiv)}");
        Assert.True(Vector3.Dot(rotatedFore, targetFfxiv) > 0.99f, $"Forearm dot was {Vector3.Dot(rotatedFore, targetFfxiv)}");
    }

    [Fact]
    public void ElbowBendAndPronationTwist_FollowAnatomicalDirections()
    {
        var solver = new BodyHandRigSolver();
        // Left upper arm pointing left (+X), forearm bent straight forward (+Z).
        BodyPoseFrame pose = MakeCustomArmPose(isLeft: true, Vector3.UnitX, Vector3.UnitZ);
        // Left hand with handOut = +Z: radial = -X -> palmBack = +Y; radial = -Y -> palmBack = -X; radial = +Y -> palmBack = +X.
        HandLandmarksFrame palmNormalUp = MakeHand(isLeft: true, handOut: Vector3.UnitZ, radial: -Vector3.UnitX, curlRad: 0f);
        HandLandmarksFrame palmNormalNegX = MakeHand(isLeft: true, handOut: Vector3.UnitZ, radial: -Vector3.UnitY, curlRad: 0f);
        HandLandmarksFrame palmNormalPosX = MakeHand(isLeft: true, handOut: Vector3.UnitZ, radial: Vector3.UnitY, curlRad: 0f);
        var settings = MacroSettings.Default with { Smoothing = 0f, MirrorMode = false };

        BodyPoseOutput outUp = StepToFullPresence(solver, pose, palmNormalUp, null, settings);
        Vector3 foreUp = Vector3.Transform(Vector3.UnitY, outUp.LeftArm.ForearmModelRotation);
        Assert.True(foreUp.Y > 0.8f, $"Expected forearm dorsal up near +Y, got {foreUp}");

        solver.ResetFilters();
        BodyPoseOutput outNegX = StepToFullPresence(solver, pose, palmNormalNegX, null, settings);
        Vector3 foreNegX = Vector3.Transform(Vector3.UnitY, outNegX.LeftArm.ForearmModelRotation);
        Assert.True(foreNegX.X < -0.5f, $"Expected forearm twist toward -X, got {foreNegX}");

        solver.ResetFilters();
        BodyPoseOutput outPosX = StepToFullPresence(solver, pose, palmNormalPosX, null, settings);
        Vector3 forePosX = Vector3.Transform(Vector3.UnitY, outPosX.LeftArm.ForearmModelRotation);
        Assert.True(forePosX.X > 0.5f, $"Expected forearm twist toward +X, got {forePosX}");
    }

    [Fact]
    public void Fingers_OpenHandNearZeroAndFistHighCurl()
    {
        var solver = new BodyHandRigSolver();
        var settings = MacroSettings.Default with { Smoothing = 0f, MirrorMode = false };

        HandLandmarksFrame openHand = MakeHand(isLeft: true, handOut: Vector3.UnitX, radial: Vector3.UnitZ, curlRad: 0f);
        BodyPoseOutput openOut = StepToFullPresence(solver, null, openHand, null, settings);
        Assert.True(MathF.Abs(openOut.LeftHand.Index.McpCurlRad) < 0.08f);
        Assert.True(openOut.LeftHand.Index.PipCurlRad < 0.08f);
        Assert.True(openOut.LeftHand.Middle.DipCurlRad < 0.08f);
        // Hands-only mode leaves arms untouched when BodyPose is absent.
        Assert.Equal(0f, openOut.LeftArm.UpperArmWeight);

        solver.ResetFilters();
        HandLandmarksFrame fistHand = MakeHand(isLeft: true, handOut: Vector3.UnitX, radial: Vector3.UnitZ, curlRad: 75f * DegToRad);
        BodyPoseOutput fistOut = StepToFullPresence(solver, null, fistHand, null, settings);
        Assert.True(fistOut.LeftHand.Index.McpCurlRad > 0.9f, $"Expected high MCP curl, got {fistOut.LeftHand.Index.McpCurlRad}");
        Assert.True(fistOut.LeftHand.Index.PipCurlRad > 0.9f, $"Expected high PIP curl, got {fistOut.LeftHand.Index.PipCurlRad}");
        Assert.True(fistOut.LeftHand.Index.DipCurlRad > 0.9f, $"Expected high DIP curl, got {fistOut.LeftHand.Index.DipCurlRad}");
        Assert.True(fistOut.LeftHand.ThumbDistalCurlRad > 0.6f, $"Expected thumb curl, got {fistOut.LeftHand.ThumbDistalCurlRad}");
    }

    [Fact]
    public void SpineAngles_MatchHeadConventionAndSuppressPitchWhenHipsOccluded()
    {
        var solver = new BodyHandRigSolver();
        var settings = MacroSettings.Default with { Smoothing = 0f, MirrorMode = false };

        // Twist shoulders +25 deg yaw (character turns left: left shoulder moves to -Z, right shoulder to +Z).
        float yaw = 25f * DegToRad;
        Vector3 shL = new(0.2f * MathF.Cos(yaw), 0.5f, -0.2f * MathF.Sin(yaw));
        Vector3 shR = new(-0.2f * MathF.Cos(yaw), 0.5f, 0.2f * MathF.Sin(yaw));
        // Lean shoulders forward (+Z) with visible hips.
        Vector3 hipL = new(0.15f, 0f, -0.2f);
        Vector3 hipR = new(-0.15f, 0f, -0.2f);
        BodyPoseFrame visibleHips = MakeSpinePose(shL, shR, hipL, hipR, hipVis: 0.9f);
        BodyPoseOutput outVis = StepToFullPresence(solver, visibleHips, null, null, settings);
        (float pVis, float yVis, _) = TrackingPipeline.ExtractPitchYawRollDegrees(outVis.SpineRotationDelta);
        Assert.InRange(yVis, 22f, 28f);
        Assert.True(pVis > 15f, $"Expected forward pitch > 15°, got {pVis}");

        // Same forward-leaning torso but hips invisible (seated webcam crop) -> pitch suppressed to 0°.
        solver.ResetFilters();
        BodyPoseFrame hiddenHips = MakeSpinePose(shL, shR, hipL, hipR, hipVis: 0.1f);
        BodyPoseOutput outHid = StepToFullPresence(solver, hiddenHips, null, null, settings);
        (float pHid, float yHid, _) = TrackingPipeline.ExtractPitchYawRollDegrees(outHid.SpineRotationDelta);
        Assert.InRange(yHid, 22f, 28f);
        Assert.InRange(pHid, -0.1f, 0.1f);
    }

    [Fact]
    public void MirrorMode_SwapsLeftAndRightAndReflectsAcrossYzPlane()
    {
        var solverUnmirrored = new BodyHandRigSolver();
        var solverMirrored = new BodyHandRigSolver();

        Vector3 leftDir = Vector3.Normalize(new Vector3(0.6f, 0.5f, 0.6f));
        BodyPoseFrame pose = MakeCustomArmPose(isLeft: true, leftDir, leftDir);
        HandLandmarksFrame leftFist = MakeHand(isLeft: true, Vector3.UnitX, Vector3.UnitZ, curlRad: 70f * DegToRad);

        BodyPoseOutput unmir = StepToFullPresence(
            solverUnmirrored, pose, leftFist, null,
            MacroSettings.Default with { Smoothing = 0f, MirrorMode = false });
        BodyPoseOutput mir = StepToFullPresence(
            solverMirrored, pose, leftFist, null,
            MacroSettings.Default with { Smoothing = 0f, MirrorMode = true });

        // Left hand fist appears on character's Right hand in Mirror Mode.
        Assert.True(unmir.LeftHand.Weight > 0.99f);
        Assert.Equal(0f, unmir.RightHand.Weight);
        Assert.True(mir.RightHand.Weight > 0.99f);
        Assert.Equal(0f, mir.LeftHand.Weight);
        Assert.Equal(unmir.LeftHand.Index.McpCurlRad, mir.RightHand.Index.McpCurlRad, 4);

        // Character's mirrored Right arm direction reflects X while preserving Y and Z.
        Vector3 rightRotated = Vector3.Transform(-Vector3.UnitX, mir.RightArm.UpperArmModelRotation);
        var expectedReflected = new Vector3(-leftDir.X, leftDir.Y, leftDir.Z);
        Assert.True(Vector3.Dot(rightRotated, expectedReflected) > 0.99f, $"Expected {expectedReflected}, got {rightRotated}");
    }

    [Fact]
    public void TrackingLost_FreezeVsFadeAndRenderRateInterpolation()
    {
        var solver = new BodyHandRigSolver();
        BodyPoseFrame neutral = MakeTPose();
        Vector3 raised = Vector3.Normalize(new Vector3(0.2f, 1f, 0f));
        BodyPoseFrame armUp = MakeCustomArmPose(isLeft: true, raised, raised);
        var smoothSettings = MacroSettings.Default with { Smoothing = 0.5f, MirrorMode = false, TrackingLostMode = TrackingLostMode.FadeToNeutral };

        // Ramp in with neutral pose first.
        StepToFullPresence(solver, neutral, null, null, smoothSettings);

        // Interpolate arm raise across 4x 120 FPS sub-ticks (packet arrives on sub0).
        float[] dots = new float[4];
        for (int i = 0; i < 4; i++)
        {
            BodyPoseOutput sub = solver.Process(armUp, null, null, smoothSettings, isNewPacket: i == 0, 1f / 30f, 1f / 120f, false, 0f, false);
            Vector3 dir = Vector3.Transform(Vector3.UnitX, sub.LeftArm.UpperArmModelRotation);
            dots[i] = dir.Y;
        }

        Assert.True(dots[1] > dots[0] && dots[2] > dots[1] && dots[3] > dots[2], $"Expected monotonic Y interpolation, got [{string.Join(", ", dots)}]");

        // FadeToNeutral shrinks weights proportionally.
        BodyPoseOutput faded = solver.Process(null, null, null, smoothSettings, isNewPacket: false, 1f / 60f, 1f / 60f, isTrackingLost: true, fadeT: 0.5f, isCalibrating: false);
        Assert.InRange(faded.LeftArm.UpperArmWeight, 0.45f, 0.55f);

        // Freeze holds last displayed weight & orientation.
        var freezeSettings = smoothSettings with { TrackingLostMode = TrackingLostMode.Freeze };
        BodyPoseOutput frozen = solver.Process(null, null, null, freezeSettings, isNewPacket: false, 1f / 60f, 1f / 60f, isTrackingLost: true, fadeT: 0.9f, isCalibrating: false);
        Assert.Equal(faded.LeftArm.UpperArmWeight, frozen.LeftArm.UpperArmWeight, 4);
    }

    private static BodyPoseOutput StepToFullPresence(
        BodyHandRigSolver solver,
        BodyPoseFrame? pose,
        HandLandmarksFrame? leftHand,
        HandLandmarksFrame? rightHand,
        MacroSettings settings)
    {
        BodyPoseOutput last = BodyPoseOutput.Empty;
        for (int i = 0; i < 12; i++)
        {
            last = solver.Process(
                pose, leftHand, rightHand, settings,
                isNewPacket: true,
                filterDeltaSeconds: 1f / 30f,
                renderDeltaSeconds: 1f / 30f,
                isTrackingLost: false,
                fadeT: 0f,
                isCalibrating: false);
        }

        return last;
    }

    private static PoseLandmark3D FromFfxiv(Vector3 ffxiv, float vis = 0.95f)
    {
        return new PoseLandmark3D(new Vector3(ffxiv.X, -ffxiv.Y, -ffxiv.Z), vis);
    }

    private static BodyPoseFrame MakeTPose()
    {
        var pts = new PoseLandmark3D[BodyPoseFrame.LandmarkCount];
        pts[11] = FromFfxiv(new Vector3(0.2f, 0.5f, 0f));
        pts[12] = FromFfxiv(new Vector3(-0.2f, 0.5f, 0f));
        pts[13] = FromFfxiv(new Vector3(0.5f, 0.5f, 0f));
        pts[14] = FromFfxiv(new Vector3(-0.5f, 0.5f, 0f));
        pts[15] = FromFfxiv(new Vector3(0.8f, 0.5f, 0f));
        pts[16] = FromFfxiv(new Vector3(-0.8f, 0.5f, 0f));
        pts[23] = FromFfxiv(new Vector3(0.15f, 0f, 0f));
        pts[24] = FromFfxiv(new Vector3(-0.15f, 0f, 0f));
        Assert.True(BodyPoseFrame.TryCreate(pts, out BodyPoseFrame? frame));
        return frame!;
    }

    private static BodyPoseFrame MakeCustomArmPose(bool isLeft, Vector3 upperDir, Vector3 foreDir)
    {
        var pts = new PoseLandmark3D[BodyPoseFrame.LandmarkCount];
        Vector3 shL = new(0.2f, 0.5f, 0f);
        Vector3 shR = new(-0.2f, 0.5f, 0f);
        pts[11] = FromFfxiv(shL);
        pts[12] = FromFfxiv(shR);
        pts[23] = FromFfxiv(new Vector3(0.15f, 0f, 0f));
        pts[24] = FromFfxiv(new Vector3(-0.15f, 0f, 0f));

        Vector3 elL = isLeft ? shL + (Vector3.Normalize(upperDir) * 0.3f) : shL + new Vector3(0.3f, 0f, 0f);
        Vector3 wrL = isLeft ? elL + (Vector3.Normalize(foreDir) * 0.25f) : elL + new Vector3(0.25f, 0f, 0f);
        Vector3 elR = !isLeft ? shR + (Vector3.Normalize(upperDir) * 0.3f) : shR + new Vector3(-0.3f, 0f, 0f);
        Vector3 wrR = !isLeft ? elR + (Vector3.Normalize(foreDir) * 0.25f) : elR + new Vector3(-0.25f, 0f, 0f);

        pts[13] = FromFfxiv(elL);
        pts[15] = FromFfxiv(wrL);
        pts[14] = FromFfxiv(elR);
        pts[16] = FromFfxiv(wrR);
        Assert.True(BodyPoseFrame.TryCreate(pts, out BodyPoseFrame? frame));
        return frame!;
    }

    private static BodyPoseFrame MakeSpinePose(Vector3 shL, Vector3 shR, Vector3 hipL, Vector3 hipR, float hipVis)
    {
        var pts = new PoseLandmark3D[BodyPoseFrame.LandmarkCount];
        pts[11] = FromFfxiv(shL);
        pts[12] = FromFfxiv(shR);
        pts[13] = FromFfxiv(shL + new Vector3(0.3f, 0f, 0f));
        pts[14] = FromFfxiv(shR + new Vector3(-0.3f, 0f, 0f));
        pts[15] = FromFfxiv(shL + new Vector3(0.55f, 0f, 0f));
        pts[16] = FromFfxiv(shR + new Vector3(-0.55f, 0f, 0f));
        pts[23] = FromFfxiv(hipL, hipVis);
        pts[24] = FromFfxiv(hipR, hipVis);
        Assert.True(BodyPoseFrame.TryCreate(pts, out BodyPoseFrame? frame));
        return frame!;
    }

    private static HandLandmarksFrame MakeHand(bool isLeft, Vector3 handOut, Vector3 radial, float curlRad)
    {
        Vector3 uOut = Vector3.Normalize(handOut);
        Vector3 rRaw = radial - (Vector3.Dot(radial, uOut) * uOut);
        Vector3 uThumb = Vector3.Normalize(rRaw);
        Vector3 uBack = isLeft
            ? Vector3.Normalize(Vector3.Cross(uThumb, uOut))
            : Vector3.Normalize(Vector3.Cross(uOut, uThumb));

        var lm = new Vector3[HandLandmarksFrame.LandmarkCount];
        Vector3 wrist = Vector3.Zero;
        lm[0] = new Vector3(wrist.X, -wrist.Y, -wrist.Z);

        void Set(int idx, Vector3 ffxiv) => lm[idx] = new Vector3(ffxiv.X, -ffxiv.Y, -ffxiv.Z);

        void PlaceFinger(int mcpIdx, float sideOffset, float fanOffsetRad)
        {
            Vector3 mcp = (uOut * 0.08f) + (uThumb * sideOffset);
            Vector3 dir0 = Vector3.Normalize((uOut * MathF.Cos(fanOffsetRad)) + (uThumb * MathF.Sin(fanOffsetRad)));
            Vector3 d1 = Vector3.Normalize((dir0 * MathF.Cos(curlRad)) - (uBack * MathF.Sin(curlRad)));
            Vector3 d2 = Vector3.Normalize((dir0 * MathF.Cos(curlRad * 2f)) - (uBack * MathF.Sin(curlRad * 2f)));
            Vector3 d3 = Vector3.Normalize((dir0 * MathF.Cos(curlRad * 3f)) - (uBack * MathF.Sin(curlRad * 3f)));
            Vector3 pip = mcp + (d1 * 0.035f);
            Vector3 dip = pip + (d2 * 0.025f);
            Vector3 tip = dip + (d3 * 0.020f);
            Set(mcpIdx, mcp);
            Set(mcpIdx + 1, pip);
            Set(mcpIdx + 2, dip);
            Set(mcpIdx + 3, tip);
        }

        PlaceFinger(5, 0.025f, 6f * DegToRad);
        PlaceFinger(9, 0.000f, 0f);
        PlaceFinger(13, -0.022f, -5f * DegToRad);
        PlaceFinger(17, -0.044f, -11f * DegToRad);

        // Thumb
        Vector3 th1 = (uOut * 0.02f) + (uThumb * 0.03f) - (uBack * 0.01f);
        Vector3 thDir1 = Vector3.Normalize((uOut * 0.72f) - (uBack * 0.48f) + (uThumb * 0.50f));
        Vector3 th2 = th1 + (thDir1 * 0.03f);
        Vector3 th3 = th2 + (thDir1 * 0.025f);
        Vector3 thDir2 = Vector3.Normalize((thDir1 * MathF.Cos(curlRad)) - (uBack * MathF.Sin(curlRad)));
        Vector3 th4 = th3 + (thDir2 * 0.02f);
        Set(1, th1);
        Set(2, th2);
        Set(3, th3);
        Set(4, th4);

        Assert.True(HandLandmarksFrame.TryCreate(lm, out HandLandmarksFrame? frame));
        return frame!;
    }

    private static float AngleDegrees(Quaternion q)
    {
        return PoseDeltaSolver.QuaternionToRotationVector(q).Length() * (180f / MathF.PI);
    }
}
