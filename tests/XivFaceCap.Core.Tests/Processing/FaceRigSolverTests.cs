using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class FaceRigSolverTests
{
    private const float DegToRad = MathF.PI / 180f;

    public static RigPoseProfile BuildSyntheticProfile()
    {
        // Mirrors Posegraph test_face_rig.py synthetic skeleton (jaw rotated -90° around Y so local Z opens jaw).
        Quaternion jawRefRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, -90f * DegToRad));
        Quaternion eyeCloseRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -30f * DegToRad));
        Quaternion eyeWideRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitZ, 8f * DegToRad));
        Quaternion squintLRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitX, -10f * DegToRad));
        Quaternion squintRRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitX, 10f * DegToRad));
        Quaternion jawOpenRot = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitZ, -18f * DegToRad));

        static float[] Q(Quaternion q) => [q.X, q.Y, q.Z, q.W];

        FaceRigBone Bone(
            string name,
            int parent,
            Vector3 refT,
            Quaternion refQ,
            Vector3? rotMin = null,
            Vector3? rotMax = null,
            Vector3? transMin = null,
            Vector3? transMax = null,
            float[]? trToRot = null)
        {
            Vector3 rLo = rotMin ?? Vector3.Zero;
            Vector3 rHi = rotMax ?? Vector3.Zero;
            Vector3 tLo = transMin ?? Vector3.Zero;
            Vector3 tHi = transMax ?? Vector3.Zero;
            return new FaceRigBone
            {
                Name = name,
                ParentIndex = parent,
                RefTranslation = [refT.X, refT.Y, refT.Z],
                RefRotation = Q(refQ),
                RotMin = [rLo.X, rLo.Y, rLo.Z],
                RotMax = [rHi.X, rHi.Y, rHi.Z],
                TransMin = [tLo.X, tLo.Y, tLo.Z],
                TransMax = [tHi.X, tHi.Y, tHi.Z],
                TransToRot = trToRot ?? new float[9],
            };
        }

        // Couple +Y translation on uslip_l to +X rotation (5° per 6mm ~= 14.54 rad/m).
        float[] cornerCoupling =
        [
            0f, 0f, 0f,
            14.54f, 0f, 0f,
            0f, 0f, 0f,
        ];

        var rig = new FaceRigData
        {
            AnimationsSampled = 4,
            FramesSampled = 12,
            SkeletonPath = "synthetic/face.sklb",
            Bones =
            [
                Bone("j_kao", -1, new(0f, 1.6f, 0.04f), Quaternion.Identity),
                Bone("j_f_face", 0, Vector3.Zero, Quaternion.Identity),
                Bone("j_f_eye_l", 1, new(0.03f, 0.03f, 0.08f), Quaternion.Identity, new(-0.48f, -0.48f, 0f), new(0.48f, 0.48f, 0f)),
                Bone("j_f_eye_r", 1, new(-0.03f, 0.03f, 0.08f), Quaternion.Identity, new(-0.48f, -0.48f, 0f), new(0.48f, 0.48f, 0f)),
                Bone("j_f_mab_l", 1, new(0.03f, 0.03f, 0.08f), Quaternion.Identity),
                Bone("j_f_mab_r", 1, new(-0.03f, 0.03f, 0.08f), Quaternion.Identity),
                Bone("j_f_mabup_01_l", 4, new(0f, 0.005f, 0f), Quaternion.Identity, new(0f, 0f, -30f * DegToRad), new(0f, 0f, 8f * DegToRad)),
                Bone("j_f_mabup_01_r", 5, new(0f, 0.005f, 0f), Quaternion.Identity, new(0f, 0f, -30f * DegToRad), new(0f, 0f, 8f * DegToRad)),
                Bone("j_f_mabdn_01_l", 4, new(0f, -0.005f, 0f), Quaternion.Identity, new(-10f * DegToRad, 0f, 0f), Vector3.Zero),
                Bone("j_f_mabdn_01_r", 5, new(0f, -0.005f, 0f), Quaternion.Identity, Vector3.Zero, new(10f * DegToRad, 0f, 0f)),
                Bone("j_f_ago", 1, new(0f, -0.03f, 0.02f), jawRefRot, new(0f, 0f, -18f * DegToRad), Vector3.Zero, new(-0.004f, 0f, -0.004f), new(0.004f, 0f, 0.004f)),
                Bone("j_f_uslip_l", 1, new(0.025f, -0.05f, 0.08f), Quaternion.Identity, new(-0.15f, -0.15f, -0.15f), new(0.15f, 0.15f, 0.15f), new(-0.008f, -0.006f, -0.006f), new(0.008f, 0.006f, 0.006f), cornerCoupling),
                Bone("j_f_uslip_r", 1, new(-0.025f, -0.05f, 0.08f), Quaternion.Identity, new(-0.15f, -0.15f, -0.15f), new(0.15f, 0.15f, 0.15f), new(-0.008f, -0.006f, -0.006f), new(0.008f, 0.006f, 0.006f)),
                Bone("j_f_dlip_01_l", 10, new(0.01f, -0.03f, 0.06f), Quaternion.Identity, new(-0.1f, -0.1f, -0.1f), new(0.1f, 0.1f, 0.1f), new(-0.01f, -0.02f, -0.01f), new(0.01f, 0.02f, 0.01f)),
                Bone("j_f_mayu_l", 1, new(0.025f, 0.055f, 0.075f), Quaternion.Identity, Vector3.Zero, Vector3.Zero, new(-0.004f, -0.006f, -0.004f), new(0.004f, 0.006f, 0.004f)),
                Bone("j_f_umlip_01", 1, new(0f, -0.045f, 0.09f), Quaternion.Identity, Vector3.Zero, Vector3.Zero, new(-0.004f, -0.006f, -0.008f), new(0.004f, 0.006f, 0.008f)),
            ],
            Extremes = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["close_l"] = [new BoneDeltaEntry { BoneName = "j_f_mabup_01_l", Rotation = Q(eyeCloseRot) }],
                ["close_r"] = [new BoneDeltaEntry { BoneName = "j_f_mabup_01_r", Rotation = Q(eyeCloseRot) }],
                ["wide_l"] = [new BoneDeltaEntry { BoneName = "j_f_mabup_01_l", Rotation = Q(eyeWideRot) }],
                ["wide_r"] = [new BoneDeltaEntry { BoneName = "j_f_mabup_01_r", Rotation = Q(eyeWideRot) }],
                ["squint_l"] = [new BoneDeltaEntry { BoneName = "j_f_mabdn_01_l", Rotation = Q(squintLRot) }],
                ["squint_r"] = [new BoneDeltaEntry { BoneName = "j_f_mabdn_01_r", Rotation = Q(squintRRot) }],
                ["jaw"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Rotation = Q(jawOpenRot) }],
            },
        };

        return new RigPoseProfile
        {
            Id = "synthetic_posegraph_rig",
            Name = "Synthetic Posegraph Rig",
            ReferenceHeadScale = 1.0f,
            Source = "posegraph-rig",
            FaceRig = rig,
        };
    }

    private static float GetAxisAngleDeg(IReadOnlyList<BoneDelta> deltas, string boneName, int axis)
    {
        BoneDelta? match = deltas.FirstOrDefault(d => d.BoneName == boneName);
        if (match is null)
        {
            return 0f;
        }

        Vector3 rv = QuaternionMath.QuaternionToRotationVector(match.Value.RotationDelta);
        float rad = axis switch
        {
            0 => rv.X,
            1 => rv.Y,
            _ => rv.Z,
        };
        return rad * (180f / MathF.PI);
    }

    private static BoneDelta? FindBone(IReadOnlyList<BoneDelta> deltas, string boneName)
    {
        for (int i = 0; i < deltas.Count; i++)
        {
            if (deltas[i].BoneName == boneName)
            {
                return deltas[i];
            }
        }

        return null;
    }

    [Fact]
    public void NeutralWeights_EmitZeroDeltas()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        Assert.True(solver.HasRig);
        Assert.True(solver.FollowBindingCount > 0);

        var weights = new float[BlendShapeNames.Count];
        IReadOnlyList<BoneDelta> deltas = solver.SolveFromBlendShapes(weights, MacroSettings.Default, actorHeadScale: 1.0f);

        Assert.Empty(deltas);
    }

    [Fact]
    public void SingleEyeClose_MovesOnlyLeftLidAndClampsAtGameLimit()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.EyeBlinkLeft] = 1.0f;

        IReadOnlyList<BoneDelta> deltas = solver.SolveFromBlendShapes(
            weights, MacroSettings.Default with { ExpressionStrength = 2.0f }, 1.0f);

        Assert.InRange(GetAxisAngleDeg(deltas, "j_f_mabup_01_l", 2), -30.05f, -29.95f);
        Assert.Null(FindBone(deltas, "j_f_mabup_01_r"));
    }

    [Fact]
    public void MouthCorner_CouplesTranslationToRotationAndClampsAtGameLimit()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.8f;

        IReadOnlyList<BoneDelta> deltas = solver.SolveFromBlendShapes(weights, MacroSettings.Default, 1.0f);
        BoneDelta? leftCorner = FindBone(deltas, "j_f_uslip_l");
        Assert.NotNull(leftCorner);
        Assert.True(leftCorner.Value.TranslationDelta.Y > 0.001f);
        Assert.True(GetAxisAngleDeg(deltas, "j_f_uslip_l", 0) > 0.5f);
        Assert.Null(FindBone(deltas, "j_f_uslip_r"));

        // Overdriven gain must clamp at bone's game-legal TransMax.Y (0.006m).
        IReadOnlyList<BoneDelta> clamped = solver.SolveFromBlendShapes(
            weights, MacroSettings.Default with { ExpressionStrength = 2.0f, MouthGain = 2.0f }, 1.0f);
        Assert.InRange(FindBone(clamped, "j_f_uslip_l")!.Value.TranslationDelta.Y, 0.00599f, 0.00601f);
    }

    [Fact]
    public void GroupToggle_DisablesOnlyThatGroup()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.EyeBlinkLeft] = 1.0f;
        weights[(int)BlendShapeId.JawOpen] = 0.6f;

        IReadOnlyList<BoneDelta> deltas = solver.SolveFromBlendShapes(
            weights, MacroSettings.Default with { EnableEyes = false }, 1.0f);

        Assert.Null(FindBone(deltas, "j_f_mabup_01_l"));
        Assert.True(GetAxisAngleDeg(deltas, "j_f_ago", 2) < -5f);
    }

    [Fact]
    public void ComputeConjugateGaze_FollowsVisibleEyeOn60DegreeProfile()
    {
        var weights = new float[BlendShapeNames.Count];
        // Left eye occluded reports looking right (negative toward-left); right eye visible reports looking left (positive).
        weights[(int)BlendShapeId.EyeLookInLeft] = 0.8f;
        weights[(int)BlendShapeId.EyeLookInRight] = 0.5f;

        Quaternion turnedLeft60 = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, 60f * DegToRad));
        Quaternion gaze = FaceRigSolver.ComputeConjugateGaze(weights, turnedLeft60, 27.5f);
        (_, float yawDeg, _) = TrackingPipeline.ExtractPitchYawRollDegrees(gaze);

        Assert.True(yawDeg > 5f, $"Expected positive yaw following visible right eye, got {yawDeg}.");
    }

    [Fact]
    public void SolveFromBlendShapes_ProducesClampedAsymmetricShapesAndFiltersNonExpressionBones()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.8f;
        weights[(int)BlendShapeId.JawOpen] = 0.6f;
        weights[(int)BlendShapeId.EyeBlinkRight] = 1.0f;
        weights[(int)BlendShapeId.BrowOuterUpLeft] = 0.9f;
        weights[(int)BlendShapeId.MouthPucker] = 0.7f;

        IReadOnlyList<BoneDelta> deltas = solver.SolveFromBlendShapes(weights, MacroSettings.Default, 1.0f);

        Assert.NotEmpty(deltas);
        Assert.True(FindBone(deltas, "j_f_uslip_l")!.Value.TranslationDelta.Y > 0.001f);
        Assert.True(GetAxisAngleDeg(deltas, "j_f_ago", 2) < -5f);
        Assert.InRange(GetAxisAngleDeg(deltas, "j_f_mabup_01_r", 2), -30.05f, -29.95f);
        Assert.True(FindBone(deltas, "j_f_mayu_l")!.Value.TranslationDelta.Y > 0.001f);
        Assert.True(FindBone(deltas, "j_f_umlip_01")!.Value.TranslationDelta.Z > 0.001f);

        // Must never emit root/head/eye bones.
        Assert.All(deltas, static d => Assert.True(DawntrailFacialBones.IsGenuineExpressionBone(d.BoneName)));
    }

    [Fact]
    public void ArkitLandmarkSynthesizer_GnmOpenXrDisplacementsAreSymmetricAndAnatomical()
    {
        var smileL = new float[BlendShapeNames.Count];
        smileL[(int)BlendShapeId.MouthSmileLeft] = 1f;
        Vector3 uslipSmileL = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("uslip", 1, smileL);
        Assert.True(uslipSmileL.X > 0.5f && uslipSmileL.Y > 0.8f && uslipSmileL.Z < -1.0f);

        var smileR = new float[BlendShapeNames.Count];
        smileR[(int)BlendShapeId.MouthSmileRight] = 1f;
        Vector3 uslipSmileR = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("uslip", -1, smileR);
        Assert.Equal(-uslipSmileL.X, uslipSmileR.X, 4);
        Assert.Equal(uslipSmileL.Y, uslipSmileR.Y, 4);
        Assert.Equal(uslipSmileL.Z, uslipSmileR.Z, 4);

        var pucker = new float[BlendShapeNames.Count];
        pucker[(int)BlendShapeId.MouthPucker] = 1f;
        Vector3 umlipPucker = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("umlip_01", 0, pucker);
        Assert.True(umlipPucker.Z > 0.5f);

        var browDown = new float[BlendShapeNames.Count];
        browDown[(int)BlendShapeId.BrowDownLeft] = 1f;
        Vector3 mayuDown = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("mayu", 1, browDown);
        Assert.True(mayuDown.X < -0.2f && mayuDown.Y < -0.2f);

        var puff = new float[BlendShapeNames.Count];
        puff[(int)BlendShapeId.CheekPuff] = 1f;
        Vector3 dhohoPuff = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("dhoho", 1, puff);
        Assert.True(dhohoPuff.Z > 0.8f);

        var sneer = new float[BlendShapeNames.Count];
        sneer[(int)BlendShapeId.NoseSneerLeft] = 1f;
        Vector3 hanaSneer = ArkitLandmarkSynthesizer.ComputeBoneDisplacementCm("hana", 1, sneer);
        Assert.True(hanaSneer.Y > 0.5f);
    }

    [Fact]
    public void SolveFromBlendShapes_BilabialMouthClose_DampsJawOpen()
    {
        var solver = new FaceRigSolver();
        solver.SetProfile(BuildSyntheticProfile());

        var openWeights = new float[BlendShapeNames.Count];
        openWeights[(int)BlendShapeId.JawOpen] = 0.6f;

        var sealedWeights = new float[BlendShapeNames.Count];
        sealedWeights[(int)BlendShapeId.JawOpen] = 0.6f;
        sealedWeights[(int)BlendShapeId.MouthClose] = 0.9f;

        IReadOnlyList<BoneDelta> open = solver.SolveFromBlendShapes(openWeights, MacroSettings.Default, 1.0f);
        IReadOnlyList<BoneDelta> sealedMouth = solver.SolveFromBlendShapes(sealedWeights, MacroSettings.Default, 1.0f);

        float openAngle = MathF.Abs(GetAxisAngleDeg(open, "j_f_ago", 2));
        float sealedAngle = MathF.Abs(GetAxisAngleDeg(sealedMouth, "j_f_ago", 2));
        Assert.True(openAngle > 5f, $"Expected open jaw rotation, got {openAngle}");
        Assert.True(sealedAngle < openAngle * 0.55f, $"Expected bilabial mouthClose to damp jaw: open={openAngle}, sealed={sealedAngle}");
    }

    [Fact]
    public void FaceSignalFilter_SpeechJawChannel_RespondsFasterThanBrowChannel()
    {
        var filter = new FaceSignalFilter();
        var zero = new float[BlendShapeNames.Count];
        var step = new float[BlendShapeNames.Count];
        step[(int)BlendShapeId.JawOpen] = 0.8f;
        step[(int)BlendShapeId.BrowInnerUp] = 0.8f;
        var outWeights = new float[BlendShapeNames.Count];

        // Seed at zero, then apply one 60 FPS step at moderate smoothing.
        filter.Filter(zero, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 0.6f, 1f / 60f, outWeights, out _, out _, out _);
        filter.Filter(step, Quaternion.Identity, Quaternion.Identity, Quaternion.Identity, 0.6f, 1f / 60f, outWeights, out _, out _, out _);

        Assert.True(
            outWeights[(int)BlendShapeId.JawOpen] > outWeights[(int)BlendShapeId.BrowInnerUp] + 0.05f,
            $"Expected JawOpen ({outWeights[(int)BlendShapeId.JawOpen]:0.000}) to track faster than BrowInnerUp ({outWeights[(int)BlendShapeId.BrowInnerUp]:0.000})");
    }
}
