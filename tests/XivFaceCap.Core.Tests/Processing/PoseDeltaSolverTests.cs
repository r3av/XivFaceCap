using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class PoseDeltaSolverTests
{
    [Fact]
    public void RotationVectorHelpers_RoundTripAndAreHemisphereInvariant()
    {
        Quaternion q = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(
            Vector3.Normalize(new Vector3(1f, -2f, 0.5f)),
            0.73f));
        Quaternion negQ = new(-q.X, -q.Y, -q.Z, -q.W);

        Vector3 v1 = PoseDeltaSolver.QuaternionToRotationVector(q);
        Vector3 v2 = PoseDeltaSolver.QuaternionToRotationVector(negQ);

        Assert.Equal(v1.X, v2.X, 5);
        Assert.Equal(v1.Y, v2.Y, 5);
        Assert.Equal(v1.Z, v2.Z, 5);

        Quaternion roundTrip = PoseDeltaSolver.RotationVectorToQuaternion(v1);
        Assert.True(MathF.Abs(Quaternion.Dot(q, roundTrip)) > 0.99999f);

        // Tiny angle Taylor stability
        Vector3 tiny = new(1e-5f, -2e-5f, 0.5e-5f);
        Quaternion tinyQ = PoseDeltaSolver.RotationVectorToQuaternion(tiny);
        Vector3 tinyBack = PoseDeltaSolver.QuaternionToRotationVector(tinyQ);
        Assert.Equal(tiny.X, tinyBack.X, 6);
        Assert.Equal(tiny.Y, tinyBack.Y, 6);
        Assert.Equal(tiny.Z, tinyBack.Z, 6);
    }

    [Fact]
    public void Solve_OverlappingRules_BlendsAxisAngleRotationVectorsAndTranslations()
    {
        Quaternion q1 = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 0.4f);
        Quaternion q2 = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 0.3f);

        var profile = new RigPoseProfile
        {
            Id = "overlap_test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0.0f, -0.01f, 0.0f],
                        Rotation = [q1.X, q1.Y, q1.Z, q1.W],
                    },
                ],
                ["jawLeft"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0.02f, 0.0f, 0.0f],
                        Rotation = [q2.X, q2.Y, q2.Z, q2.W],
                    },
                ],
            },
        };

        var solver = new PoseDeltaSolver();
        solver.SetProfile(profile);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.75f;
        weights[(int)BlendShapeId.JawLeft] = 0.50f;

        IReadOnlyList<BoneDelta> deltas = solver.Solve(weights, actorHeadScale: 1.0f);
        BoneDelta jaw = Assert.Single(deltas);

        Vector3 expectedRotVec = (PoseDeltaSolver.QuaternionToRotationVector(q1) * 0.75f)
            + (PoseDeltaSolver.QuaternionToRotationVector(q2) * 0.50f);
        Quaternion expectedRot = PoseDeltaSolver.RotationVectorToQuaternion(expectedRotVec);
        Vector3 expectedTrans = new(0.01f, -0.0075f, 0.0f);

        Assert.Equal("j_f_ago", jaw.BoneName);
        Assert.True(MathF.Abs(Quaternion.Dot(jaw.RotationDelta, expectedRot)) > 0.99999f);
        Assert.Equal(expectedTrans.X, jaw.TranslationDelta.X, 5);
        Assert.Equal(expectedTrans.Y, jaw.TranslationDelta.Y, 5);
        Assert.Equal(expectedTrans.Z, jaw.TranslationDelta.Z, 5);
    }

    [Fact]
    public void Solve_HemisphereFlippedProfileQuaternions_ProduceIdenticalOutput()
    {
        Quaternion q = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.Normalize(new Vector3(0.2f, 0.8f, -0.4f)), 0.55f));
        Quaternion negQ = new(-q.X, -q.Y, -q.Z, -q.W);

        var profilePos = new RigPoseProfile
        {
            Id = "pos",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["mouthSmileLeft"] =
                [
                    new BoneDeltaEntry { BoneName = "j_f_kuchi_l", Rotation = [q.X, q.Y, q.Z, q.W] },
                ],
            },
        };

        var profileNeg = new RigPoseProfile
        {
            Id = "neg",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["mouthSmileLeft"] =
                [
                    new BoneDeltaEntry { BoneName = "j_f_kuchi_l", Rotation = [negQ.X, negQ.Y, negQ.Z, negQ.W] },
                ],
            },
        };

        var solverPos = new PoseDeltaSolver();
        solverPos.SetProfile(profilePos);
        var solverNeg = new PoseDeltaSolver();
        solverNeg.SetProfile(profileNeg);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.6f;

        BoneDelta dPos = Assert.Single(solverPos.Solve(weights, 1.0f));
        BoneDelta dNeg = Assert.Single(solverNeg.Solve(weights, 1.0f));

        Assert.Equal(dPos.RotationDelta.X, dNeg.RotationDelta.X, 5);
        Assert.Equal(dPos.RotationDelta.Y, dNeg.RotationDelta.Y, 5);
        Assert.Equal(dPos.RotationDelta.Z, dNeg.RotationDelta.Z, 5);
        Assert.Equal(dPos.RotationDelta.W, dNeg.RotationDelta.W, 5);
    }

    [Fact]
    public void Solve_ScalesTranslationsByHeadScaleAndClampsExtremes()
    {
        var profile = new RigPoseProfile
        {
            Id = "scale_test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0.0f, -0.01f, 0.0f],
                        Rotation = [0f, 0f, 0f, 1f],
                    },
                ],
            },
        };

        var solver = new PoseDeltaSolver();
        solver.SetProfile(profile);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 1.0f;

        // Lalafell vs Roegadyn transfer
        BoneDelta small = Assert.Single(solver.Solve(weights, actorHeadScale: 0.7f));
        BoneDelta large = Assert.Single(solver.Solve(weights, actorHeadScale: 1.4f));
        Assert.Equal(-0.007f, small.TranslationDelta.Y, 5);
        Assert.Equal(-0.014f, large.TranslationDelta.Y, 5);

        // Extreme scale clamping to [0.25, 4.0]
        BoneDelta minClamped = Assert.Single(solver.Solve(weights, actorHeadScale: 0.01f));
        BoneDelta maxClamped = Assert.Single(solver.Solve(weights, actorHeadScale: 50.0f));
        Assert.Equal(-0.0025f, minClamped.TranslationDelta.Y, 5);
        Assert.Equal(-0.04f, maxClamped.TranslationDelta.Y, 5);
    }

    [Fact]
    public void Solve_ClampsExtremeRotationAndTranslationMagnitudes()
    {
        Quaternion bigRot1 = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 1.2f);
        Quaternion bigRot2 = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 1.2f);

        var profile = new RigPoseProfile
        {
            Id = "clamp_test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0f, -0.2f, 0f],
                        Rotation = [bigRot1.X, bigRot1.Y, bigRot1.Z, bigRot1.W],
                    },
                ],
                ["mouthFunnel"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0f, -0.2f, 0f],
                        Rotation = [bigRot2.X, bigRot2.Y, bigRot2.Z, bigRot2.W],
                    },
                ],
            },
        };

        var solver = new PoseDeltaSolver();
        solver.SetProfile(profile);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 1.0f;
        weights[(int)BlendShapeId.MouthFunnel] = 1.0f;

        BoneDelta delta = Assert.Single(solver.Solve(weights, 1.0f));
        float angle = PoseDeltaSolver.QuaternionToRotationVector(delta.RotationDelta).Length();
        Assert.Equal(PoseDeltaSolver.DefaultMaxRotationRadians, angle, 4);
        Assert.Equal(PoseDeltaSolver.DefaultMaxTranslationMeters, delta.TranslationDelta.Length(), 4);
    }

    [Fact]
    public void Solve_OmitsNoOpDeltasAndHandlesEmptyOrNullProfile()
    {
        var solver = new PoseDeltaSolver();
        float[] weights = new float[BlendShapeNames.Count];
        Assert.Empty(solver.Solve(weights, 1.0f));

        solver.SetProfile(new RigPoseProfile
        {
            Id = "noop",
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry
                    {
                        BoneName = "j_f_ago",
                        Translation = [0f, 0f, 0f],
                        Rotation = [0f, 0f, 0f, 1f],
                    },
                ],
            },
        });

        weights[(int)BlendShapeId.JawOpen] = 1.0f;
        Assert.Empty(solver.Solve(weights, 1.0f));

        solver.SetProfile(null);
        Assert.Empty(solver.Solve(weights, 1.0f));
    }

    [Fact]
    public void Solve_ReturnsBonesSortedDeterministicallyByOrdinalName()
    {
        var profile = new RigPoseProfile
        {
            Id = "sort_test",
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry { BoneName = "z_bone", Translation = [0f, 0.01f, 0f] },
                    new BoneDeltaEntry { BoneName = "a_bone", Translation = [0f, 0.01f, 0f] },
                    new BoneDeltaEntry { BoneName = "m_bone", Translation = [0f, 0.01f, 0f] },
                ],
            },
        };

        var solver = new PoseDeltaSolver();
        solver.SetProfile(profile);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 1.0f;

        IReadOnlyList<BoneDelta> result = solver.Solve(weights, 1.0f);
        Assert.Equal(3, result.Count);
        Assert.Equal("a_bone", result[0].BoneName);
        Assert.Equal("m_bone", result[1].BoneName);
        Assert.Equal("z_bone", result[2].BoneName);
    }

    [Fact]
    public void Solve_WithChannelMultipliers_ScalesSuppressesAndClampsSafely()
    {
        Quaternion q = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 0.2f);
        var profile = new RigPoseProfile
        {
            Id = "mult_test",
            ReferenceHeadScale = 1.0f,
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago", Translation = [0f, -0.01f, 0f], Rotation = [q.X, q.Y, q.Z, q.W] }],
                ["mouthSmileLeft"] = [new BoneDeltaEntry { BoneName = "j_f_ulip_01_l", Translation = [0f, 0.01f, 0f] }],
            },
        };

        var solver = new PoseDeltaSolver();
        solver.SetProfile(profile);

        float[] weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 0.5f;
        weights[(int)BlendShapeId.MouthSmileLeft] = 0.8f;

        float[] multipliers = new float[BlendShapeNames.Count];
        Array.Fill(multipliers, 1.0f);
        multipliers[(int)BlendShapeId.JawOpen] = 1.6f; // effective weight = 0.8
        multipliers[(int)BlendShapeId.MouthSmileLeft] = 0.0f; // suppressed

        IReadOnlyList<BoneDelta> deltas = solver.Solve(weights, 1.0f, multipliers);
        BoneDelta jaw = Assert.Single(deltas);
        Assert.Equal("j_f_ago", jaw.BoneName);
        Assert.Equal(-0.008f, jaw.TranslationDelta.Y, 5);
        Quaternion expectedRot = Quaternion.CreateFromAxisAngle(Vector3.UnitX, 0.16f);
        Assert.True(MathF.Abs(Quaternion.Dot(jaw.RotationDelta, expectedRot)) > 0.9999f);
    }
}
