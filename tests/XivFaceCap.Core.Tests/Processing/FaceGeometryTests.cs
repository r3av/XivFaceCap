using System.Numerics;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class FaceGeometryTests
{
    [Fact]
    public void CanonicalFaceData_SatisfiesGeometryAndMirrorInvariants()
    {
        Assert.Equal(729, CanonicalFaceData.NeutralVertices.Length);
        Assert.Equal(729, CanonicalFaceData.MirrorIndex.Length);
        Assert.Equal(31, CanonicalFaceData.ProcrustesBasis.Length);
        Assert.True(CanonicalFaceData.ProcrustesWeightSum > 0.99f);
        Assert.True(CanonicalFaceData.TrackedLandmarkIndices.Length > 100);
        Assert.Equal(8, CanonicalFaceData.LeftIrisIndices.Length);
        Assert.Equal(8, CanonicalFaceData.RightIrisIndices.Length);

        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector3 v = CanonicalFaceData.NeutralVertices[i];
            Assert.True(float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z));

            int m = CanonicalFaceData.MirrorIndex[i];
            Assert.InRange(m, 0, CanonicalFaceData.VertexCount - 1);
            Assert.Equal(i, CanonicalFaceData.MirrorIndex[m]);
        }

        Assert.Equal(CanonicalFaceData.CornerLeft, CanonicalFaceData.MirrorIndex[CanonicalFaceData.CornerRight]);
        Assert.Equal(CanonicalFaceData.CornerRight, CanonicalFaceData.MirrorIndex[CanonicalFaceData.CornerLeft]);
        Assert.Equal(CanonicalFaceData.EyeLeftUpper, CanonicalFaceData.MirrorIndex[CanonicalFaceData.EyeRightUpper]);
        Assert.Equal(CanonicalFaceData.EyeLeftOuter, CanonicalFaceData.MirrorIndex[CanonicalFaceData.EyeRightOuter]);
        Assert.Equal(CanonicalFaceData.Chin, CanonicalFaceData.MirrorIndex[CanonicalFaceData.Chin]);
    }

    [Fact]
    public void Align2D_RecoversExactCanonicalDisplacementsUnderHeadRotation()
    {
        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        Quaternion headRot = Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(0.35f, -0.22f, 0.14f));
        float pixelScale = 24.0f;
        Vector2 center = new(320f, 240f);

        Vector3 cornerDisplacement = new(0.45f, 0.65f, 0f);
        Vector3 chinDisplacement = new(0f, -1.2f, 0f);

        var landmarks2D = new Vector2[CanonicalFaceData.VertexCount];
        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector3 pt = neutral[i];
            if (i == CanonicalFaceData.CornerLeft)
            {
                pt += cornerDisplacement;
            }
            else if (i == CanonicalFaceData.Chin)
            {
                pt += chinDisplacement;
            }

            Vector3 rotated = Vector3.Transform(pt, headRot);
            landmarks2D[i] = new Vector2((rotated.X * pixelScale) + center.X, (-rotated.Y * pixelScale) + center.Y);
        }

        var aligned = new Vector3[CanonicalFaceData.VertexCount];
        Assert.True(FaceGeometry.Align2D(landmarks2D, headRot, aligned));

        Vector3 recoveredCorner = aligned[CanonicalFaceData.CornerLeft] - neutral[CanonicalFaceData.CornerLeft];
        Vector3 recoveredChin = aligned[CanonicalFaceData.Chin] - neutral[CanonicalFaceData.Chin];
        Assert.InRange(recoveredCorner.X, 0.35f, 0.55f);
        Assert.InRange(recoveredCorner.Y, 0.55f, 0.75f);
        Assert.InRange(recoveredChin.Y, -1.35f, -1.05f);

        FaceMeasurements m = FaceGeometry.Measure(aligned, neutral);
        Assert.InRange(m.CornerUpLeft, 0.55f, 0.75f);
        Assert.InRange(m.CornerOutLeft, 0.35f, 0.55f);
        Assert.InRange(m.JawOpen, 1.05f, 1.35f);
        Assert.InRange(m.EyeOpenLeft, 0.98f, 1.02f);
    }

    [Theory]
    [InlineData(0f, 0f, 0f)]
    [InlineData(35f, -20f, 15f)]
    [InlineData(-50f, 25f, -20f)]
    [InlineData(65f, 10f, -5f)]
    public void EstimateHeadPose_RecoversPoseDespiteOccludedHighSigmaEar(float yawDeg, float pitchDeg, float rollDeg)
    {
        const float degToRad = MathF.PI / 180f;
        Quaternion gt = Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(yawDeg * degToRad, pitchDeg * degToRad, rollDeg * degToRad));
        const float focal = 640f;
        const float cx = 320f;
        const float cy = 240f;
        const float tz = 55f;

        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        var landmarks2D = new Vector2[CanonicalFaceData.VertexCount];
        var sigmas = new float[CanonicalFaceData.VertexCount];
        Array.Fill(sigmas, 0.005f);

        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector3 r = Vector3.Transform(neutral[i], gt);
            float u = cx + (focal * (r.X + 2.0f) / (tz - r.Z));
            float v = cy + (focal * (-r.Y - 1.5f) / (tz - r.Z));
            if (i is 204 or 220 or 212)
            {
                u += 40f;
                v -= 30f;
                sigmas[i] = 0.25f;
            }

            landmarks2D[i] = new Vector2(u, v);
        }

        Assert.True(FaceGeometry.EstimateHeadPose(landmarks2D, sigmas, 640f, 480f, Quaternion.Identity, out Quaternion estimated));
        float dot = Math.Clamp(MathF.Abs(Quaternion.Dot(gt, estimated)), 0f, 1f);
        float angleErrDeg = 2f * MathF.Acos(dot) * (180f / MathF.PI);
        Assert.True(angleErrDeg < 1.0f, $"Expected < 1° error for ({yawDeg}, {pitchDeg}, {rollDeg}), got {angleErrDeg:0.000}°.");
    }

    [Fact]
    public void EstimateIrisGaze_TracksDirectionAndAttenuatesClosedOrNoisyEyes()
    {
        var neutral = CanonicalFaceData.NeutralVertices.ToArray();
        var aligned = (Vector3[])neutral.Clone();
        var sigmas = new float[CanonicalFaceData.VertexCount];
        Array.Fill(sigmas, 0.005f);

        // Shift both iris rings left (+X) and up (+Y).
        foreach (int idx in CanonicalFaceData.LeftIrisIndices)
        {
            aligned[idx] += new Vector3(0.35f, 0.20f, 0f);
        }

        foreach (int idx in CanonicalFaceData.RightIrisIndices)
        {
            aligned[idx] += new Vector3(0.35f, 0.20f, 0f);
        }

        Quaternion gaze = FaceGeometry.EstimateIrisGaze(aligned, neutral, sigmas, Quaternion.Identity, 1.0f, 1.0f);
        (float pitchDeg, float yawDeg, _) = TrackingPipeline.ExtractPitchYawRollDegrees(gaze);
        Assert.True(yawDeg > 8f, $"Expected positive yaw looking left, got {yawDeg}.");
        Assert.True(pitchDeg < -3f, $"Expected negative pitch looking up, got {pitchDeg}.");

        // Closed eyes suppress gaze output.
        Quaternion closedGaze = FaceGeometry.EstimateIrisGaze(aligned, neutral, sigmas, Quaternion.Identity, 0.1f, 0.1f);
        Assert.True(Quaternion.Dot(closedGaze, Quaternion.Identity) > 0.9999f);

        // High sigma on left eye causes right eye to dominate cleanly.
        var shiftedMixed = (Vector3[])neutral.Clone();
        foreach (int idx in CanonicalFaceData.LeftIrisIndices)
        {
            shiftedMixed[idx] += new Vector3(-0.4f, 0f, 0f);
            sigmas[idx] = 0.20f;
        }

        foreach (int idx in CanonicalFaceData.RightIrisIndices)
        {
            shiftedMixed[idx] += new Vector3(0.35f, 0f, 0f);
            sigmas[idx] = 0.003f;
        }

        Quaternion sigmaWeighted = FaceGeometry.EstimateIrisGaze(shiftedMixed, neutral, sigmas, Quaternion.Identity, 1.0f, 1.0f);
        (_, float weightedYaw, _) = TrackingPipeline.ExtractPitchYawRollDegrees(sigmaWeighted);
        Assert.True(weightedYaw > 8f, $"Expected right eye to dominate, got yaw={weightedYaw}.");
    }

    [Fact]
    public void ComputeSigmaOcclusionBlend_DetectsAsymmetricOcclusion()
    {
        var sigmas = new float[CanonicalFaceData.VertexCount];
        Array.Fill(sigmas, 0.008f);

        Assert.Equal(0f, FaceGeometry.ComputeSigmaOcclusionBlend(sigmas, out _), 4);

        sigmas[CanonicalFaceData.EyeLeftUpper] = 0.06f;
        sigmas[CanonicalFaceData.EyeLeftLower] = 0.06f;
        sigmas[CanonicalFaceData.EyeLeftOuter] = 0.06f;
        sigmas[CanonicalFaceData.CornerLeft] = 0.06f;
        sigmas[CanonicalFaceData.BrowLeftMid] = 0.06f;

        float blend = FaceGeometry.ComputeSigmaOcclusionBlend(sigmas, out bool hideLeft);
        Assert.True(hideLeft);
        Assert.Equal(1.0f, blend, 4);
    }

    [Fact]
    public void FillHalfDisplacements_AndMirrorDisplacements_BehaveSymmetrically()
    {
        var displacements = new Vector3[CanonicalFaceData.VertexCount];
        displacements[CanonicalFaceData.CornerRight] = new Vector3(-0.3f, 0.7f, 0.1f);
        displacements[CanonicalFaceData.CornerLeft] = Vector3.Zero;

        FaceGeometry.FillHalfDisplacements(displacements, hideLeft: true, blend: 1.0f);
        Vector3 leftDisp = displacements[CanonicalFaceData.CornerLeft];
        Assert.Equal(0.3f, leftDisp.X, 4);
        Assert.Equal(0.7f, leftDisp.Y, 4);
        Assert.Equal(0.1f, leftDisp.Z, 4);

        var mirrored = new Vector3[CanonicalFaceData.VertexCount];
        var asymmetric = new Vector3[CanonicalFaceData.VertexCount];
        asymmetric[CanonicalFaceData.CornerLeft] = new Vector3(0.5f, 0.4f, -0.2f);
        FaceGeometry.MirrorDisplacements(asymmetric, mirrored);

        Assert.Equal(-0.5f, mirrored[CanonicalFaceData.CornerRight].X, 4);
        Assert.Equal(0.4f, mirrored[CanonicalFaceData.CornerRight].Y, 4);
        Assert.Equal(-0.2f, mirrored[CanonicalFaceData.CornerRight].Z, 4);
        Assert.Equal(Vector3.Zero, mirrored[CanonicalFaceData.CornerLeft]);
    }

    [Fact]
    public void ComputeEyeVisibility_PrefersCameraFacingEyeOnProfile()
    {
        // +60° yaw around +Y turns subject's face toward their left -> right eye faces camera, left eye occluded.
        Quaternion yawLeft60 = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, 60f * (MathF.PI / 180f)));
        (float visL, float visR) = FaceGeometry.ComputeEyeVisibility(yawLeft60);
        Assert.True(visR > visL * 4f, $"Expected right eye visibility ({visR}) >> left ({visL}) on +60° yaw.");

        Quaternion yawRight60 = Quaternion.Normalize(Quaternion.CreateFromAxisAngle(Vector3.UnitY, -60f * (MathF.PI / 180f)));
        (visL, visR) = FaceGeometry.ComputeEyeVisibility(yawRight60);
        Assert.True(visL > visR * 4f, $"Expected left eye visibility ({visL}) >> right ({visR}) on -60° yaw.");
    }
}
