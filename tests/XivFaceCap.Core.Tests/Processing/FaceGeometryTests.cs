using System.Numerics;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class FaceGeometryTests
{
    [Fact]
    public void CanonicalFaceData_SatisfiesGeometryAndMirrorInvariants()
    {
        Assert.Equal(468, CanonicalFaceData.NeutralVertices.Length);
        Assert.Equal(468, CanonicalFaceData.MirrorIndex.Length);
        Assert.Equal(33, CanonicalFaceData.ProcrustesBasis.Length);
        Assert.True(CanonicalFaceData.ProcrustesWeightSum > 0.5f);
        Assert.True(CanonicalFaceData.TrackedLandmarkIndices.Length > 80);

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
