using System.Numerics;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class Matrix3x3MathTests
{
    [Fact]
    public void SolveLinear3x3_RecoversExactRidgeRegressionCoupling()
    {
        // True coupling matrix M: rv = dt @ M.
        float[] trueM =
        [
            0.5f, 2.0f, -1.0f,
            -3.0f, 0.25f, 1.5f,
            1.2f, -0.75f, 4.0f,
        ];

        Vector3[] dts =
        [
            new(0.01f, 0.002f, -0.003f),
            new(-0.005f, 0.012f, 0.004f),
            new(0.003f, -0.006f, 0.015f),
            new(0.008f, 0.009f, 0.007f),
            new(-0.009f, -0.004f, 0.006f),
        ];

        double[] a = new double[9];
        double[] b = new double[9];
        foreach (Vector3 dt in dts)
        {
            Vector3 rv = Matrix3x3Math.MultiplyRowVector3x3(dt, trueM);
            double[] dv = [dt.X, dt.Y, dt.Z];
            double[] rvv = [rv.X, rv.Y, rv.Z];
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++)
                {
                    a[(r * 3) + c] += dv[r] * dv[c];
                    b[(r * 3) + c] += dv[r] * rvv[c];
                }
            }
        }

        // Tiny ridge regularization should still recover M accurately.
        a[0] += 1e-12;
        a[4] += 1e-12;
        a[8] += 1e-12;

        float[] solved = new float[9];
        Assert.True(Matrix3x3Math.SolveLinear3x3(a, b, solved));

        for (int i = 0; i < 9; i++)
        {
            Assert.InRange(MathF.Abs(solved[i] - trueM[i]), 0f, 1e-3f);
        }
    }

    [Fact]
    public void SolveLinear3x3_ReturnsFalseForSingularMatrix()
    {
        double[] singular =
        [
            1, 2, 3,
            2, 4, 6,
            3, 6, 9,
        ];
        double[] rhs = [1, 0, 0, 0, 1, 0, 0, 0, 1];
        float[] output = [1, 2, 3, 4, 5, 6, 7, 8, 9];

        Assert.False(Matrix3x3Math.SolveLinear3x3(singular, rhs, output));
        Assert.All(output, static v => Assert.Equal(0f, v));
    }

    [Fact]
    public void FitSimilarityTransform_RecoversGeneral3DRotationScaleAndMeans()
    {
        Quaternion expectedRot = Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(0.45f, -0.32f, 0.21f));
        float expectedScale = 12.5f;
        Vector3 offset = new(1.2f, -0.4f, 0.7f);

        Vector3[] src =
        [
            new(0.03f, 0.03f, 0.08f),
            new(-0.03f, 0.03f, 0.08f),
            new(0.025f, -0.05f, 0.06f),
            new(-0.025f, -0.05f, 0.075f),
            new(0.0f, -0.01f, 0.11f),
        ];

        Vector3[] dst = new Vector3[src.Length];
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (Vector3.Transform(src[i], expectedRot) * expectedScale) + offset;
        }

        Assert.True(Matrix3x3Math.FitSimilarityTransform(
            src,
            dst,
            ReadOnlySpan<float>.Empty,
            out Quaternion fittedRot,
            out float fittedScale,
            out Vector3 srcMean,
            out Vector3 dstMean));

        Assert.InRange(MathF.Abs(fittedScale - expectedScale), 0f, 1e-3f);
        Assert.True(MathF.Abs(Quaternion.Dot(fittedRot, expectedRot)) > 0.9999f);

        for (int i = 0; i < src.Length; i++)
        {
            Vector3 reconstructed = (Vector3.Transform(src[i] - srcMean, fittedRot) * fittedScale) + dstMean;
            Assert.True(Vector3.Distance(reconstructed, dst[i]) < 1e-4f);
        }
    }

    [Fact]
    public void FitSimilarityTransform_HandlesCoplanarEyeMouthAnchors()
    {
        // Four strictly coplanar points (Z = 0.08 in game space), matching FFXIV eye + mouth corner anchors.
        Quaternion expectedRot = Quaternion.Normalize(Quaternion.CreateFromYawPitchRoll(-0.7f, 0.5f, 0.25f));
        float expectedScale = 100.0f;
        Vector3 translation = new(0.0f, -1.5f, 3.2f);

        Vector3[] src =
        [
            new(0.03f, 0.03f, 0.08f),
            new(-0.03f, 0.03f, 0.08f),
            new(0.025f, -0.05f, 0.08f),
            new(-0.025f, -0.05f, 0.08f),
        ];

        Vector3[] dst = new Vector3[4];
        for (int i = 0; i < 4; i++)
        {
            dst[i] = (Vector3.Transform(src[i], expectedRot) * expectedScale) + translation;
        }

        Assert.True(Matrix3x3Math.FitSimilarityTransform(
            src,
            dst,
            ReadOnlySpan<float>.Empty,
            out Quaternion fittedRot,
            out float fittedScale,
            out Vector3 srcMean,
            out Vector3 dstMean));

        Assert.InRange(MathF.Abs(fittedScale - expectedScale), 0f, 1e-2f);
        Assert.True(MathF.Abs(Quaternion.Dot(fittedRot, expectedRot)) > 0.9999f);

        for (int i = 0; i < 4; i++)
        {
            Vector3 reconstructed = (Vector3.Transform(src[i] - srcMean, fittedRot) * fittedScale) + dstMean;
            Assert.True(Vector3.Distance(reconstructed, dst[i]) < 1e-3f);
        }
    }
}
