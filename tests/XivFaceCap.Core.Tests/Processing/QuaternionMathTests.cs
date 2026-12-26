using System.Numerics;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class QuaternionMathTests
{
    [Fact]
    public void QuaternionToRotationVector_AndBack_RoundTripsAcrossAnglesAndHemispheres()
    {
        Vector3[] testVectors =
        [
            Vector3.Zero,
            new Vector3(1e-5f, -2e-5f, 3e-5f),
            new Vector3(0.35f, -0.22f, 0.14f),
            new Vector3(-1.2f, 0.8f, -0.5f),
        ];

        foreach (Vector3 rv in testVectors)
        {
            Quaternion q = QuaternionMath.RotationVectorToQuaternion(rv);
            Vector3 recovered = QuaternionMath.QuaternionToRotationVector(q);
            Assert.Equal(rv.X, recovered.X, 4);
            Assert.Equal(rv.Y, recovered.Y, 4);
            Assert.Equal(rv.Z, recovered.Z, 4);

            // Antiparallel quaternion (-q) represents the same rotation and must recover the same shortest-arc vector.
            Quaternion negated = new(-q.X, -q.Y, -q.Z, -q.W);
            Vector3 recoveredNeg = QuaternionMath.QuaternionToRotationVector(negated);
            Assert.Equal(rv.X, recoveredNeg.X, 4);
            Assert.Equal(rv.Y, recoveredNeg.Y, 4);
            Assert.Equal(rv.Z, recoveredNeg.Z, 4);

            Quaternion normalized = QuaternionMath.NormalizeHemisphere(negated);
            Assert.True(normalized.W >= 0f);
            Assert.Equal(1f, normalized.Length(), 4);
        }
    }

    [Fact]
    public void NonFiniteAndZeroInputs_ReturnSafeIdentityOrZero()
    {
        Assert.Equal(Vector3.Zero, QuaternionMath.QuaternionToRotationVector(new Quaternion(0f, 0f, 0f, 0f)));
        Assert.Equal(Vector3.Zero, QuaternionMath.QuaternionToRotationVector(new Quaternion(float.NaN, 0f, 0f, 1f)));
        Assert.Equal(Quaternion.Identity, QuaternionMath.RotationVectorToQuaternion(new Vector3(float.PositiveInfinity, 0f, 0f)));
        Assert.Equal(Quaternion.Identity, QuaternionMath.NormalizeHemisphere(new Quaternion(0f, 0f, 0f, 0f)));
        Assert.Equal(Quaternion.Identity, QuaternionMath.Sanitize(new Quaternion(float.NaN, 0f, 0f, 1f)));
    }
}
