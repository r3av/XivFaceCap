using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Hemisphere-consistent quaternion and axis-angle rotation-vector helpers.
/// </summary>
public static class QuaternionMath
{
    public const float QuaternionEpsilonSquared = 1e-12f;
    private const float LogSmallSinThreshold = 1e-6f;
    private const float ExpSmallThetaSquaredThreshold = 1e-8f;

    /// <summary>
    /// Normalizes a quaternion into the canonical positive-W hemisphere, returning
    /// <see cref="Quaternion.Identity"/> for non-finite or near-zero inputs.
    /// </summary>
    public static Quaternion NormalizeHemisphere(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lengthSquared = q.LengthSquared();
        if (!float.IsFinite(lengthSquared) || lengthSquared < QuaternionEpsilonSquared)
        {
            return Quaternion.Identity;
        }

        Quaternion unit = Quaternion.Normalize(q);
        return unit.W < 0f
            ? new Quaternion(-unit.X, -unit.Y, -unit.Z, -unit.W)
            : unit;
    }

    /// <summary>
    /// Normalizes a quaternion, returning <see cref="Quaternion.Identity"/> for non-finite or near-zero inputs.
    /// </summary>
    public static Quaternion Sanitize(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lengthSquared = q.LengthSquared();
        if (!float.IsFinite(lengthSquared) || lengthSquared < QuaternionEpsilonSquared)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }

    /// <summary>
    /// Converts a quaternion into a shortest-arc axis-angle rotation vector (radians).
    /// </summary>
    public static Vector3 QuaternionToRotationVector(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Vector3.Zero;
        }

        float lengthSquared = q.LengthSquared();
        if (lengthSquared < QuaternionEpsilonSquared || !float.IsFinite(lengthSquared))
        {
            return Vector3.Zero;
        }

        Quaternion unit = Quaternion.Normalize(q);
        if (unit.W < 0f)
        {
            unit = new Quaternion(-unit.X, -unit.Y, -unit.Z, -unit.W);
        }

        Vector3 vectorPart = new(unit.X, unit.Y, unit.Z);
        float sinHalfAngle = vectorPart.Length();

        if (sinHalfAngle < LogSmallSinThreshold)
        {
            float invW = 1f / unit.W;
            float ratio = sinHalfAngle * invW;
            float scale = 2f * invW * (1f - ((ratio * ratio) / 3f));
            return vectorPart * scale;
        }

        float halfAngle = MathF.Atan2(sinHalfAngle, unit.W);
        float angle = 2f * halfAngle;
        return vectorPart * (angle / sinHalfAngle);
    }

    /// <summary>
    /// Converts an axis-angle rotation vector (radians) into a unit quaternion.
    /// </summary>
    public static Quaternion RotationVectorToQuaternion(Vector3 rotVec)
    {
        if (!float.IsFinite(rotVec.X) || !float.IsFinite(rotVec.Y) || !float.IsFinite(rotVec.Z))
        {
            return Quaternion.Identity;
        }

        float thetaSquared = rotVec.LengthSquared();
        if (!float.IsFinite(thetaSquared))
        {
            return Quaternion.Identity;
        }

        if (thetaSquared < ExpSmallThetaSquaredThreshold)
        {
            float sinFactor = 0.5f - (thetaSquared / 48f);
            float cosHalf = 1f - (thetaSquared / 8f);
            return Quaternion.Normalize(new Quaternion(
                rotVec.X * sinFactor,
                rotVec.Y * sinFactor,
                rotVec.Z * sinFactor,
                cosHalf));
        }

        float theta = MathF.Sqrt(thetaSquared);
        float halfTheta = 0.5f * theta;
        float generalSinFactor = MathF.Sin(halfTheta) / theta;
        Quaternion q = new(
            rotVec.X * generalSinFactor,
            rotVec.Y * generalSinFactor,
            rotVec.Z * generalSinFactor,
            MathF.Cos(halfTheta));

        return Quaternion.Normalize(q);
    }
}
