using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Links left and right eye blinks to suppress far-eye flutter during head yaw turns.
/// </summary>
public static class EyeBlinkLinker
{
    private const float RadiansToDegrees = 180f / MathF.PI;
    private const float DefaultYawThresholdDegrees = 20f;
    private const float QuaternionEpsilonSquared = 1e-12f;

    public static float ExtractYawDegrees(Quaternion headRotation)
    {
        Quaternion safeHead = SanitizeQuaternion(headRotation);
        Vector3 forward = Vector3.Transform(Vector3.UnitZ, safeHead);
        float yawDegrees = MathF.Atan2(forward.X, forward.Z) * RadiansToDegrees;
        return float.IsFinite(yawDegrees) ? yawDegrees : 0f;
    }

    public static bool Apply(
        Span<float> weights,
        Quaternion headRotation,
        BlinkLinkMode mode,
        float yawThresholdDegrees,
        out float headYawDegrees)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {weights.Length}.", nameof(weights));
        }

        headYawDegrees = ExtractYawDegrees(headRotation);
        float safeThreshold = float.IsFinite(yawThresholdDegrees)
            ? Math.Clamp(yawThresholdDegrees, 0f, 90f)
            : DefaultYawThresholdDegrees;

        bool shouldLink = mode switch
        {
            BlinkLinkMode.Always => true,
            BlinkLinkMode.Auto => MathF.Abs(headYawDegrees) > safeThreshold,
            BlinkLinkMode.Off => false,
            _ => false,
        };

        if (!shouldLink)
        {
            return false;
        }

        int leftIndex = (int)BlendShapeId.EyeBlinkLeft;
        int rightIndex = (int)BlendShapeId.EyeBlinkRight;
        float left = float.IsFinite(weights[leftIndex]) ? Math.Clamp(weights[leftIndex], 0f, 1f) : 0f;
        float right = float.IsFinite(weights[rightIndex]) ? Math.Clamp(weights[rightIndex], 0f, 1f) : 0f;
        float linked = MathF.Max(left, right);

        weights[leftIndex] = linked;
        weights[rightIndex] = linked;
        return true;
    }

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lengthSquared = q.LengthSquared();
        if (lengthSquared < QuaternionEpsilonSquared || !float.IsFinite(lengthSquared))
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }
}
