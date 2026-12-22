using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Smoothly mirrors camera-facing (near) side facial expression weights onto the occluded (far)
/// side when the tracked head turns past a yaw threshold, preventing collapsed smiles/brows.
/// </summary>
public static class SideFaceSymmetryFilter
{
    public const float RampWidthDegrees = 15.0f;

    private static readonly (BlendShapeId Left, BlendShapeId Right)[] SymmetricPairs =
    [
        (BlendShapeId.BrowDownLeft, BlendShapeId.BrowDownRight),
        (BlendShapeId.BrowOuterUpLeft, BlendShapeId.BrowOuterUpRight),
        (BlendShapeId.CheekSquintLeft, BlendShapeId.CheekSquintRight),
        (BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight),
        (BlendShapeId.EyeSquintLeft, BlendShapeId.EyeSquintRight),
        (BlendShapeId.EyeWideLeft, BlendShapeId.EyeWideRight),
        (BlendShapeId.MouthDimpleLeft, BlendShapeId.MouthDimpleRight),
        (BlendShapeId.MouthFrownLeft, BlendShapeId.MouthFrownRight),
        (BlendShapeId.MouthLowerDownLeft, BlendShapeId.MouthLowerDownRight),
        (BlendShapeId.MouthPressLeft, BlendShapeId.MouthPressRight),
        (BlendShapeId.MouthSmileLeft, BlendShapeId.MouthSmileRight),
        (BlendShapeId.MouthStretchLeft, BlendShapeId.MouthStretchRight),
        (BlendShapeId.MouthUpperUpLeft, BlendShapeId.MouthUpperUpRight),
        (BlendShapeId.NoseSneerLeft, BlendShapeId.NoseSneerRight),
    ];

    public static float Apply(
        Span<float> weights,
        float headYawDegrees,
        bool enabled,
        float yawThresholdDegrees = 25.0f)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {weights.Length}.", nameof(weights));
        }

        if (!enabled || !float.IsFinite(headYawDegrees) || !float.IsFinite(yawThresholdDegrees))
        {
            return 0f;
        }

        float threshold = Math.Clamp(yawThresholdDegrees, 0f, 90f);
        float absYaw = MathF.Abs(headYawDegrees);
        if (absYaw <= threshold)
        {
            return 0f;
        }

        float u = Math.Clamp((absYaw - threshold) / RampWidthDegrees, 0f, 1f);
        float t = u * u * (3f - (2f * u));

        // Canonical unmirrored yaw convention:
        // +yaw = user turns left -> Right side faces camera (near), Left side occluded (far).
        // -yaw = user turns right -> Left side faces camera (near), Right side occluded (far).
        bool rightIsNear = headYawDegrees > 0f;

        for (int i = 0; i < SymmetricPairs.Length; i++)
        {
            (BlendShapeId leftId, BlendShapeId rightId) = SymmetricPairs[i];
            int nearIdx = rightIsNear ? (int)rightId : (int)leftId;
            int farIdx = rightIsNear ? (int)leftId : (int)rightId;

            float near = weights[nearIdx];
            float far = weights[farIdx];
            weights[farIdx] = far + ((near - far) * t);
        }

        return t;
    }
}
