using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Synthesizes canonical-space facial landmark displacements (centimeters, +X subject left,
/// +Y up, +Z forward) from the 52 Apple ARKit blendshapes so VTube Studio, iFacialMocap, and
/// VMC providers drive the exact same Posegraph <see cref="FaceRigSolver"/> follow bones,
/// <c>tr_to_rot</c> coupling, and game-legal bounds as webcam landmark tracking.
/// </summary>
public static class ArkitLandmarkSynthesizer
{
    public static Vector3 ComputeBoneDisplacementCm(string boneCoreName, int sideSign, ReadOnlySpan<float> weights)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            return Vector3.Zero;
        }

        bool isLeft = sideSign >= 0;
        float side = sideSign == 0 ? 0f : (sideSign > 0 ? 1f : -1f);

        float mouthLeft = W(weights, BlendShapeId.MouthLeft);
        float mouthRight = W(weights, BlendShapeId.MouthRight);
        float lateralShiftX = (mouthLeft - mouthRight) * 0.70f;
        float pucker = W(weights, BlendShapeId.MouthPucker);
        float funnel = W(weights, BlendShapeId.MouthFunnel);
        float rollUpper = W(weights, BlendShapeId.MouthRollUpper);
        float rollLower = W(weights, BlendShapeId.MouthRollLower);
        float shrugUpper = W(weights, BlendShapeId.MouthShrugUpper);
        float shrugLower = W(weights, BlendShapeId.MouthShrugLower);
        float mouthClose = W(weights, BlendShapeId.MouthClose);
        float cheekPuff = W(weights, BlendShapeId.CheekPuff);

        float smile = W(weights, isLeft ? BlendShapeId.MouthSmileLeft : BlendShapeId.MouthSmileRight);
        float frown = W(weights, isLeft ? BlendShapeId.MouthFrownLeft : BlendShapeId.MouthFrownRight);
        float stretch = W(weights, isLeft ? BlendShapeId.MouthStretchLeft : BlendShapeId.MouthStretchRight);
        float dimple = W(weights, isLeft ? BlendShapeId.MouthDimpleLeft : BlendShapeId.MouthDimpleRight);
        float press = W(weights, isLeft ? BlendShapeId.MouthPressLeft : BlendShapeId.MouthPressRight);
        float upperUp = W(weights, isLeft ? BlendShapeId.MouthUpperUpLeft : BlendShapeId.MouthUpperUpRight);
        float lowerDown = W(weights, isLeft ? BlendShapeId.MouthLowerDownLeft : BlendShapeId.MouthLowerDownRight);
        float sneer = W(weights, isLeft ? BlendShapeId.NoseSneerLeft : BlendShapeId.NoseSneerRight);
        float cheekSquint = W(weights, isLeft ? BlendShapeId.CheekSquintLeft : BlendShapeId.CheekSquintRight);

        float browDown = W(weights, isLeft ? BlendShapeId.BrowDownLeft : BlendShapeId.BrowDownRight);
        float browOuterUp = W(weights, isLeft ? BlendShapeId.BrowOuterUpLeft : BlendShapeId.BrowOuterUpRight);
        float browInnerUp = W(weights, BlendShapeId.BrowInnerUp);

        float avgUpperUp = 0.5f * (W(weights, BlendShapeId.MouthUpperUpLeft) + W(weights, BlendShapeId.MouthUpperUpRight));
        float avgLowerDown = 0.5f * (W(weights, BlendShapeId.MouthLowerDownLeft) + W(weights, BlendShapeId.MouthLowerDownRight));

        switch (boneCoreName)
        {
            case "uslip":
            case "dslip":
                {
                    float outward = (0.55f * smile) + (0.65f * stretch) + (0.25f * dimple) - (0.65f * pucker) - (0.35f * funnel) - (0.15f * frown);
                    float dx = (side * outward) + lateralShiftX;
                    float dy = (0.85f * smile) - (0.65f * frown) - (0.18f * press) + (0.15f * shrugUpper) - (0.10f * stretch) + (0.10f * dimple);
                    float dz = (0.40f * pucker) + (0.25f * funnel) - (0.25f * smile) - (0.15f * dimple) - (0.15f * press);
                    if (boneCoreName == "dslip")
                    {
                        dy -= 0.15f * lowerDown;
                    }

                    return new Vector3(dx, dy, dz);
                }

            case "ulip_01":
                {
                    float dx = lateralShiftX - (side * (0.25f * pucker));
                    float dy = (0.70f * upperUp) + (0.40f * shrugUpper) + (0.30f * sneer) + (0.25f * funnel) - (0.30f * rollUpper) - (0.25f * press) + (0.20f * smile) - (0.25f * mouthClose);
                    float dz = (0.55f * pucker) + (0.45f * funnel) - (0.30f * rollUpper) - (0.20f * press);
                    return new Vector3(dx, dy, dz);
                }

            case "umlip_01":
                {
                    float dx = lateralShiftX;
                    float dy = (0.65f * avgUpperUp) + (0.45f * shrugUpper) + (0.30f * funnel) - (0.30f * rollUpper) - (0.20f * 0.5f * (W(weights, BlendShapeId.MouthPressLeft) + W(weights, BlendShapeId.MouthPressRight))) - (0.25f * mouthClose);
                    float dz = (0.60f * pucker) + (0.50f * funnel) - (0.30f * rollUpper);
                    return new Vector3(dx, dy, dz);
                }

            case "dlip_01":
                {
                    float dx = lateralShiftX - (side * (0.25f * pucker));
                    float dy = (-0.75f * lowerDown) + (0.50f * shrugLower) + (0.30f * mouthClose) + (0.25f * rollLower) - (0.20f * funnel) + (0.15f * press) - (0.20f * frown);
                    float dz = (0.55f * pucker) + (0.40f * funnel) - (0.30f * rollLower) - (0.15f * press);
                    return new Vector3(dx, dy, dz);
                }

            case "dmlip_01":
                {
                    float dx = lateralShiftX;
                    float dy = (-0.70f * avgLowerDown) + (0.55f * shrugLower) + (0.35f * mouthClose) + (0.25f * rollLower) - (0.25f * funnel);
                    float dz = (0.60f * pucker) + (0.45f * funnel) - (0.30f * rollLower);
                    return new Vector3(dx, dy, dz);
                }

            case "dmemoto":
                {
                    float dx = lateralShiftX * 0.5f;
                    float dy = (0.45f * shrugLower) + (0.25f * mouthClose) - (0.25f * lowerDown) - (0.20f * frown) + (0.15f * smile);
                    float dz = (0.25f * pucker) + (0.20f * shrugLower);
                    return new Vector3(dx, dy, dz);
                }

            case "mayu":
                {
                    // Outer brow.
                    float dx = side * (-0.15f * browDown);
                    float dy = (0.90f * browOuterUp) + (0.20f * browInnerUp) - (0.75f * browDown);
                    float dz = 0.0f;
                    return new Vector3(dx, dy, dz);
                }

            case "mmayu":
                {
                    // Mid brow.
                    float dx = side * (-0.25f * browDown);
                    float dy = (0.60f * browOuterUp) + (0.65f * browInnerUp) - (0.85f * browDown);
                    float dz = 0.0f;
                    return new Vector3(dx, dy, dz);
                }

            case "miken_01":
            case "dmiken":
                {
                    // Inner brow / glabella.
                    float dx = side * (-0.45f * browDown);
                    float dy = (0.90f * browInnerUp) - (0.80f * browDown) + (0.10f * browOuterUp);
                    float dz = 0.0f;
                    return new Vector3(dx, dy, dz);
                }

            case "hoho":
            case "shoho":
            case "dhoho":
                {
                    float dx = side * ((0.55f * cheekPuff) + (0.20f * smile));
                    float dy = (0.50f * cheekSquint) + (0.45f * smile) + (0.20f * sneer) - (0.15f * frown);
                    float dz = (0.60f * cheekPuff) + (0.20f * smile);
                    return new Vector3(dx, dy, dz);
                }

            case "hana":
                {
                    float dx = side * (0.25f * sneer);
                    float dy = (0.65f * sneer) + (0.15f * upperUp) + (0.10f * smile);
                    float dz = 0.15f * sneer;
                    return new Vector3(dx, dy, dz);
                }

            default:
                return Vector3.Zero;
        }
    }

    private static float W(ReadOnlySpan<float> weights, BlendShapeId id)
    {
        float v = weights[(int)id];
        return float.IsFinite(v) ? Math.Clamp(v, 0f, 1f) : 0f;
    }
}
