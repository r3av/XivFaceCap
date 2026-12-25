using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Synthesizes anatomically grounded canonical-space facial landmark displacements (centimeters,
/// +X subject left, +Y up, +Z forward) from the 52 Apple ARKit blendshapes so VTube Studio,
/// iFacialMocap, and VMC providers drive the exact same <see cref="FaceRigSolver"/> follow bones,
/// <c>tr_to_rot</c> coupling, and game-legal bounds as webcam landmark tracking.
/// </summary>
/// <remarks>
/// Displacement vectors are baked offline from Google GNM v4.0 <c>gnm_openxr_head.npz</c>
/// (Apache-2.0 License) sampled at each FFXIV facial bone's canonical landmark vertex.
/// </remarks>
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
        float pucker = W(weights, BlendShapeId.MouthPucker);
        float funnel = W(weights, BlendShapeId.MouthFunnel);
        float rollUpper = W(weights, BlendShapeId.MouthRollUpper);
        float rollLower = W(weights, BlendShapeId.MouthRollLower);
        float shrugUpper = W(weights, BlendShapeId.MouthShrugUpper);
        float shrugLower = W(weights, BlendShapeId.MouthShrugLower);
        float mouthClose = W(weights, BlendShapeId.MouthClose);
        float cheekPuff = W(weights, BlendShapeId.CheekPuff);
        float browInnerUp = W(weights, BlendShapeId.BrowInnerUp);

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

        float avgSmile = 0.5f * (W(weights, BlendShapeId.MouthSmileLeft) + W(weights, BlendShapeId.MouthSmileRight));
        float avgFrown = 0.5f * (W(weights, BlendShapeId.MouthFrownLeft) + W(weights, BlendShapeId.MouthFrownRight));
        float avgStretch = 0.5f * (W(weights, BlendShapeId.MouthStretchLeft) + W(weights, BlendShapeId.MouthStretchRight));
        float avgDimple = 0.5f * (W(weights, BlendShapeId.MouthDimpleLeft) + W(weights, BlendShapeId.MouthDimpleRight));
        float avgPress = 0.5f * (W(weights, BlendShapeId.MouthPressLeft) + W(weights, BlendShapeId.MouthPressRight));
        float avgUpperUp = 0.5f * (W(weights, BlendShapeId.MouthUpperUpLeft) + W(weights, BlendShapeId.MouthUpperUpRight));
        float avgLowerDown = 0.5f * (W(weights, BlendShapeId.MouthLowerDownLeft) + W(weights, BlendShapeId.MouthLowerDownRight));
        float avgSneer = 0.5f * (W(weights, BlendShapeId.NoseSneerLeft) + W(weights, BlendShapeId.NoseSneerRight));
        float avgCheekSquint = 0.5f * (W(weights, BlendShapeId.CheekSquintLeft) + W(weights, BlendShapeId.CheekSquintRight));
        float avgBrowDown = 0.5f * (W(weights, BlendShapeId.BrowDownLeft) + W(weights, BlendShapeId.BrowDownRight));
        float avgBrowOuterUp = 0.5f * (W(weights, BlendShapeId.BrowOuterUpLeft) + W(weights, BlendShapeId.BrowOuterUpRight));

        _ = avgCheekSquint;
        _ = avgBrowDown;
        _ = avgBrowOuterUp;

        switch (boneCoreName)
        {
            case "uslip":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, -0.132f, 0.065f, 0.466f, side, ref dx, ref dy, ref dz);
                    AddSigned(mouthClose, -0.198f, 0.071f, -0.211f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.433f, 0.182f, -0.573f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.234f, -0.491f, -0.022f, side, ref dx, ref dy, ref dz);
                    AddSigned(funnel, -0.250f, -0.015f, 0.905f, side, ref dx, ref dy, ref dz);
                    AddSigned(lowerDown, 0.043f, -0.251f, 0.044f, side, ref dx, ref dy, ref dz);
                    AddSigned(press, 0.054f, 0.100f, -0.153f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.584f, 0.142f, 1.265f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollLower, 0.071f, 0.142f, -0.182f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.023f, 0.084f, -0.065f, side, ref dx, ref dy, ref dz);
                    AddSigned(shrugLower, 0.056f, 0.117f, 0.111f, side, ref dx, ref dy, ref dz);
                    AddSigned(shrugUpper, 0.018f, 0.039f, 0.037f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.706f, 1.107f, -1.408f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.457f, -0.346f, -0.519f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, -0.043f, 0.254f, 0.011f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.772f, 0.580f, -0.738f, -2.260f, 0.070f, 1.133f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dslip":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, -0.122f, 0.057f, 0.454f, side, ref dx, ref dy, ref dz);
                    AddSigned(mouthClose, -0.236f, 0.316f, -0.148f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.391f, 0.179f, -0.544f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.276f, -0.430f, -0.004f, side, ref dx, ref dy, ref dz);
                    AddSigned(funnel, -0.198f, -0.080f, 0.888f, side, ref dx, ref dy, ref dz);
                    AddSigned(lowerDown, 0.057f, -0.356f, 0.055f, side, ref dx, ref dy, ref dz);
                    AddSigned(press, 0.058f, 0.164f, -0.128f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.541f, 0.110f, 1.235f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollLower, 0.092f, 0.224f, -0.216f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.013f, 0.080f, -0.026f, side, ref dx, ref dy, ref dz);
                    AddSigned(shrugLower, 0.130f, 0.071f, 0.180f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.629f, 1.111f, -1.332f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.605f, -0.389f, -0.583f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, -0.040f, 0.142f, 0.035f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.843f, 0.545f, -0.791f, -2.261f, 0.059f, 1.060f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "ulip_01":
            case "ulip_02":
            case "ulip_a":
            case "ulip_b":
            case "uago":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, -0.065f, 0.036f, 0.130f, side, ref dx, ref dy, ref dz);
                    AddSigned(mouthClose, -0.327f, -1.149f, -0.502f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.182f, 0.027f, -0.230f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.077f, -0.213f, -0.179f, side, ref dx, ref dy, ref dz);
                    AddSigned(funnel, 0.113f, 0.741f, 0.546f, side, ref dx, ref dy, ref dz);
                    AddSigned(press, -0.063f, -0.206f, -0.143f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.275f, 0.323f, 0.808f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.052f, -0.671f, -0.282f, side, ref dx, ref dy, ref dz);
                    AddSigned(shrugUpper, 0.088f, 0.606f, -0.217f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.428f, 0.396f, -0.492f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.066f, -0.192f, -0.228f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, 0.118f, 0.926f, -0.225f, side, ref dx, ref dy, ref dz);
                    AddSigned(sneer, 0.013f, 0.156f, -0.028f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 1.226f, 0.415f, -0.718f, -2.029f, 0.207f, 0.218f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "umlip_01":
            case "umlip_02":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddMid(cheekPuff, 0.024f, 0.083f, ref dy, ref dz);
                    AddMid(mouthClose, -1.381f, -0.564f, ref dy, ref dz);
                    AddMid(avgDimple, 0.009f, -0.193f, ref dy, ref dz);
                    AddMid(avgFrown, -0.088f, -0.179f, ref dy, ref dz);
                    AddMid(funnel, 0.929f, 0.464f, ref dy, ref dz);
                    AddMid(avgPress, -0.249f, -0.182f, ref dy, ref dz);
                    AddMid(pucker, 0.432f, 0.734f, ref dy, ref dz);
                    AddMid(rollUpper, -0.734f, -0.335f, ref dy, ref dz);
                    AddMid(shrugUpper, 0.620f, -0.193f, ref dy, ref dz);
                    AddMid(avgSmile, 0.368f, -0.405f, ref dy, ref dz);
                    AddMid(avgStretch, -0.187f, -0.208f, ref dy, ref dz);
                    AddMid(avgUpperUp, 1.016f, -0.201f, ref dy, ref dz);
                    AddMid(avgSneer, 0.141f, -0.031f, ref dy, ref dz);
                    AddSigned(mouthLeft, 1.748f, 0.314f, -0.317f, 1f, ref dx, ref dy, ref dz);
                    AddSigned(mouthRight, -1.748f, 0.314f, -0.317f, 1f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dlip_01":
            case "dlip_02":
            case "dlip_a":
            case "dlip_b":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, -0.051f, 0.014f, 0.169f, side, ref dx, ref dy, ref dz);
                    AddSigned(mouthClose, -0.348f, 1.250f, -0.067f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.254f, 0.086f, -0.104f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.106f, -0.108f, -0.042f, side, ref dx, ref dy, ref dz);
                    AddSigned(funnel, 0.103f, -0.727f, 0.332f, side, ref dx, ref dy, ref dz);
                    AddSigned(lowerDown, 0.058f, -0.968f, -0.089f, side, ref dx, ref dy, ref dz);
                    AddSigned(press, 0.012f, 0.174f, -0.094f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.252f, -0.211f, 0.766f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollLower, 0.087f, 0.614f, -0.219f, side, ref dx, ref dy, ref dz);
                    AddSigned(shrugLower, -0.027f, 0.751f, 0.302f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.280f, 0.597f, -0.536f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.274f, -0.120f, -0.441f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 1.512f, 0.210f, -0.931f, -2.374f, 0.082f, -0.036f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dmlip_01":
            case "dmlip_02":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddMid(cheekPuff, 0.009f, 0.157f, ref dy, ref dz);
                    AddMid(mouthClose, 1.441f, -0.043f, ref dy, ref dz);
                    AddMid(avgDimple, 0.064f, 0.018f, ref dy, ref dz);
                    AddMid(avgFrown, -0.026f, -0.055f, ref dy, ref dz);
                    AddMid(funnel, -1.044f, 0.114f, ref dy, ref dz);
                    AddMid(avgLowerDown, -1.090f, -0.176f, ref dy, ref dz);
                    AddMid(avgPress, 0.214f, -0.095f, ref dy, ref dz);
                    AddMid(pucker, -0.305f, 0.617f, ref dy, ref dz);
                    AddMid(rollLower, 0.711f, -0.119f, ref dy, ref dz);
                    AddMid(shrugLower, 0.869f, 0.280f, ref dy, ref dz);
                    AddMid(avgSmile, 0.577f, -0.409f, ref dy, ref dz);
                    AddMid(avgStretch, -0.016f, -0.346f, ref dy, ref dz);
                    AddSigned(mouthLeft, 2.029f, 0.125f, -0.608f, 1f, ref dx, ref dy, ref dz);
                    AddSigned(mouthRight, -2.029f, 0.125f, -0.608f, 1f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dago":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddMid(mouthClose, 0.188f, 0.158f, ref dy, ref dz);
                    AddMid(avgDimple, 0.085f, 0.167f, ref dy, ref dz);
                    AddMid(avgFrown, 0.059f, 0.010f, ref dy, ref dz);
                    AddMid(funnel, -0.058f, -0.034f, ref dy, ref dz);
                    AddMid(avgLowerDown, -0.242f, -0.024f, ref dy, ref dz);
                    AddMid(avgPress, 0.070f, 0.019f, ref dy, ref dz);
                    AddMid(rollLower, 0.555f, 0.181f, ref dy, ref dz);
                    AddMid(shrugLower, 0.894f, 0.248f, ref dy, ref dz);
                    AddMid(avgSmile, 0.752f, 0.132f, ref dy, ref dz);
                    AddMid(avgStretch, 0.165f, 0.067f, ref dy, ref dz);
                    AddSigned(mouthLeft, 0.694f, -0.106f, 0.007f, 1f, ref dx, ref dy, ref dz);
                    AddSigned(mouthRight, -0.694f, -0.106f, 0.007f, 1f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "mayu":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(browDown, -0.454f, -0.434f, 0.425f, side, ref dx, ref dy, ref dz);
                    AddSigned(browOuterUp, 0.069f, 0.572f, 0.001f, side, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "mmayu":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(browDown, -0.394f, -0.554f, 0.240f, side, ref dx, ref dy, ref dz);
                    AddSigned(browInnerUp, 0.057f, 0.412f, 0.006f, side, ref dx, ref dy, ref dz);
                    AddSigned(browOuterUp, 0.057f, 0.408f, 0.006f, side, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "miken_01":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(browDown, -0.208f, -0.530f, 0.199f, side, ref dx, ref dy, ref dz);
                    AddSigned(browInnerUp, 0.061f, 0.700f, 0.015f, side, ref dx, ref dy, ref dz);
                    AddSigned(browOuterUp, 0.013f, 0.148f, 0.003f, side, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dmiken":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(browDown, -0.064f, -0.439f, 0.122f, side, ref dx, ref dy, ref dz);
                    AddSigned(browInnerUp, 0.038f, 0.691f, 0.047f, side, ref dx, ref dy, ref dz);
                    AddSigned(browOuterUp, 0.004f, 0.065f, 0.004f, side, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "hoho":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, 0.132f, 0.373f, 0.500f, side, ref dx, ref dy, ref dz);
                    AddSigned(cheekSquint, -0.197f, 0.613f, 0.268f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.333f, 0.112f, 0.215f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, -0.015f, -0.060f, -0.020f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.135f, 0.003f, 0.086f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.060f, 0.066f, 0.028f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.602f, 0.885f, 0.278f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.007f, -0.048f, -0.027f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, 0.075f, 0.160f, 0.041f, side, ref dx, ref dy, ref dz);
                    AddSigned(sneer, -0.180f, 0.398f, 0.196f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.304f, 0.468f, 0.127f, -0.433f, 0.005f, 0.336f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dmemoto":
            case "shoho":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, -0.086f, 0.144f, 0.043f, side, ref dx, ref dy, ref dz);
                    AddSigned(cheekSquint, -0.178f, 0.310f, 0.106f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.004f, 0.067f, 0.050f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.061f, 0.537f, 0.028f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, 0.062f, 0.104f, -0.020f, side, ref dx, ref dy, ref dz);
                    AddSigned(sneer, -0.091f, 0.369f, 0.086f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.020f, 0.311f, 0.055f, -0.210f, -0.039f, 0.114f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "dhoho":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(cheekPuff, 0.249f, 0.368f, 1.037f, side, ref dx, ref dy, ref dz);
                    AddSigned(cheekSquint, -0.075f, 0.504f, 0.171f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.344f, 0.125f, 0.010f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.105f, -0.160f, -0.009f, side, ref dx, ref dy, ref dz);
                    AddSigned(pucker, -0.355f, 0.112f, 0.259f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollLower, 0.064f, 0.033f, 0.062f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.097f, -0.008f, 0.078f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.613f, 0.862f, -0.062f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.068f, -0.081f, -0.106f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, -0.041f, 0.223f, 0.034f, side, ref dx, ref dy, ref dz);
                    AddSigned(sneer, -0.216f, 0.365f, 0.136f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.413f, 0.499f, -0.125f, -0.798f, 0.109f, 0.668f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            case "hana":
                {
                    float dx = 0f;
                    float dy = 0f;
                    float dz = 0f;
                    AddSigned(mouthClose, -0.050f, -0.094f, -0.012f, side, ref dx, ref dy, ref dz);
                    AddSigned(dimple, 0.110f, 0.024f, 0.048f, side, ref dx, ref dy, ref dz);
                    AddSigned(frown, 0.023f, -0.075f, -0.063f, side, ref dx, ref dy, ref dz);
                    AddSigned(rollUpper, 0.016f, -0.131f, -0.074f, side, ref dx, ref dy, ref dz);
                    AddSigned(smile, 0.159f, 0.290f, -0.113f, side, ref dx, ref dy, ref dz);
                    AddSigned(stretch, 0.004f, -0.065f, -0.039f, side, ref dx, ref dy, ref dz);
                    AddSigned(upperUp, 0.160f, 0.548f, -0.147f, side, ref dx, ref dy, ref dz);
                    AddSigned(sneer, 0.051f, 0.728f, -0.034f, side, ref dx, ref dy, ref dz);
                    AddShift(mouthLeft, mouthRight, isLeft, 0.368f, 0.370f, -0.222f, -0.495f, -0.084f, 0.308f, ref dx, ref dy, ref dz);
                    return new Vector3(dx, dy, dz);
                }

            default:
                return Vector3.Zero;
        }
    }

    private static void AddSigned(
        float weight,
        float x,
        float y,
        float z,
        float side,
        ref float dx,
        ref float dy,
        ref float dz)
    {
        if (weight <= 1e-6f)
        {
            return;
        }

        dx += weight * x * side;
        dy += weight * y;
        dz += weight * z;
    }

    private static void AddMid(
        float weight,
        float y,
        float z,
        ref float dy,
        ref float dz)
    {
        if (weight <= 1e-6f)
        {
            return;
        }

        dy += weight * y;
        dz += weight * z;
    }

    private static void AddShift(
        float mouthLeft,
        float mouthRight,
        bool isLeft,
        float lx,
        float ly,
        float lz,
        float rx,
        float ry,
        float rz,
        ref float dx,
        ref float dy,
        ref float dz)
    {
        if (isLeft)
        {
            dx += (mouthLeft * lx) + (mouthRight * rx);
            dy += (mouthLeft * ly) + (mouthRight * ry);
            dz += (mouthLeft * lz) + (mouthRight * rz);
        }
        else
        {
            // Mirror across X = 0 so MouthRight pushes the right corner outward (-X) symmetrically to MouthLeft.
            dx += (mouthRight * -lx) + (mouthLeft * -rx);
            dy += (mouthRight * ly) + (mouthLeft * ry);
            dz += (mouthRight * lz) + (mouthLeft * rz);
        }
    }

    private static float W(ReadOnlySpan<float> weights, BlendShapeId id)
    {
        float v = weights[(int)id];
        return float.IsFinite(v) ? Math.Clamp(v, 0f, 1f) : 0f;
    }
}
