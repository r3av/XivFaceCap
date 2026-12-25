using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Anatomical measurements derived from canonical-space MediaPipe 468 face landmarks
/// relative to a neutral baseline (units in centimeters except dimensionless eye-open ratios).
/// </summary>
public readonly record struct FaceMeasurements(
    float EyeOpenLeft,
    float EyeOpenRight,
    float LowerLidLeft,
    float LowerLidRight,
    float JawOpen,
    float LipsApart,
    float UpperLipUp,
    float LowerLipDown,
    float MouthSide,
    float CornerUpLeft,
    float CornerUpRight,
    float CornerOutLeft,
    float CornerOutRight,
    float BrowInnerLeft,
    float BrowInnerRight)
{
    public static FaceMeasurements Neutral { get; } = new(
        EyeOpenLeft: 1.0f,
        EyeOpenRight: 1.0f,
        LowerLidLeft: 0.0f,
        LowerLidRight: 0.0f,
        JawOpen: 0.0f,
        LipsApart: 0.0f,
        UpperLipUp: 0.0f,
        LowerLipDown: 0.0f,
        MouthSide: 0.0f,
        CornerUpLeft: 0.0f,
        CornerUpRight: 0.0f,
        CornerOutLeft: 0.0f,
        CornerOutRight: 0.0f,
        BrowInnerLeft: 0.0f,
        BrowInnerRight: 0.0f);
}

/// <summary>
/// C# port of Posegraph's depth-free 2D-to-face-plane landmark alignment, geometric measurement,
/// half-face occlusion completion, mirroring, and eye-visibility weighting.
/// </summary>
public static class FaceGeometry
{
    public const float DefaultFlatLimit = 0.35f;
    private const float HalfFaceXThresholdCm = 0.05f;
    private const float MinDenominator = 1e-6f;

    /// <summary>
    /// Aligns isotropic 2D image landmarks (Y downward, equal X/Y pixel scale) onto the canonical
    /// neutral face plane without relying on noisy MediaPipe Z depth.
    /// </summary>
    /// <param name="landmarks2D">At least 468 image-space landmark points (pixel X right, pixel Y down).</param>
    /// <param name="rawFaceRotation">Raw MediaPipe head rotation (standard face -> camera, OpenGL convention).</param>
    /// <param name="alignedOut">Output span of length 468 receiving <c>neutral + facePlaneDisplacement</c> in cm.</param>
    /// <param name="flatLimit">Regularization limit preventing noise blow-up on steep side profiles.</param>
    public static bool Align2D(
        ReadOnlySpan<Vector2> landmarks2D,
        Quaternion rawFaceRotation,
        Span<Vector3> alignedOut,
        float flatLimit = DefaultFlatLimit)
    {
        if (landmarks2D.Length < CanonicalFaceData.VertexCount || alignedOut.Length < CanonicalFaceData.VertexCount)
        {
            return false;
        }

        if (!IsValidQuaternion(rawFaceRotation, out Quaternion rot))
        {
            rot = Quaternion.Identity;
        }

        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        ReadOnlySpan<(int LandmarkId, float Weight)> basis = CanonicalFaceData.ProcrustesBasis;
        double invWeightSum = 1.0 / CanonicalFaceData.ProcrustesWeightSum;

        // Weighted centroids of projected neutral face (Y flipped down) and observed 2D landmarks.
        double mqx = 0.0;
        double mqy = 0.0;
        double mpx = 0.0;
        double mpy = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            (int id, float weight) = basis[i];
            Vector2 p = landmarks2D[id];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                return false;
            }

            Vector3 q = Vector3.Transform(neutral[id], rot);
            double w = weight * invWeightSum;
            mqx += w * q.X;
            mqy += w * (-q.Y);
            mpx += w * p.X;
            mpy += w * p.Y;
        }

        double numerator = 0.0;
        double denominator = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            (int id, float weight) = basis[i];
            Vector3 q = Vector3.Transform(neutral[id], rot);
            double dqx = q.X - mqx;
            double dqy = (-q.Y) - mqy;
            double dpx = landmarks2D[id].X - mpx;
            double dpy = landmarks2D[id].Y - mpy;
            double w = weight * invWeightSum;
            numerator += w * ((dqx * dpx) + (dqy * dpy));
            denominator += w * ((dqx * dqx) + (dqy * dqy));
        }

        if (!double.IsFinite(numerator) || !double.IsFinite(denominator) || denominator < 1e-12)
        {
            return false;
        }

        double scale = numerator / denominator;
        if (!double.IsFinite(scale) || scale <= 1e-6)
        {
            return false;
        }

        // Face-plane X/Y basis vectors projected onto the 2D image plane (Y downward).
        Vector3 col0 = Vector3.Transform(Vector3.UnitX, rot);
        Vector3 col1 = Vector3.Transform(Vector3.UnitY, rot);
        double b00 = scale * col0.X;
        double b01 = scale * col1.X;
        double b10 = scale * (-col0.Y);
        double b11 = scale * (-col1.Y);

        double safeFlatLimit = float.IsFinite(flatLimit) && flatLimit > 0f ? flatLimit : DefaultFlatLimit;
        double lambda = (safeFlatLimit * scale) * (safeFlatLimit * scale) * 0.1;

        // Normal matrix G = B^T B + lambda * I.
        double g00 = (b00 * b00) + (b10 * b10) + lambda;
        double g01 = (b00 * b01) + (b10 * b11);
        double g11 = (b01 * b01) + (b11 * b11) + lambda;
        double det = (g00 * g11) - (g01 * g01);
        if (!double.IsFinite(det) || Math.Abs(det) < 1e-18)
        {
            return false;
        }

        double invDet = 1.0 / det;
        double invG00 = g11 * invDet;
        double invG01 = -g01 * invDet;
        double invG11 = g00 * invDet;

        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector2 p = landmarks2D[i];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                alignedOut[i] = neutral[i];
                continue;
            }

            Vector3 n = neutral[i];
            Vector3 q = Vector3.Transform(n, rot);
            double predX = (scale * (q.X - mqx)) + mpx;
            double predY = (scale * ((-q.Y) - mqy)) + mpy;
            double rx = p.X - predX;
            double ry = p.Y - predY;

            double rhsX = (b00 * rx) + (b10 * ry);
            double rhsY = (b01 * rx) + (b11 * ry);
            double dispX = (invG00 * rhsX) + (invG01 * rhsY);
            double dispY = (invG01 * rhsX) + (invG11 * rhsY);

            alignedOut[i] = double.IsFinite(dispX) && double.IsFinite(dispY)
                ? new Vector3(n.X + (float)dispX, n.Y + (float)dispY, n.Z)
                : n;
        }

        return true;
    }

    /// <summary>
    /// Measures anatomical deviations of <paramref name="aligned"/> relative to <paramref name="referenceNeutral"/>.
    /// </summary>
    public static FaceMeasurements Measure(ReadOnlySpan<Vector3> aligned, ReadOnlySpan<Vector3> referenceNeutral)
    {
        if (aligned.Length < CanonicalFaceData.VertexCount || referenceNeutral.Length < CanonicalFaceData.VertexCount)
        {
            return FaceMeasurements.Neutral;
        }

        float eyeOpenRight = ComputeEyeOpenRatio(
            aligned, referenceNeutral,
            CanonicalFaceData.EyeRightUpper, CanonicalFaceData.EyeRightLower);
        float eyeOpenLeft = ComputeEyeOpenRatio(
            aligned, referenceNeutral,
            CanonicalFaceData.EyeLeftUpper, CanonicalFaceData.EyeLeftLower);

        float lowerLidRight = ComputeLowerLidRise(
            aligned, referenceNeutral,
            CanonicalFaceData.EyeRightOuter, CanonicalFaceData.EyeRightInner, CanonicalFaceData.EyeRightLower);
        float lowerLidLeft = ComputeLowerLidRise(
            aligned, referenceNeutral,
            CanonicalFaceData.EyeLeftOuter, CanonicalFaceData.EyeLeftInner, CanonicalFaceData.EyeLeftLower);

        float upperLipUp = VerticalGap(referenceNeutral, CanonicalFaceData.NoseBase, CanonicalFaceData.UpperLipIn)
            - VerticalGap(aligned, CanonicalFaceData.NoseBase, CanonicalFaceData.UpperLipIn);
        float lowerLipDown = VerticalGap(referenceNeutral, CanonicalFaceData.LowerLipIn, CanonicalFaceData.Chin)
            - VerticalGap(aligned, CanonicalFaceData.LowerLipIn, CanonicalFaceData.Chin);
        float jawOpen = VerticalGap(aligned, CanonicalFaceData.NoseBase, CanonicalFaceData.Chin)
            - VerticalGap(referenceNeutral, CanonicalFaceData.NoseBase, CanonicalFaceData.Chin);
        float lipsApart = VerticalGap(aligned, CanonicalFaceData.UpperLipIn, CanonicalFaceData.LowerLipIn)
            - VerticalGap(referenceNeutral, CanonicalFaceData.UpperLipIn, CanonicalFaceData.LowerLipIn);

        Vector3 dCornerL = aligned[CanonicalFaceData.CornerLeft] - referenceNeutral[CanonicalFaceData.CornerLeft];
        Vector3 dCornerR = aligned[CanonicalFaceData.CornerRight] - referenceNeutral[CanonicalFaceData.CornerRight];
        float mouthSide = 0.5f * (dCornerL.X + dCornerR.X);

        float browInnerL = aligned[CanonicalFaceData.BrowLeftInner].Y - referenceNeutral[CanonicalFaceData.BrowLeftInner].Y;
        float browInnerR = aligned[CanonicalFaceData.BrowRightInner].Y - referenceNeutral[CanonicalFaceData.BrowRightInner].Y;

        return new FaceMeasurements(
            EyeOpenLeft: eyeOpenLeft,
            EyeOpenRight: eyeOpenRight,
            LowerLidLeft: lowerLidLeft,
            LowerLidRight: lowerLidRight,
            JawOpen: jawOpen,
            LipsApart: lipsApart,
            UpperLipUp: upperLipUp,
            LowerLipDown: lowerLipDown,
            MouthSide: mouthSide,
            CornerUpLeft: dCornerL.Y,
            CornerUpRight: dCornerR.Y,
            CornerOutLeft: dCornerL.X,
            CornerOutRight: -dCornerR.X,
            BrowInnerLeft: browInnerL,
            BrowInnerRight: browInnerR);
    }

    /// <summary>
    /// Completes the occluded half of the face on side profiles by blending displacements from the
    /// visible side (mirrored across X = 0) onto vertices on the hidden side.
    /// </summary>
    public static void FillHalfDisplacements(Span<Vector3> displacements, bool hideLeft, float blend = 1.0f)
    {
        if (displacements.Length < CanonicalFaceData.VertexCount)
        {
            return;
        }

        float t = Math.Clamp(blend, 0f, 1f);
        if (t <= 0f)
        {
            return;
        }

        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        ReadOnlySpan<ushort> mirror = CanonicalFaceData.MirrorIndex;
        float sign = hideLeft ? 1.0f : -1.0f;

        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            if (neutral[i].X * sign > HalfFaceXThresholdCm)
            {
                Vector3 src = displacements[mirror[i]];
                Vector3 mirrored = new(-src.X, src.Y, src.Z);
                displacements[i] = Vector3.Lerp(displacements[i], mirrored, t);
            }
        }
    }

    /// <summary>
    /// Horizontally mirrors canonical vertex displacements across the subject's midsagittal plane (X = 0).
    /// </summary>
    public static void MirrorDisplacements(ReadOnlySpan<Vector3> src, Span<Vector3> dst)
    {
        if (src.Length < CanonicalFaceData.VertexCount || dst.Length < CanonicalFaceData.VertexCount)
        {
            return;
        }

        ReadOnlySpan<ushort> mirror = CanonicalFaceData.MirrorIndex;
        for (int i = 0; i < CanonicalFaceData.VertexCount; i++)
        {
            Vector3 m = src[mirror[i]];
            dst[i] = new Vector3(-m.X, m.Y, m.Z);
        }
    }

    /// <summary>
    /// Computes squared camera-facing visibility weights for the subject's left and right eyes
    /// (used for side-profile gaze weighting and occluded-side detection).
    /// </summary>
    public static (float Left, float Right) ComputeEyeVisibility(Quaternion rawFaceRotation)
    {
        if (!IsValidQuaternion(rawFaceRotation, out Quaternion rot))
        {
            return (1.0f, 1.0f);
        }

        float leftTowardCamera = Vector3.Transform(new Vector3(0.7f, 0f, 0.7f), rot).Z;
        float rightTowardCamera = Vector3.Transform(new Vector3(-0.7f, 0f, 0.7f), rot).Z;
        float leftWeight = MathF.Max(leftTowardCamera, 0.05f);
        float rightWeight = MathF.Max(rightTowardCamera, 0.05f);
        return (leftWeight * leftWeight, rightWeight * rightWeight);
    }

    private static float ComputeEyeOpenRatio(
        ReadOnlySpan<Vector3> aligned,
        ReadOnlySpan<Vector3> referenceNeutral,
        int upperIdx,
        int lowerIdx)
    {
        float refGap = referenceNeutral[upperIdx].Y - referenceNeutral[lowerIdx].Y;
        if (MathF.Abs(refGap) < MinDenominator)
        {
            return 1.0f;
        }

        float curGap = aligned[upperIdx].Y - aligned[lowerIdx].Y;
        float ratio = curGap / refGap;
        return float.IsFinite(ratio) ? ratio : 1.0f;
    }

    private static float ComputeLowerLidRise(
        ReadOnlySpan<Vector3> aligned,
        ReadOnlySpan<Vector3> referenceNeutral,
        int outerIdx,
        int innerIdx,
        int lowerIdx)
    {
        float cornerY = 0.5f * (aligned[outerIdx].Y + aligned[innerIdx].Y);
        float refCornerY = 0.5f * (referenceNeutral[outerIdx].Y + referenceNeutral[innerIdx].Y);
        float rise = (aligned[lowerIdx].Y - cornerY) - (referenceNeutral[lowerIdx].Y - refCornerY);
        return float.IsFinite(rise) ? rise : 0.0f;
    }

    private static float VerticalGap(ReadOnlySpan<Vector3> pts, int upperIdx, int lowerIdx)
    {
        return pts[upperIdx].Y - pts[lowerIdx].Y;
    }

    private static bool IsValidQuaternion(Quaternion q, out Quaternion normalized)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            normalized = Quaternion.Identity;
            return false;
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < 1e-12f)
        {
            normalized = Quaternion.Identity;
            return false;
        }

        normalized = Quaternion.Normalize(q);
        return true;
    }
}
