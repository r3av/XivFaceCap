using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Anatomical measurements derived from canonical-space GNM 729 face landmarks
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
/// Weighted 2D-to-3D head pose estimation, depth-free 2D-to-face-plane landmark alignment,
/// iris gaze estimation, geometric measurement, half-face occlusion completion, mirroring,
/// and eye-visibility weighting for the GNM 729-point canonical face.
/// </summary>
public static class FaceGeometry
{
    public const float DefaultFlatLimit = 0.35f;
    private const float HalfFaceXThresholdCm = 0.05f;
    private const float MinDenominator = 1e-6f;
    private const double SigmaVarianceFloor = 0.0004;
    private const double HuberDeltaPixels = 12.0;
    private const double PnpRmsFallbackThreshold = 6.0;
    private const float GazeDeadzoneDegrees = 2.0f;

    /// <summary>
    /// Estimates the 3D head orientation (canonical face -> camera, OpenGL convention) from
    /// 2D GNM GLR landmarks using Huber-reweighted, sigma-weighted Levenberg-Marquardt PnP.
    /// </summary>
    public static bool EstimateHeadPose(
        ReadOnlySpan<Vector2> landmarks2D,
        ReadOnlySpan<float> sigmas,
        float imageWidth,
        float imageHeight,
        Quaternion initialRotation,
        out Quaternion headRotation)
    {
        headRotation = Quaternion.Identity;
        if (landmarks2D.Length < CanonicalFaceData.VertexCount)
        {
            return false;
        }

        ReadOnlySpan<Vector3> neutral = CanonicalFaceData.NeutralVertices;
        ReadOnlySpan<(int LandmarkId, float Weight)> basis = CanonicalFaceData.ProcrustesBasis;
        bool hasSigmas = sigmas.Length >= CanonicalFaceData.VertexCount;

        Span<int> ids = stackalloc int[basis.Length];
        Span<double> weights = stackalloc double[basis.Length];
        double weightSum = 0.0;
        double minX = double.MaxValue;
        double maxX = double.MinValue;
        double minY = double.MaxValue;
        double maxY = double.MinValue;

        for (int i = 0; i < basis.Length; i++)
        {
            (int id, float bw) = basis[i];
            Vector2 p = landmarks2D[id];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                return false;
            }

            double w = bw;
            if (hasSigmas)
            {
                float s = sigmas[id];
                if (!float.IsFinite(s) || s < 0f)
                {
                    return false;
                }

                w = bw / (((double)s * s) + SigmaVarianceFloor);
            }

            ids[i] = id;
            weights[i] = w;
            weightSum += w;

            if (p.X < minX) minX = p.X;
            if (p.X > maxX) maxX = p.X;
            if (p.Y < minY) minY = p.Y;
            if (p.Y > maxY) maxY = p.Y;
        }

        if (!double.IsFinite(weightSum) || weightSum <= 1e-12)
        {
            return false;
        }

        double mpx = 0.0;
        double mpy = 0.0;
        double mqx = 0.0;
        double mqy = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            int id = ids[i];
            double w = weights[i] / weightSum;
            mpx += w * landmarks2D[id].X;
            mpy += w * landmarks2D[id].Y;
            mqx += w * neutral[id].X;
            mqy += w * (-neutral[id].Y);
        }

        double spread2DSq = 0.0;
        double spread3DSq = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            int id = ids[i];
            double w = weights[i] / weightSum;
            double dpx = landmarks2D[id].X - mpx;
            double dpy = landmarks2D[id].Y - mpy;
            double dqx = neutral[id].X - mqx;
            double dqy = (-neutral[id].Y) - mqy;
            spread2DSq += w * ((dpx * dpx) + (dpy * dpy));
            spread3DSq += w * ((dqx * dqx) + (dqy * dqy));
        }

        double scale = Math.Sqrt(spread2DSq) / Math.Max(Math.Sqrt(spread3DSq), 1e-3);
        if (!double.IsFinite(scale) || scale <= 1e-4)
        {
            return false;
        }

        double focal;
        double cx;
        double cy;
        if (float.IsFinite(imageWidth) && imageWidth > 0f && float.IsFinite(imageHeight) && imageHeight > 0f)
        {
            focal = Math.Max(imageWidth, imageHeight);
            cx = imageWidth * 0.5;
            cy = imageHeight * 0.5;
        }
        else
        {
            double bboxMax = Math.Max(maxX - minX, maxY - minY);
            focal = Math.Max(bboxMax * 2.5, 640.0);
            cx = mpx;
            cy = mpy;
        }

        bool hasNonIdentityInit = IsValidQuaternion(initialRotation, out Quaternion initNorm)
            && ((initNorm.X * initNorm.X) + (initNorm.Y * initNorm.Y) + (initNorm.Z * initNorm.Z) > 1e-6f);

        Quaternion startQ = hasNonIdentityInit ? initNorm : Quaternion.Identity;
        if (!SolvePnpFromSeed(landmarks2D, neutral, ids, weights, weightSum, mpx, mpy, scale, focal, cx, cy, startQ, out Quaternion bestQ, out double bestRms))
        {
            return false;
        }

        if (hasNonIdentityInit && bestRms > PnpRmsFallbackThreshold)
        {
            if (SolvePnpFromSeed(landmarks2D, neutral, ids, weights, weightSum, mpx, mpy, scale, focal, cx, cy, Quaternion.Identity, out Quaternion altQ, out double altRms)
                && altRms < bestRms)
            {
                bestQ = altQ;
            }
        }

        headRotation = EnsurePositiveW(Quaternion.Normalize(bestQ));
        return true;
    }

    /// <summary>
    /// Aligns isotropic 2D image landmarks (Y downward, equal X/Y pixel scale) onto the canonical
    /// neutral face plane without relying on noisy depth. Optionally weights the Procrustes fit
    /// by inverse landmark variance when per-point normalized sigmas are supplied.
    /// </summary>
    /// <param name="landmarks2D">At least 729 image-space landmark points (pixel X right, pixel Y down).</param>
    /// <param name="rawFaceRotation">Head rotation (canonical face -> camera, OpenGL convention).</param>
    /// <param name="alignedOut">Output span of length 729 receiving <c>neutral + facePlaneDisplacement</c> in cm.</param>
    /// <param name="flatLimit">Regularization limit preventing noise blow-up on steep side profiles.</param>
    /// <param name="sigmas">Optional per-point normalized uncertainty sigmas.</param>
    public static bool Align2D(
        ReadOnlySpan<Vector2> landmarks2D,
        Quaternion rawFaceRotation,
        Span<Vector3> alignedOut,
        float flatLimit = DefaultFlatLimit,
        ReadOnlySpan<float> sigmas = default)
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
        bool hasSigmas = sigmas.Length >= CanonicalFaceData.VertexCount;

        Span<double> normWeights = stackalloc double[basis.Length];
        double weightSum = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            (int id, float weight) = basis[i];
            Vector2 p = landmarks2D[id];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                return false;
            }

            double w = weight;
            if (hasSigmas)
            {
                float s = sigmas[id];
                if (!float.IsFinite(s) || s < 0f)
                {
                    return false;
                }

                w = weight / (((double)s * s) + SigmaVarianceFloor);
            }

            normWeights[i] = w;
            weightSum += w;
        }

        if (!double.IsFinite(weightSum) || weightSum <= 1e-12)
        {
            return false;
        }

        double invWeightSum = 1.0 / weightSum;

        // Weighted centroids of projected neutral face (Y flipped down) and observed 2D landmarks.
        double mqx = 0.0;
        double mqy = 0.0;
        double mpx = 0.0;
        double mpy = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            int id = basis[i].LandmarkId;
            Vector2 p = landmarks2D[id];
            Vector3 q = Vector3.Transform(neutral[id], rot);
            double w = normWeights[i] * invWeightSum;
            mqx += w * q.X;
            mqy += w * (-q.Y);
            mpx += w * p.X;
            mpy += w * p.Y;
        }

        double numerator = 0.0;
        double denominator = 0.0;
        for (int i = 0; i < basis.Length; i++)
        {
            int id = basis[i].LandmarkId;
            Vector3 q = Vector3.Transform(neutral[id], rot);
            double dqx = q.X - mqx;
            double dqy = (-q.Y) - mqy;
            double dpx = landmarks2D[id].X - mpx;
            double dpy = landmarks2D[id].Y - mpy;
            double w = normWeights[i] * invWeightSum;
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

    private const float MeasureSigmaFloorSq = 0.0004f;

    private static float InverseSigmaWeight(float sigma) =>
        float.IsFinite(sigma) && sigma > 0f ? 1f / ((sigma * sigma) + MeasureSigmaFloorSq) : 1f / MeasureSigmaFloorSq;

    /// <summary>
    /// Measures anatomical deviations of <paramref name="aligned"/> relative to <paramref name="referenceNeutral"/>.
    /// </summary>
    public static FaceMeasurements Measure(
        ReadOnlySpan<Vector3> aligned,
        ReadOnlySpan<Vector3> referenceNeutral,
        ReadOnlySpan<float> sigmas = default)
    {
        if (aligned.Length < CanonicalFaceData.VertexCount || referenceNeutral.Length < CanonicalFaceData.VertexCount)
        {
            return FaceMeasurements.Neutral;
        }

        bool hasSigmas = sigmas.Length >= CanonicalFaceData.VertexCount;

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

        float jawOpenFront = VerticalGap(aligned, CanonicalFaceData.NoseBase, CanonicalFaceData.FrontChin)
            - VerticalGap(referenceNeutral, CanonicalFaceData.NoseBase, CanonicalFaceData.FrontChin);
        float jawOpenUnder = VerticalGap(aligned, CanonicalFaceData.NoseBase, CanonicalFaceData.Chin)
            - VerticalGap(referenceNeutral, CanonicalFaceData.NoseBase, CanonicalFaceData.Chin);
        float jawOpen;
        if (MathF.Abs(jawOpenFront) < 0.10f * MathF.Abs(jawOpenUnder) && MathF.Abs(jawOpenUnder) > 0.25f)
        {
            jawOpen = jawOpenUnder;
        }
        else
        {
            float wFront = 0.70f;
            float wUnder = 0.30f;
            if (hasSigmas)
            {
                wFront *= InverseSigmaWeight(sigmas[CanonicalFaceData.FrontChin]);
                wUnder *= InverseSigmaWeight(sigmas[CanonicalFaceData.Chin]);
            }

            float wSum = wFront + wUnder;
            jawOpen = wSum > 0f ? ((wFront * jawOpenFront) + (wUnder * jawOpenUnder)) / wSum : jawOpenFront;
        }

        float gapCenter = VerticalGap(aligned, CanonicalFaceData.UpperLipIn, CanonicalFaceData.LowerLipIn)
            - VerticalGap(referenceNeutral, CanonicalFaceData.UpperLipIn, CanonicalFaceData.LowerLipIn);
        float gapLeft = VerticalGap(aligned, CanonicalFaceData.UpperLipInLeft, CanonicalFaceData.LowerLipInLeft)
            - VerticalGap(referenceNeutral, CanonicalFaceData.UpperLipInLeft, CanonicalFaceData.LowerLipInLeft);
        float gapRight = VerticalGap(aligned, CanonicalFaceData.UpperLipInRight, CanonicalFaceData.LowerLipInRight)
            - VerticalGap(referenceNeutral, CanonicalFaceData.UpperLipInRight, CanonicalFaceData.LowerLipInRight);

        float wCenter = 0.50f;
        float wLeft = 0.25f;
        float wRight = 0.25f;
        if (hasSigmas)
        {
            wCenter *= InverseSigmaWeight(MathF.Max(sigmas[CanonicalFaceData.UpperLipIn], sigmas[CanonicalFaceData.LowerLipIn]));
            wLeft *= InverseSigmaWeight(MathF.Max(sigmas[CanonicalFaceData.UpperLipInLeft], sigmas[CanonicalFaceData.LowerLipInLeft]));
            wRight *= InverseSigmaWeight(MathF.Max(sigmas[CanonicalFaceData.UpperLipInRight], sigmas[CanonicalFaceData.LowerLipInRight]));
        }

        float lipWeightSum = wCenter + wLeft + wRight;
        float lipsApart = lipWeightSum > 0f
            ? ((wCenter * gapCenter) + (wLeft * gapLeft) + (wRight * gapRight)) / lipWeightSum
            : gapCenter;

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

    /// <summary>
    /// Computes visibility-, open-gate-, and sigma-weighted conjugate eye gaze from GNM iris ring
    /// displacements relative to each eye's corner midpoint.
    /// </summary>
    public static Quaternion EstimateIrisGaze(
        ReadOnlySpan<Vector3> aligned,
        ReadOnlySpan<Vector3> referenceNeutral,
        ReadOnlySpan<float> sigmas,
        Quaternion rawFaceRotation,
        float eyeOpenLeft,
        float eyeOpenRight,
        float limitDegrees = FaceRigSolver.DefaultGazeLimitDegrees)
    {
        if (aligned.Length < CanonicalFaceData.VertexCount || referenceNeutral.Length < CanonicalFaceData.VertexCount)
        {
            return Quaternion.Identity;
        }

        (float visL, float visR) = ComputeEyeVisibility(rawFaceRotation);
        bool hasSigmas = sigmas.Length >= CanonicalFaceData.VertexCount;

        float weightL = ComputeEyeGazeSample(
            aligned, referenceNeutral, sigmas, hasSigmas,
            CanonicalFaceData.LeftIrisIndices,
            CanonicalFaceData.EyeLeftOuter, CanonicalFaceData.EyeLeftInner,
            visL, eyeOpenLeft,
            out float dxL, out float dyL);

        float weightR = ComputeEyeGazeSample(
            aligned, referenceNeutral, sigmas, hasSigmas,
            CanonicalFaceData.RightIrisIndices,
            CanonicalFaceData.EyeRightOuter, CanonicalFaceData.EyeRightInner,
            visR, eyeOpenRight,
            out float dxR, out float dyR);

        float totalWeight = weightL + weightR;
        if (totalWeight <= 1e-6f)
        {
            return Quaternion.Identity;
        }

        float dx = ((dxL * weightL) + (dxR * weightR)) / totalWeight;
        float dy = ((dyL * weightL) + (dyR * weightR)) / totalWeight;

        float radius = CanonicalFaceData.EyeballRadiusCm;
        float yawDeg = MathF.Asin(Math.Clamp(dx / radius, -0.7f, 0.7f)) * (180f / MathF.PI);
        float upDeg = MathF.Asin(Math.Clamp(dy / radius, -0.7f, 0.7f)) * (180f / MathF.PI);

        float safeLimit = float.IsFinite(limitDegrees) && limitDegrees > 1.0f
            ? limitDegrees
            : FaceRigSolver.DefaultGazeLimitDegrees;
        yawDeg = Math.Clamp(yawDeg, -safeLimit, safeLimit);
        upDeg = Math.Clamp(upDeg, -safeLimit, safeLimit);

        float mag = MathF.Sqrt((yawDeg * yawDeg) + (upDeg * upDeg));
        if (!float.IsFinite(mag) || mag < GazeDeadzoneDegrees)
        {
            return Quaternion.Identity;
        }

        // Smooth deadzone exit so small eye movements don't jump at 2 degrees.
        float scale = (mag - GazeDeadzoneDegrees) / mag;
        const float degToRad = MathF.PI / 180f;
        return Quaternion.Normalize(
            Quaternion.CreateFromYawPitchRoll(yawDeg * scale * degToRad, -upDeg * scale * degToRad, 0f));
    }

    /// <summary>
    /// Detects asymmetric landmark uncertainty (e.g. hand/hair/profile occlusion) from GLR sigmas
    /// and returns a [0, 1] blend weight toward mirroring the cleaner side onto the occluded side.
    /// </summary>
    public static float ComputeSigmaOcclusionBlend(ReadOnlySpan<float> sigmas, out bool hideLeft)
    {
        hideLeft = false;
        if (sigmas.Length < CanonicalFaceData.VertexCount)
        {
            return 0f;
        }

        float leftMean = MeanSigma(
            sigmas,
            CanonicalFaceData.EyeLeftUpper,
            CanonicalFaceData.EyeLeftLower,
            CanonicalFaceData.EyeLeftOuter,
            CanonicalFaceData.CornerLeft,
            CanonicalFaceData.BrowLeftMid);

        float rightMean = MeanSigma(
            sigmas,
            CanonicalFaceData.EyeRightUpper,
            CanonicalFaceData.EyeRightLower,
            CanonicalFaceData.EyeRightOuter,
            CanonicalFaceData.CornerRight,
            CanonicalFaceData.BrowRightMid);

        if (!float.IsFinite(leftMean) || !float.IsFinite(rightMean))
        {
            return 0f;
        }

        float noisier;
        float cleaner;
        if (leftMean >= rightMean)
        {
            hideLeft = true;
            noisier = leftMean;
            cleaner = MathF.Max(rightMean, 1e-4f);
        }
        else
        {
            hideLeft = false;
            noisier = rightMean;
            cleaner = MathF.Max(leftMean, 1e-4f);
        }

        if (noisier <= 0.025f)
        {
            return 0f;
        }

        float ratio = noisier / cleaner;
        if (ratio <= 1.8f)
        {
            return 0f;
        }

        return Math.Clamp((ratio - 1.8f) / 1.2f, 0f, 1f);
    }

    private static float ComputeEyeGazeSample(
        ReadOnlySpan<Vector3> aligned,
        ReadOnlySpan<Vector3> referenceNeutral,
        ReadOnlySpan<float> sigmas,
        bool hasSigmas,
        ReadOnlySpan<int> irisIndices,
        int outerCornerIdx,
        int innerCornerIdx,
        float visibility,
        float eyeOpen,
        out float dx,
        out float dy)
    {
        dx = 0f;
        dy = 0f;
        float openGate = Math.Clamp((eyeOpen - 0.25f) / 0.45f, 0f, 1f);
        if (openGate <= 1e-4f || visibility <= 1e-4f)
        {
            return 0f;
        }

        double irisX = 0.0;
        double irisY = 0.0;
        double sigmaSum = 0.0;
        for (int i = 0; i < irisIndices.Length; i++)
        {
            int idx = irisIndices[i];
            Vector3 d = aligned[idx] - referenceNeutral[idx];
            irisX += d.X;
            irisY += d.Y;
            if (hasSigmas)
            {
                sigmaSum += sigmas[idx];
            }
        }

        double invCount = 1.0 / irisIndices.Length;
        Vector3 dOuter = aligned[outerCornerIdx] - referenceNeutral[outerCornerIdx];
        Vector3 dInner = aligned[innerCornerIdx] - referenceNeutral[innerCornerIdx];
        float midX = 0.5f * (dOuter.X + dInner.X);
        float midY = 0.5f * (dOuter.Y + dInner.Y);

        dx = (float)(irisX * invCount) - midX;
        dy = (float)(irisY * invCount) - midY;
        if (!float.IsFinite(dx) || !float.IsFinite(dy))
        {
            dx = 0f;
            dy = 0f;
            return 0f;
        }

        double meanSigma = hasSigmas ? sigmaSum * invCount : 0.01;
        double invSigmaSq = 1.0 / ((meanSigma * meanSigma) + SigmaVarianceFloor);
        return (float)(visibility * openGate * invSigmaSq);
    }

    private static float MeanSigma(ReadOnlySpan<float> sigmas, int i0, int i1, int i2, int i3, int i4)
    {
        return 0.2f * (sigmas[i0] + sigmas[i1] + sigmas[i2] + sigmas[i3] + sigmas[i4]);
    }

    private static bool SolvePnpFromSeed(
        ReadOnlySpan<Vector2> landmarks2D,
        ReadOnlySpan<Vector3> neutral,
        ReadOnlySpan<int> ids,
        ReadOnlySpan<double> weights,
        double weightSum,
        double mpx,
        double mpy,
        double scale,
        double focal,
        double cx,
        double cy,
        Quaternion initialQ,
        out Quaternion solvedQ,
        out double rmsPixels)
    {
        solvedQ = initialQ;
        rmsPixels = double.MaxValue;

        double qx = initialQ.X;
        double qy = initialQ.Y;
        double qz = initialQ.Z;
        double qw = initialQ.W;

        double tz = Math.Max(focal / scale, 20.0);
        double tx = (mpx - cx) * tz / focal;
        double ty = (mpy - cy) * tz / focal;

        double currentCost = EvaluatePnpCost(landmarks2D, neutral, ids, weights, focal, cx, cy, qx, qy, qz, qw, tx, ty, tz);
        if (!double.IsFinite(currentCost) || currentCost >= 1e29)
        {
            return false;
        }

        double lambda = 1e-2;
        Span<double> h = stackalloc double[36];
        Span<double> g = stackalloc double[6];
        Span<double> ju = stackalloc double[6];
        Span<double> jv = stackalloc double[6];
        Span<double> step = stackalloc double[6];

        for (int iter = 0; iter < 15; iter++)
        {
            h.Clear();
            g.Clear();

            for (int i = 0; i < ids.Length; i++)
            {
                int id = ids[i];
                Vector3 n = neutral[id];
                RotateVector(qx, qy, qz, qw, n.X, n.Y, n.Z, out double rx, out double ry, out double rz);
                double denom = tz - rz;
                if (denom < 5.0)
                {
                    continue;
                }

                double invD = 1.0 / denom;
                double x = rx + tx;
                double y = -ry + ty;
                double u = cx + (focal * x * invD);
                double v = cy + (focal * y * invD);
                double ru = u - landmarks2D[id].X;
                double rv = v - landmarks2D[id].Y;

                double fInv = focal * invD;
                double fInv2 = fInv * invD;

                ju[0] = fInv2 * (x * ry);
                ju[1] = (fInv * rz) - (fInv2 * x * rx);
                ju[2] = -fInv * ry;
                ju[3] = fInv;
                ju[4] = 0.0;
                ju[5] = -fInv2 * x;

                jv[0] = (fInv * rz) + (fInv2 * y * ry);
                jv[1] = -fInv2 * y * rx;
                jv[2] = -fInv * rx;
                jv[3] = 0.0;
                jv[4] = fInv;
                jv[5] = -fInv2 * y;

                double err = Math.Sqrt((ru * ru) + (rv * rv));
                double huber = err <= HuberDeltaPixels ? 1.0 : (HuberDeltaPixels / err);
                double wi = weights[i] * huber;

                for (int r = 0; r < 6; r++)
                {
                    g[r] -= wi * ((ju[r] * ru) + (jv[r] * rv));
                    int rowBase = r * 6;
                    for (int c = r; c < 6; c++)
                    {
                        h[rowBase + c] += wi * ((ju[r] * ju[c]) + (jv[r] * jv[c]));
                    }
                }
            }

            for (int r = 0; r < 6; r++)
            {
                int rowBase = r * 6;
                for (int c = 0; c < r; c++)
                {
                    h[rowBase + c] = h[(c * 6) + r];
                }

                double diag = h[rowBase + r];
                h[rowBase + r] = diag + (lambda * Math.Max(diag, 1.0));
            }

            if (!SolveLinear6x6(h, g, step))
            {
                break;
            }

            double angSq = (step[0] * step[0]) + (step[1] * step[1]) + (step[2] * step[2]);
            double ang = Math.Sqrt(angSq);
            double dqx = 0.0;
            double dqy = 0.0;
            double dqz = 0.0;
            double dqw = 1.0;
            if (ang > 1e-10)
            {
                double s = Math.Sin(0.5 * ang) / ang;
                dqx = step[0] * s;
                dqy = step[1] * s;
                dqz = step[2] * s;
                dqw = Math.Cos(0.5 * ang);
            }

            // Left perturbation: nq = dq * q.
            double nqx = (dqw * qx) + (dqx * qw) + (dqy * qz) - (dqz * qy);
            double nqy = (dqw * qy) - (dqx * qz) + (dqy * qw) + (dqz * qx);
            double nqz = (dqw * qz) + (dqx * qy) - (dqy * qx) + (dqz * qw);
            double nqw = (dqw * qw) - (dqx * qx) - (dqy * qy) - (dqz * qz);
            double qNorm = Math.Sqrt((nqx * nqx) + (nqy * nqy) + (nqz * nqz) + (nqw * nqw));
            if (qNorm < 1e-12 || !double.IsFinite(qNorm))
            {
                break;
            }

            nqx /= qNorm;
            nqy /= qNorm;
            nqz /= qNorm;
            nqw /= qNorm;
            if (nqw < 0.0)
            {
                nqx = -nqx;
                nqy = -nqy;
                nqz = -nqz;
                nqw = -nqw;
            }

            double ntx = tx + step[3];
            double nty = ty + step[4];
            double ntz = tz + step[5];

            double nextCost = EvaluatePnpCost(landmarks2D, neutral, ids, weights, focal, cx, cy, nqx, nqy, nqz, nqw, ntx, nty, ntz);
            if (nextCost < currentCost)
            {
                qx = nqx;
                qy = nqy;
                qz = nqz;
                qw = nqw;
                tx = ntx;
                ty = nty;
                tz = ntz;
                currentCost = nextCost;
                lambda = Math.Max(lambda * 0.3, 1e-6);
                if (angSq < 1e-10)
                {
                    break;
                }
            }
            else
            {
                lambda = Math.Min(lambda * 5.0, 1e6);
            }
        }

        solvedQ = new Quaternion((float)qx, (float)qy, (float)qz, (float)qw);
        rmsPixels = Math.Sqrt(currentCost / weightSum);
        return double.IsFinite(rmsPixels);
    }

    private static double EvaluatePnpCost(
        ReadOnlySpan<Vector2> landmarks2D,
        ReadOnlySpan<Vector3> neutral,
        ReadOnlySpan<int> ids,
        ReadOnlySpan<double> weights,
        double focal,
        double cx,
        double cy,
        double qx,
        double qy,
        double qz,
        double qw,
        double tx,
        double ty,
        double tz)
    {
        double cost = 0.0;
        for (int i = 0; i < ids.Length; i++)
        {
            int id = ids[i];
            Vector3 n = neutral[id];
            RotateVector(qx, qy, qz, qw, n.X, n.Y, n.Z, out double rx, out double ry, out double rz);
            double denom = tz - rz;
            if (denom < 5.0)
            {
                return 1e30;
            }

            double invD = 1.0 / denom;
            double du = cx + (focal * (rx + tx) * invD) - landmarks2D[id].X;
            double dv = cy + (focal * (-ry + ty) * invD) - landmarks2D[id].Y;
            cost += weights[i] * ((du * du) + (dv * dv));
        }

        return cost;
    }

    private static void RotateVector(
        double qx,
        double qy,
        double qz,
        double qw,
        double vx,
        double vy,
        double vz,
        out double rx,
        out double ry,
        out double rz)
    {
        double tx = 2.0 * ((qy * vz) - (qz * vy));
        double ty = 2.0 * ((qz * vx) - (qx * vz));
        double tz = 2.0 * ((qx * vy) - (qy * vx));
        rx = vx + (qw * tx) + ((qy * tz) - (qz * ty));
        ry = vy + (qw * ty) + ((qz * tx) - (qx * tz));
        rz = vz + (qw * tz) + ((qx * ty) - (qy * tx));
    }

    private static bool SolveLinear6x6(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> x)
    {
        Span<double> m = stackalloc double[6 * 7];
        for (int r = 0; r < 6; r++)
        {
            for (int c = 0; c < 6; c++)
            {
                m[(r * 7) + c] = a[(r * 6) + c];
            }

            m[(r * 7) + 6] = b[r];
        }

        for (int col = 0; col < 6; col++)
        {
            int pivot = col;
            double maxVal = Math.Abs(m[(col * 7) + col]);
            for (int r = col + 1; r < 6; r++)
            {
                double v = Math.Abs(m[(r * 7) + col]);
                if (v > maxVal)
                {
                    maxVal = v;
                    pivot = r;
                }
            }

            if (maxVal < 1e-15 || !double.IsFinite(maxVal))
            {
                return false;
            }

            if (pivot != col)
            {
                for (int j = col; j < 7; j++)
                {
                    (m[(col * 7) + j], m[(pivot * 7) + j]) = (m[(pivot * 7) + j], m[(col * 7) + j]);
                }
            }

            double invPivot = 1.0 / m[(col * 7) + col];
            for (int j = col; j < 7; j++)
            {
                m[(col * 7) + j] *= invPivot;
            }

            for (int r = 0; r < 6; r++)
            {
                if (r == col)
                {
                    continue;
                }

                double factor = m[(r * 7) + col];
                for (int j = col; j < 7; j++)
                {
                    m[(r * 7) + j] -= factor * m[(col * 7) + j];
                }
            }
        }

        for (int i = 0; i < 6; i++)
        {
            if (!double.IsFinite(m[(i * 7) + 6]))
            {
                return false;
            }

            x[i] = m[(i * 7) + 6];
        }

        return true;
    }

    private static Quaternion EnsurePositiveW(Quaternion q)
    {
        return q.W < 0f ? new Quaternion(-q.X, -q.Y, -q.Z, -q.W) : q;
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
