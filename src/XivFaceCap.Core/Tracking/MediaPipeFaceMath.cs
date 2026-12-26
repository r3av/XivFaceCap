using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;

namespace XivFaceCap.Core.Tracking;

/// <summary>
/// Parameters describing how a source image was letterboxed into a square detector input.
/// </summary>
public readonly record struct LetterboxTransform(
    float Scale,
    float OffsetX,
    float OffsetY,
    int SourceWidth,
    int SourceHeight,
    int DestSize);

/// <summary>
/// Decoded BlazeFace short-range face detection in full-frame source pixel coordinates.
/// </summary>
public readonly record struct FaceDetection(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float Score,
    Vector2 RightEye,
    Vector2 LeftEye,
    Vector2 NoseTip,
    Vector2 MouthCenter,
    Vector2 RightEar,
    Vector2 LeftEar);

/// <summary>
/// Oriented square region of interest in full-frame source pixel coordinates for FaceMesh inference.
/// </summary>
public readonly record struct FaceRoi(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float RotationRadians);

/// <summary>
/// Pure .NET 10 BCL geometry, image sampling, PnP head-pose, iris-gaze, and tensor-packing math
/// for Google MediaPipe's BlazeFace 128x128, FaceMesh 478-pt, and FaceBlendshapes 146-pt ONNX models.
/// </summary>
public static class MediaPipeFaceMath
{
    public const int BlazeFaceInputSize = 128;
    public const int BlazeFaceAnchorCount = 896;
    public const int BlazeFaceBoxStride = 16;
    public const int FaceMeshInputSize = 256;
    public const int LandmarkCount = 478;
    public const int BlendshapeLandmarkCount = 146;
    public const int MediaPipeBlendshapeCount = 52;
    public const float DefaultRoiScale = 1.5f;

    // Key MediaPipe 478-pt landmark indices (viewer perspective: RightEye = subject right / viewer left).
    public const int LandmarkRightEyeOuter = 33;
    public const int LandmarkRightEyeInner = 133;
    public const int LandmarkRightEyeUpper = 159;
    public const int LandmarkRightEyeLower = 145;
    public const int LandmarkLeftEyeOuter = 263;
    public const int LandmarkLeftEyeInner = 362;
    public const int LandmarkLeftEyeUpper = 386;
    public const int LandmarkLeftEyeLower = 374;
    public const int LandmarkRightIrisCenter = 468;
    public const int LandmarkLeftIrisCenter = 473;

    private const float DegreesToRadians = MathF.PI / 180f;
    private const float RadiansToDegrees = 180f / MathF.PI;
    private const float IrisHorizontalAngleScale = 58.0f;
    private const float IrisVerticalAngleScale = 48.0f;
    private const float MinEyeOpenRatioForGaze = 0.08f;
    private const float FullEyeOpenRatioForGaze = 0.22f;

    private static readonly Vector2[] BlazeFaceAnchorsBacking = GenerateBlazeFaceShortRangeAnchors();

    /// <summary>
    /// Exact 146-landmark subset (<c>kLandmarksSubsetIdxs</c>) from MediaPipe
    /// <c>face_blendshapes_graph.cc</c> (Apache-2.0 License).
    /// </summary>
    private static readonly int[] BlendshapeLandmarkSubsetBacking =
    [
        0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39,
        40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
        81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
        136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
        161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
        249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
        296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
        336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
        384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
        466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
    ];

    /// <summary>
    /// Canonical MediaPipe 468-pt rigid facial anchors in centimeters (OpenGL right-handed:
    /// +X = subject's left / viewer's right, +Y = up, +Z = forward toward camera).
    /// </summary>
    private static readonly (int LandmarkIndex, Vector3 PositionCm, float Weight)[] CanonicalHeadPoseAnchorsBacking =
    [
        (1, new Vector3(0.000f, -0.464f, 6.469f), 1.6f),     // Nose tip
        (4, new Vector3(0.000f, 0.340f, 6.763f), 1.4f),      // Nose tip upper
        (6, new Vector3(0.000f, 2.388f, 4.948f), 1.5f),      // Nose bridge
        (168, new Vector3(0.000f, 3.310f, 4.660f), 1.4f),    // Glabella
        (2, new Vector3(0.000f, -1.682f, 5.158f), 1.2f),     // Subnasale
        (33, new Vector3(-4.527f, 2.559f, 2.095f), 1.6f),    // Right eye outer corner
        (133, new Vector3(-1.737f, 2.419f, 3.314f), 1.5f),   // Right eye inner corner
        (263, new Vector3(4.527f, 2.559f, 2.095f), 1.6f),    // Left eye outer corner
        (362, new Vector3(1.737f, 2.419f, 3.314f), 1.5f),    // Left eye inner corner
        (10, new Vector3(0.000f, 7.684f, 2.337f), 0.9f),     // Forehead top
        (151, new Vector3(0.000f, 5.656f, 3.928f), 1.0f),    // Forehead center
        (127, new Vector3(-6.939f, 2.662f, -1.529f), 0.7f),  // Right temple
        (356, new Vector3(6.939f, 2.662f, -1.529f), 0.7f),   // Left temple
        (234, new Vector3(-7.056f, 0.340f, -2.012f), 0.6f),  // Right cheek/ear
        (454, new Vector3(7.056f, 0.340f, -2.012f), 0.6f),   // Left cheek/ear
        (152, new Vector3(0.000f, -7.406f, 2.415f), 0.35f),  // Chin (lower weight due to jaw motion)
    ];

    public static ReadOnlySpan<Vector2> BlazeFaceAnchors => BlazeFaceAnchorsBacking;

    public static ReadOnlySpan<int> BlendshapeLandmarkSubset => BlendshapeLandmarkSubsetBacking;

    public static ReadOnlySpan<(int LandmarkIndex, Vector3 PositionCm, float Weight)> CanonicalHeadPoseAnchors =>
        CanonicalHeadPoseAnchorsBacking;

    /// <summary>
    /// Letterboxes a BGRA32 image into a square NHWC RGB float tensor (pre-allocated) using bilinear sampling.
    /// </summary>
    public static void SampleLetterboxRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        Span<float> dstNhwc,
        int dstSize,
        out LetterboxTransform transform,
        bool normalizeMinusOneToOne = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(srcWidth, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(srcHeight, 0);
        ArgumentOutOfRangeException.ThrowIfLessThan(srcStride, srcWidth * 4);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(dstSize, 0);

        int requiredBytes = ((srcHeight - 1) * srcStride) + (srcWidth * 4);
        if (bgra.Length < requiredBytes)
        {
            throw new ArgumentException($"BGRA buffer too small: need {requiredBytes} bytes, got {bgra.Length}.", nameof(bgra));
        }

        int requiredFloats = dstSize * dstSize * 3;
        if (dstNhwc.Length < requiredFloats)
        {
            throw new ArgumentException($"Destination tensor too small: need {requiredFloats} floats, got {dstNhwc.Length}.", nameof(dstNhwc));
        }

        float scale = MathF.Min((float)dstSize / srcWidth, (float)dstSize / srcHeight);
        float scaledW = srcWidth * scale;
        float scaledH = srcHeight * scale;
        float offsetX = (dstSize - scaledW) * 0.5f;
        float offsetY = (dstSize - scaledH) * 0.5f;
        float invScale = 1f / scale;

        transform = new LetterboxTransform(scale, offsetX, offsetY, srcWidth, srcHeight, dstSize);

        float padValue = normalizeMinusOneToOne ? -1f : 0f;
        float channelScale = normalizeMinusOneToOne ? (2f / 255f) : (1f / 255f);
        float channelBias = normalizeMinusOneToOne ? -1f : 0f;

        int dstIdx = 0;
        for (int dy = 0; dy < dstSize; dy++)
        {
            float sy = ((dy + 0.5f - offsetY) * invScale) - 0.5f;
            bool yInBounds = sy >= -0.5f && sy <= srcHeight - 0.5f;

            for (int dx = 0; dx < dstSize; dx++)
            {
                float sx = ((dx + 0.5f - offsetX) * invScale) - 0.5f;
                if (!yInBounds || sx < -0.5f || sx > srcWidth - 0.5f)
                {
                    dstNhwc[dstIdx++] = padValue;
                    dstNhwc[dstIdx++] = padValue;
                    dstNhwc[dstIdx++] = padValue;
                    continue;
                }

                SampleBilinearBgra(bgra, srcWidth, srcHeight, srcStride, sx, sy, out float b, out float g, out float r);
                dstNhwc[dstIdx++] = (r * channelScale) + channelBias;
                dstNhwc[dstIdx++] = (g * channelScale) + channelBias;
                dstNhwc[dstIdx++] = (b * channelScale) + channelBias;
            }
        }
    }

    /// <summary>
    /// Decodes BlazeFace short-range 128x128 SSD boxes &amp; logits, applies Non-Maximum Suppression,
    /// and un-letterboxes detections back to full-frame source pixel coordinates.
    /// </summary>
    public static int DecodeBlazeFaceDetections(
        ReadOnlySpan<float> rawBoxes,
        ReadOnlySpan<float> rawScores,
        in LetterboxTransform letterbox,
        Span<FaceDetection> outDetections,
        float scoreThreshold = 0.5f,
        float iouThreshold = 0.3f)
    {
        if (rawBoxes.Length < BlazeFaceAnchorCount * BlazeFaceBoxStride
            || rawScores.Length < BlazeFaceAnchorCount
            || outDetections.IsEmpty
            || letterbox.Scale <= 0f)
        {
            return 0;
        }

        const int maxCandidates = 64;
        Span<FaceDetection> candidates = stackalloc FaceDetection[maxCandidates];
        int candidateCount = 0;

        float invInput = 1f / BlazeFaceInputSize;
        float invScale = 1f / letterbox.Scale;
        float destSize = letterbox.DestSize;
        ReadOnlySpan<Vector2> anchors = BlazeFaceAnchorsBacking;

        for (int i = 0; i < BlazeFaceAnchorCount; i++)
        {
            float logit = rawScores[i];
            if (!float.IsFinite(logit))
            {
                continue;
            }

            float score = Sigmoid(logit);
            if (score < scoreThreshold)
            {
                continue;
            }

            int boxOffset = i * BlazeFaceBoxStride;
            Vector2 anchor = anchors[i];

            float cxNorm = (rawBoxes[boxOffset] * invInput) + anchor.X;
            float cyNorm = (rawBoxes[boxOffset + 1] * invInput) + anchor.Y;
            float wNorm = rawBoxes[boxOffset + 2] * invInput;
            float hNorm = rawBoxes[boxOffset + 3] * invInput;
            if (!float.IsFinite(cxNorm) || !float.IsFinite(cyNorm) || !float.IsFinite(wNorm) || !float.IsFinite(hNorm)
                || wNorm <= 0f || hNorm <= 0f)
            {
                continue;
            }

            float cx = ((cxNorm * destSize) - letterbox.OffsetX) * invScale;
            float cy = ((cyNorm * destSize) - letterbox.OffsetY) * invScale;
            float w = wNorm * destSize * invScale;
            float h = hNorm * destSize * invScale;

            static Vector2 UnprojectKp(
                ReadOnlySpan<float> boxes,
                int bOff,
                int kpIndex,
                Vector2 anc,
                float invIn,
                float dstSz,
                float offX,
                float offY,
                float invSc)
            {
                int kOff = bOff + 4 + (kpIndex * 2);
                float kxNorm = (boxes[kOff] * invIn) + anc.X;
                float kyNorm = (boxes[kOff + 1] * invIn) + anc.Y;
                return new Vector2(
                    ((kxNorm * dstSz) - offX) * invSc,
                    ((kyNorm * dstSz) - offY) * invSc);
            }

            FaceDetection det = new(
                cx,
                cy,
                w,
                h,
                score,
                RightEye: UnprojectKp(rawBoxes, boxOffset, 0, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                LeftEye: UnprojectKp(rawBoxes, boxOffset, 1, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                NoseTip: UnprojectKp(rawBoxes, boxOffset, 2, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                MouthCenter: UnprojectKp(rawBoxes, boxOffset, 3, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                RightEar: UnprojectKp(rawBoxes, boxOffset, 4, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                LeftEar: UnprojectKp(rawBoxes, boxOffset, 5, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale));

            InsertSortedCandidate(candidates, ref candidateCount, det);
        }

        if (candidateCount == 0)
        {
            return 0;
        }

        // Greedy NMS in descending score order.
        Span<bool> suppressed = stackalloc bool[candidateCount];
        int outCount = 0;

        for (int i = 0; i < candidateCount && outCount < outDetections.Length; i++)
        {
            if (suppressed[i])
            {
                continue;
            }

            FaceDetection best = candidates[i];
            outDetections[outCount++] = best;

            for (int j = i + 1; j < candidateCount; j++)
            {
                if (!suppressed[j] && ComputeIoU(best, candidates[j]) > iouThreshold)
                {
                    suppressed[j] = true;
                }
            }
        }

        return outCount;
    }

    /// <summary>
    /// Computes an eye-line-aligned, 1.5x expanded square FaceMesh ROI from a BlazeFace detection.
    /// </summary>
    public static FaceRoi ComputeRoiFromDetection(in FaceDetection detection, float scale = DefaultRoiScale)
    {
        float safeScale = float.IsFinite(scale) && scale > 0.1f ? scale : DefaultRoiScale;
        float dx = detection.LeftEye.X - detection.RightEye.X;
        float dy = detection.LeftEye.Y - detection.RightEye.Y;
        float rotation = (dx * dx) + (dy * dy) > 1e-4f
            ? MathF.Atan2(dy, dx)
            : 0f;

        float side = MathF.Max(detection.Width, detection.Height) * safeScale;
        return new FaceRoi(detection.CenterX, detection.CenterY, side, side, rotation);
    }

    /// <summary>
    /// Extracts a rotated affine crop from a BGRA32 image into a pre-allocated NHWC RGB float tensor
    /// using bilinear interpolation (zero heap allocations).
    /// </summary>
    public static void SampleRotatedCropRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        in FaceRoi roi,
        Span<float> dstNhwc,
        int dstSize,
        bool normalizeMinusOneToOne = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(srcWidth, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(srcHeight, 0);
        ArgumentOutOfRangeException.ThrowIfLessThan(srcStride, srcWidth * 4);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(dstSize, 0);

        int requiredBytes = ((srcHeight - 1) * srcStride) + (srcWidth * 4);
        if (bgra.Length < requiredBytes)
        {
            throw new ArgumentException($"BGRA buffer too small: need {requiredBytes} bytes, got {bgra.Length}.", nameof(bgra));
        }

        int requiredFloats = dstSize * dstSize * 3;
        if (dstNhwc.Length < requiredFloats)
        {
            throw new ArgumentException($"Destination tensor too small: need {requiredFloats} floats, got {dstNhwc.Length}.", nameof(dstNhwc));
        }

        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);
        float invSize = 1f / dstSize;

        // Affine basis steps per destination pixel.
        float stepX_sx = roi.Width * invSize * cosR;
        float stepX_sy = roi.Width * invSize * sinR;
        float stepY_sx = -roi.Height * invSize * sinR;
        float stepY_sy = roi.Height * invSize * cosR;

        // Origin at destination pixel (0, 0) center -> u = 0.5/dstSize - 0.5, v = 0.5/dstSize - 0.5.
        float halfOffset = (0.5f * invSize) - 0.5f;
        float rowStartSx = roi.CenterX + (halfOffset * roi.Width * cosR) - (halfOffset * roi.Height * sinR) - 0.5f;
        float rowStartSy = roi.CenterY + (halfOffset * roi.Width * sinR) + (halfOffset * roi.Height * cosR) - 0.5f;

        float padValue = normalizeMinusOneToOne ? -1f : 0f;
        float channelScale = normalizeMinusOneToOne ? (2f / 255f) : (1f / 255f);
        float channelBias = normalizeMinusOneToOne ? -1f : 0f;

        int dstIdx = 0;
        for (int dy = 0; dy < dstSize; dy++)
        {
            float sx = rowStartSx;
            float sy = rowStartSy;

            for (int dx = 0; dx < dstSize; dx++)
            {
                if (sx < -0.5f || sx > srcWidth - 0.5f || sy < -0.5f || sy > srcHeight - 0.5f)
                {
                    dstNhwc[dstIdx++] = padValue;
                    dstNhwc[dstIdx++] = padValue;
                    dstNhwc[dstIdx++] = padValue;
                }
                else
                {
                    SampleBilinearBgra(bgra, srcWidth, srcHeight, srcStride, sx, sy, out float b, out float g, out float r);
                    dstNhwc[dstIdx++] = (r * channelScale) + channelBias;
                    dstNhwc[dstIdx++] = (g * channelScale) + channelBias;
                    dstNhwc[dstIdx++] = (b * channelScale) + channelBias;
                }

                sx += stepX_sx;
                sy += stepX_sy;
            }

            rowStartSx += stepY_sx;
            rowStartSy += stepY_sy;
        }
    }

    /// <summary>
    /// Inverse-affine unprojects 478 FaceMesh landmarks from crop space (<c>[0, modelInputSize]</c>)
    /// back into full-frame pixel coordinates (<c>X, Y</c>) and isotropic pixel depth (<c>Z</c>).
    /// </summary>
    public static void UnprojectLandmarks(
        ReadOnlySpan<float> rawLandmarks,
        in FaceRoi roi,
        float modelInputSize,
        Span<Vector3> outLandmarks)
    {
        if (rawLandmarks.Length < LandmarkCount * 3)
        {
            throw new ArgumentException($"Expected at least {LandmarkCount * 3} raw landmark floats, got {rawLandmarks.Length}.", nameof(rawLandmarks));
        }

        if (outLandmarks.Length < LandmarkCount)
        {
            throw new ArgumentException($"Expected at least {LandmarkCount} output landmarks, got {outLandmarks.Length}.", nameof(outLandmarks));
        }

        float invSize = float.IsFinite(modelInputSize) && modelInputSize > 1e-6f ? (1f / modelInputSize) : 1f;
        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);

        for (int i = 0; i < LandmarkCount; i++)
        {
            int off = i * 3;
            float u = (rawLandmarks[off] * invSize) - 0.5f;
            float v = (rawLandmarks[off + 1] * invSize) - 0.5f;
            float z = rawLandmarks[off + 2] * invSize;

            float ux = u * roi.Width;
            float vy = v * roi.Height;
            float px = roi.CenterX + (ux * cosR) - (vy * sinR);
            float py = roi.CenterY + (ux * sinR) + (vy * cosR);
            float pz = z * roi.Width;

            outLandmarks[i] = new Vector3(px, py, pz);
        }
    }

    /// <summary>
    /// Computes the next-frame square tracking ROI from the previous frame's 478 unprojected landmarks
    /// so BlazeFace only needs to run on startup or after tracking loss.
    /// </summary>
    public static FaceRoi ComputeRoiFromLandmarks(ReadOnlySpan<Vector3> landmarks, float scale = DefaultRoiScale)
    {
        if (landmarks.Length < LandmarkCount)
        {
            throw new ArgumentException($"Expected at least {LandmarkCount} landmarks, got {landmarks.Length}.", nameof(landmarks));
        }

        float safeScale = float.IsFinite(scale) && scale > 0.1f ? scale : DefaultRoiScale;

        Vector3 rightOuter = landmarks[LandmarkRightEyeOuter];
        Vector3 leftOuter = landmarks[LandmarkLeftEyeOuter];
        float dx = leftOuter.X - rightOuter.X;
        float dy = leftOuter.Y - rightOuter.Y;
        float rotation = (dx * dx) + (dy * dy) > 1e-4f
            ? MathF.Atan2(dy, dx)
            : 0f;

        float cosR = MathF.Cos(-rotation);
        float sinR = MathF.Sin(-rotation);

        float minX = float.MaxValue;
        float maxX = float.MinValue;
        float minY = float.MaxValue;
        float maxY = float.MinValue;

        // Rotate all 468 face mesh points into upright face frame to obtain a tight oriented bounding box.
        for (int i = 0; i < 468; i++)
        {
            Vector3 p = landmarks[i];
            float rx = (p.X * cosR) - (p.Y * sinR);
            float ry = (p.X * sinR) + (p.Y * cosR);
            if (rx < minX) minX = rx;
            if (rx > maxX) maxX = rx;
            if (ry < minY) minY = ry;
            if (ry > maxY) maxY = ry;
        }

        float localCx = 0.5f * (minX + maxX);
        float localCy = 0.5f * (minY + maxY);
        float boxW = maxX - minX;
        float boxH = maxY - minY;
        float side = MathF.Max(boxW, boxH) * safeScale;

        // Rotate center back to image pixel coordinates.
        float invCos = MathF.Cos(rotation);
        float invSin = MathF.Sin(rotation);
        float cx = (localCx * invCos) - (localCy * invSin);
        float cy = (localCx * invSin) + (localCy * invCos);

        return new FaceRoi(cx, cy, side, side, rotation);
    }

    /// <summary>
    /// Solves 3D-to-2D perspective head pose using damped Levenberg-Marquardt PnP on MediaPipe's
    /// canonical 468-pt rigid facial anchors. Returns an OpenGL hemisphere-consistent quaternion
    /// (<c>W &gt;= 0</c>, +X subject left, +Y up, +Z forward toward camera).
    /// </summary>
    public static bool EstimateHeadPose(
        ReadOnlySpan<Vector3> landmarks,
        float imageWidth,
        float imageHeight,
        Quaternion previousHeadRotation,
        out Quaternion headRotation,
        float focalLengthPixels = 0f)
    {
        return EstimateHeadPoseWithTranslation(
            landmarks,
            imageWidth,
            imageHeight,
            previousHeadRotation,
            out headRotation,
            out _,
            out _,
            focalLengthPixels);
    }

    /// <summary>
    /// Solves 3D-to-2D perspective head pose using damped Levenberg-Marquardt PnP on MediaPipe's
    /// canonical 468-pt rigid facial anchors, also returning the solved head position in meters
    /// (<c>+X</c> subject left, <c>+Y</c> up, <c>+Z</c> camera depth) and effective focal length.
    /// </summary>
    public static bool EstimateHeadPoseWithTranslation(
        ReadOnlySpan<Vector3> landmarks,
        float imageWidth,
        float imageHeight,
        Quaternion previousHeadRotation,
        out Quaternion headRotation,
        out Vector3 headPositionMeters,
        out float effectiveFocalLengthPixels,
        float focalLengthPixels = 0f)
    {
        headRotation = Quaternion.Identity;
        headPositionMeters = Vector3.Zero;
        effectiveFocalLengthPixels = 0f;
        if (landmarks.Length < 468
            || !float.IsFinite(imageWidth) || imageWidth <= 1f
            || !float.IsFinite(imageHeight) || imageHeight <= 1f)
        {
            return false;
        }

        ReadOnlySpan<(int LandmarkIndex, Vector3 PositionCm, float Weight)> anchors = CanonicalHeadPoseAnchorsBacking;
        int n = anchors.Length;

        float fx = float.IsFinite(focalLengthPixels) && focalLengthPixels > 1f
            ? focalLengthPixels
            : MathF.Max(imageWidth, imageHeight);
        effectiveFocalLengthPixels = fx;
        float cx = imageWidth * 0.5f;
        float cy = imageHeight * 0.5f;

        // Validate finite anchor observations and compute weak-perspective initialization.
        Vector2 rightEye2D = new(landmarks[LandmarkRightEyeOuter].X, landmarks[LandmarkRightEyeOuter].Y);
        Vector2 leftEye2D = new(landmarks[LandmarkLeftEyeOuter].X, landmarks[LandmarkLeftEyeOuter].Y);
        if (!float.IsFinite(rightEye2D.X) || !float.IsFinite(rightEye2D.Y)
            || !float.IsFinite(leftEye2D.X) || !float.IsFinite(leftEye2D.Y))
        {
            return false;
        }

        float eyeDist2D = Vector2.Distance(leftEye2D, rightEye2D);
        if (!float.IsFinite(eyeDist2D) || eyeDist2D < 2f)
        {
            return false;
        }

        // Canonical distance between landmarks 33 and 263 is 2 * 4.527 = 9.054 cm.
        const float canonicalEyeDistCm = 9.054f;
        float tz = Math.Clamp((fx * canonicalEyeDistCm) / eyeDist2D, 15f, 300f);

        // Initialize rotation from previous frame if valid, otherwise from eye-line roll.
        Quaternion q = QuaternionMath.NormalizeHemisphere(previousHeadRotation);
        if ((q.X * q.X) + (q.Y * q.Y) + (q.Z * q.Z) < 1e-8f)
        {
            float roll = -MathF.Atan2(leftEye2D.Y - rightEye2D.Y, leftEye2D.X - rightEye2D.X);
            q = QuaternionMath.NormalizeHemisphere(Quaternion.CreateFromAxisAngle(Vector3.UnitZ, roll));
        }

        // Initialize (tx, ty) from weighted centroid projection.
        float wSum = 0f;
        float txSum = 0f;
        float tySum = 0f;
        for (int i = 0; i < n; i++)
        {
            (int idx, Vector3 p3, float w) = anchors[i];
            Vector3 obs = landmarks[idx];
            if (!float.IsFinite(obs.X) || !float.IsFinite(obs.Y))
            {
                return false;
            }

            Vector3 rp = Vector3.Transform(p3, q);
            float zCam = MathF.Max(tz - rp.Z, 5f);
            txSum += w * ((((obs.X - cx) * zCam) / fx) - rp.X);
            tySum += w * (((-(obs.Y - cy) * zCam) / fx) - rp.Y);
            wSum += w;
        }

        float tx = txSum / wSum;
        float ty = tySum / wSum;

        // Damped Levenberg-Marquardt optimization over 6 DOF: [drx, dry, drz, dtx, dty, dtz].
        Span<double> h = stackalloc double[36];
        Span<double> g = stackalloc double[6];
        Span<double> a = stackalloc double[36];
        Span<double> b = stackalloc double[6];
        Span<double> delta = stackalloc double[6];

        double cost = ComputePnPCost(anchors, landmarks, q, tx, ty, tz, fx, cx, cy);
        double lambda = 1e-2;

        for (int iter = 0; iter < 16; iter++)
        {
            h.Clear();
            g.Clear();

            for (int i = 0; i < n; i++)
            {
                (int idx, Vector3 p3, float w) = anchors[i];
                Vector3 obs = landmarks[idx];
                Vector3 rp = Vector3.Transform(p3, q);

                double xCam = rp.X + tx;
                double yCam = rp.Y + ty;
                double zCam = tz - rp.Z;
                if (zCam < 5.0)
                {
                    zCam = 5.0;
                }

                double invZ = 1.0 / zCam;
                double invZ2 = invZ * invZ;

                double uPred = cx + (fx * xCam * invZ);
                double vPred = cy - (fx * yCam * invZ);
                double ru = uPred - obs.X;
                double rv = vPred - obs.Y;

                // Left-multiplied incremental rotation: q_new = exp(d_omega) * q
                // => d(rp) = d_omega x rp = [-rp.z * dwy + rp.y * dwz, rp.z * dwx - rp.x * dwz, -rp.y * dwx + rp.x * dwy]
                // Note zCam = tz - rp.z => dzCam = -d(rp.z) = rp.y * dwx - rp.x * dwy + dtz.
                double dx_dwx = 0.0;
                double dx_dwy = rp.Z;
                double dx_dwz = -rp.Y;

                double dy_dwx = -rp.Z;
                double dy_dwy = 0.0;
                double dy_dwz = rp.X;

                double dzc_dwx = -rp.Y;
                double dzc_dwy = rp.X;
                double dzc_dwz = 0.0;

                // du/d(param) = fx * (dx/zCam - xCam * dzCam / zCam^2)
                // dv/d(param) = -fx * (dy/zCam - yCam * dzCam / zCam^2)
                double ju0 = fx * ((dx_dwx * invZ) - (xCam * dzc_dwx * invZ2));
                double ju1 = fx * ((dx_dwy * invZ) - (xCam * dzc_dwy * invZ2));
                double ju2 = fx * ((dx_dwz * invZ) - (xCam * dzc_dwz * invZ2));
                double ju3 = fx * invZ;
                double ju4 = 0.0;
                double ju5 = -fx * xCam * invZ2;

                double jv0 = -fx * ((dy_dwx * invZ) - (yCam * dzc_dwx * invZ2));
                double jv1 = -fx * ((dy_dwy * invZ) - (yCam * dzc_dwy * invZ2));
                double jv2 = -fx * ((dy_dwz * invZ) - (yCam * dzc_dwz * invZ2));
                double jv3 = 0.0;
                double jv4 = -fx * invZ;
                double jv5 = fx * yCam * invZ2;

                Span<double> ju = [ju0, ju1, ju2, ju3, ju4, ju5];
                Span<double> jv = [jv0, jv1, jv2, jv3, jv4, jv5];

                double wd = w;
                for (int r = 0; r < 6; r++)
                {
                    g[r] += wd * ((ju[r] * ru) + (jv[r] * rv));
                    int rowOff = r * 6;
                    for (int c = r; c < 6; c++)
                    {
                        double val = wd * ((ju[r] * ju[c]) + (jv[r] * jv[c]));
                        h[rowOff + c] += val;
                    }
                }
            }

            // Mirror upper triangle to lower triangle.
            for (int r = 0; r < 6; r++)
            {
                for (int c = 0; c < r; c++)
                {
                    h[(r * 6) + c] = h[(c * 6) + r];
                }
            }

            bool accepted = false;
            for (int attempt = 0; attempt < 4; attempt++)
            {
                h.CopyTo(a);
                for (int r = 0; r < 6; r++)
                {
                    double diag = a[(r * 6) + r];
                    a[(r * 6) + r] = diag + (lambda * (diag > 1e-6 ? diag : 1.0));
                    b[r] = -g[r];
                }

                if (!SolveLinear6x6(a, b, delta))
                {
                    lambda *= 10.0;
                    continue;
                }

                Vector3 dOmega = new((float)delta[0], (float)delta[1], (float)delta[2]);
                float stepAngle = dOmega.Length();
                if (!float.IsFinite(stepAngle))
                {
                    lambda *= 10.0;
                    continue;
                }

                if (stepAngle > 0.5f)
                {
                    dOmega *= 0.5f / stepAngle;
                }

                Quaternion qCand = QuaternionMath.NormalizeHemisphere(QuaternionMath.RotationVectorToQuaternion(dOmega) * q);
                float txCand = tx + (float)delta[3];
                float tyCand = ty + (float)delta[4];
                float tzCand = Math.Clamp(tz + (float)delta[5], 10f, 400f);

                double candCost = ComputePnPCost(anchors, landmarks, qCand, txCand, tyCand, tzCand, fx, cx, cy);
                if (candCost < cost)
                {
                    double improvement = cost - candCost;
                    q = qCand;
                    tx = txCand;
                    ty = tyCand;
                    tz = tzCand;
                    cost = candCost;
                    lambda = Math.Max(lambda * 0.3, 1e-6);
                    accepted = true;

                    if (improvement < 1e-5 && stepAngle < 1e-4f)
                    {
                        headRotation = q;
                        headPositionMeters = new Vector3(tx * 0.01f, ty * 0.01f, tz * 0.01f);
                        return true;
                    }

                    break;
                }

                lambda = Math.Min(lambda * 5.0, 1e6);
            }

            if (!accepted && lambda >= 1e5)
            {
                break;
            }
        }

        headRotation = QuaternionMath.NormalizeHemisphere(q);
        headPositionMeters = new Vector3(tx * 0.01f, ty * 0.01f, tz * 0.01f);
        return true;
    }

    /// <summary>
    /// Estimates conjugate eye gaze quaternions from MediaPipe's 10 iris landmarks (<c>468..477</c>)
    /// relative to eye corners and eyelids, weighted by camera-facing eye visibility and openness.
    /// </summary>
    public static bool EstimateIrisGaze(
        ReadOnlySpan<Vector3> landmarks,
        Quaternion headRotation,
        out Quaternion leftEyeRotation,
        out Quaternion rightEyeRotation,
        float limitDegrees = FaceRigSolver.DefaultGazeLimitDegrees)
    {
        leftEyeRotation = Quaternion.Identity;
        rightEyeRotation = Quaternion.Identity;
        if (landmarks.Length < LandmarkCount)
        {
            return false;
        }

        (float visL, float visR) = FaceRigSolver.ComputeEyeVisibility(headRotation);

        float weightR = ComputeSingleEyeIrisOffset(
            landmarks,
            outerCornerIdx: LandmarkRightEyeOuter,
            innerCornerIdx: LandmarkRightEyeInner,
            upperLidIdx: LandmarkRightEyeUpper,
            lowerLidIdx: LandmarkRightEyeLower,
            irisStartIdx: LandmarkRightIrisCenter,
            isLeftEye: false,
            visibilityWeight: visR,
            out float rx,
            out float ry);

        float weightL = ComputeSingleEyeIrisOffset(
            landmarks,
            outerCornerIdx: LandmarkLeftEyeOuter,
            innerCornerIdx: LandmarkLeftEyeInner,
            upperLidIdx: LandmarkLeftEyeUpper,
            lowerLidIdx: LandmarkLeftEyeLower,
            irisStartIdx: LandmarkLeftIrisCenter,
            isLeftEye: true,
            visibilityWeight: visL,
            out float lx,
            out float ly);

        float totalWeight = weightL + weightR;
        if (totalWeight <= 1e-5f)
        {
            return false;
        }

        // Conjugate gaze: average horizontal (+X = subject left / viewer right) and vertical (+Y = up).
        float avgX = ((lx * weightL) + (rx * weightR)) / totalWeight;
        float avgY = ((ly * weightL) + (ry * weightR)) / totalWeight;

        float safeLimit = float.IsFinite(limitDegrees) && limitDegrees > 1f
            ? limitDegrees
            : FaceRigSolver.DefaultGazeLimitDegrees;

        float yawDeg = Math.Clamp(avgX * IrisHorizontalAngleScale, -safeLimit, safeLimit);
        float upDeg = Math.Clamp(avgY * IrisVerticalAngleScale, -safeLimit, safeLimit);

        if (MathF.Abs(yawDeg) < 0.35f && MathF.Abs(upDeg) < 0.35f)
        {
            return true;
        }

        Quaternion gaze = QuaternionMath.NormalizeHemisphere(
            Quaternion.CreateFromYawPitchRoll(yawDeg * DegreesToRadians, -upDeg * DegreesToRadians, 0f));
        leftEyeRotation = gaze;
        rightEyeRotation = gaze;
        return true;
    }

    /// <summary>
    /// Packs the exact MediaPipe 146-landmark subset from 478 unprojected landmarks into a
    /// pre-allocated <c>[1, 146, 2]</c> float tensor (292 floats).
    /// </summary>
    public static void PackBlendshapeInput(
        ReadOnlySpan<Vector3> landmarks,
        Span<float> dst146x2,
        float scaleX = 1f,
        float scaleY = 1f)
    {
        if (landmarks.Length < LandmarkCount)
        {
            throw new ArgumentException($"Expected at least {LandmarkCount} landmarks, got {landmarks.Length}.", nameof(landmarks));
        }

        if (dst146x2.Length < BlendshapeLandmarkCount * 2)
        {
            throw new ArgumentException($"Expected at least {BlendshapeLandmarkCount * 2} floats, got {dst146x2.Length}.", nameof(dst146x2));
        }

        ReadOnlySpan<int> subset = BlendshapeLandmarkSubsetBacking;
        for (int i = 0; i < BlendshapeLandmarkCount; i++)
        {
            Vector3 p = landmarks[subset[i]];
            int outOff = i * 2;
            dst146x2[outOff] = p.X * scaleX;
            dst146x2[outOff + 1] = p.Y * scaleY;
        }
    }

    /// <summary>
    /// Packs the exact MediaPipe 146-landmark subset directly from raw FaceMesh output (<c>[478 * 3]</c>)
    /// into crop-normalized <c>[1, 146, 2]</c> coordinates for <c>face_blendshapes.onnx</c>.
    /// </summary>
    public static void PackBlendshapeInputFromCrop(
        ReadOnlySpan<float> rawLandmarks478x3,
        float modelInputSize,
        Span<float> dst146x2)
    {
        if (rawLandmarks478x3.Length < LandmarkCount * 3)
        {
            throw new ArgumentException($"Expected at least {LandmarkCount * 3} raw landmark floats, got {rawLandmarks478x3.Length}.", nameof(rawLandmarks478x3));
        }

        if (dst146x2.Length < BlendshapeLandmarkCount * 2)
        {
            throw new ArgumentException($"Expected at least {BlendshapeLandmarkCount * 2} floats, got {dst146x2.Length}.", nameof(dst146x2));
        }

        float invSize = float.IsFinite(modelInputSize) && modelInputSize > 1e-6f ? (1f / modelInputSize) : 1f;
        ReadOnlySpan<int> subset = BlendshapeLandmarkSubsetBacking;
        for (int i = 0; i < BlendshapeLandmarkCount; i++)
        {
            int srcOff = subset[i] * 3;
            int outOff = i * 2;
            dst146x2[outOff] = rawLandmarks478x3[srcOff] * invSize;
            dst146x2[outOff + 1] = rawLandmarks478x3[srcOff + 1] * invSize;
        }
    }

    /// <summary>
    /// Maps MediaPipe's 52-element blendshape output (<c>[0] = _neutral</c>, <c>[1..51] = browDownLeft..noseSneerRight</c>)
    /// into canonical 52-element ARKit <see cref="BlendShapeId"/> order (<c>[51] = TongueOut = 0</c>).
    /// </summary>
    public static void MapMediaPipeBlendshapesToArkit(ReadOnlySpan<float> mediaPipeScores52, Span<float> arkitWeights52)
    {
        if (mediaPipeScores52.Length < MediaPipeBlendshapeCount)
        {
            throw new ArgumentException($"Expected at least {MediaPipeBlendshapeCount} MediaPipe scores, got {mediaPipeScores52.Length}.", nameof(mediaPipeScores52));
        }

        if (arkitWeights52.Length < BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected at least {BlendShapeNames.Count} ARKit output weights, got {arkitWeights52.Length}.", nameof(arkitWeights52));
        }

        for (int i = 0; i < 51; i++)
        {
            float v = mediaPipeScores52[i + 1];
            arkitWeights52[i] = float.IsFinite(v) ? Math.Clamp(v, 0f, 1f) : 0f;
        }

        arkitWeights52[(int)BlendShapeId.TongueOut] = 0f;
    }

    private static Vector2[] GenerateBlazeFaceShortRangeAnchors()
    {
        // Exact MediaPipe SsdAnchorsCalculator config for face_detection_short_range (128x128):
        // strides = [8, 16, 16, 16], 2 anchors per cell per layer => 16*16*2 + 8*8*6 = 896 anchors.
        var anchors = new Vector2[BlazeFaceAnchorCount];
        int writeIdx = 0;

        // Layer 0: stride 8 -> 16x16 grid, 2 anchors per cell.
        const int grid0 = BlazeFaceInputSize / 8;
        for (int y = 0; y < grid0; y++)
        {
            float cy = (y + 0.5f) / grid0;
            for (int x = 0; x < grid0; x++)
            {
                float cx = (x + 0.5f) / grid0;
                anchors[writeIdx++] = new Vector2(cx, cy);
                anchors[writeIdx++] = new Vector2(cx, cy);
            }
        }

        // Layers 1..3: stride 16 -> 8x8 grid, 3 layers * 2 anchors = 6 anchors per cell.
        const int grid1 = BlazeFaceInputSize / 16;
        for (int y = 0; y < grid1; y++)
        {
            float cy = (y + 0.5f) / grid1;
            for (int x = 0; x < grid1; x++)
            {
                float cx = (x + 0.5f) / grid1;
                for (int k = 0; k < 6; k++)
                {
                    anchors[writeIdx++] = new Vector2(cx, cy);
                }
            }
        }

        return anchors;
    }

    private static void SampleBilinearBgra(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        float sx,
        float sy,
        out float b,
        out float g,
        out float r)
    {
        float clampedX = Math.Clamp(sx, 0f, srcWidth - 1f);
        float clampedY = Math.Clamp(sy, 0f, srcHeight - 1f);

        int x0 = (int)clampedX;
        int y0 = (int)clampedY;
        int x1 = Math.Min(x0 + 1, srcWidth - 1);
        int y1 = Math.Min(y0 + 1, srcHeight - 1);

        float fx = clampedX - x0;
        float fy = clampedY - y0;
        float w00 = (1f - fx) * (1f - fy);
        float w10 = fx * (1f - fy);
        float w01 = (1f - fx) * fy;
        float w11 = fx * fy;

        int row0 = y0 * srcStride;
        int row1 = y1 * srcStride;
        int p00 = row0 + (x0 * 4);
        int p10 = row0 + (x1 * 4);
        int p01 = row1 + (x0 * 4);
        int p11 = row1 + (x1 * 4);

        b = (bgra[p00] * w00) + (bgra[p10] * w10) + (bgra[p01] * w01) + (bgra[p11] * w11);
        g = (bgra[p00 + 1] * w00) + (bgra[p10 + 1] * w10) + (bgra[p01 + 1] * w01) + (bgra[p11 + 1] * w11);
        r = (bgra[p00 + 2] * w00) + (bgra[p10 + 2] * w10) + (bgra[p01 + 2] * w01) + (bgra[p11 + 2] * w11);
    }

    private static float Sigmoid(float x)
    {
        float clamped = Math.Clamp(x, -80f, 80f);
        return 1f / (1f + MathF.Exp(-clamped));
    }

    private static void InsertSortedCandidate(Span<FaceDetection> buffer, ref int count, in FaceDetection candidate)
    {
        int insertAt = count;
        if (count == buffer.Length)
        {
            if (candidate.Score <= buffer[count - 1].Score)
            {
                return;
            }

            insertAt = count - 1;
        }
        else
        {
            count++;
        }

        while (insertAt > 0 && buffer[insertAt - 1].Score < candidate.Score)
        {
            buffer[insertAt] = buffer[insertAt - 1];
            insertAt--;
        }

        buffer[insertAt] = candidate;
    }

    private static float ComputeIoU(in FaceDetection a, in FaceDetection b)
    {
        float aMinX = a.CenterX - (a.Width * 0.5f);
        float aMaxX = a.CenterX + (a.Width * 0.5f);
        float aMinY = a.CenterY - (a.Height * 0.5f);
        float aMaxY = a.CenterY + (a.Height * 0.5f);

        float bMinX = b.CenterX - (b.Width * 0.5f);
        float bMaxX = b.CenterX + (b.Width * 0.5f);
        float bMinY = b.CenterY - (b.Height * 0.5f);
        float bMaxY = b.CenterY + (b.Height * 0.5f);

        float interW = MathF.Max(0f, MathF.Min(aMaxX, bMaxX) - MathF.Max(aMinX, bMinX));
        float interH = MathF.Max(0f, MathF.Min(aMaxY, bMaxY) - MathF.Max(aMinY, bMinY));
        float interArea = interW * interH;
        if (interArea <= 0f)
        {
            return 0f;
        }

        float unionArea = (a.Width * a.Height) + (b.Width * b.Height) - interArea;
        return unionArea > 1e-6f ? interArea / unionArea : 0f;
    }

    private static double ComputePnPCost(
        ReadOnlySpan<(int LandmarkIndex, Vector3 PositionCm, float Weight)> anchors,
        ReadOnlySpan<Vector3> landmarks,
        Quaternion q,
        float tx,
        float ty,
        float tz,
        float fx,
        float cx,
        float cy)
    {
        double total = 0.0;
        for (int i = 0; i < anchors.Length; i++)
        {
            (int idx, Vector3 p3, float w) = anchors[i];
            Vector3 obs = landmarks[idx];
            Vector3 rp = Vector3.Transform(p3, q);
            double zCam = tz - rp.Z;
            if (zCam < 5.0)
            {
                zCam = 5.0;
            }

            double uPred = cx + (fx * (rp.X + tx) / zCam);
            double vPred = cy - (fx * (rp.Y + ty) / zCam);
            double du = uPred - obs.X;
            double dv = vPred - obs.Y;
            total += w * ((du * du) + (dv * dv));
        }

        return total;
    }

    private static bool SolveLinear6x6(Span<double> a, Span<double> b, Span<double> x)
    {
        const int n = 6;
        for (int col = 0; col < n; col++)
        {
            int pivotRow = col;
            double maxAbs = Math.Abs(a[(col * n) + col]);
            for (int r = col + 1; r < n; r++)
            {
                double val = Math.Abs(a[(r * n) + col]);
                if (val > maxAbs)
                {
                    maxAbs = val;
                    pivotRow = r;
                }
            }

            if (maxAbs < 1e-12 || !double.IsFinite(maxAbs))
            {
                return false;
            }

            if (pivotRow != col)
            {
                for (int c = col; c < n; c++)
                {
                    (a[(col * n) + c], a[(pivotRow * n) + c]) = (a[(pivotRow * n) + c], a[(col * n) + c]);
                }

                (b[col], b[pivotRow]) = (b[pivotRow], b[col]);
            }

            double pivot = a[(col * n) + col];
            for (int r = col + 1; r < n; r++)
            {
                double factor = a[(r * n) + col] / pivot;
                for (int c = col + 1; c < n; c++)
                {
                    a[(r * n) + c] -= factor * a[(col * n) + c];
                }

                b[r] -= factor * b[col];
            }
        }

        for (int r = n - 1; r >= 0; r--)
        {
            double sum = b[r];
            for (int c = r + 1; c < n; c++)
            {
                sum -= a[(r * n) + c] * x[c];
            }

            double diag = a[(r * n) + r];
            if (Math.Abs(diag) < 1e-12)
            {
                return false;
            }

            x[r] = sum / diag;
            if (!double.IsFinite(x[r]))
            {
                return false;
            }
        }

        return true;
    }

    private static float ComputeSingleEyeIrisOffset(
        ReadOnlySpan<Vector3> landmarks,
        int outerCornerIdx,
        int innerCornerIdx,
        int upperLidIdx,
        int lowerLidIdx,
        int irisStartIdx,
        bool isLeftEye,
        float visibilityWeight,
        out float offsetX,
        out float offsetY)
    {
        offsetX = 0f;
        offsetY = 0f;

        Vector2 outer = new(landmarks[outerCornerIdx].X, landmarks[outerCornerIdx].Y);
        Vector2 inner = new(landmarks[innerCornerIdx].X, landmarks[innerCornerIdx].Y);
        Vector2 upper = new(landmarks[upperLidIdx].X, landmarks[upperLidIdx].Y);
        Vector2 lower = new(landmarks[lowerLidIdx].X, landmarks[lowerLidIdx].Y);

        // Build consistent +X (viewer right / subject left) and +Y (up in image = -imageY) basis.
        Vector2 leftMost = isLeftEye ? inner : outer;
        Vector2 rightMost = isLeftEye ? outer : inner;
        Vector2 horiz = rightMost - leftMost;
        float eyeWidth = horiz.Length();
        if (!float.IsFinite(eyeWidth) || eyeWidth < 2f)
        {
            return 0f;
        }

        Vector2 eX = horiz / eyeWidth;
        // Image Y points down, so "up" is rotated -90 deg from +eX: (eX.Y, -eX.X).
        Vector2 eY = new(eX.Y, -eX.X);

        float eyeOpenPixels = MathF.Abs(Vector2.Dot(upper - lower, eY));
        float openRatio = eyeOpenPixels / eyeWidth;
        float openWeight = Math.Clamp((openRatio - MinEyeOpenRatioForGaze) / (FullEyeOpenRatioForGaze - MinEyeOpenRatioForGaze), 0f, 1f);
        if (openWeight <= 1e-4f)
        {
            return 0f;
        }

        // Average iris center + 4 ring points for sub-pixel stability.
        Vector2 iris = Vector2.Zero;
        for (int k = 0; k < 5; k++)
        {
            Vector3 p = landmarks[irisStartIdx + k];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                return 0f;
            }

            iris += new Vector2(p.X, p.Y);
        }

        iris *= 0.2f;

        Vector2 cornerMid = 0.5f * (outer + inner);
        Vector2 lidMid = 0.5f * (upper + lower);

        float dx = Vector2.Dot(iris - cornerMid, eX) / eyeWidth;
        float dy = Vector2.Dot(iris - lidMid, eY) / eyeWidth;
        if (!float.IsFinite(dx) || !float.IsFinite(dy))
        {
            return 0f;
        }

        offsetX = Math.Clamp(dx, -0.5f, 0.5f);
        offsetY = Math.Clamp(dy, -0.5f, 0.5f);
        return visibilityWeight * openWeight;
    }
}
