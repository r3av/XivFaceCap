using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Tracking;

/// <summary>
/// Decoded MediaPipe palm detection in full-frame source pixel coordinates.
/// </summary>
public readonly record struct PalmDetection(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float Score,
    Vector2 WristCenter,
    Vector2 IndexMcp,
    Vector2 MiddleMcp,
    Vector2 RingMcp,
    Vector2 PinkyMcp,
    Vector2 ThumbCmc,
    Vector2 ThumbMcp);

/// <summary>
/// Oriented square region of interest in full-frame source pixel coordinates for Hand Landmark inference.
/// </summary>
public readonly record struct HandRoi(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float RotationRadians);

/// <summary>
/// Tracked hand candidate awaiting subject left/right slot assignment.
/// </summary>
public sealed record HandSlotCandidate(
    SingleHandFrame Frame,
    bool IsSubjectLeft,
    float HandednessConfidence,
    float CenterX);

/// <summary>
/// Pure .NET 10 BCL geometry, SSD anchor decoding, ROI tracking, depth estimation, and handedness math
/// for Google MediaPipe's Palm Detector (192x192) and Hand Landmarker (224x224) ONNX models.
/// </summary>
public static class MediaPipeHandMath
{
    public const int PalmDetectorInputSize = 192;
    public const int PalmAnchorCount = 2016;
    public const int PalmBoxStride = 18;
    public const int PalmKeypointCount = 7;

    public const int HandLandmarksInputSize = 224;
    public const int HandLandmarkCount = 21;
    public const int MaxTrackedHands = 2;

    public const float PalmRoiScale = 2.6f;
    public const float PalmRoiShiftY = -0.5f;
    public const float LandmarkRoiScale = 2.0f;
    public const float LandmarkRoiShiftY = -0.1f;

    public const float MinHandDepthMeters = 0.20f;
    public const float MaxHandDepthMeters = 1.60f;

    private const float HalfPi = MathF.PI * 0.5f;
    private const float TwoPi = MathF.PI * 2f;

    private static readonly Vector2[] PalmAnchorsBacking = GeneratePalmDetectorAnchors();
    private static readonly int[] RigidPalmIndices = [0, 1, 5, 9, 13, 17];

    public static ReadOnlySpan<Vector2> PalmAnchors => PalmAnchorsBacking;

    /// <summary>
    /// Letterboxes a BGRA32 image into a 192x192 NHWC RGB float tensor in <c>[0, 1]</c>
    /// (required by MediaPipe <c>palm_detection_full</c> / <c>hand_detector.tflite</c>).
    /// </summary>
    public static void SamplePalmDetectorRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        Span<float> dstNhwc,
        out LetterboxTransform transform)
    {
        MediaPipeFaceMath.SampleLetterboxRgb(
            bgra,
            srcWidth,
            srcHeight,
            srcStride,
            dstNhwc,
            PalmDetectorInputSize,
            out transform,
            normalizeMinusOneToOne: false);
    }

    /// <summary>
    /// Decodes MediaPipe 192x192 palm SSD boxes &amp; logits, applies weighted IoU NMS,
    /// and un-letterboxes detections back to full-frame source pixel coordinates.
    /// </summary>
    public static int DecodePalmDetections(
        ReadOnlySpan<float> rawBoxes,
        ReadOnlySpan<float> rawScores,
        in LetterboxTransform letterbox,
        Span<PalmDetection> outDetections,
        float scoreThreshold = 0.5f,
        float iouThreshold = 0.3f)
    {
        if (rawBoxes.Length < PalmAnchorCount * PalmBoxStride
            || rawScores.Length < PalmAnchorCount
            || outDetections.IsEmpty
            || !float.IsFinite(letterbox.Scale)
            || letterbox.Scale <= 0f)
        {
            return 0;
        }

        const int maxCandidates = 64;
        Span<PalmDetection> candidates = stackalloc PalmDetection[maxCandidates];
        int candidateCount = 0;

        float invInput = 1f / PalmDetectorInputSize;
        float invScale = 1f / letterbox.Scale;
        float destSize = letterbox.DestSize;
        ReadOnlySpan<Vector2> anchors = PalmAnchorsBacking;

        for (int i = 0; i < PalmAnchorCount; i++)
        {
            float logit = rawScores[i];
            if (!float.IsFinite(logit))
            {
                continue;
            }

            float score = Sigmoid(Math.Clamp(logit, -100f, 100f));
            if (score < scoreThreshold)
            {
                continue;
            }

            int boxOffset = i * PalmBoxStride;
            Vector2 anchor = anchors[i];

            float cxNorm = (rawBoxes[boxOffset] * invInput) + anchor.X;
            float cyNorm = (rawBoxes[boxOffset + 1] * invInput) + anchor.Y;
            float wNorm = rawBoxes[boxOffset + 2] * invInput;
            float hNorm = rawBoxes[boxOffset + 3] * invInput;
            if (!float.IsFinite(cxNorm) || !float.IsFinite(cyNorm)
                || !float.IsFinite(wNorm) || !float.IsFinite(hNorm)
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

            PalmDetection det = new(
                cx,
                cy,
                w,
                h,
                score,
                WristCenter: UnprojectKp(rawBoxes, boxOffset, 0, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                IndexMcp: UnprojectKp(rawBoxes, boxOffset, 1, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                MiddleMcp: UnprojectKp(rawBoxes, boxOffset, 2, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                RingMcp: UnprojectKp(rawBoxes, boxOffset, 3, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                PinkyMcp: UnprojectKp(rawBoxes, boxOffset, 4, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                ThumbCmc: UnprojectKp(rawBoxes, boxOffset, 5, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                ThumbMcp: UnprojectKp(rawBoxes, boxOffset, 6, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale));

            InsertSortedCandidate(candidates, ref candidateCount, det);
        }

        if (candidateCount == 0)
        {
            return 0;
        }

        // Weighted IoU NMS matching MediaPipe NonMaxSuppressionCalculator (algorithm: WEIGHTED).
        Span<bool> suppressed = stackalloc bool[candidateCount];
        int outCount = 0;

        for (int i = 0; i < candidateCount && outCount < outDetections.Length; i++)
        {
            if (suppressed[i])
            {
                continue;
            }

            PalmDetection seed = candidates[i];
            float wSum = seed.Score;
            float cxSum = seed.CenterX * seed.Score;
            float cySum = seed.CenterY * seed.Score;
            float bwSum = seed.Width * seed.Score;
            float bhSum = seed.Height * seed.Score;
            Vector2 kp0 = seed.WristCenter * seed.Score;
            Vector2 kp1 = seed.IndexMcp * seed.Score;
            Vector2 kp2 = seed.MiddleMcp * seed.Score;
            Vector2 kp3 = seed.RingMcp * seed.Score;
            Vector2 kp4 = seed.PinkyMcp * seed.Score;
            Vector2 kp5 = seed.ThumbCmc * seed.Score;
            Vector2 kp6 = seed.ThumbMcp * seed.Score;
            suppressed[i] = true;

            for (int j = i + 1; j < candidateCount; j++)
            {
                if (!suppressed[j] && ComputeIoU(seed, candidates[j]) > iouThreshold)
                {
                    PalmDetection c = candidates[j];
                    suppressed[j] = true;
                    wSum += c.Score;
                    cxSum += c.CenterX * c.Score;
                    cySum += c.CenterY * c.Score;
                    bwSum += c.Width * c.Score;
                    bhSum += c.Height * c.Score;
                    kp0 += c.WristCenter * c.Score;
                    kp1 += c.IndexMcp * c.Score;
                    kp2 += c.MiddleMcp * c.Score;
                    kp3 += c.RingMcp * c.Score;
                    kp4 += c.PinkyMcp * c.Score;
                    kp5 += c.ThumbCmc * c.Score;
                    kp6 += c.ThumbMcp * c.Score;
                }
            }

            float invW = 1f / MathF.Max(wSum, 1e-6f);
            outDetections[outCount++] = new PalmDetection(
                cxSum * invW,
                cySum * invW,
                bwSum * invW,
                bhSum * invW,
                seed.Score,
                kp0 * invW,
                kp1 * invW,
                kp2 * invW,
                kp3 * invW,
                kp4 * invW,
                kp5 * invW,
                kp6 * invW);
        }

        return outCount;
    }

    /// <summary>
    /// Computes the upright, shifted, and 2.6x-expanded square hand ROI from a palm detection
    /// (matching MediaPipe <c>palm_detection_detection_to_roi.pbtxt</c>).
    /// </summary>
    public static HandRoi ComputeRoiFromPalmDetection(in PalmDetection detection, float scale = PalmRoiScale)
    {
        float safeScale = float.IsFinite(scale) && scale > 0.1f ? scale : PalmRoiScale;
        float dx = detection.MiddleMcp.X - detection.WristCenter.X;
        float dy = detection.MiddleMcp.Y - detection.WristCenter.Y;
        float rotation = (dx * dx) + (dy * dy) > 1e-4f
            ? NormalizeAngleRadians(MathF.Atan2(dy, dx) + HalfPi)
            : 0f;

        float longSide = MathF.Max(detection.Width, detection.Height);
        // Shift along rotated local Y by PalmRoiShiftY * longSide = -0.5 * longSide:
        // local (0, dy) rotated by +theta -> (-dy * sin(theta), dy * cos(theta)).
        float shiftY = PalmRoiShiftY * longSide;
        float cx = detection.CenterX - (shiftY * MathF.Sin(rotation));
        float cy = detection.CenterY + (shiftY * MathF.Cos(rotation));
        float side = longSide * safeScale;
        return new HandRoi(cx, cy, side, side, rotation);
    }

    /// <summary>
    /// Extracts a rotated affine hand crop from a BGRA32 image into a pre-allocated 224x224
    /// NHWC RGB float tensor in <c>[0, 1]</c>.
    /// </summary>
    public static void SampleHandCropRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        in HandRoi roi,
        Span<float> dstNhwc)
    {
        MediaPipeFaceMath.SampleRotatedCropRgb(
            bgra,
            srcWidth,
            srcHeight,
            srcStride,
            new FaceRoi(roi.CenterX, roi.CenterY, roi.Width, roi.Height, roi.RotationRadians),
            dstNhwc,
            HandLandmarksInputSize,
            normalizeMinusOneToOne: false);
    }

    /// <summary>
    /// Inverse-affine unprojects 21 Hand Landmarker image coordinates from crop space
    /// (<c>[0, 224]</c>) back into full-frame pixel coordinates (<c>X, Y</c>) and scaled depth (<c>Z</c>).
    /// </summary>
    public static void UnprojectHandLandmarks(
        ReadOnlySpan<float> raw63,
        in HandRoi roi,
        Span<Vector3> outImage21)
    {
        if (raw63.Length < HandLandmarkCount * 3)
        {
            throw new ArgumentException($"Expected at least {HandLandmarkCount * 3} landmark floats, got {raw63.Length}.", nameof(raw63));
        }

        if (outImage21.Length < HandLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {HandLandmarkCount} output landmarks, got {outImage21.Length}.", nameof(outImage21));
        }

        const float invSize = 1f / HandLandmarksInputSize;
        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);

        for (int i = 0; i < HandLandmarkCount; i++)
        {
            int off = i * 3;
            float u = (raw63[off] * invSize) - 0.5f;
            float v = (raw63[off + 1] * invSize) - 0.5f;
            float z = raw63[off + 2] * invSize;

            float ux = u * roi.Width;
            float vy = v * roi.Height;
            float px = roi.CenterX + (ux * cosR) - (vy * sinR);
            float py = roi.CenterY + (ux * sinR) + (vy * cosR);
            float pz = z * roi.Width;
            outImage21[i] = new Vector3(px, py, pz);
        }
    }

    /// <summary>
    /// Un-rotates 21 metric world landmarks (<c>Identity_3</c>) from upright crop space back into
    /// full-image orientation by rotating <c>(X, Y)</c> by <c>+roi.RotationRadians</c>.
    /// </summary>
    public static void UnprojectWorldLandmarks(
        ReadOnlySpan<float> rawWorld63,
        in HandRoi roi,
        Span<Vector3> outWorld21)
    {
        if (rawWorld63.Length < HandLandmarkCount * 3)
        {
            throw new ArgumentException($"Expected at least {HandLandmarkCount * 3} world landmark floats, got {rawWorld63.Length}.", nameof(rawWorld63));
        }

        if (outWorld21.Length < HandLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {HandLandmarkCount} output world landmarks, got {outWorld21.Length}.", nameof(outWorld21));
        }

        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);

        for (int i = 0; i < HandLandmarkCount; i++)
        {
            int off = i * 3;
            float wx = rawWorld63[off];
            float wy = rawWorld63[off + 1];
            float wz = rawWorld63[off + 2];

            float ix = (wx * cosR) - (wy * sinR);
            float iy = (wx * sinR) + (wy * cosR);
            outWorld21[i] = new Vector3(ix, iy, wz);
        }
    }

    /// <summary>
    /// Computes the next-frame square tracking ROI from the previous frame's 21 unprojected image landmarks
    /// (matching MediaPipe <c>hand_landmark_landmarks_to_roi.pbtxt</c>: <c>shift_y = -0.1</c>, <c>scale = 2.0</c>).
    /// </summary>
    public static HandRoi ComputeRoiFromHandLandmarks(ReadOnlySpan<Vector3> imageLandmarks21, float scale = LandmarkRoiScale)
    {
        if (imageLandmarks21.Length < HandLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {HandLandmarkCount} landmarks, got {imageLandmarks21.Length}.", nameof(imageLandmarks21));
        }

        float safeScale = float.IsFinite(scale) && scale > 0.1f ? scale : LandmarkRoiScale;
        Vector3 wrist = imageLandmarks21[0];
        Vector3 midPalm = 0.5f * ((0.5f * (imageLandmarks21[5] + imageLandmarks21[17])) + imageLandmarks21[9]);

        float dx = midPalm.X - wrist.X;
        float dy = midPalm.Y - wrist.Y;
        float rotation = (dx * dx) + (dy * dy) > 1e-4f
            ? NormalizeAngleRadians(MathF.Atan2(dy, dx) + HalfPi)
            : 0f;

        float cosNeg = MathF.Cos(-rotation);
        float sinNeg = MathF.Sin(-rotation);

        float minX = float.MaxValue;
        float maxX = float.MinValue;
        float minY = float.MaxValue;
        float maxY = float.MinValue;

        for (int i = 0; i < HandLandmarkCount; i++)
        {
            Vector3 p = imageLandmarks21[i];
            float rx = (p.X * cosNeg) - (p.Y * sinNeg);
            float ry = (p.X * sinNeg) + (p.Y * cosNeg);
            if (rx < minX) minX = rx;
            if (rx > maxX) maxX = rx;
            if (ry < minY) minY = ry;
            if (ry > maxY) maxY = ry;
        }

        float localCx = 0.5f * (minX + maxX);
        float localCy = 0.5f * (minY + maxY);
        float boxW = maxX - minX;
        float boxH = maxY - minY;
        float longSide = MathF.Max(boxW, boxH);

        float localShiftedCy = localCy + (LandmarkRoiShiftY * longSide);
        float cosPos = MathF.Cos(rotation);
        float sinPos = MathF.Sin(rotation);
        float cx = (localCx * cosPos) - (localShiftedCy * sinPos);
        float cy = (localCx * sinPos) + (localShiftedCy * cosPos);
        float side = longSide * safeScale;

        return new HandRoi(cx, cy, side, side, rotation);
    }

    /// <summary>
    /// Sanitizes MediaPipe's already-sigmoided hand presence score (<c>Identity_1</c>) into <c>[0, 1]</c>.
    /// </summary>
    public static float DecodeHandPresence(float rawPresenceOutput)
    {
        return float.IsFinite(rawPresenceOutput) ? Math.Clamp(rawPresenceOutput, 0f, 1f) : 0f;
    }

    /// <summary>
    /// Decodes MediaPipe's already-sigmoided handedness score (<c>Identity_2[0]</c>) into subject anatomical side
    /// and confidence. Per MediaPipe <c>TensorsToClassificationCalculator</c> binary classification,
    /// index <c>0</c> (<c>p</c>) is <c>Right</c> on unmirrored frames and index <c>1</c> (<c>1 - p</c>) is <c>Left</c>;
    /// on raw unmirrored webcam frames (<paramref name="inputIsMirrored"/> = <c>false</c>),
    /// scores <c>&lt; 0.5</c> correspond to subject Left hand and <c>&gt;= 0.5</c> to subject Right hand.
    /// </summary>
    public static (bool IsSubjectLeft, float Confidence) DecodeHandedness(
        float rawHandednessOutput,
        bool inputIsMirrored = false)
    {
        float p = float.IsFinite(rawHandednessOutput) ? Math.Clamp(rawHandednessOutput, 0f, 1f) : 0.5f;
        bool isLeft = inputIsMirrored ? p >= 0.5f : p < 0.5f;
        float confidence = MathF.Max(p, 1f - p);
        return (isLeft, confidence);
    }

    /// <summary>
    /// Estimates monocular wrist depth (meters) from the rigid 6-point palm subset
    /// (<c>{0, 1, 5, 9, 13, 17}</c>) 2D-vs-3D scale ratio multiplied by camera focal length.
    /// </summary>
    public static float EstimateHandDepthMeters(
        ReadOnlySpan<Vector3> imageLandmarks21,
        ReadOnlySpan<Vector3> worldLandmarks21,
        float focalLengthPixels)
    {
        if (imageLandmarks21.Length < HandLandmarkCount
            || worldLandmarks21.Length < HandLandmarkCount
            || !float.IsFinite(focalLengthPixels)
            || focalLengthPixels <= 1f)
        {
            return float.NaN;
        }

        Vector2 imgCentroid = Vector2.Zero;
        Vector2 worldCentroid = Vector2.Zero;
        for (int i = 0; i < RigidPalmIndices.Length; i++)
        {
            int idx = RigidPalmIndices[i];
            Vector3 ip = imageLandmarks21[idx];
            Vector3 wp = worldLandmarks21[idx];
            if (!float.IsFinite(ip.X) || !float.IsFinite(ip.Y)
                || !float.IsFinite(wp.X) || !float.IsFinite(wp.Y) || !float.IsFinite(wp.Z))
            {
                return float.NaN;
            }

            imgCentroid += new Vector2(ip.X, ip.Y);
            worldCentroid += new Vector2(wp.X, wp.Y);
        }

        float invN = 1f / RigidPalmIndices.Length;
        imgCentroid *= invN;
        worldCentroid *= invN;

        float sumImgDist = 0f;
        float sumWorldXyDist = 0f;
        for (int i = 0; i < RigidPalmIndices.Length; i++)
        {
            int idx = RigidPalmIndices[i];
            Vector2 ip = new(imageLandmarks21[idx].X, imageLandmarks21[idx].Y);
            Vector2 wp = new(worldLandmarks21[idx].X, worldLandmarks21[idx].Y);
            sumImgDist += Vector2.Distance(ip, imgCentroid);
            sumWorldXyDist += Vector2.Distance(wp, worldCentroid);
        }

        float metersPerPixel;
        if (sumImgDist >= 10f && sumWorldXyDist >= 0.01f)
        {
            metersPerPixel = sumWorldXyDist / sumImgDist;
        }
        else
        {
            // Foreshortened edge-on palm fallback using wrist->middle-MCP segment.
            float pxLen = Vector2.Distance(
                new Vector2(imageLandmarks21[0].X, imageLandmarks21[0].Y),
                new Vector2(imageLandmarks21[9].X, imageLandmarks21[9].Y));
            float mLen = Vector3.Distance(worldLandmarks21[0], worldLandmarks21[9]);
            if (pxLen < 4f || mLen < 0.01f)
            {
                return float.NaN;
            }

            metersPerPixel = mLen / pxLen;
        }

        float depth = focalLengthPixels * metersPerPixel;
        return float.IsFinite(depth) ? Math.Clamp(depth, MinHandDepthMeters, MaxHandDepthMeters) : float.NaN;
    }

    /// <summary>
    /// Computes axis-aligned bounding-box IoU between two square ROIs for slot deduplication.
    /// </summary>
    public static float ComputeRoiIoU(in HandRoi a, in HandRoi b)
    {
        float inter = ComputeRoiIntersectionArea(in a, in b);
        if (inter <= 0f)
        {
            return 0f;
        }

        float areaA = MathF.Max(0f, a.Width) * MathF.Max(0f, a.Height);
        float areaB = MathF.Max(0f, b.Width) * MathF.Max(0f, b.Height);
        float union = areaA + areaB - inter;
        return union > 1e-6f ? inter / union : 0f;
    }

    /// <summary>
    /// Computes intersection area divided by the smaller ROI area to catch nested palm/landmark ROIs
    /// on the same hand where plain IoU falls below threshold.
    /// </summary>
    public static float ComputeRoiIntersectionOverMinArea(in HandRoi a, in HandRoi b)
    {
        float areaA = MathF.Max(0f, a.Width) * MathF.Max(0f, a.Height);
        float areaB = MathF.Max(0f, b.Width) * MathF.Max(0f, b.Height);
        float minArea = MathF.Min(areaA, areaB);
        if (minArea <= 1e-6f)
        {
            return 0f;
        }

        float inter = ComputeRoiIntersectionArea(in a, in b);
        return inter > 0f ? inter / minArea : 0f;
    }

    /// <summary>
    /// Computes the palm centroid (<c>{0, 5, 9, 13, 17}</c>) and MediaPipe baseline span
    /// (<c>max(d(0,5), d(5,17), d(17,0))</c>) in full-frame pixel coordinates.
    /// </summary>
    public static bool ComputeHandPalmMetrics(
        ReadOnlySpan<Vector3> imageLandmarks21,
        out Vector2 palmCenter,
        out float baselineSpan)
    {
        palmCenter = Vector2.Zero;
        baselineSpan = 0f;
        if (imageLandmarks21.Length < HandLandmarkCount)
        {
            return false;
        }

        Vector3 w = imageLandmarks21[0];
        Vector3 i = imageLandmarks21[5];
        Vector3 m = imageLandmarks21[9];
        Vector3 r = imageLandmarks21[13];
        Vector3 p = imageLandmarks21[17];

        if (!float.IsFinite(w.X) || !float.IsFinite(w.Y)
            || !float.IsFinite(i.X) || !float.IsFinite(i.Y)
            || !float.IsFinite(m.X) || !float.IsFinite(m.Y)
            || !float.IsFinite(r.X) || !float.IsFinite(r.Y)
            || !float.IsFinite(p.X) || !float.IsFinite(p.Y))
        {
            return false;
        }

        Vector2 w2 = new(w.X, w.Y);
        Vector2 i2 = new(i.X, i.Y);
        Vector2 m2 = new(m.X, m.Y);
        Vector2 r2 = new(r.X, r.Y);
        Vector2 p2 = new(p.X, p.Y);

        palmCenter = (w2 + i2 + m2 + r2 + p2) * 0.2f;
        baselineSpan = MathF.Max(
            Vector2.Distance(w2, i2),
            MathF.Max(Vector2.Distance(i2, p2), Vector2.Distance(p2, w2)));
        return float.IsFinite(baselineSpan) && baselineSpan > 0f;
    }

    /// <summary>
    /// Determines whether a newly detected palm duplicates an already-active tracking slot,
    /// handling scale mismatches between 2.6x palm ROIs and 2.0x landmark ROIs.
    /// </summary>
    public static bool IsPalmDetectionDuplicateOfSlot(
        in PalmDetection detection,
        in HandRoi candidateRoi,
        in HandRoi existingRoi,
        bool existingHasPalmMetrics,
        Vector2 existingPalmCenter,
        float existingBaselineSpan)
    {
        if (ComputeRoiIoU(in existingRoi, in candidateRoi) > 0.20f)
        {
            return true;
        }

        if (ComputeRoiIntersectionOverMinArea(in existingRoi, in candidateRoi) > 0.45f)
        {
            return true;
        }

        if (existingHasPalmMetrics
            && float.IsFinite(existingPalmCenter.X)
            && float.IsFinite(existingPalmCenter.Y))
        {
            Vector2 detPalmCenter = float.IsFinite(detection.WristCenter.X)
                && float.IsFinite(detection.WristCenter.Y)
                && float.IsFinite(detection.MiddleMcp.X)
                && float.IsFinite(detection.MiddleMcp.Y)
                ? 0.5f * (detection.WristCenter + detection.MiddleMcp)
                : new Vector2(detection.CenterX, detection.CenterY);

            float scaleRef = MathF.Max(
                MathF.Max(existingBaselineSpan, MathF.Max(detection.Width, detection.Height)),
                24f);
            if (Vector2.Distance(detPalmCenter, existingPalmCenter) < 1.15f * scaleRef)
            {
                return true;
            }
        }
        else
        {
            float scaleRef = MathF.Max(MathF.Min(existingRoi.Width, candidateRoi.Width), 24f);
            if (Vector2.Distance(
                new Vector2(existingRoi.CenterX, existingRoi.CenterY),
                new Vector2(candidateRoi.CenterX, candidateRoi.CenterY)) < 0.45f * scaleRef)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Detects converged duplicate hand slots using MediaPipe <c>HandLandmarksDeduplicationCalculator</c>
    /// landmark matching plus tight AABB overlap and palm-centroid proximity checks.
    /// </summary>
    public static bool AreLandmarksDuplicateHand(
        ReadOnlySpan<Vector3> landmarksA,
        ReadOnlySpan<Vector3> landmarksB,
        bool sameHandedness)
    {
        if (!ComputeHandPalmMetrics(landmarksA, out Vector2 palmCenterA, out float baselineA)
            || !ComputeHandPalmMetrics(landmarksB, out Vector2 palmCenterB, out float baselineB))
        {
            return false;
        }

        float maxBaseline = MathF.Max(MathF.Max(baselineA, baselineB), 16f);
        float distThreshold = maxBaseline * 0.2f;

        int matchedCount = 0;
        float minAx = float.MaxValue, maxAx = float.MinValue, minAy = float.MaxValue, maxAy = float.MinValue;
        float minBx = float.MaxValue, maxBx = float.MinValue, minBy = float.MaxValue, maxBy = float.MinValue;

        for (int i = 0; i < HandLandmarkCount; i++)
        {
            Vector3 a = landmarksA[i];
            Vector3 b = landmarksB[i];
            if (!float.IsFinite(a.X) || !float.IsFinite(a.Y) || !float.IsFinite(b.X) || !float.IsFinite(b.Y))
            {
                return false;
            }

            if (a.X < minAx) minAx = a.X;
            if (a.X > maxAx) maxAx = a.X;
            if (a.Y < minAy) minAy = a.Y;
            if (a.Y > maxAy) maxAy = a.Y;

            if (b.X < minBx) minBx = b.X;
            if (b.X > maxBx) maxBx = b.X;
            if (b.Y < minBy) minBy = b.Y;
            if (b.Y > maxBy) maxBy = b.Y;

            if (Vector2.Distance(new Vector2(a.X, a.Y), new Vector2(b.X, b.Y)) < distThreshold)
            {
                matchedCount++;
            }
        }

        float ix1 = MathF.Max(minAx, minBx);
        float iy1 = MathF.Max(minAy, minBy);
        float ix2 = MathF.Min(maxAx, maxBx);
        float iy2 = MathF.Min(maxAy, maxBy);
        float inter = MathF.Max(0f, ix2 - ix1) * MathF.Max(0f, iy2 - iy1);
        float areaA = MathF.Max(0f, maxAx - minAx) * MathF.Max(0f, maxAy - minAy);
        float areaB = MathF.Max(0f, maxBx - minBx) * MathF.Max(0f, maxBy - minBy);
        float union = areaA + areaB - inter;
        float minArea = MathF.Min(areaA, areaB);

        float iou = union > 1e-6f ? inter / union : 0f;
        float ioMin = minArea > 1e-6f ? inter / minArea : 0f;
        float palmDist = Vector2.Distance(palmCenterA, palmCenterB);

        return (matchedCount >= 10 && iou > 0.2f)
            || matchedCount >= 12
            || (iou > 0.55f && palmDist < 0.55f * maxBaseline)
            || (sameHandedness && ioMin > 0.50f && palmDist < 0.85f * maxBaseline);
    }

    private static float ComputeRoiIntersectionArea(in HandRoi a, in HandRoi b)
    {
        float ax1 = a.CenterX - (a.Width * 0.5f);
        float ay1 = a.CenterY - (a.Height * 0.5f);
        float ax2 = a.CenterX + (a.Width * 0.5f);
        float ay2 = a.CenterY + (a.Height * 0.5f);

        float bx1 = b.CenterX - (b.Width * 0.5f);
        float by1 = b.CenterY - (b.Height * 0.5f);
        float bx2 = b.CenterX + (b.Width * 0.5f);
        float by2 = b.CenterY + (b.Height * 0.5f);

        float ix1 = MathF.Max(ax1, bx1);
        float iy1 = MathF.Max(ay1, by1);
        float ix2 = MathF.Min(ax2, bx2);
        float iy2 = MathF.Min(ay2, by2);

        float iw = MathF.Max(0f, ix2 - ix1);
        float ih = MathF.Max(0f, iy2 - iy1);
        return iw * ih;
    }

    /// <summary>
    /// Assigns up to two tracked hand candidates into anatomical subject Left and Right slots,
    /// using handedness confidence first and spatial horizontal position as tie-breaker when both
    /// candidates claim the same side.
    /// </summary>
    public static (SingleHandFrame? Left, SingleHandFrame? Right) AssignHandsToLeftRight(
        ReadOnlySpan<HandSlotCandidate> candidates)
    {
        if (candidates.IsEmpty)
        {
            return (null, null);
        }

        if (candidates.Length == 1)
        {
            HandSlotCandidate only = candidates[0];
            return only.IsSubjectLeft ? (only.Frame, null) : (null, only.Frame);
        }

        // Pick top two candidates by handedness confidence.
        int bestA = 0;
        int bestB = 1;
        if (candidates[1].HandednessConfidence > candidates[0].HandednessConfidence)
        {
            bestA = 1;
            bestB = 0;
        }

        for (int i = 2; i < candidates.Length; i++)
        {
            float conf = candidates[i].HandednessConfidence;
            if (conf > candidates[bestA].HandednessConfidence)
            {
                bestB = bestA;
                bestA = i;
            }
            else if (conf > candidates[bestB].HandednessConfidence)
            {
                bestB = i;
            }
        }

        HandSlotCandidate a = candidates[bestA];
        HandSlotCandidate b = candidates[bestB];

        if (a.IsSubjectLeft != b.IsSubjectLeft)
        {
            return a.IsSubjectLeft ? (a.Frame, b.Frame) : (b.Frame, a.Frame);
        }

        // Defensive duplicate guard: never mirror a duplicate single hand onto the opposite side.
        if (float.IsFinite(a.Frame.WristImageNorm.X)
            && float.IsFinite(a.Frame.WristImageNorm.Y)
            && float.IsFinite(b.Frame.WristImageNorm.X)
            && float.IsFinite(b.Frame.WristImageNorm.Y)
            && Vector2.Distance(a.Frame.WristImageNorm, b.Frame.WristImageNorm) < 0.06f)
        {
            return a.IsSubjectLeft ? (a.Frame, null) : (null, a.Frame);
        }

        // Both claimed the same side: in an unmirrored camera frame facing the subject,
        // subject's anatomical Left hand appears on the viewer's RIGHT (larger X).
        return a.CenterX >= b.CenterX ? (a.Frame, b.Frame) : (b.Frame, a.Frame);
    }

    private static Vector2[] GeneratePalmDetectorAnchors()
    {
        // Exact MediaPipe SsdAnchorsCalculator config for palm_detection_cpu.pbtxt (192x192):
        // strides = [8, 16, 16, 16], 2 anchors per cell per layer => 24*24*2 + 12*12*6 = 1152 + 864 = 2016.
        var anchors = new Vector2[PalmAnchorCount];
        int writeIdx = 0;

        // Layer 0: stride 8 -> 24x24 grid, 2 anchors per cell.
        const int grid0 = PalmDetectorInputSize / 8;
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

        // Layers 1..3: stride 16 -> 12x12 grid, 3 layers * 2 anchors = 6 anchors per cell.
        const int grid1 = PalmDetectorInputSize / 16;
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

    private static float NormalizeAngleRadians(float angle)
    {
        if (!float.IsFinite(angle))
        {
            return 0f;
        }

        while (angle > MathF.PI) angle -= TwoPi;
        while (angle < -MathF.PI) angle += TwoPi;
        return angle;
    }

    private static float Sigmoid(float x)
    {
        return 1f / (1f + MathF.Exp(-x));
    }

    private static void InsertSortedCandidate(Span<PalmDetection> buffer, ref int count, in PalmDetection candidate)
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

        while (insertAt > 0 && candidate.Score > buffer[insertAt - 1].Score)
        {
            buffer[insertAt] = buffer[insertAt - 1];
            insertAt--;
        }

        buffer[insertAt] = candidate;
    }

    private static float ComputeIoU(in PalmDetection a, in PalmDetection b)
    {
        float ax1 = a.CenterX - (a.Width * 0.5f);
        float ay1 = a.CenterY - (a.Height * 0.5f);
        float ax2 = a.CenterX + (a.Width * 0.5f);
        float ay2 = a.CenterY + (a.Height * 0.5f);

        float bx1 = b.CenterX - (b.Width * 0.5f);
        float by1 = b.CenterY - (b.Height * 0.5f);
        float bx2 = b.CenterX + (b.Width * 0.5f);
        float by2 = b.CenterY + (b.Height * 0.5f);

        float ix1 = MathF.Max(ax1, bx1);
        float iy1 = MathF.Max(ay1, by1);
        float ix2 = MathF.Min(ax2, bx2);
        float iy2 = MathF.Min(ay2, by2);

        float iw = MathF.Max(0f, ix2 - ix1);
        float ih = MathF.Max(0f, iy2 - iy1);
        float inter = iw * ih;
        if (inter <= 0f)
        {
            return 0f;
        }

        float areaA = MathF.Max(0f, a.Width) * MathF.Max(0f, a.Height);
        float areaB = MathF.Max(0f, b.Width) * MathF.Max(0f, b.Height);
        float union = areaA + areaB - inter;
        return union > 1e-6f ? inter / union : 0f;
    }
}
