using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Tracking;

/// <summary>
/// Decoded MediaPipe BlazePose detection in full-frame source pixel coordinates.
/// </summary>
public readonly record struct PoseDetection(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float Score,
    Vector2 MidHip,
    Vector2 FullBodyScale,
    Vector2 MidShoulder,
    Vector2 UpperBodyScale);

/// <summary>
/// Oriented square region of interest in full-frame source pixel coordinates for Pose Landmark inference.
/// </summary>
public readonly record struct PoseRoi(
    float CenterX,
    float CenterY,
    float Width,
    float Height,
    float RotationRadians);

/// <summary>
/// Unprojected pose landmark in full-frame source pixel coordinates with clamped visibility and presence.
/// </summary>
public readonly record struct PoseImageLandmark(
    float X,
    float Y,
    float Z,
    float Visibility,
    float Presence);

/// <summary>
/// Pure .NET 10 BCL geometry, SSD anchor decoding, heatmap refinement, ROI tracking, and
/// Holistic pose-to-hand ROI projection math for Google MediaPipe's Pose Detector (224x224),
/// Pose Landmarker (256x256), and Hand ROI Refinement (256x256) ONNX models.
/// </summary>
public static class MediaPipePoseMath
{
    public const int PoseDetectorInputSize = 224;
    public const int PoseAnchorCount = 2254;
    public const int PoseBoxStride = 12;
    public const int PoseKeypointCount = 4;

    public const int PoseLandmarksInputSize = 256;
    public const int PoseLandmarkCount = 33;
    public const int PoseTotalLandmarkCount = 39;
    public const int PoseHeatmapSize = 64;
    public const float PoseRoiScale = 1.25f;

    public const int HandRecropInputSize = 256;
    public const float PoseHandRoiScale = 2.7f;
    public const float PoseHandRoiShiftY = -0.1f;
    public const float HandRecropShiftY = -0.1f;

    public const int LeftShoulder = 11;
    public const int RightShoulder = 12;
    public const int LeftElbow = 13;
    public const int RightElbow = 14;
    public const int LeftWrist = 15;
    public const int RightWrist = 16;
    public const int LeftPinky = 17;
    public const int RightPinky = 18;
    public const int LeftIndex = 19;
    public const int RightIndex = 20;
    public const int LeftThumb = 21;
    public const int RightThumb = 22;
    public const int LeftHip = 23;
    public const int RightHip = 24;
    public const int AuxMidHip = 33;
    public const int AuxFullBodyScale = 34;

    private const float HalfPi = MathF.PI * 0.5f;
    private const float TwoPi = MathF.PI * 2f;
    private const float RadToDeg = 180f / MathF.PI;
    private const float MinHeatmapConfidenceToRefine = 0.5f;
    private const int HeatmapKernelRadius = 3; // 7x7 kernel per MediaPipe pose_landmarks_detector_graph.cc

    private const float MinPoseWristVisibility = 0.1f;
    private const float TrackRotationThresholdDeg = 40.0f;
    private const float TrackTranslationThreshold = 0.2f;
    private const float TrackScaleThreshold = 0.4f;
    private const float TrackRecropMargin = -0.1f;

    private static readonly Vector2[] PoseAnchorsBacking = GeneratePoseDetectorAnchors();

    public static ReadOnlySpan<Vector2> PoseAnchors => PoseAnchorsBacking;

    /// <summary>
    /// Letterboxes a BGRA32 image into a 224x224 NHWC RGB float tensor in <c>[-1, 1]</c>
    /// (required by MediaPipe <c>pose_detection_cpu.pbtxt</c>).
    /// </summary>
    public static void SamplePoseDetectorRgb(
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
            PoseDetectorInputSize,
            out transform,
            normalizeMinusOneToOne: true);
    }

    /// <summary>
    /// Decodes MediaPipe 224x224 BlazePose SSD boxes &amp; logits, applies weighted IoU NMS,
    /// and un-letterboxes detections back to full-frame source pixel coordinates.
    /// </summary>
    public static int DecodePoseDetections(
        ReadOnlySpan<float> rawBoxes,
        ReadOnlySpan<float> rawScores,
        in LetterboxTransform letterbox,
        Span<PoseDetection> outDetections,
        float scoreThreshold = 0.5f,
        float iouThreshold = 0.3f)
    {
        if (rawBoxes.Length < PoseAnchorCount * PoseBoxStride
            || rawScores.Length < PoseAnchorCount
            || outDetections.IsEmpty
            || !float.IsFinite(letterbox.Scale)
            || letterbox.Scale <= 0f)
        {
            return 0;
        }

        const int maxCandidates = 64;
        Span<PoseDetection> candidates = stackalloc PoseDetection[maxCandidates];
        int candidateCount = 0;

        float invInput = 1f / PoseDetectorInputSize;
        float invScale = 1f / letterbox.Scale;
        float destSize = letterbox.DestSize;
        ReadOnlySpan<Vector2> anchors = PoseAnchorsBacking;

        for (int i = 0; i < PoseAnchorCount; i++)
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

            int boxOffset = i * PoseBoxStride;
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

            PoseDetection det = new(
                cx,
                cy,
                w,
                h,
                score,
                MidHip: UnprojectKp(rawBoxes, boxOffset, 0, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                FullBodyScale: UnprojectKp(rawBoxes, boxOffset, 1, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                MidShoulder: UnprojectKp(rawBoxes, boxOffset, 2, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale),
                UpperBodyScale: UnprojectKp(rawBoxes, boxOffset, 3, anchor, invInput, destSize, letterbox.OffsetX, letterbox.OffsetY, invScale));

            InsertSortedCandidate(candidates, ref candidateCount, det);
        }

        if (candidateCount == 0)
        {
            return 0;
        }

        Span<bool> suppressed = stackalloc bool[candidateCount];
        int outCount = 0;

        for (int i = 0; i < candidateCount && outCount < outDetections.Length; i++)
        {
            if (suppressed[i])
            {
                continue;
            }

            PoseDetection seed = candidates[i];
            float wSum = seed.Score;
            float cxSum = seed.CenterX * seed.Score;
            float cySum = seed.CenterY * seed.Score;
            float bwSum = seed.Width * seed.Score;
            float bhSum = seed.Height * seed.Score;
            Vector2 kp0 = seed.MidHip * seed.Score;
            Vector2 kp1 = seed.FullBodyScale * seed.Score;
            Vector2 kp2 = seed.MidShoulder * seed.Score;
            Vector2 kp3 = seed.UpperBodyScale * seed.Score;
            suppressed[i] = true;

            for (int j = i + 1; j < candidateCount; j++)
            {
                if (!suppressed[j] && ComputeIoU(seed, candidates[j]) > iouThreshold)
                {
                    PoseDetection c = candidates[j];
                    suppressed[j] = true;
                    wSum += c.Score;
                    cxSum += c.CenterX * c.Score;
                    cySum += c.CenterY * c.Score;
                    bwSum += c.Width * c.Score;
                    bhSum += c.Height * c.Score;
                    kp0 += c.MidHip * c.Score;
                    kp1 += c.FullBodyScale * c.Score;
                    kp2 += c.MidShoulder * c.Score;
                    kp3 += c.UpperBodyScale * c.Score;
                }
            }

            float invW = 1f / MathF.Max(wSum, 1e-6f);
            outDetections[outCount++] = new PoseDetection(
                cxSum * invW,
                cySum * invW,
                bwSum * invW,
                bhSum * invW,
                seed.Score,
                kp0 * invW,
                kp1 * invW,
                kp2 * invW,
                kp3 * invW);
        }

        return outCount;
    }

    /// <summary>
    /// Computes the upright square pose ROI from a BlazePose detection using alignment keypoints
    /// <c>0 (MidHip) -&gt; 1 (FullBodyScale)</c> with target angle <c>+90°</c> and <c>1.25x</c> scaling.
    /// </summary>
    public static PoseRoi ComputeRoiFromPoseDetection(in PoseDetection detection, float scale = PoseRoiScale)
    {
        return ComputeAlignmentRect(detection.MidHip, detection.FullBodyScale, scale);
    }

    /// <summary>
    /// Computes the next-frame upright square pose ROI from auxiliary landmarks <c>33</c> and <c>34</c>
    /// using <c>AlignmentPointsRectsCalculator</c> (<c>target_angle = +90°</c>, <c>scale = 1.25x</c>).
    /// </summary>
    public static PoseRoi ComputeRoiFromAuxiliaryLandmarks(Vector2 auxCenter, Vector2 auxScale, float scale = PoseRoiScale)
    {
        return ComputeAlignmentRect(auxCenter, auxScale, scale);
    }

    /// <summary>
    /// Extracts a rotated affine pose crop from a BGRA32 image into a pre-allocated 256x256
    /// NHWC RGB float tensor in <c>[0, 1]</c> (required by MediaPipe <c>pose_landmark_by_roi_cpu.pbtxt</c>).
    /// </summary>
    public static void SamplePoseCropRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        in PoseRoi roi,
        Span<float> dstNhwc)
    {
        MediaPipeFaceMath.SampleRotatedCropRgb(
            bgra,
            srcWidth,
            srcHeight,
            srcStride,
            new FaceRoi(roi.CenterX, roi.CenterY, roi.Width, roi.Height, roi.RotationRadians),
            dstNhwc,
            PoseLandmarksInputSize,
            normalizeMinusOneToOne: false);
    }

    /// <summary>
    /// Sanitizes MediaPipe's pose presence score (<c>Identity_1</c>) into <c>[0, 1]</c>.
    /// </summary>
    public static float DecodePosePresence(float rawPresenceOutput)
    {
        return float.IsFinite(rawPresenceOutput) ? Math.Clamp(rawPresenceOutput, 0f, 1f) : 0f;
    }

    /// <summary>
    /// Decodes the 39x5 pose landmarks tensor, applies optional 7x7 heatmap refinement,
    /// and inverse-affine unprojects the 33 body landmarks plus auxiliary landmarks 33 &amp; 34
    /// back into full-frame pixel coordinates.
    /// </summary>
    public static void DecodeAndUnprojectPoseLandmarks(
        ReadOnlySpan<float> raw195,
        ReadOnlySpan<float> rawHeatmap64x64x39,
        in PoseRoi roi,
        Span<PoseImageLandmark> outImage33,
        out Vector2 auxCenter,
        out Vector2 auxScale)
    {
        if (raw195.Length < PoseTotalLandmarkCount * 5)
        {
            throw new ArgumentException($"Expected at least {PoseTotalLandmarkCount * 5} pose landmark floats, got {raw195.Length}.", nameof(raw195));
        }

        if (outImage33.Length < PoseLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {PoseLandmarkCount} output pose landmarks, got {outImage33.Length}.", nameof(outImage33));
        }

        bool useHeatmap = rawHeatmap64x64x39.Length >= PoseHeatmapSize * PoseHeatmapSize * PoseTotalLandmarkCount;
        const float invInputSize = 1f / PoseLandmarksInputSize;
        const float invHmSize = 1f / PoseHeatmapSize;
        const int hmRowStride = PoseHeatmapSize * PoseTotalLandmarkCount;

        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);

        auxCenter = new Vector2(roi.CenterX, roi.CenterY);
        auxScale = new Vector2(roi.CenterX, roi.CenterY - (roi.Height * 0.4f));

        for (int i = 0; i < AuxFullBodyScale + 1; i++)
        {
            int off = i * 5;
            float xNorm = raw195[off] * invInputSize;
            float yNorm = raw195[off + 1] * invInputSize;
            float zNorm = raw195[off + 2] * invInputSize;
            float visLogit = raw195[off + 3];
            float presLogit = raw195[off + 4];

            float visibility = float.IsFinite(visLogit) ? Sigmoid(Math.Clamp(visLogit, -100f, 100f)) : 0f;
            float presence = float.IsFinite(presLogit) ? Sigmoid(Math.Clamp(presLogit, -100f, 100f)) : 0f;

            if (useHeatmap && float.IsFinite(xNorm) && float.IsFinite(yNorm))
            {
                int centerCol = (int)(xNorm * PoseHeatmapSize);
                int centerRow = (int)(yNorm * PoseHeatmapSize);
                if (centerCol >= 0 && centerCol < PoseHeatmapSize && centerRow >= 0 && centerRow < PoseHeatmapSize)
                {
                    int beginCol = Math.Max(0, centerCol - HeatmapKernelRadius);
                    int endCol = Math.Min(PoseHeatmapSize, centerCol + HeatmapKernelRadius + 1);
                    int beginRow = Math.Max(0, centerRow - HeatmapKernelRadius);
                    int endRow = Math.Min(PoseHeatmapSize, centerRow + HeatmapKernelRadius + 1);

                    float sum = 0f;
                    float weightedCol = 0f;
                    float weightedRow = 0f;
                    float maxConf = 0f;

                    for (int row = beginRow; row < endRow; row++)
                    {
                        int rowOff = row * hmRowStride;
                        for (int col = beginCol; col < endCol; col++)
                        {
                            float logit = rawHeatmap64x64x39[rowOff + (col * PoseTotalLandmarkCount) + i];
                            if (!float.IsFinite(logit))
                            {
                                continue;
                            }

                            float conf = Sigmoid(Math.Clamp(logit, -100f, 100f));
                            sum += conf;
                            if (conf > maxConf)
                            {
                                maxConf = conf;
                            }

                            weightedCol += col * conf;
                            weightedRow += row * conf;
                        }
                    }

                    if (maxConf >= MinHeatmapConfidenceToRefine && sum > 0f)
                    {
                        xNorm = (weightedCol / sum) * invHmSize;
                        yNorm = (weightedRow / sum) * invHmSize;
                    }
                }
            }

            float u = xNorm - 0.5f;
            float v = yNorm - 0.5f;
            float ux = u * roi.Width;
            float vy = v * roi.Height;
            float px = roi.CenterX + (ux * cosR) - (vy * sinR);
            float py = roi.CenterY + (ux * sinR) + (vy * cosR);

            if (i < PoseLandmarkCount)
            {
                float pz = zNorm * roi.Width;
                outImage33[i] = new PoseImageLandmark(px, py, pz, visibility, presence);
            }
            else if (i == AuxMidHip)
            {
                auxCenter = new Vector2(px, py);
            }
            else if (i == AuxFullBodyScale)
            {
                auxScale = new Vector2(px, py);
            }
        }
    }

    /// <summary>
    /// Un-rotates the first 33 metric world landmarks (meters, hip-centered) from upright crop space
    /// into full-image orientation by rotating <c>(X, Y)</c> by <c>+roi.RotationRadians</c> and copies
    /// visibility &amp; presence from <paramref name="imageLandmarks33"/>.
    /// </summary>
    public static void UnprojectPoseWorldLandmarks(
        ReadOnlySpan<float> rawWorld117,
        ReadOnlySpan<PoseImageLandmark> imageLandmarks33,
        in PoseRoi roi,
        Span<PoseLandmark3D> outWorld33)
    {
        if (rawWorld117.Length < PoseLandmarkCount * 3)
        {
            throw new ArgumentException($"Expected at least {PoseLandmarkCount * 3} pose world landmark floats, got {rawWorld117.Length}.", nameof(rawWorld117));
        }

        if (imageLandmarks33.Length < PoseLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {PoseLandmarkCount} image pose landmarks, got {imageLandmarks33.Length}.", nameof(imageLandmarks33));
        }

        if (outWorld33.Length < PoseLandmarkCount)
        {
            throw new ArgumentException($"Expected at least {PoseLandmarkCount} output world landmarks, got {outWorld33.Length}.", nameof(outWorld33));
        }

        float cosR = MathF.Cos(roi.RotationRadians);
        float sinR = MathF.Sin(roi.RotationRadians);

        for (int i = 0; i < PoseLandmarkCount; i++)
        {
            int off = i * 3;
            float wx = rawWorld117[off];
            float wy = rawWorld117[off + 1];
            float wz = rawWorld117[off + 2];

            float ix = (wx * cosR) - (wy * sinR);
            float iy = (wx * sinR) + (wy * cosR);
            outWorld33[i] = new PoseLandmark3D(
                new Vector3(ix, iy, wz),
                imageLandmarks33[i].Visibility,
                imageLandmarks33[i].Presence);
        }
    }

    /// <summary>
    /// Derives a coarse oriented hand ROI from Pose Landmarker wrist, pinky, and index landmarks
    /// matching MediaPipe <c>HandDetectionsFromPoseToRectsCalculator</c> and
    /// <c>holistic_hand_tracking.cc</c> (<c>scale = 2.7</c>, <c>shift_y = -0.1</c>).
    /// </summary>
    public static bool TryComputeHandRoiFromPose(
        ReadOnlySpan<PoseImageLandmark> poseImage33,
        bool isLeft,
        int imageWidth,
        int imageHeight,
        out HandRoi roi)
    {
        roi = default;
        if (poseImage33.Length < PoseLandmarkCount || imageWidth <= 0 || imageHeight <= 0)
        {
            return false;
        }

        PoseImageLandmark wrist = poseImage33[isLeft ? LeftWrist : RightWrist];
        PoseImageLandmark pinky = poseImage33[isLeft ? LeftPinky : RightPinky];
        PoseImageLandmark index = poseImage33[isLeft ? LeftIndex : RightIndex];

        if (!float.IsFinite(wrist.X) || !float.IsFinite(wrist.Y)
            || !float.IsFinite(pinky.X) || !float.IsFinite(pinky.Y)
            || !float.IsFinite(index.X) || !float.IsFinite(index.Y)
            || wrist.Visibility < MinPoseWristVisibility)
        {
            return false;
        }

        if (wrist.X < -0.15f * imageWidth || wrist.X > 1.15f * imageWidth
            || wrist.Y < -0.15f * imageHeight || wrist.Y > 1.15f * imageHeight)
        {
            return false;
        }

        float midX = ((2f * index.X) + pinky.X) / 3f;
        float midY = ((2f * index.Y) + pinky.Y) / 3f;
        float dx = midX - wrist.X;
        float dy = midY - wrist.Y;
        float dist = MathF.Sqrt((dx * dx) + (dy * dy));
        if (!float.IsFinite(dist) || dist < 4f)
        {
            return false;
        }

        float boxSize = dist * 2f;
        float rotation = NormalizeAngleRadians(MathF.Atan2(dy, dx) + HalfPi);
        // RectTransformationCalculator shifts by original rect height * shift_y before scaling.
        float shiftY = PoseHandRoiShiftY * boxSize;
        float cx = midX - (shiftY * MathF.Sin(rotation));
        float cy = midY + (shiftY * MathF.Cos(rotation));
        float side = boxSize * PoseHandRoiScale;

        roi = new HandRoi(cx, cy, side, side, rotation);
        return true;
    }

    /// <summary>
    /// Extracts a rotated affine crop into a pre-allocated 256x256 NHWC RGB float tensor in <c>[0, 1]</c>
    /// for MediaPipe's <c>hand_roi_refinement.onnx</c> model.
    /// </summary>
    public static void SampleHandRecropRgb(
        ReadOnlySpan<byte> bgra,
        int srcWidth,
        int srcHeight,
        int srcStride,
        in HandRoi coarseRoi,
        Span<float> dstNhwc)
    {
        MediaPipeFaceMath.SampleRotatedCropRgb(
            bgra,
            srcWidth,
            srcHeight,
            srcStride,
            new FaceRoi(coarseRoi.CenterX, coarseRoi.CenterY, coarseRoi.Width, coarseRoi.Height, coarseRoi.RotationRadians),
            dstNhwc,
            HandRecropInputSize,
            normalizeMinusOneToOne: false);
    }

    /// <summary>
    /// Decodes the 2 alignment points emitted by <c>hand_roi_refinement.onnx</c> (4-float or 6-float layout)
    /// into a refined hand ROI matching MediaPipe <c>HandRoiRefinementGraph</c>
    /// (<c>target_angle = -90°</c>, <c>scale = 1.0</c>, <c>shift_y = -0.1</c>).
    /// </summary>
    public static bool TryDecodeRefinedHandRoi(
        ReadOnlySpan<float> rawRecrop,
        in HandRoi coarseRoi,
        out HandRoi refinedRoi)
    {
        refinedRoi = default;
        if (rawRecrop.Length < 4
            || !float.IsFinite(coarseRoi.Width) || coarseRoi.Width <= 1f
            || !float.IsFinite(coarseRoi.Height) || coarseRoi.Height <= 1f)
        {
            return false;
        }

        int dims = rawRecrop.Length / 2;
        if (dims < 2)
        {
            return false;
        }

        float x0Raw = rawRecrop[0];
        float y0Raw = rawRecrop[1];
        float x1Raw = rawRecrop[dims];
        float y1Raw = rawRecrop[dims + 1];
        if (!float.IsFinite(x0Raw) || !float.IsFinite(y0Raw)
            || !float.IsFinite(x1Raw) || !float.IsFinite(y1Raw))
        {
            return false;
        }

        const float invSize = 1f / HandRecropInputSize;
        float cosC = MathF.Cos(coarseRoi.RotationRadians);
        float sinC = MathF.Sin(coarseRoi.RotationRadians);

        float u0 = (x0Raw * invSize) - 0.5f;
        float v0 = (y0Raw * invSize) - 0.5f;
        float kp0x = coarseRoi.CenterX + (u0 * coarseRoi.Width * cosC) - (v0 * coarseRoi.Height * sinC);
        float kp0y = coarseRoi.CenterY + (u0 * coarseRoi.Width * sinC) + (v0 * coarseRoi.Height * cosC);

        float u1 = (x1Raw * invSize) - 0.5f;
        float v1 = (y1Raw * invSize) - 0.5f;
        float kp1x = coarseRoi.CenterX + (u1 * coarseRoi.Width * cosC) - (v1 * coarseRoi.Height * sinC);
        float kp1y = coarseRoi.CenterY + (u1 * coarseRoi.Width * sinC) + (v1 * coarseRoi.Height * cosC);

        float dx = kp1x - kp0x;
        float dy = kp1y - kp0y;
        float dist = MathF.Sqrt((dx * dx) + (dy * dy));
        if (!float.IsFinite(dist) || dist < 4f)
        {
            return false;
        }

        float boxSize = dist * 2f;
        // HandRoiRefinementGraph aligns kp0 -> kp1 with target_angle = -90° (-HalfPi).
        float rotation = NormalizeAngleRadians(MathF.Atan2(dy, dx) - HalfPi);
        float shiftY = HandRecropShiftY * boxSize;
        float cx = kp0x - (shiftY * MathF.Sin(rotation));
        float cy = kp0y + (shiftY * MathF.Cos(rotation));

        refinedRoi = new HandRoi(cx, cy, boxSize, boxSize, rotation);
        return true;
    }

    /// <summary>
    /// Evaluates MediaPipe's <c>RoiTrackingCalculator</c> consistency checks to decide whether the
    /// previous frame's hand ROI can be reused instead of snapping to the Pose/recrop ROI.
    /// </summary>
    public static bool ShouldKeepPreviousHandRoi(
        in HandRoi prevHandRoi,
        ReadOnlySpan<Vector3> prevLandmarks21,
        in HandRoi recropRoi)
    {
        if (prevLandmarks21.Length < MediaPipeHandMath.HandLandmarkCount
            || !float.IsFinite(prevHandRoi.Width) || prevHandRoi.Width <= 1f
            || !float.IsFinite(prevHandRoi.Height) || prevHandRoi.Height <= 1f
            || !float.IsFinite(recropRoi.Width) || recropRoi.Width <= 1f
            || !float.IsFinite(recropRoi.Height) || recropRoi.Height <= 1f)
        {
            return false;
        }

        float rotDiffDeg = MathF.Abs(NormalizeAngleRadians(prevHandRoi.RotationRadians - recropRoi.RotationRadians)) * RadToDeg;
        if (rotDiffDeg > TrackRotationThresholdDeg)
        {
            return false;
        }

        if (MathF.Abs(prevHandRoi.Width - recropRoi.Width) > recropRoi.Width * TrackScaleThreshold
            || MathF.Abs(prevHandRoi.Height - recropRoi.Height) > recropRoi.Height * TrackScaleThreshold)
        {
            return false;
        }

        float cosNeg = MathF.Cos(-recropRoi.RotationRadians);
        float sinNeg = MathF.Sin(-recropRoi.RotationRadians);

        float prevRx = (prevHandRoi.CenterX * cosNeg) - (prevHandRoi.CenterY * sinNeg);
        float prevRy = (prevHandRoi.CenterX * sinNeg) + (prevHandRoi.CenterY * cosNeg);
        float recRx = (recropRoi.CenterX * cosNeg) - (recropRoi.CenterY * sinNeg);
        float recRy = (recropRoi.CenterX * sinNeg) + (recropRoi.CenterY * cosNeg);

        if (MathF.Abs(prevRx - recRx) > recropRoi.Width * TrackTranslationThreshold
            || MathF.Abs(prevRy - recRy) > recropRoi.Height * TrackTranslationThreshold)
        {
            return false;
        }

        float halfW = recropRoi.Width * 0.5f * (1f + TrackRecropMargin);
        float halfH = recropRoi.Height * 0.5f * (1f + TrackRecropMargin);

        for (int i = 0; i < MediaPipeHandMath.HandLandmarkCount; i++)
        {
            Vector3 p = prevLandmarks21[i];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
            {
                return false;
            }

            float px = (p.X * cosNeg) - (p.Y * sinNeg);
            float py = (p.X * sinNeg) + (p.Y * cosNeg);
            if (MathF.Abs(px - recRx) > halfW || MathF.Abs(py - recRy) > halfH)
            {
                return false;
            }
        }

        return true;
    }

    private static PoseRoi ComputeAlignmentRect(Vector2 center, Vector2 scalePoint, float scale)
    {
        float safeScale = float.IsFinite(scale) && scale > 0.1f ? scale : PoseRoiScale;
        float dx = scalePoint.X - center.X;
        float dy = scalePoint.Y - center.Y;
        float dist = MathF.Sqrt((dx * dx) + (dy * dy));
        if (!float.IsFinite(dist) || dist < 1e-2f)
        {
            return new PoseRoi(center.X, center.Y, 1f, 1f, 0f);
        }

        float boxSize = dist * 2f;
        float rotation = NormalizeAngleRadians(MathF.Atan2(dy, dx) + HalfPi);
        float side = boxSize * safeScale;
        return new PoseRoi(center.X, center.Y, side, side, rotation);
    }

    private static Vector2[] GeneratePoseDetectorAnchors()
    {
        // Derived from MediaPipe pose_detector_graph.cc:
        // input_size = 224, strides = [8, 16, 32, 32, 32], aspect_ratios = [1.0], fixed_anchor_size = true.
        // Consecutive layers sharing the same stride merge into 2 anchors/cell per layer:
        // 28*28*2 + 14*14*2 + 7*7*6 = 1568 + 392 + 294 = 2254 anchors.
        var anchors = new Vector2[PoseAnchorCount];
        int idx = 0;

        AppendLayerAnchors(anchors, ref idx, gridSize: 28, anchorsPerCell: 2);
        AppendLayerAnchors(anchors, ref idx, gridSize: 14, anchorsPerCell: 2);
        AppendLayerAnchors(anchors, ref idx, gridSize: 7, anchorsPerCell: 6);

        return anchors;
    }

    private static void AppendLayerAnchors(Vector2[] dst, ref int idx, int gridSize, int anchorsPerCell)
    {
        float invGrid = 1f / gridSize;
        for (int y = 0; y < gridSize; y++)
        {
            float cy = (y + 0.5f) * invGrid;
            for (int x = 0; x < gridSize; x++)
            {
                float cx = (x + 0.5f) * invGrid;
                for (int a = 0; a < anchorsPerCell; a++)
                {
                    dst[idx++] = new Vector2(cx, cy);
                }
            }
        }
    }

    private static void InsertSortedCandidate(Span<PoseDetection> candidates, ref int count, in PoseDetection item)
    {
        int insertAt = count;
        for (int i = 0; i < count; i++)
        {
            if (item.Score > candidates[i].Score)
            {
                insertAt = i;
                break;
            }
        }

        if (insertAt >= candidates.Length)
        {
            return;
        }

        int end = Math.Min(count, candidates.Length - 1);
        for (int i = end; i > insertAt; i--)
        {
            candidates[i] = candidates[i - 1];
        }

        candidates[insertAt] = item;
        if (count < candidates.Length)
        {
            count++;
        }
    }

    private static float ComputeIoU(in PoseDetection a, in PoseDetection b)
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
        float union = (a.Width * a.Height) + (b.Width * b.Height) - inter;
        return union > 1e-6f ? inter / union : 0f;
    }

    private static float Sigmoid(float x)
    {
        return 1f / (1f + MathF.Exp(-x));
    }

    private static float NormalizeAngleRadians(float radians)
    {
        return radians - (TwoPi * MathF.Floor((radians + MathF.PI) / TwoPi));
    }
}
