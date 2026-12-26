using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Tracking;
using Xunit;

namespace XivFaceCap.Core.Tests.Tracking;

public sealed class MediaPipeHandMathTests
{
    [Fact]
    public void GeneratePalmAnchors_ProducesExactly2016ValidAnchorsInUnitSquare()
    {
        ReadOnlySpan<Vector2> anchors = MediaPipeHandMath.PalmAnchors;
        Assert.Equal(MediaPipeHandMath.PalmAnchorCount, anchors.Length);
        Assert.Equal((24 * 24 * 2) + (12 * 12 * 6), anchors.Length);

        for (int i = 0; i < anchors.Length; i++)
        {
            Vector2 a = anchors[i];
            Assert.True(float.IsFinite(a.X) && a.X > 0f && a.X < 1f, $"Anchor {i} X out of range: {a.X}");
            Assert.True(float.IsFinite(a.Y) && a.Y > 0f && a.Y < 1f, $"Anchor {i} Y out of range: {a.Y}");
        }

        // First two anchors sit at stride-8 cell (0,0) center; last six sit at stride-16 cell (11,11) center.
        Assert.Equal(0.5f / 24f, anchors[0].X, 5);
        Assert.Equal(0.5f / 24f, anchors[0].Y, 5);
        Assert.Equal(anchors[0], anchors[1]);
        Assert.Equal(11.5f / 12f, anchors[^1].X, 5);
        Assert.Equal(11.5f / 12f, anchors[^1].Y, 5);
    }

    [Fact]
    public void DecodePalmDetections_DecodesBoxesKeypointsAndAppliesWeightedNms()
    {
        float[] boxes = new float[MediaPipeHandMath.PalmAnchorCount * MediaPipeHandMath.PalmBoxStride];
        float[] scores = new float[MediaPipeHandMath.PalmAnchorCount];
        Array.Fill(scores, -10f);

        // Two overlapping candidates on anchors 0 and 1 (same cell) with different logits (weights) + offsets.
        float logitA = 3.0f; // sigmoid ~0.9526
        float logitB = 1.5f; // sigmoid ~0.8176
        float wA = 1f / (1f + MathF.Exp(-logitA));
        float wB = 1f / (1f + MathF.Exp(-logitB));

        SetSyntheticPalm(boxes, scores, anchorIndex: 0, logit: logitA, cxPx: 40f, cyPx: 50f, wPx: 30f, hPx: 30f, wristOffsetY: 10f, midMcpOffsetY: -10f);
        SetSyntheticPalm(boxes, scores, anchorIndex: 1, logit: logitB, cxPx: 44f, cyPx: 54f, wPx: 30f, hPx: 30f, wristOffsetY: 10f, midMcpOffsetY: -10f);

        // Distant second hand on a stride-16 anchor.
        SetSyntheticPalm(boxes, scores, anchorIndex: 2000, logit: 2.5f, cxPx: 140f, cyPx: 120f, wPx: 28f, hPx: 28f, wristOffsetY: 9f, midMcpOffsetY: -9f);

        // Simulate 640x480 letterboxed into 192x192: scale = 192/640 = 0.3, offsetX = 0, offsetY = (192 - 144)/2 = 24.
        var letterbox = new LetterboxTransform(
            Scale: 0.3f,
            OffsetX: 0f,
            OffsetY: 24f,
            SourceWidth: 640,
            SourceHeight: 480,
            DestSize: MediaPipeHandMath.PalmDetectorInputSize);
        Span<PalmDetection> output = stackalloc PalmDetection[4];
        int count = MediaPipeHandMath.DecodePalmDetections(boxes, scores, letterbox, output, scoreThreshold: 0.5f, iouThreshold: 0.3f);

        Assert.Equal(2, count);

        float expectedMergedCxDest = ((40f * wA) + (44f * wB)) / (wA + wB);
        float expectedMergedCyDest = ((50f * wA) + (54f * wB)) / (wA + wB);
        float expectedSrcCx = (expectedMergedCxDest - letterbox.OffsetX) / letterbox.Scale;
        float expectedSrcCy = (expectedMergedCyDest - letterbox.OffsetY) / letterbox.Scale;

        Assert.Equal(expectedSrcCx, output[0].CenterX, 2);
        Assert.Equal(expectedSrcCy, output[0].CenterY, 2);
        Assert.Equal(wA, output[0].Score, 4);
        Assert.True(output[0].WristCenter.Y > output[0].MiddleMcp.Y);

        float expectedSecondSrcCx = (140f - letterbox.OffsetX) / letterbox.Scale;
        float expectedSecondSrcCy = (120f - letterbox.OffsetY) / letterbox.Scale;
        Assert.Equal(expectedSecondSrcCx, output[1].CenterX, 2);
        Assert.Equal(expectedSecondSrcCy, output[1].CenterY, 2);
    }

    [Fact]
    public void ComputeRoiFromPalmDetection_AlignsWristToMiddleMcpUpwardWithShiftAndScale()
    {
        var upright = new PalmDetection(
            CenterX: 320f,
            CenterY: 240f,
            Width: 80f,
            Height: 100f,
            Score: 0.9f,
            WristCenter: new Vector2(320f, 280f),
            IndexMcp: new Vector2(300f, 210f),
            MiddleMcp: new Vector2(320f, 200f),
            RingMcp: new Vector2(340f, 210f),
            PinkyMcp: new Vector2(355f, 225f),
            ThumbCmc: new Vector2(290f, 260f),
            ThumbMcp: new Vector2(275f, 240f));

        HandRoi uprightRoi = MediaPipeHandMath.ComputeRoiFromPalmDetection(upright);
        Assert.Equal(0f, uprightRoi.RotationRadians, 4);
        Assert.Equal(320f, uprightRoi.CenterX, 3);
        Assert.Equal(190f, uprightRoi.CenterY, 3); // 240 - 0.5 * 100
        Assert.Equal(260f, uprightRoi.Width, 3);   // 2.6 * 100
        Assert.Equal(260f, uprightRoi.Height, 3);

        // Fingers pointing right (+X): rotation = +pi/2, shift_y = -0.5 moves center toward +X.
        var rotated90 = upright with
        {
            WristCenter = new Vector2(280f, 240f),
            MiddleMcp = new Vector2(360f, 240f),
        };
        HandRoi rotRoi = MediaPipeHandMath.ComputeRoiFromPalmDetection(rotated90);
        Assert.Equal(MathF.PI * 0.5f, rotRoi.RotationRadians, 4);
        Assert.Equal(370f, rotRoi.CenterX, 3); // 320 + 0.5 * 100
        Assert.Equal(240f, rotRoi.CenterY, 3);

        // 45-degree tilt upward-right.
        var tilted = upright with
        {
            WristCenter = new Vector2(300f, 260f),
            MiddleMcp = new Vector2(340f, 220f),
        };
        HandRoi tiltedRoi = MediaPipeHandMath.ComputeRoiFromPalmDetection(tilted);
        Assert.Equal(MathF.PI * 0.25f, tiltedRoi.RotationRadians, 4);
        Assert.True(tiltedRoi.CenterX > tilted.CenterX);
        Assert.True(tiltedRoi.CenterY < tilted.CenterY);
    }

    [Fact]
    public void UnprojectImageAndWorldLandmarks_RotatesWorldXyByPositiveRoiRotation()
    {
        var roi = new HandRoi(CenterX: 400f, CenterY: 300f, Width: 200f, Height: 200f, RotationRadians: MathF.PI * 0.5f);
        float[] rawImg = new float[MediaPipeHandMath.HandLandmarkCount * 3];
        float[] rawWorld = new float[MediaPipeHandMath.HandLandmarkCount * 3];

        // Landmark 0 at center (112, 112), landmark 9 at crop top (112, 0) -> rotated +90 deg -> image right (+X).
        rawImg[0] = 112f;
        rawImg[1] = 112f;
        rawImg[2] = 0f;

        rawImg[(9 * 3) + 0] = 112f;
        rawImg[(9 * 3) + 1] = 0f;
        rawImg[(9 * 3) + 2] = -22.4f;

        // World landmark 9 pointing straight up in crop space (0, -0.08, 0.02) -> rotated +90 deg -> (+0.08, 0, 0.02).
        rawWorld[(9 * 3) + 0] = 0f;
        rawWorld[(9 * 3) + 1] = -0.08f;
        rawWorld[(9 * 3) + 2] = 0.02f;

        Span<Vector3> imgOut = stackalloc Vector3[MediaPipeHandMath.HandLandmarkCount];
        Span<Vector3> worldOut = stackalloc Vector3[MediaPipeHandMath.HandLandmarkCount];

        MediaPipeHandMath.UnprojectHandLandmarks(rawImg, roi, imgOut);
        MediaPipeHandMath.UnprojectWorldLandmarks(rawWorld, roi, worldOut);

        Assert.Equal(400f, imgOut[0].X, 3);
        Assert.Equal(300f, imgOut[0].Y, 3);

        // u = 0, v = -0.5 -> vy = -100; rotated by +90 deg: px = 400 - (-100)*1 = 500, py = 300.
        Assert.Equal(500f, imgOut[9].X, 3);
        Assert.Equal(300f, imgOut[9].Y, 3);
        Assert.Equal(-20f, imgOut[9].Z, 3);

        Assert.Equal(0.08f, worldOut[9].X, 4);
        Assert.Equal(0f, worldOut[9].Y, 4);
        Assert.Equal(0.02f, worldOut[9].Z, 4);
    }

    [Fact]
    public void ComputeRoiFromHandLandmarks_TracksRotatedHandBoundsWithShiftAndScale()
    {
        Span<Vector3> lm = stackalloc Vector3[MediaPipeHandMath.HandLandmarkCount];
        // Upright hand centered around (300, 250) spanning X=[260..340], Y=[200..300] (longSide = 100).
        for (int i = 0; i < lm.Length; i++)
        {
            lm[i] = new Vector3(300f, 250f, 0f);
        }

        lm[0] = new Vector3(300f, 300f, 0f);  // wrist
        lm[5] = new Vector3(260f, 240f, 0f);  // index MCP
        lm[9] = new Vector3(300f, 200f, 0f);  // middle MCP
        lm[17] = new Vector3(340f, 240f, 0f); // pinky MCP

        HandRoi roi = MediaPipeHandMath.ComputeRoiFromHandLandmarks(lm);
        Assert.Equal(0f, roi.RotationRadians, 4);
        Assert.Equal(300f, roi.CenterX, 3);
        Assert.Equal(240f, roi.CenterY, 3); // 250 + (-0.1 * 100)
        Assert.Equal(200f, roi.Width, 3);   // 2.0 * 100
        Assert.Equal(200f, roi.Height, 3);
    }

    [Fact]
    public void DecodeHandPresenceAndHandedness_TreatsOutputsAsAlreadySigmoidedProbabilities()
    {
        Assert.Equal(0f, MediaPipeHandMath.DecodeHandPresence(0f), 5);
        Assert.Equal(0.5f, MediaPipeHandMath.DecodeHandPresence(0.5f), 5);
        Assert.Equal(0.95f, MediaPipeHandMath.DecodeHandPresence(0.95f), 5);
        Assert.Equal(0f, MediaPipeHandMath.DecodeHandPresence(float.NaN), 5);
        Assert.Equal(1f, MediaPipeHandMath.DecodeHandPresence(1.4f), 5);
        Assert.Equal(0f, MediaPipeHandMath.DecodeHandPresence(-0.2f), 5);

        // Raw unmirrored frames: index 0 (p) = Right, index 1 (1 - p) = Left
        // so < 0.5 corresponds to subject anatomical Left and >= 0.5 to subject Right.
        (bool isLeftHigh, float confHigh) = MediaPipeHandMath.DecodeHandedness(0.9f, inputIsMirrored: false);
        Assert.False(isLeftHigh);
        Assert.Equal(0.9f, confHigh, 4);

        (bool isLeftMid, float confMid) = MediaPipeHandMath.DecodeHandedness(0.5f, inputIsMirrored: false);
        Assert.False(isLeftMid);
        Assert.Equal(0.5f, confMid, 4);

        (bool isLeftLow, float confLow) = MediaPipeHandMath.DecodeHandedness(0.15f, inputIsMirrored: false);
        Assert.True(isLeftLow);
        Assert.Equal(0.85f, confLow, 4);

        // Mirrored input inverts side label while preserving confidence.
        (bool isLeftMirroredHigh, float confMirroredHigh) = MediaPipeHandMath.DecodeHandedness(0.9f, inputIsMirrored: true);
        Assert.True(isLeftMirroredHigh);
        Assert.Equal(0.9f, confMirroredHigh, 4);

        (bool isLeftMirroredLow, float confMirroredLow) = MediaPipeHandMath.DecodeHandedness(0.15f, inputIsMirrored: true);
        Assert.False(isLeftMirroredLow);
        Assert.Equal(0.85f, confMirroredLow, 4);

        (bool isLeftNaN, float confNaN) = MediaPipeHandMath.DecodeHandedness(float.NaN, inputIsMirrored: false);
        Assert.False(isLeftNaN);
        Assert.Equal(0.5f, confNaN, 4);
    }

    [Fact]
    public void EstimateHandDepthMeters_UsesRigidSixPointPalmAndHandlesForeshorteningAndInvalidInputs()
    {
        const float focalPx = 640f;
        const float trueDepth = 0.45f;

        Span<Vector3> world = stackalloc Vector3[MediaPipeHandMath.HandLandmarkCount];
        Span<Vector3> image = stackalloc Vector3[MediaPipeHandMath.HandLandmarkCount];

        world[0] = new Vector3(0f, 0.05f, 0f);
        world[1] = new Vector3(-0.025f, 0.025f, 0f);
        world[5] = new Vector3(-0.03f, -0.04f, 0f);
        world[9] = new Vector3(0f, -0.05f, 0f);
        world[13] = new Vector3(0.028f, -0.042f, 0f);
        world[17] = new Vector3(0.05f, -0.025f, 0f);

        for (int i = 0; i < MediaPipeHandMath.HandLandmarkCount; i++)
        {
            image[i] = new Vector3(
                320f + ((world[i].X * focalPx) / trueDepth),
                240f + ((world[i].Y * focalPx) / trueDepth),
                0f);
        }

        float estimated = MediaPipeHandMath.EstimateHandDepthMeters(image, world, focalPx);
        Assert.InRange(estimated, trueDepth * 0.98f, trueDepth * 1.02f);

        // Invalid focal length and NaN coordinates produce NaN.
        Assert.True(float.IsNaN(MediaPipeHandMath.EstimateHandDepthMeters(image, world, 0f)));
        image[5] = new Vector3(float.NaN, 0f, 0f);
        Assert.True(float.IsNaN(MediaPipeHandMath.EstimateHandDepthMeters(image, world, focalPx)));

        // Edge-on foreshortened fallback uses wrist (0) -> middle MCP (9).
        image.Clear();
        world.Clear();
        world[0] = new Vector3(0f, 0f, 0f);
        world[9] = new Vector3(0f, 0f, 0.08f);
        image[0] = new Vector3(320f, 240f, 0f);
        image[9] = new Vector3(320f, 240f + ((0.08f * focalPx) / 0.50f), 0f);
        float fallbackDepth = MediaPipeHandMath.EstimateHandDepthMeters(image, world, focalPx);
        Assert.InRange(fallbackDepth, 0.49f, 0.51f);
    }

    [Fact]
    public void ComputeRoiIoU_And_AssignHandsToLeftRight_DeduplicatesAndBreaksSameSideTies()
    {
        var a = new HandRoi(100f, 100f, 100f, 100f, 0f);
        var b = new HandRoi(150f, 100f, 100f, 100f, 0f);
        var c = new HandRoi(500f, 500f, 100f, 100f, 0f);

        Assert.Equal(1f, MediaPipeHandMath.ComputeRoiIoU(a, a), 4);
        Assert.Equal(1f / 3f, MediaPipeHandMath.ComputeRoiIoU(a, b), 4);
        Assert.Equal(0f, MediaPipeHandMath.ComputeRoiIoU(a, c), 4);

        Assert.Equal((null, null), MediaPipeHandMath.AssignHandsToLeftRight([]));

        Assert.True(SingleHandFrame.TryCreate(new Vector3[21], new Vector2(0.7f, 0.5f), 0.4f, 0.9f, out SingleHandFrame? f1));
        Assert.True(SingleHandFrame.TryCreate(new Vector3[21], new Vector2(0.3f, 0.5f), 0.4f, 0.85f, out SingleHandFrame? f2));
        Assert.True(SingleHandFrame.TryCreate(new Vector3[21], new Vector2(0.71f, 0.505f), 0.4f, 0.80f, out SingleHandFrame? fDup));
        Assert.NotNull(f1);
        Assert.NotNull(f2);
        Assert.NotNull(fDup);

        // Single candidate.
        (SingleHandFrame? onlyL, SingleHandFrame? onlyR) = MediaPipeHandMath.AssignHandsToLeftRight([new(f1, true, 0.9f, 400f)]);
        Assert.Same(f1, onlyL);
        Assert.Null(onlyR);

        // Distinct sides.
        (SingleHandFrame? distL, SingleHandFrame? distR) = MediaPipeHandMath.AssignHandsToLeftRight([
            new(f2, false, 0.85f, 150f),
            new(f1, true, 0.9f, 500f),
        ]);
        Assert.Same(f1, distL);
        Assert.Same(f2, distR);

        // Same-side tie breaker (spatially separated hands): in unmirrored view, larger CenterX (viewer right) is subject Left.
        (SingleHandFrame? tieL, SingleHandFrame? tieR) = MediaPipeHandMath.AssignHandsToLeftRight([
            new(f2, true, 0.7f, 150f),
            new(f1, true, 0.75f, 500f),
        ]);
        Assert.Same(f1, tieL);
        Assert.Same(f2, tieR);

        // Defensive duplicate guard: two same-side candidates on the same wrist collapse to a single slot.
        (SingleHandFrame? dupL, SingleHandFrame? dupR) = MediaPipeHandMath.AssignHandsToLeftRight([
            new(fDup, true, 0.80f, 454f),
            new(f1, true, 0.90f, 448f),
        ]);
        Assert.Same(f1, dupL);
        Assert.Null(dupR);
    }

    [Fact]
    public void IsPalmDetectionDuplicateOfSlot_CatchesSizeMismatchedRoisAndNearbyPalms()
    {
        // Concentric 2.0x landmark ROI (120px) inside 2.6x palm ROI (260px) => plain IoU = 120^2 / 260^2 ~= 0.213 (< 0.30).
        var existingRoi = new HandRoi(320f, 240f, 120f, 120f, 0f);
        var candidateRoi = new HandRoi(320f, 240f, 260f, 260f, 0f);
        Assert.True(MediaPipeHandMath.ComputeRoiIoU(in existingRoi, in candidateRoi) < 0.30f);

        var samePalm = new PalmDetection(
            CenterX: 320f,
            CenterY: 260f,
            Width: 100f,
            Height: 100f,
            Score: 0.9f,
            WristCenter: new Vector2(320f, 290f),
            IndexMcp: new Vector2(295f, 230f),
            MiddleMcp: new Vector2(320f, 225f),
            RingMcp: new Vector2(345f, 230f),
            PinkyMcp: new Vector2(360f, 245f),
            ThumbCmc: new Vector2(285f, 270f),
            ThumbMcp: new Vector2(275f, 250f));

        Assert.True(MediaPipeHandMath.IsPalmDetectionDuplicateOfSlot(
            in samePalm,
            in candidateRoi,
            in existingRoi,
            existingHasPalmMetrics: true,
            existingPalmCenter: new Vector2(320f, 250f),
            existingBaselineSpan: 75f));

        // Second distinct hand shifted 250px away must NOT be suppressed.
        var farRoi = new HandRoi(570f, 240f, 260f, 260f, 0f);
        var farPalm = samePalm with
        {
            CenterX = 570f,
            WristCenter = new Vector2(570f, 290f),
            MiddleMcp = new Vector2(570f, 225f),
        };

        Assert.False(MediaPipeHandMath.IsPalmDetectionDuplicateOfSlot(
            in farPalm,
            in farRoi,
            in existingRoi,
            existingHasPalmMetrics: true,
            existingPalmCenter: new Vector2(320f, 250f),
            existingBaselineSpan: 75f));
    }

    [Fact]
    public void AreLandmarksDuplicateHand_SuppressesConvergedDuplicateSlotsButKeepsDistinctHands()
    {
        Vector3[] handA = BuildSyntheticImageHand(new Vector2(300f, 260f), xScale: 1f);
        Vector3[] handAJittered = BuildSyntheticImageHand(new Vector2(304f, 258f), xScale: 1f);
        Assert.True(MediaPipeHandMath.AreLandmarksDuplicateHand(handA, handAJittered, sameHandedness: true));
        Assert.True(MediaPipeHandMath.AreLandmarksDuplicateHand(handA, handAJittered, sameHandedness: false));

        // Spatially separated second hand.
        Vector3[] handFar = BuildSyntheticImageHand(new Vector2(520f, 260f), xScale: -1f);
        Assert.False(MediaPipeHandMath.AreLandmarksDuplicateHand(handA, handFar, sameHandedness: false));

        // Two close opposite-handed hands (e.g. clapping/praying) with offset wrists and mirrored fingers.
        Vector3[] handCloseOpposite = BuildSyntheticImageHand(new Vector2(375f, 260f), xScale: -1f);
        Assert.False(MediaPipeHandMath.AreLandmarksDuplicateHand(handA, handCloseOpposite, sameHandedness: false));
    }

    private static Vector3[] BuildSyntheticImageHand(Vector2 wrist, float xScale)
    {
        var lm = new Vector3[MediaPipeHandMath.HandLandmarkCount];
        lm[0] = new Vector3(wrist.X, wrist.Y, 0f);

        // Thumb
        lm[1] = new Vector3(wrist.X + (xScale * -18f), wrist.Y - 15f, 0f);
        lm[2] = new Vector3(wrist.X + (xScale * -32f), wrist.Y - 32f, 0f);
        lm[3] = new Vector3(wrist.X + (xScale * -40f), wrist.Y - 48f, 0f);
        lm[4] = new Vector3(wrist.X + (xScale * -46f), wrist.Y - 62f, 0f);

        // Index, middle, ring, pinky MCP->PIP->DIP->TIP
        float[] xOffsets = [-22f, -4f, 14f, 30f];
        float[] heights = [90f, 100f, 92f, 76f];
        int[] bases = [5, 9, 13, 17];
        for (int f = 0; f < 4; f++)
        {
            int b = bases[f];
            float mx = wrist.X + (xScale * xOffsets[f]);
            float my = wrist.Y - 52f;
            float h = heights[f];
            lm[b + 0] = new Vector3(mx, my, 0f);
            lm[b + 1] = new Vector3(mx, my - (h * 0.40f), 0f);
            lm[b + 2] = new Vector3(mx, my - (h * 0.72f), 0f);
            lm[b + 3] = new Vector3(mx, my - h, 0f);
        }

        return lm;
    }

    private static void SetSyntheticPalm(
        float[] boxes,
        float[] scores,
        int anchorIndex,
        float logit,
        float cxPx,
        float cyPx,
        float wPx,
        float hPx,
        float wristOffsetY,
        float midMcpOffsetY)
    {
        Vector2 anchor = MediaPipeHandMath.PalmAnchors[anchorIndex];
        float anchorX = anchor.X * MediaPipeHandMath.PalmDetectorInputSize;
        float anchorY = anchor.Y * MediaPipeHandMath.PalmDetectorInputSize;
        int off = anchorIndex * MediaPipeHandMath.PalmBoxStride;

        scores[anchorIndex] = logit;
        boxes[off + 0] = cxPx - anchorX;
        boxes[off + 1] = cyPx - anchorY;
        boxes[off + 2] = wPx;
        boxes[off + 3] = hPx;

        // Keypoint 0: wrist, Keypoint 2: middle MCP.
        boxes[off + 4 + (0 * 2) + 0] = cxPx - anchorX;
        boxes[off + 4 + (0 * 2) + 1] = (cyPx + wristOffsetY) - anchorY;
        boxes[off + 4 + (2 * 2) + 0] = cxPx - anchorX;
        boxes[off + 4 + (2 * 2) + 1] = (cyPx + midMcpOffsetY) - anchorY;
    }
}
