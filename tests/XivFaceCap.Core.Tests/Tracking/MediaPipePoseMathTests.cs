using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Tracking;
using Xunit;

namespace XivFaceCap.Core.Tests.Tracking;

public sealed class MediaPipePoseMathTests
{
    [Fact]
    public void PoseAnchors_HasExact2254AnchorsInsideUnitSquare()
    {
        ReadOnlySpan<Vector2> anchors = MediaPipePoseMath.PoseAnchors;
        Assert.Equal(MediaPipePoseMath.PoseAnchorCount, anchors.Length);
        Assert.Equal(2254, anchors.Length);

        for (int i = 0; i < anchors.Length; i++)
        {
            Assert.InRange(anchors[i].X, 0f, 1f);
            Assert.InRange(anchors[i].Y, 0f, 1f);
        }
    }

    [Fact]
    public void SamplePoseDetectorRgb_NormalizesMinusOneToOneAndPadsMinusOne()
    {
        // Wide 2x1 BGRA image: left pixel black (0,0,0), right pixel white (255,255,255).
        byte[] bgra =
        [
            0, 0, 0, 255,
            255, 255, 255, 255,
        ];
        var dst = new float[MediaPipePoseMath.PoseDetectorInputSize * MediaPipePoseMath.PoseDetectorInputSize * 3];

        MediaPipePoseMath.SamplePoseDetectorRgb(bgra, 2, 1, 8, dst, out LetterboxTransform transform);

        Assert.Equal(MediaPipePoseMath.PoseDetectorInputSize, transform.DestSize);
        Assert.Equal(112f, transform.Scale, 3);
        Assert.True(transform.OffsetY > 0f);

        // Top row is letterbox padding -> -1.0f.
        Assert.Equal(-1f, dst[0], 4);
        Assert.Equal(-1f, dst[1], 4);
        Assert.Equal(-1f, dst[2], 4);

        // Center row left pixel -> -1.0f, right pixel -> +1.0f.
        int midRow = MediaPipePoseMath.PoseDetectorInputSize / 2;
        int leftIdx = (midRow * MediaPipePoseMath.PoseDetectorInputSize) * 3;
        int rightIdx = ((midRow * MediaPipePoseMath.PoseDetectorInputSize) + MediaPipePoseMath.PoseDetectorInputSize - 1) * 3;
        Assert.Equal(-1f, dst[leftIdx], 3);
        Assert.Equal(1f, dst[rightIdx], 3);
    }

    [Fact]
    public void DecodePoseDetections_DecodesKeypointsAppliesSigmoidAndWeightedNms()
    {
        var boxes = new float[MediaPipePoseMath.PoseAnchorCount * MediaPipePoseMath.PoseBoxStride];
        var scores = new float[MediaPipePoseMath.PoseAnchorCount];
        Array.Fill(scores, -100f);

        // Populate two overlapping high-score anchors.
        int idx0 = 100;
        int idx1 = 101;
        Vector2 a0 = MediaPipePoseMath.PoseAnchors[idx0];
        Vector2 a1 = MediaPipePoseMath.PoseAnchors[idx1];

        scores[idx0] = 4.0f; // sigmoid ~0.982
        boxes[idx0 * 12] = 0f;
        boxes[(idx0 * 12) + 1] = 0f;
        boxes[(idx0 * 12) + 2] = 80f;
        boxes[(idx0 * 12) + 3] = 100f;
        boxes[(idx0 * 12) + 4] = 0f;   // kp0 mid-hip x
        boxes[(idx0 * 12) + 5] = 20f;  // kp0 mid-hip y
        boxes[(idx0 * 12) + 6] = 0f;   // kp1 full-body scale x
        boxes[(idx0 * 12) + 7] = -40f; // kp1 full-body scale y

        scores[idx1] = 2.0f; // sigmoid ~0.881 (should merge via weighted NMS)
        boxes[idx1 * 12] = (a0.X - a1.X) * 224f;
        boxes[(idx1 * 12) + 1] = (a0.Y - a1.Y) * 224f;
        boxes[(idx1 * 12) + 2] = 80f;
        boxes[(idx1 * 12) + 3] = 100f;
        boxes[(idx1 * 12) + 4] = (a0.X - a1.X) * 224f;
        boxes[(idx1 * 12) + 5] = ((a0.Y - a1.Y) * 224f) + 20f;
        boxes[(idx1 * 12) + 6] = (a0.X - a1.X) * 224f;
        boxes[(idx1 * 12) + 7] = ((a0.Y - a1.Y) * 224f) - 40f;

        var letterbox = new LetterboxTransform(Scale: 0.5f, OffsetX: 0f, OffsetY: 0f, SourceWidth: 448, SourceHeight: 448, DestSize: 224);
        Span<PoseDetection> dets = stackalloc PoseDetection[4];
        int count = MediaPipePoseMath.DecodePoseDetections(boxes, scores, in letterbox, dets, scoreThreshold: 0.5f);

        Assert.Equal(1, count);
        Assert.Equal(a0.X * 448f, dets[0].CenterX, 1);
        Assert.Equal(a0.Y * 448f, dets[0].CenterY, 1);
        Assert.Equal(160f, dets[0].Width, 1);
        Assert.Equal(200f, dets[0].Height, 1);
        Assert.Equal((a0.Y * 448f) + 40f, dets[0].MidHip.Y, 1);
        Assert.Equal((a0.Y * 448f) - 80f, dets[0].FullBodyScale.Y, 1);
        Assert.True(dets[0].Score > 0.95f);
    }

    [Fact]
    public void ComputeRoiFromPoseAndAuxiliary_AlignsUprightWith125Scale()
    {
        var det = new PoseDetection(
            CenterX: 320f,
            CenterY: 240f,
            Width: 200f,
            Height: 300f,
            Score: 0.95f,
            MidHip: new Vector2(320f, 300f),
            FullBodyScale: new Vector2(320f, 200f), // directly above MidHip -> upright 0°
            MidShoulder: new Vector2(320f, 220f),
            UpperBodyScale: new Vector2(320f, 180f));

        PoseRoi roi = MediaPipePoseMath.ComputeRoiFromPoseDetection(in det);
        Assert.Equal(320f, roi.CenterX, 3);
        Assert.Equal(300f, roi.CenterY, 3);
        Assert.Equal(250f, roi.Width, 3); // 2 * 100 * 1.25 = 250
        Assert.Equal(250f, roi.Height, 3);
        Assert.Equal(0f, roi.RotationRadians, 3);

        PoseRoi auxRoi = MediaPipePoseMath.ComputeRoiFromAuxiliaryLandmarks(det.MidHip, det.FullBodyScale);
        Assert.Equal(roi.CenterX, auxRoi.CenterX, 3);
        Assert.Equal(roi.Width, auxRoi.Width, 3);
        Assert.Equal(roi.RotationRadians, auxRoi.RotationRadians, 3);
    }

    [Fact]
    public void DecodeAndUnprojectPoseLandmarks_AppliesSigmoidAndHeatmapRefinement()
    {
        var raw = new float[MediaPipePoseMath.PoseTotalLandmarkCount * 5];
        var heatmap = new float[MediaPipePoseMath.PoseHeatmapSize * MediaPipePoseMath.PoseHeatmapSize * MediaPipePoseMath.PoseTotalLandmarkCount];
        Array.Fill(heatmap, -10f);

        // Landmark 11 (LeftShoulder) starts at (128, 128) = (0.5, 0.5) with visibility logit 2.0, presence logit -2.0.
        int off11 = MediaPipePoseMath.LeftShoulder * 5;
        raw[off11] = 128f;
        raw[off11 + 1] = 128f;
        raw[off11 + 2] = 0f;
        raw[off11 + 3] = 2.0f;
        raw[off11 + 4] = -2.0f;

        // Place confident heatmap peak 2 cells right of center (col=34, row=32 -> xNorm=34/64=0.53125).
        int hmIdx = (((32 * MediaPipePoseMath.PoseHeatmapSize) + 34) * MediaPipePoseMath.PoseTotalLandmarkCount) + MediaPipePoseMath.LeftShoulder;
        heatmap[hmIdx] = 8.0f;

        // Aux 33 & 34
        int off33 = MediaPipePoseMath.AuxMidHip * 5;
        raw[off33] = 128f;
        raw[off33 + 1] = 160f;
        int off34 = MediaPipePoseMath.AuxFullBodyScale * 5;
        raw[off34] = 128f;
        raw[off34 + 1] = 64f;

        var roi = new PoseRoi(CenterX: 320f, CenterY: 240f, Width: 256f, Height: 256f, RotationRadians: 0f);
        Span<PoseImageLandmark> img33 = stackalloc PoseImageLandmark[MediaPipePoseMath.PoseLandmarkCount];

        MediaPipePoseMath.DecodeAndUnprojectPoseLandmarks(raw, heatmap, in roi, img33, out Vector2 auxCenter, out Vector2 auxScale);

        Assert.InRange(img33[MediaPipePoseMath.LeftShoulder].Visibility, 0.87f, 0.89f);
        Assert.InRange(img33[MediaPipePoseMath.LeftShoulder].Presence, 0.11f, 0.13f);
        // Heatmap shifted x from 0.50 (320px) to ~0.53125 (328px).
        Assert.Equal(328f, img33[MediaPipePoseMath.LeftShoulder].X, 1.0f);
        Assert.Equal(240f, img33[MediaPipePoseMath.LeftShoulder].Y, 1.0f);
        Assert.Equal(272f, auxCenter.Y, 1.0f);
        Assert.Equal(176f, auxScale.Y, 1.0f);
    }

    [Fact]
    public void UnprojectPoseWorldLandmarks_RotatesByRoiAngleAndCopiesVisibility()
    {
        var rawWorld = new float[MediaPipePoseMath.PoseTotalLandmarkCount * 3];
        rawWorld[MediaPipePoseMath.LeftShoulder * 3] = 1.0f;
        rawWorld[(MediaPipePoseMath.LeftShoulder * 3) + 1] = 0.0f;
        rawWorld[(MediaPipePoseMath.LeftShoulder * 3) + 2] = -0.2f;

        var img33 = new PoseImageLandmark[MediaPipePoseMath.PoseLandmarkCount];
        img33[MediaPipePoseMath.LeftShoulder] = new PoseImageLandmark(0f, 0f, 0f, 0.91f, 0.83f);

        var roi = new PoseRoi(320f, 240f, 200f, 200f, MathF.PI * 0.5f);
        Span<PoseLandmark3D> world33 = stackalloc PoseLandmark3D[MediaPipePoseMath.PoseLandmarkCount];
        MediaPipePoseMath.UnprojectPoseWorldLandmarks(rawWorld, img33, in roi, world33);

        PoseLandmark3D sh = world33[MediaPipePoseMath.LeftShoulder];
        Assert.Equal(0f, sh.Position.X, 4);
        Assert.Equal(1f, sh.Position.Y, 4);
        Assert.Equal(-0.2f, sh.Position.Z, 4);
        Assert.Equal(0.91f, sh.Visibility, 4);
        Assert.Equal(0.83f, sh.Presence, 4);
    }

    [Fact]
    public void TryComputeHandRoiFromPose_ProducesExpectedUprightRoiAndRejectsLowVisibility()
    {
        var pose = new PoseImageLandmark[MediaPipePoseMath.PoseLandmarkCount];
        pose[MediaPipePoseMath.LeftWrist] = new PoseImageLandmark(400f, 300f, 0f, 0.85f, 0.9f);
        pose[MediaPipePoseMath.LeftIndex] = new PoseImageLandmark(400f, 260f, 0f, 0.85f, 0.9f);
        pose[MediaPipePoseMath.LeftPinky] = new PoseImageLandmark(400f, 260f, 0f, 0.85f, 0.9f);

        Assert.True(MediaPipePoseMath.TryComputeHandRoiFromPose(pose, isLeft: true, 640, 480, out HandRoi roi));
        Assert.Equal(0f, roi.RotationRadians, 3);
        Assert.Equal(400f, roi.CenterX, 2);
        // dist=40, boxSize=80, shiftY=-0.1*80=-8 -> cy=260-8=252, side=80*2.7=216.
        Assert.Equal(252f, roi.CenterY, 2);
        Assert.Equal(216f, roi.Width, 2);

        // Low visibility right wrist rejected.
        pose[MediaPipePoseMath.RightWrist] = new PoseImageLandmark(200f, 300f, 0f, 0.05f, 0.9f);
        pose[MediaPipePoseMath.RightIndex] = new PoseImageLandmark(200f, 260f, 0f, 0.85f, 0.9f);
        pose[MediaPipePoseMath.RightPinky] = new PoseImageLandmark(200f, 260f, 0f, 0.85f, 0.9f);
        Assert.False(MediaPipePoseMath.TryComputeHandRoiFromPose(pose, isLeft: false, 640, 480, out _));
    }

    [Fact]
    public void TryDecodeRefinedHandRoi_Supports4And6FloatLayoutsWithMinus90Alignment()
    {
        var coarse = new HandRoi(320f, 240f, 256f, 256f, 0f);
        // kp0 = (128, 128) -> (320, 240), kp1 = (128, 178) -> (320, 290) (below kp0 => -90° target => 0° rotation).
        float[] raw4 = [128f, 128f, 128f, 178f];
        float[] raw6 = [128f, 128f, 0f, 128f, 178f, 0f];

        Assert.True(MediaPipePoseMath.TryDecodeRefinedHandRoi(raw4, in coarse, out HandRoi r4));
        Assert.True(MediaPipePoseMath.TryDecodeRefinedHandRoi(raw6, in coarse, out HandRoi r6));

        Assert.Equal(0f, r4.RotationRadians, 3);
        Assert.Equal(100f, r4.Width, 2); // 2 * 50
        Assert.Equal(230f, r4.CenterY, 2); // 240 + (-0.1 * 100)
        Assert.Equal(r4.CenterX, r6.CenterX, 3);
        Assert.Equal(r4.CenterY, r6.CenterY, 3);
        Assert.Equal(r4.Width, r6.Width, 3);
        Assert.Equal(r4.RotationRadians, r6.RotationRadians, 3);
    }

    [Fact]
    public void ShouldKeepPreviousHandRoi_AcceptsConsistentAndRejectsLargeShifts()
    {
        var recrop = new HandRoi(320f, 240f, 200f, 200f, 0f);
        var prevOk = new HandRoi(330f, 235f, 210f, 210f, 0.1f);
        var landmarks = new Vector3[MediaPipeHandMath.HandLandmarkCount];
        Array.Fill(landmarks, new Vector3(320f, 240f, 0f));

        Assert.True(MediaPipePoseMath.ShouldKeepPreviousHandRoi(in prevOk, landmarks, in recrop));

        // Excessive rotation (> 40°).
        var prevRotated = prevOk with { RotationRadians = 50f * MathF.PI / 180f };
        Assert.False(MediaPipePoseMath.ShouldKeepPreviousHandRoi(in prevRotated, landmarks, in recrop));

        // Excessive translation (> 20%).
        var prevShifted = prevOk with { CenterX = 380f };
        Assert.False(MediaPipePoseMath.ShouldKeepPreviousHandRoi(in prevShifted, landmarks, in recrop));

        // Excessive scale (> 40%).
        var prevScaled = prevOk with { Width = 300f, Height = 300f };
        Assert.False(MediaPipePoseMath.ShouldKeepPreviousHandRoi(in prevScaled, landmarks, in recrop));

        // Landmark outside shrunk margin (-0.1 -> half width 90px).
        landmarks[8] = new Vector3(420f, 240f, 0f);
        Assert.False(MediaPipePoseMath.ShouldKeepPreviousHandRoi(in prevOk, landmarks, in recrop));
    }
}
