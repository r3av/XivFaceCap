using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Tracking;
using Xunit;

namespace XivFaceCap.Core.Tests.Tracking;

public sealed class MediaPipeFaceMathTests
{
    private const float DegToRad = MathF.PI / 180f;

    [Fact]
    public void BlazeFaceAnchors_Has896ValidShortRangeAnchors()
    {
        ReadOnlySpan<Vector2> anchors = MediaPipeFaceMath.BlazeFaceAnchors;
        Assert.Equal(896, anchors.Length);

        for (int i = 0; i < anchors.Length; i++)
        {
            Assert.InRange(anchors[i].X, 0f, 1f);
            Assert.InRange(anchors[i].Y, 0f, 1f);
        }

        // First 512 anchors: 16x16 grid, 2 anchors per cell -> cell (0,0) center is (0.5/16, 0.5/16).
        Assert.Equal(0.5f / 16f, anchors[0].X, 5);
        Assert.Equal(0.5f / 16f, anchors[0].Y, 5);
        Assert.Equal(anchors[0], anchors[1]);

        // Remaining 384 anchors: 8x8 grid, 6 anchors per cell -> cell (0,0) center is (0.5/8, 0.5/8).
        Assert.Equal(0.5f / 8f, anchors[512].X, 5);
        Assert.Equal(0.5f / 8f, anchors[512].Y, 5);
        for (int k = 1; k < 6; k++)
        {
            Assert.Equal(anchors[512], anchors[512 + k]);
        }
    }

    [Fact]
    public void DecodeBlazeFaceDetections_DecodesUnletterboxesAndAppliesNms()
    {
        // Simulate a 640x480 image letterboxed into 128x128: scale = 128/640 = 0.2, offsetX = 0, offsetY = (128 - 96)/2 = 16.
        var letterbox = new LetterboxTransform(0.2f, 0f, 16f, 640, 480, 128);
        var rawBoxes = new float[MediaPipeFaceMath.BlazeFaceAnchorCount * MediaPipeFaceMath.BlazeFaceBoxStride];
        var rawScores = new float[MediaPipeFaceMath.BlazeFaceAnchorCount];
        Array.Fill(rawScores, -10f);

        void WriteFace(int anchorIdx, float scoreLogit, float targetCx, float targetCy, float targetW, float targetH, Vector2 rightEye, Vector2 leftEye)
        {
            Vector2 anc = MediaPipeFaceMath.BlazeFaceAnchors[anchorIdx];
            float cxNorm = ((targetCx * letterbox.Scale) + letterbox.OffsetX) / letterbox.DestSize;
            float cyNorm = ((targetCy * letterbox.Scale) + letterbox.OffsetY) / letterbox.DestSize;
            float wNorm = (targetW * letterbox.Scale) / letterbox.DestSize;
            float hNorm = (targetH * letterbox.Scale) / letterbox.DestSize;

            int off = anchorIdx * MediaPipeFaceMath.BlazeFaceBoxStride;
            rawBoxes[off] = (cxNorm - anc.X) * 128f;
            rawBoxes[off + 1] = (cyNorm - anc.Y) * 128f;
            rawBoxes[off + 2] = wNorm * 128f;
            rawBoxes[off + 3] = hNorm * 128f;

            float rxNorm = ((rightEye.X * letterbox.Scale) + letterbox.OffsetX) / letterbox.DestSize;
            float ryNorm = ((rightEye.Y * letterbox.Scale) + letterbox.OffsetY) / letterbox.DestSize;
            float lxNorm = ((leftEye.X * letterbox.Scale) + letterbox.OffsetX) / letterbox.DestSize;
            float lyNorm = ((leftEye.Y * letterbox.Scale) + letterbox.OffsetY) / letterbox.DestSize;
            rawBoxes[off + 4] = (rxNorm - anc.X) * 128f;
            rawBoxes[off + 5] = (ryNorm - anc.Y) * 128f;
            rawBoxes[off + 6] = (lxNorm - anc.X) * 128f;
            rawBoxes[off + 7] = (lyNorm - anc.Y) * 128f;

            rawScores[anchorIdx] = scoreLogit;
        }

        // Primary face at (320, 240), 200x220 px.
        WriteFace(200, 4.0f, 320f, 240f, 200f, 220f, new Vector2(280f, 210f), new Vector2(360f, 220f));
        // Overlapping lower-score duplicate -> must be suppressed by NMS.
        WriteFace(201, 2.0f, 324f, 242f, 200f, 220f, new Vector2(284f, 212f), new Vector2(364f, 222f));
        // Distinct second face at (100, 120) -> must survive NMS.
        WriteFace(50, 3.0f, 100f, 120f, 80f, 80f, new Vector2(85f, 110f), new Vector2(115f, 110f));

        Span<FaceDetection> detections = stackalloc FaceDetection[8];
        int count = MediaPipeFaceMath.DecodeBlazeFaceDetections(rawBoxes, rawScores, letterbox, detections, scoreThreshold: 0.5f, iouThreshold: 0.3f);

        Assert.Equal(2, count);
        Assert.True(detections[0].Score > detections[1].Score);
        Assert.Equal(320f, detections[0].CenterX, 2);
        Assert.Equal(240f, detections[0].CenterY, 2);
        Assert.Equal(200f, detections[0].Width, 2);
        Assert.Equal(220f, detections[0].Height, 2);
        Assert.Equal(280f, detections[0].RightEye.X, 2);
        Assert.Equal(360f, detections[0].LeftEye.X, 2);

        FaceRoi roi = MediaPipeFaceMath.ComputeRoiFromDetection(detections[0]);
        Assert.Equal(320f, roi.CenterX, 2);
        Assert.Equal(240f, roi.CenterY, 2);
        Assert.Equal(220f * 1.5f, roi.Width, 2);
        Assert.Equal(roi.Width, roi.Height, 2);
        Assert.Equal(MathF.Atan2(10f, 80f), roi.RotationRadians, 4);
    }

    [Fact]
    public void SampleLetterboxRgb_SwizzlesBgraToRgbAndPadsBars()
    {
        // 8x4 BGRA32 image filled with B=51, G=102, R=204, A=255.
        const int w = 8;
        const int h = 4;
        var bgra = new byte[w * h * 4];
        for (int i = 0; i < w * h; i++)
        {
            bgra[(i * 4)] = 51;
            bgra[(i * 4) + 1] = 102;
            bgra[(i * 4) + 2] = 204;
            bgra[(i * 4) + 3] = 255;
        }

        const int dstSize = 8;
        var dst = new float[dstSize * dstSize * 3];
        MediaPipeFaceMath.SampleLetterboxRgb(bgra, w, h, w * 4, dst, dstSize, out LetterboxTransform tx);

        Assert.Equal(1f, tx.Scale, 4);
        Assert.Equal(0f, tx.OffsetX, 4);
        Assert.Equal(2f, tx.OffsetY, 4);

        // Top letterbox bar (row 0) should be 0.
        Assert.Equal(0f, dst[0], 5);
        Assert.Equal(0f, dst[1], 5);
        Assert.Equal(0f, dst[2], 5);

        // Center row (row 3) should contain normalized RGB (204/255, 102/255, 51/255).
        int centerOffset = ((3 * dstSize) + 4) * 3;
        Assert.Equal(204f / 255f, dst[centerOffset], 4);
        Assert.Equal(102f / 255f, dst[centerOffset + 1], 4);
        Assert.Equal(51f / 255f, dst[centerOffset + 2], 4);
    }

    [Fact]
    public void SampleRotatedCropRgb_ExtractsRotatedRegionAccurately()
    {
        // Create a 64x64 BGRA image with a red upper half (y < 32) and blue lower half (y >= 32).
        const int w = 64;
        const int h = 64;
        var bgra = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int off = ((y * w) + x) * 4;
                if (y < 32)
                {
                    bgra[off] = 0;     // B
                    bgra[off + 1] = 0; // G
                    bgra[off + 2] = 255; // R
                }
                else
                {
                    bgra[off] = 255;   // B
                    bgra[off + 1] = 0; // G
                    bgra[off + 2] = 0; // R
                }

                bgra[off + 3] = 255;
            }
        }

        // Rotate ROI by +90 degrees around center (32, 32):
        // Destination +X maps to source +Y (blue), Destination -X maps to source -Y (red).
        var roi = new FaceRoi(32f, 32f, 32f, 32f, MathF.PI * 0.5f);
        const int dstSize = 16;
        var dst = new float[dstSize * dstSize * 3];
        MediaPipeFaceMath.SampleRotatedCropRgb(bgra, w, h, w * 4, roi, dst, dstSize);

        // Left side of crop (dx = 2, dy = 8) should sample red (y < 32).
        int leftIdx = ((8 * dstSize) + 2) * 3;
        Assert.Equal(1f, dst[leftIdx], 3);     // R
        Assert.Equal(0f, dst[leftIdx + 2], 3); // B

        // Right side of crop (dx = 13, dy = 8) should sample blue (y >= 32).
        int rightIdx = ((8 * dstSize) + 13) * 3;
        Assert.Equal(0f, dst[rightIdx], 3);     // R
        Assert.Equal(1f, dst[rightIdx + 2], 3); // B
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(30f)]
    [InlineData(-45f)]
    public void UnprojectLandmarks_And_ComputeRoiFromLandmarks_RoundTripAccurately(float rollDegrees)
    {
        float rollRad = rollDegrees * DegToRad;
        var roi = new FaceRoi(310f, 230f, 240f, 240f, rollRad);

        var raw = new float[MediaPipeFaceMath.LandmarkCount * 3];
        for (int i = 0; i < MediaPipeFaceMath.LandmarkCount; i++)
        {
            raw[i * 3] = 128f;
            raw[(i * 3) + 1] = 128f;
            raw[(i * 3) + 2] = 0f;
        }

        // Place right eye outer (33) at crop (80, 128) and left eye outer (263) at crop (176, 128),
        // forehead (10) at (128, 64), chin (152) at (128, 192).
        void SetCropPt(int idx, float x, float y, float z = 0f)
        {
            raw[idx * 3] = x;
            raw[(idx * 3) + 1] = y;
            raw[(idx * 3) + 2] = z;
        }

        SetCropPt(MediaPipeFaceMath.LandmarkRightEyeOuter, 80f, 128f, -10f);
        SetCropPt(MediaPipeFaceMath.LandmarkLeftEyeOuter, 176f, 128f, -10f);
        SetCropPt(10, 128f, 64f, 0f);
        SetCropPt(152, 128f, 192f, 0f);

        var unprojected = new Vector3[MediaPipeFaceMath.LandmarkCount];
        MediaPipeFaceMath.UnprojectLandmarks(raw, roi, MediaPipeFaceMath.FaceMeshInputSize, unprojected);

        // Center point (0) must map directly to ROI center.
        Assert.Equal(roi.CenterX, unprojected[0].X, 3);
        Assert.Equal(roi.CenterY, unprojected[0].Y, 3);

        // Next-frame ROI from unprojected landmarks must recover exact roll and center.
        FaceRoi nextRoi = MediaPipeFaceMath.ComputeRoiFromLandmarks(unprojected, scale: 1.5f);
        Assert.Equal(roi.CenterX, nextRoi.CenterX, 2);
        Assert.Equal(roi.CenterY, nextRoi.CenterY, 2);
        Assert.Equal(rollRad, nextRoi.RotationRadians, 3);
        Assert.True(nextRoi.Width > 100f);
        Assert.Equal(nextRoi.Width, nextRoi.Height, 3);
    }

    [Theory]
    [InlineData(0f, 0f, 0f)]
    [InlineData(15f, -25f, 10f)]
    [InlineData(-20f, 30f, -15f)]
    [InlineData(12f, 18f, -8f)]
    public void EstimateHeadPose_RecoversSyntheticPitchYawRollWithinHalfDegree(float gtPitchDeg, float gtYawDeg, float gtRollDeg)
    {
        const float width = 640f;
        const float height = 480f;
        const float focal = 640f;
        const float tx = 2.5f;
        const float ty = -1.5f;
        const float tz = 55f;

        Quaternion gt = QuaternionMath.NormalizeHemisphere(
            Quaternion.CreateFromYawPitchRoll(gtYawDeg * DegToRad, gtPitchDeg * DegToRad, gtRollDeg * DegToRad));

        var landmarks = new Vector3[MediaPipeFaceMath.LandmarkCount];
        foreach ((int idx, Vector3 p3, _) in MediaPipeFaceMath.CanonicalHeadPoseAnchors)
        {
            Vector3 rp = Vector3.Transform(p3, gt);
            float zCam = tz - rp.Z;
            float u = (width * 0.5f) + (focal * (rp.X + tx) / zCam);
            float v = (height * 0.5f) - (focal * (rp.Y + ty) / zCam);
            landmarks[idx] = new Vector3(u, v, 0f);
        }

        bool ok = MediaPipeFaceMath.EstimateHeadPose(
            landmarks,
            width,
            height,
            Quaternion.Identity,
            out Quaternion estimated,
            focalLengthPixels: focal);

        Assert.True(ok);
        Assert.True(estimated.W >= 0f);
        (float estPitch, float estYaw, float estRoll) = TrackingPipeline.ExtractPitchYawRollDegrees(estimated);
        Assert.InRange(estPitch, gtPitchDeg - 0.5f, gtPitchDeg + 0.5f);
        Assert.InRange(estYaw, gtYawDeg - 0.5f, gtYawDeg + 0.5f);
        Assert.InRange(estRoll, gtRollDeg - 0.5f, gtRollDeg + 0.5f);
    }

    [Fact]
    public void EstimateIrisGaze_TracksHorizontalAndVerticalGazeAndSuppressesClosedEyes()
    {
        static Vector3[] BuildEyeLandmarks(float irisDxNorm, float irisDyNorm, float eyeOpenRatio = 0.30f)
        {
            var lm = new Vector3[MediaPipeFaceMath.LandmarkCount];

            void SetEye(int outer, int inner, int upper, int lower, int irisStart, float cx, float cy, float width, bool isLeftEye)
            {
                float halfW = width * 0.5f;
                float halfH = width * eyeOpenRatio * 0.5f;
                lm[outer] = new Vector3(isLeftEye ? cx + halfW : cx - halfW, cy, 0f);
                lm[inner] = new Vector3(isLeftEye ? cx - halfW : cx + halfW, cy, 0f);
                lm[upper] = new Vector3(cx, cy - halfH, 0f);
                lm[lower] = new Vector3(cx, cy + halfH, 0f);

                float ix = cx + (irisDxNorm * width);
                float iy = cy - (irisDyNorm * width); // +dy is up, image Y is down.
                for (int k = 0; k < 5; k++)
                {
                    lm[irisStart + k] = new Vector3(ix, iy, 0f);
                }
            }

            SetEye(33, 133, 159, 145, 468, 260f, 200f, 40f, isLeftEye: false);
            SetEye(263, 362, 386, 374, 473, 380f, 200f, 40f, isLeftEye: true);
            return lm;
        }

        // Looking subject's left (+X) and up (+Y).
        Vector3[] lookLeftUp = BuildEyeLandmarks(irisDxNorm: 0.20f, irisDyNorm: 0.15f);
        Assert.True(MediaPipeFaceMath.EstimateIrisGaze(lookLeftUp, Quaternion.Identity, out Quaternion eyeL, out Quaternion eyeR));
        Assert.Equal(eyeL, eyeR);
        (float pitchDeg, float yawDeg, _) = TrackingPipeline.ExtractPitchYawRollDegrees(eyeL);
        Assert.True(yawDeg > 8f, $"Expected positive yaw looking left, got {yawDeg}");
        Assert.True(pitchDeg < -5f, $"Expected negative pitch looking up, got {pitchDeg}");

        // Closed eyes must suppress gaze estimation.
        Vector3[] closedEyes = BuildEyeLandmarks(irisDxNorm: 0.25f, irisDyNorm: 0.15f, eyeOpenRatio: 0.04f);
        Assert.False(MediaPipeFaceMath.EstimateIrisGaze(closedEyes, Quaternion.Identity, out Quaternion closedL, out Quaternion closedR));
        Assert.Equal(Quaternion.Identity, closedL);
        Assert.Equal(Quaternion.Identity, closedR);
    }

    [Fact]
    public void BlendshapeLandmarkSubset_And_Packers_MatchMediaPipeContract()
    {
        ReadOnlySpan<int> subset = MediaPipeFaceMath.BlendshapeLandmarkSubset;
        Assert.Equal(146, subset.Length);
        for (int i = 0; i < subset.Length; i++)
        {
            Assert.InRange(subset[i], 0, MediaPipeFaceMath.LandmarkCount - 1);
            if (i > 0)
            {
                Assert.True(subset[i] > subset[i - 1], $"Expected strictly increasing subset indices at {i}.");
            }
        }

        // Must include all 10 iris landmarks 468..477.
        for (int iris = 468; iris <= 477; iris++)
        {
            Assert.Contains(iris, subset.ToArray());
        }

        // Verify PackBlendshapeInputFromCrop extracts the exact subset normalized by 256.
        var raw478 = new float[MediaPipeFaceMath.LandmarkCount * 3];
        for (int i = 0; i < MediaPipeFaceMath.LandmarkCount; i++)
        {
            raw478[i * 3] = i * 0.5f;
            raw478[(i * 3) + 1] = i * 0.25f;
        }

        var packed = new float[MediaPipeFaceMath.BlendshapeLandmarkCount * 2];
        MediaPipeFaceMath.PackBlendshapeInputFromCrop(raw478, 256f, packed);
        Assert.Equal((subset[12] * 0.5f) / 256f, packed[12 * 2], 5);
        Assert.Equal((subset[12] * 0.25f) / 256f, packed[(12 * 2) + 1], 5);

        // Verify MapMediaPipeBlendshapesToArkit skips _neutral (index 0) and zeroes TongueOut.
        var mpScores = new float[52];
        mpScores[0] = 0.99f; // _neutral -> ignored
        mpScores[1] = 0.42f; // browDownLeft -> BlendShapeId.BrowDownLeft (0)
        mpScores[25] = 1.5f; // jawOpen -> BlendShapeId.JawOpen (24), clamped to 1.0
        mpScores[51] = float.NaN; // noseSneerRight -> BlendShapeId.NoseSneerRight (50), sanitized to 0

        var arkit = new float[BlendShapeNames.Count];
        MediaPipeFaceMath.MapMediaPipeBlendshapesToArkit(mpScores, arkit);
        Assert.Equal(0.42f, arkit[(int)BlendShapeId.BrowDownLeft], 5);
        Assert.Equal(1.0f, arkit[(int)BlendShapeId.JawOpen], 5);
        Assert.Equal(0.0f, arkit[(int)BlendShapeId.NoseSneerRight], 5);
        Assert.Equal(0.0f, arkit[(int)BlendShapeId.TongueOut], 5);
    }
}
