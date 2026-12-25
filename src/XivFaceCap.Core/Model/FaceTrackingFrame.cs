using System.Numerics;
using XivFaceCap.Core.Processing;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Immutable snapshot of a single normalized facial tracking frame.
/// </summary>
public sealed class FaceTrackingFrame
{
    private readonly float[] _weights;
    private readonly Vector2[] _landmarks2D;
    private readonly float[] _landmarkSigmas;

    private FaceTrackingFrame(
        float[] weights,
        Quaternion headRotation,
        Quaternion leftEyeRotation,
        Quaternion rightEyeRotation,
        long timestampUtcTicks,
        TrackingSourceKind source,
        Vector2[] landmarks2D,
        float[] landmarkSigmas,
        float imageWidth,
        float imageHeight,
        bool hasExplicitHeadRotation,
        BodyPoseFrame? bodyPose,
        HandLandmarksFrame? leftHand,
        HandLandmarksFrame? rightHand)
    {
        _weights = weights;
        HeadRotation = headRotation;
        LeftEyeRotation = leftEyeRotation;
        RightEyeRotation = rightEyeRotation;
        TimestampUtcTicks = timestampUtcTicks;
        Source = source;
        _landmarks2D = landmarks2D;
        _landmarkSigmas = landmarkSigmas;
        ImageWidth = imageWidth;
        ImageHeight = imageHeight;
        HasExplicitHeadRotation = hasExplicitHeadRotation;
        BodyPose = bodyPose;
        LeftHand = leftHand;
        RightHand = rightHand;
    }

    public static FaceTrackingFrame Neutral { get; } = new(
        new float[BlendShapeNames.Count],
        Quaternion.Identity,
        Quaternion.Identity,
        Quaternion.Identity,
        0L,
        TrackingSourceKind.None,
        [],
        [],
        0f,
        0f,
        true,
        null,
        null,
        null);

    public ReadOnlySpan<float> Weights => _weights;

    public ReadOnlySpan<Vector2> Landmarks2D => _landmarks2D;

    public ReadOnlySpan<float> LandmarkSigmas => _landmarkSigmas;

    public bool HasLandmarks => _landmarks2D.Length >= CanonicalFaceData.VertexCount;

    public bool HasLandmarkSigmas => _landmarkSigmas.Length >= CanonicalFaceData.VertexCount;

    public BodyPoseFrame? BodyPose { get; }

    public HandLandmarksFrame? LeftHand { get; }

    public HandLandmarksFrame? RightHand { get; }

    public bool HasBodyPose => BodyPose is not null;

    public bool HasLeftHand => LeftHand is not null;

    public bool HasRightHand => RightHand is not null;

    public float ImageWidth { get; }

    public float ImageHeight { get; }

    public bool HasExplicitHeadRotation { get; }

    public float this[BlendShapeId id]
    {
        get
        {
            var index = (int)id;
            if ((uint)index >= BlendShapeNames.Count)
            {
                throw new ArgumentOutOfRangeException(nameof(id), id, $"BlendShapeId must be between 0 and {BlendShapeNames.Count - 1}.");
            }

            return _weights[index];
        }
    }

    public Quaternion HeadRotation { get; }

    public Quaternion LeftEyeRotation { get; }

    public Quaternion RightEyeRotation { get; }

    public long TimestampUtcTicks { get; }

    public TrackingSourceKind Source { get; }

    /// <summary>
    /// Creates an immutable frame by copying and sanitizing weights into [0, 1], normalizing rotations,
    /// and optionally copying isotropic 2D image landmarks (at least 729 GNM GLR points), per-point
    /// normalized sigmas, source image dimensions, whether an explicit head quaternion was supplied,
    /// and optional MediaPipe body pose / hand world landmarks.
    /// </summary>
    public static FaceTrackingFrame Create(
        ReadOnlySpan<float> weights,
        Quaternion headRotation,
        Quaternion leftEyeRotation,
        Quaternion rightEyeRotation,
        long timestampUtcTicks,
        TrackingSourceKind source,
        ReadOnlyMemory<Vector2> landmarks2D = default,
        ReadOnlyMemory<float> landmarkSigmas = default,
        float imageWidth = 0f,
        float imageHeight = 0f,
        bool hasExplicitHeadRotation = true,
        BodyPoseFrame? bodyPose = null,
        HandLandmarksFrame? leftHand = null,
        HandLandmarksFrame? rightHand = null)
    {
        if (weights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {weights.Length}.", nameof(weights));
        }

        var copy = new float[BlendShapeNames.Count];
        for (var i = 0; i < copy.Length; i++)
        {
            var value = weights[i];
            copy[i] = float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
        }

        Vector2[] landmarkCopy = SanitizeLandmarks(landmarks2D.Span);
        float[] sigmaCopy = landmarkCopy.Length > 0 ? SanitizeSigmas(landmarkSigmas.Span) : [];
        float safeWidth = float.IsFinite(imageWidth) && imageWidth > 0f ? imageWidth : 0f;
        float safeHeight = float.IsFinite(imageHeight) && imageHeight > 0f ? imageHeight : 0f;

        return new FaceTrackingFrame(
            copy,
            SanitizeQuaternion(headRotation),
            SanitizeQuaternion(leftEyeRotation),
            SanitizeQuaternion(rightEyeRotation),
            timestampUtcTicks,
            source,
            landmarkCopy,
            sigmaCopy,
            safeWidth,
            safeHeight,
            hasExplicitHeadRotation,
            bodyPose,
            leftHand,
            rightHand);
    }

    private static Vector2[] SanitizeLandmarks(ReadOnlySpan<Vector2> input)
    {
        if (input.Length < CanonicalFaceData.VertexCount)
        {
            return [];
        }

        var copy = new Vector2[input.Length];
        for (int i = 0; i < input.Length; i++)
        {
            Vector2 pt = input[i];
            if (!float.IsFinite(pt.X) || !float.IsFinite(pt.Y))
            {
                return [];
            }

            copy[i] = pt;
        }

        return copy;
    }

    private static float[] SanitizeSigmas(ReadOnlySpan<float> input)
    {
        if (input.Length < CanonicalFaceData.VertexCount)
        {
            return [];
        }

        var copy = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
        {
            float sigma = input[i];
            if (!float.IsFinite(sigma) || sigma < 0f)
            {
                return [];
            }

            copy[i] = sigma;
        }

        return copy;
    }

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        var lengthSquared = q.LengthSquared();
        if (lengthSquared < 1e-12f || !float.IsFinite(lengthSquared))
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }
}
