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

    private FaceTrackingFrame(
        float[] weights,
        Quaternion headRotation,
        Quaternion leftEyeRotation,
        Quaternion rightEyeRotation,
        long timestampUtcTicks,
        TrackingSourceKind source,
        Vector2[] landmarks2D)
    {
        _weights = weights;
        HeadRotation = headRotation;
        LeftEyeRotation = leftEyeRotation;
        RightEyeRotation = rightEyeRotation;
        TimestampUtcTicks = timestampUtcTicks;
        Source = source;
        _landmarks2D = landmarks2D;
    }

    public static FaceTrackingFrame Neutral { get; } = new(
        new float[BlendShapeNames.Count],
        Quaternion.Identity,
        Quaternion.Identity,
        Quaternion.Identity,
        0L,
        TrackingSourceKind.None,
        []);

    public ReadOnlySpan<float> Weights => _weights;

    public ReadOnlySpan<Vector2> Landmarks2D => _landmarks2D;

    public bool HasLandmarks => _landmarks2D.Length >= CanonicalFaceData.VertexCount;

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
    /// and optionally copying isotropic 2D image landmarks (at least 468 points).
    /// </summary>
    public static FaceTrackingFrame Create(
        ReadOnlySpan<float> weights,
        Quaternion headRotation,
        Quaternion leftEyeRotation,
        Quaternion rightEyeRotation,
        long timestampUtcTicks,
        TrackingSourceKind source,
        ReadOnlyMemory<Vector2> landmarks2D = default)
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

        return new FaceTrackingFrame(
            copy,
            SanitizeQuaternion(headRotation),
            SanitizeQuaternion(leftEyeRotation),
            SanitizeQuaternion(rightEyeRotation),
            timestampUtcTicks,
            source,
            landmarkCopy);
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
