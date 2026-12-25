using System.Numerics;

namespace XivFaceCap.Core.Model;

/// <summary>
/// A single 3D body pose world landmark with normalized visibility in [0, 1].
/// </summary>
public readonly record struct PoseLandmark3D(Vector3 Position, float Visibility);

/// <summary>
/// Immutable snapshot of 33 MediaPipe Pose 3D world landmarks (meters, hip-centered).
/// </summary>
public sealed class BodyPoseFrame
{
    public const int LandmarkCount = 33;

    private readonly PoseLandmark3D[] _landmarks;

    private BodyPoseFrame(PoseLandmark3D[] landmarks)
    {
        _landmarks = landmarks;
    }

    public ReadOnlySpan<PoseLandmark3D> Landmarks => _landmarks;

    public static bool TryCreate(ReadOnlySpan<PoseLandmark3D> landmarks, out BodyPoseFrame? frame)
    {
        frame = null;
        if (landmarks.Length != LandmarkCount)
        {
            return false;
        }

        var copy = new PoseLandmark3D[LandmarkCount];
        for (int i = 0; i < LandmarkCount; i++)
        {
            Vector3 p = landmarks[i].Position;
            float vis = landmarks[i].Visibility;
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z) || !float.IsFinite(vis))
            {
                return false;
            }

            copy[i] = new PoseLandmark3D(p, Math.Clamp(vis, 0f, 1f));
        }

        frame = new BodyPoseFrame(copy);
        return true;
    }
}

/// <summary>
/// Immutable snapshot of 21 MediaPipe Hand 3D world landmarks (meters, wrist-relative).
/// </summary>
public sealed class HandLandmarksFrame
{
    public const int LandmarkCount = 21;

    private readonly Vector3[] _landmarks;

    private HandLandmarksFrame(Vector3[] landmarks)
    {
        _landmarks = landmarks;
    }

    public ReadOnlySpan<Vector3> Landmarks => _landmarks;

    public static bool TryCreate(ReadOnlySpan<Vector3> landmarks, out HandLandmarksFrame? frame)
    {
        frame = null;
        if (landmarks.Length != LandmarkCount)
        {
            return false;
        }

        var copy = new Vector3[LandmarkCount];
        for (int i = 0; i < LandmarkCount; i++)
        {
            Vector3 p = landmarks[i];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
            {
                return false;
            }

            copy[i] = p;
        }

        frame = new HandLandmarksFrame(copy);
        return true;
    }
}
