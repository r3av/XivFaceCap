using System.Numerics;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Immutable snapshot of 21 MediaPipe Hand 3D world landmarks (meters, full-image orientation:
/// +X subject left / viewer right, +Y down, +Z away from camera) plus optional monocular wrist depth.
/// </summary>
public sealed class SingleHandFrame
{
    public const int LandmarkCount = 21;

    private readonly Vector3[] _worldLandmarks;

    private SingleHandFrame(
        Vector3[] worldLandmarks,
        Vector2 wristImageNorm,
        float depthMeters,
        float confidence)
    {
        _worldLandmarks = worldLandmarks;
        WristImageNorm = wristImageNorm;
        DepthMeters = depthMeters;
        Confidence = confidence;
    }

    public ReadOnlySpan<Vector3> WorldLandmarks => _worldLandmarks;

    /// <summary>
    /// Normalized [0..1] full-image coordinates of landmark 0 (wrist), or (NaN, NaN) when unavailable.
    /// </summary>
    public Vector2 WristImageNorm { get; }

    /// <summary>
    /// Estimated wrist depth from the camera in meters, or NaN when unavailable.
    /// </summary>
    public float DepthMeters { get; }

    /// <summary>
    /// Hand presence/tracking confidence clamped to [0, 1].
    /// </summary>
    public float Confidence { get; }

    public static bool TryCreate(
        ReadOnlySpan<Vector3> worldLandmarks,
        Vector2 wristImageNorm,
        float depthMeters,
        float confidence,
        out SingleHandFrame? frame)
    {
        frame = null;
        if (worldLandmarks.Length != LandmarkCount)
        {
            return false;
        }

        var copy = new Vector3[LandmarkCount];
        for (int i = 0; i < LandmarkCount; i++)
        {
            Vector3 p = worldLandmarks[i];
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
            {
                return false;
            }

            copy[i] = p;
        }

        Vector2 safeWrist = float.IsFinite(wristImageNorm.X) && float.IsFinite(wristImageNorm.Y)
            ? wristImageNorm
            : new Vector2(float.NaN, float.NaN);
        float safeDepth = float.IsFinite(depthMeters) && depthMeters > 0f
            ? depthMeters
            : float.NaN;
        float safeConfidence = float.IsFinite(confidence)
            ? Math.Clamp(confidence, 0f, 1f)
            : 0f;

        frame = new SingleHandFrame(copy, safeWrist, safeDepth, safeConfidence);
        return true;
    }
}

/// <summary>
/// Optional normalized FFXIV right-handed local quaternions parsed from VMC OSC
/// <c>/VMC/Ext/Bone/Pos</c> messages for one arm and hand.
/// </summary>
public sealed record VmcHandSideData(
    Quaternion? UpperArm = null,
    Quaternion? LowerArm = null,
    Quaternion? Hand = null,
    Quaternion? ThumbProximal = null,
    Quaternion? ThumbIntermediate = null,
    Quaternion? ThumbDistal = null,
    Quaternion? IndexProximal = null,
    Quaternion? IndexIntermediate = null,
    Quaternion? IndexDistal = null,
    Quaternion? MiddleProximal = null,
    Quaternion? MiddleIntermediate = null,
    Quaternion? MiddleDistal = null,
    Quaternion? RingProximal = null,
    Quaternion? RingIntermediate = null,
    Quaternion? RingDistal = null,
    Quaternion? LittleProximal = null,
    Quaternion? LittleIntermediate = null,
    Quaternion? LittleDistal = null)
{
    public bool HasAnyArmBone => UpperArm.HasValue || LowerArm.HasValue;

    public bool HasWristBone => Hand.HasValue;

    public bool HasAnyFingerBone =>
        ThumbProximal.HasValue || ThumbIntermediate.HasValue || ThumbDistal.HasValue
        || IndexProximal.HasValue || IndexIntermediate.HasValue || IndexDistal.HasValue
        || MiddleProximal.HasValue || MiddleIntermediate.HasValue || MiddleDistal.HasValue
        || RingProximal.HasValue || RingIntermediate.HasValue || RingDistal.HasValue
        || LittleProximal.HasValue || LittleIntermediate.HasValue || LittleDistal.HasValue;

    public bool HasAnyBone => HasAnyArmBone || HasWristBone || HasAnyFingerBone;
}

/// <summary>
/// Camera-space head anchor derived from the face tracker's PnP solve for computing
/// head-relative 3D wrist offsets.
/// </summary>
public readonly record struct FaceAnchorMetadata(
    bool IsValid,
    Vector3 HeadPositionMeters,
    float FocalLengthPixels,
    int ImageWidth,
    int ImageHeight)
{
    public static FaceAnchorMetadata Invalid { get; } = new(false, Vector3.Zero, 0f, 0, 0);
}

/// <summary>
/// Single 3D metric pose landmark with clamped visibility and presence scores in [0, 1].
/// Coordinates follow MediaPipe full-image orientation (+X subject left / viewer right, +Y down, +Z away).
/// </summary>
public readonly record struct PoseLandmark3D(
    Vector3 Position,
    float Visibility,
    float Presence);

/// <summary>
/// Immutable snapshot of 33 MediaPipe BlazePose 3D world landmarks (meters, hip-centered)
/// plus pose presence confidence.
/// </summary>
public sealed class PoseTrackingFrame
{
    public const int LandmarkCount = 33;

    private readonly PoseLandmark3D[] _worldLandmarks;

    private PoseTrackingFrame(PoseLandmark3D[] worldLandmarks, float confidence)
    {
        _worldLandmarks = worldLandmarks;
        Confidence = confidence;
    }

    public ReadOnlySpan<PoseLandmark3D> WorldLandmarks => _worldLandmarks;

    /// <summary>
    /// Pose presence confidence clamped to [0, 1].
    /// </summary>
    public float Confidence { get; }

    public static bool TryCreate(
        ReadOnlySpan<PoseLandmark3D> worldLandmarks,
        float confidence,
        out PoseTrackingFrame? frame)
    {
        frame = null;
        if (worldLandmarks.Length != LandmarkCount)
        {
            return false;
        }

        var copy = new PoseLandmark3D[LandmarkCount];
        for (int i = 0; i < LandmarkCount; i++)
        {
            PoseLandmark3D lm = worldLandmarks[i];
            Vector3 p = lm.Position;
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
            {
                return false;
            }

            float vis = float.IsFinite(lm.Visibility) ? Math.Clamp(lm.Visibility, 0f, 1f) : 0f;
            float pres = float.IsFinite(lm.Presence) ? Math.Clamp(lm.Presence, 0f, 1f) : 0f;
            copy[i] = new PoseLandmark3D(p, vis, pres);
        }

        float safeConfidence = float.IsFinite(confidence)
            ? Math.Clamp(confidence, 0f, 1f)
            : 0f;

        frame = new PoseTrackingFrame(copy, safeConfidence);
        return true;
    }
}

/// <summary>
/// Immutable snapshot of optional left/right hand tracking inputs and optional Holistic pose
/// from either the native MediaPipe worker or VMC OSC.
/// </summary>
public sealed record HandTrackingSnapshot(
    SingleHandFrame? LeftHand,
    SingleHandFrame? RightHand,
    VmcHandSideData? VmcLeftHand,
    VmcHandSideData? VmcRightHand,
    FaceAnchorMetadata FaceAnchor,
    long TimestampUtcTicks,
    PoseTrackingFrame? Pose = null)
{
    public bool HasAnyHand =>
        LeftHand is not null
        || RightHand is not null
        || (VmcLeftHand?.HasAnyBone ?? false)
        || (VmcRightHand?.HasAnyBone ?? false);

    public bool HasPose => Pose is not null;

    public bool HasAnyTracking => HasAnyHand || HasPose;
}
