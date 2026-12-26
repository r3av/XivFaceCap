using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Per-tick output of the signal conditioning and pose-delta pipeline.
/// </summary>
public sealed record TrackingPipelineResult(
    FaceTrackingFrame RawFrame,
    FaceTrackingFrame ConditionedFrame,
    IReadOnlyList<BoneDelta> BoneDeltas,
    bool IsTrackingLost,
    bool IsCalibrating,
    float CalibrationProgress,
    float MouthOpenIn,
    float MouthOpenOut,
    float EyeBlinkIn,
    float EyeBlinkOut,
    float SmileBrowIn,
    float SmileBrowOut,
    float SmoothingIn,
    float SmoothingOut,
    float HeadFollowIn,
    float HeadFollowOut,
    float HeadYawDegrees,
    HandPoseOutput? HandPose = null);

/// <summary>
/// Processes raw tracking frames into conditioned weights and local pose deltas.
/// </summary>
public interface ITrackingPipeline
{
    void SetProfile(RigPoseProfile? profile);

    void UpdateSettings(MacroSettings settings);

    void BeginCalibration(double durationSeconds = 1.5);

    void ResetCalibration();

    void ResetFilters();

    TrackingPipelineResult Process(
        FaceTrackingFrame? latestFrame,
        long lastPacketUtcTicks,
        long nowUtcTicks,
        float deltaSeconds,
        float actorHeadScale);
}
