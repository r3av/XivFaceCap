namespace XivFaceCap.Core.Processing;

/// <summary>
/// Behavior applied when no tracking packet arrives within the configured timeout.
/// </summary>
public enum TrackingLostMode
{
    Freeze = 0,
    FadeToNeutral = 1,
}

/// <summary>
/// Controls linking left and right eye blinks to suppress far-eye flutter during side turns.
/// </summary>
public enum BlinkLinkMode
{
    Auto = 0,
    Always = 1,
    Off = 2,
}

/// <summary>
/// User-tunable macro controls and signal-conditioning parameters.
/// </summary>
public sealed record MacroSettings(
    float MouthOpenThreshold = 0.05f,
    float EyeBlinkOffset = 0.0f,
    float SmileBrowSensitivity = 1.0f,
    float Smoothing = 0.5f,
    float HeadBodyFollow = 1.0f,
    BlinkLinkMode BlinkLinkMode = BlinkLinkMode.Auto,
    float BlinkLinkYawDegrees = 20.0f,
    TrackingLostMode TrackingLostMode = TrackingLostMode.FadeToNeutral,
    int TrackingLostTimeoutMs = 500,
    float FadeToNeutralSeconds = 0.5f,
    float NeutralDeadzone = 0.02f,
    bool MirrorMode = false,
    bool InvertPitch = false,
    bool InvertYaw = false,
    bool InvertRoll = false)
{
    public static MacroSettings Default { get; } = new();

    public MacroSettings Clamp()
    {
        return new MacroSettings(
            MouthOpenThreshold: ClampFinite(MouthOpenThreshold, 0.0f, 0.5f, Default.MouthOpenThreshold),
            EyeBlinkOffset: ClampFinite(EyeBlinkOffset, -0.5f, 0.5f, Default.EyeBlinkOffset),
            SmileBrowSensitivity: ClampFinite(SmileBrowSensitivity, 0.1f, 2.5f, Default.SmileBrowSensitivity),
            Smoothing: ClampFinite(Smoothing, 0.0f, 1.0f, Default.Smoothing),
            HeadBodyFollow: ClampFinite(HeadBodyFollow, 0.0f, 1.0f, Default.HeadBodyFollow),
            BlinkLinkMode: Enum.IsDefined(BlinkLinkMode) ? BlinkLinkMode : Default.BlinkLinkMode,
            BlinkLinkYawDegrees: ClampFinite(BlinkLinkYawDegrees, 0.0f, 90.0f, Default.BlinkLinkYawDegrees),
            TrackingLostMode: Enum.IsDefined(TrackingLostMode) ? TrackingLostMode : Default.TrackingLostMode,
            TrackingLostTimeoutMs: Math.Clamp(TrackingLostTimeoutMs, 100, 5000),
            FadeToNeutralSeconds: ClampFinite(FadeToNeutralSeconds, 0.05f, 5.0f, Default.FadeToNeutralSeconds),
            NeutralDeadzone: ClampFinite(NeutralDeadzone, 0.0f, 0.25f, Default.NeutralDeadzone),
            MirrorMode: MirrorMode,
            InvertPitch: InvertPitch,
            InvertYaw: InvertYaw,
            InvertRoll: InvertRoll);
    }

    private static float ClampFinite(float value, float min, float max, float fallback)
    {
        return float.IsFinite(value) ? Math.Clamp(value, min, max) : fallback;
    }
}
