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
/// Controls how tracked arms and hands behave when tracking drops or becomes occluded while face tracking remains active.
/// </summary>
public enum HandDropMode
{
    SmoothReturn = 0,
    HoldLastPose = 1,
    RelaxAtSides = 2,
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
    bool InvertRoll = false,
    float ExpressionStrength = 1.0f,
    float EyesGain = 1.0f,
    float BrowsGain = 1.0f,
    float MouthGain = 1.0f,
    float JawGain = 1.0f,
    float GazeGain = 1.0f,
    bool EnableEyes = true,
    bool EnableBrows = true,
    bool EnableMouth = true,
    bool EnableJaw = true,
    bool EnableGaze = true,
    bool SideFaceSymmetry = true,
    float SideFaceSymmetryYawDegrees = 25.0f,
    bool EnableHands = false,
    bool EnableWristRotation = true,
    bool EnableArmFollow = true,
    float HandsGain = 1.0f,
    float HandSmoothing = 0.5f,
    bool EnableHolisticPose = true,
    bool EnableUpperBodyLean = true,
    HandDropMode HandDropMode = HandDropMode.SmoothReturn,
    float HandDropFadeSeconds = 1.4f)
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
            InvertRoll: InvertRoll,
            ExpressionStrength: ClampFinite(ExpressionStrength, 0.0f, 2.0f, Default.ExpressionStrength),
            EyesGain: ClampFinite(EyesGain, 0.0f, 2.0f, Default.EyesGain),
            BrowsGain: ClampFinite(BrowsGain, 0.0f, 2.0f, Default.BrowsGain),
            MouthGain: ClampFinite(MouthGain, 0.0f, 2.0f, Default.MouthGain),
            JawGain: ClampFinite(JawGain, 0.0f, 2.0f, Default.JawGain),
            GazeGain: ClampFinite(GazeGain, 0.0f, 2.0f, Default.GazeGain),
            EnableEyes: EnableEyes,
            EnableBrows: EnableBrows,
            EnableMouth: EnableMouth,
            EnableJaw: EnableJaw,
            EnableGaze: EnableGaze,
            SideFaceSymmetry: SideFaceSymmetry,
            SideFaceSymmetryYawDegrees: ClampFinite(SideFaceSymmetryYawDegrees, 10.0f, 60.0f, Default.SideFaceSymmetryYawDegrees),
            EnableHands: EnableHands,
            EnableWristRotation: EnableWristRotation,
            EnableArmFollow: EnableArmFollow,
            HandsGain: ClampFinite(HandsGain, 0.0f, 1.5f, Default.HandsGain),
            HandSmoothing: ClampFinite(HandSmoothing, 0.0f, 1.0f, Default.HandSmoothing),
            EnableHolisticPose: EnableHolisticPose,
            EnableUpperBodyLean: EnableUpperBodyLean,
            HandDropMode: Enum.IsDefined(HandDropMode) ? HandDropMode : Default.HandDropMode,
            HandDropFadeSeconds: ClampFinite(HandDropFadeSeconds, 0.3f, 3.0f, Default.HandDropFadeSeconds));
    }

    private static float ClampFinite(float value, float min, float max, float fallback)
    {
        return float.IsFinite(value) ? Math.Clamp(value, min, max) : fallback;
    }
}
