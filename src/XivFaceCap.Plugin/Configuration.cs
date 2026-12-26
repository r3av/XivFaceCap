using Dalamud.Configuration;
using Dalamud.Plugin;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Plugin.StreamRig;

namespace XivFaceCap.Plugin;

[Serializable]
public sealed class HotkeyBinding
{
    public int VirtualKey { get; set; }

    public bool Ctrl { get; set; }

    public bool Shift { get; set; }

    public bool Alt { get; set; }
}

/// <summary>
/// Persisted Dalamud configuration for XivFaceCap v2.0.
/// </summary>
[Serializable]
public sealed class Configuration : IPluginConfiguration
{
    public const int CurrentVersion = 9;

    public int Version { get; set; } = CurrentVersion;

    public TrackingSourceKind ActiveSource { get; set; } = TrackingSourceKind.NativeWebcam;

    // Native Webcam (Windows MediaFoundation + ONNX Runtime) settings.
    public string WebcamDeviceSymbolicLink { get; set; } = string.Empty;

    public string WebcamPreferredModeKey { get; set; } = string.Empty;

    public bool WebcamAutoExposure { get; set; } = true;

    public int WebcamManualExposure { get; set; } = -6;

    public bool WebcamDisableLowLightCompensation { get; set; } = true;

    public int WebcamIntraOpThreads { get; set; } = 3;

    public int WebcamHandThreads { get; set; } = 2;

    // Hand & Holistic Pose tracking settings (native MediaPipe ONNX or VMC OSC).
    public bool EnableHands { get; set; }

    public bool EnableHolisticPose { get; set; } = true;

    public bool EnableUpperBodyLean { get; set; } = true;

    public bool EnableWristRotation { get; set; } = true;

    public bool EnableArmFollow { get; set; } = true;

    public float HandsGain { get; set; } = 1.0f;

    public float HandSmoothing { get; set; } = 0.5f;

    public HandDropMode HandDropMode { get; set; } = HandDropMode.SmoothReturn;

    public float HandDropFadeSeconds { get; set; } = 1.4f;

    // Optional external tracker UDP ports.
    public int IFacialMocapPort { get; set; } = 49983;

    public int VmcOscPort { get; set; } = 39539;

    // Face tuning & conditioning.
    public bool MirrorMode { get; set; } = true;

    public bool InvertPitch { get; set; }

    public bool InvertYaw { get; set; }

    public bool InvertRoll { get; set; }

    public float ExpressionStrength { get; set; } = 1.0f;

    public float EyesGain { get; set; } = 1.0f;

    public float BrowsGain { get; set; } = 1.0f;

    public float MouthGain { get; set; } = 1.0f;

    public float JawGain { get; set; } = 1.0f;

    public float GazeGain { get; set; } = 1.0f;

    public bool EnableEyes { get; set; } = true;

    public bool EnableBrows { get; set; } = true;

    public bool EnableMouth { get; set; } = true;

    public bool EnableJaw { get; set; } = true;

    public bool EnableGaze { get; set; } = true;

    public bool SideFaceSymmetry { get; set; } = true;

    public float SideFaceSymmetryYawDegrees { get; set; } = 25.0f;

    public TrackingLostMode TrackingLostMode { get; set; } = TrackingLostMode.FadeToNeutral;

    public int TrackingLostTimeoutMs { get; set; } = 500;

    public float FadeToNeutralSeconds { get; set; } = 0.5f;

    public BlinkLinkMode BlinkLinkMode { get; set; } = BlinkLinkMode.Auto;

    public float BlinkLinkYawDegrees { get; set; } = 20.0f;

    public MacroSettings MacroSettings { get; set; } = MacroSettings.Default;

    public string ActiveProfileId { get; set; } = "dawntrail_base_template";

    public HotkeyBinding CalibrateHotkey { get; set; } = new();

    public HotkeyBinding FreezePoseHotkey { get; set; } = new();

    public StreamRigSettings StreamRigSettings { get; set; } = new();

    public bool MigrateAndSanitize()
    {
        bool dirty = false;

        if (Version < CurrentVersion)
        {
            if (Version < 2)
            {
                MirrorMode = true;
            }

            if (Version < 4)
            {
                ExpressionStrength = 1.0f;
                EyesGain = 1.0f;
                BrowsGain = 1.0f;
                MouthGain = 1.0f;
                JawGain = 1.0f;
                GazeGain = 1.0f;
                EnableEyes = true;
                EnableBrows = true;
                EnableMouth = true;
                EnableJaw = true;
                EnableGaze = true;
                SideFaceSymmetry = true;
                SideFaceSymmetryYawDegrees = 25.0f;
            }

            if (Version < 7)
            {
                ActiveSource = TrackingSourceKind.NativeWebcam;
                WebcamAutoExposure = true;
                WebcamManualExposure = -6;
                WebcamDisableLowLightCompensation = true;
                WebcamIntraOpThreads = 3;
            }

            if (Version < 8)
            {
                EnableHands = false;
                EnableWristRotation = true;
                EnableArmFollow = true;
                HandsGain = 1.0f;
                HandSmoothing = 0.5f;
                WebcamHandThreads = 2;
            }

            if (Version < 9)
            {
                EnableHolisticPose = true;
                EnableUpperBodyLean = true;
                HandDropMode = HandDropMode.SmoothReturn;
                HandDropFadeSeconds = 1.4f;
            }

            Version = CurrentVersion;
            dirty = true;
        }

        if (!Enum.IsDefined(ActiveSource))
        {
            ActiveSource = TrackingSourceKind.NativeWebcam;
            dirty = true;
        }

        if (!Enum.IsDefined(HandDropMode))
        {
            HandDropMode = HandDropMode.SmoothReturn;
            dirty = true;
        }

        if (IFacialMocapPort is < 1 or > 65535)
        {
            IFacialMocapPort = 49983;
            dirty = true;
        }

        if (VmcOscPort is < 1 or > 65535)
        {
            VmcOscPort = 39539;
            dirty = true;
        }

        if (WebcamIntraOpThreads is < 1 or > 8)
        {
            WebcamIntraOpThreads = Math.Clamp(WebcamIntraOpThreads, 1, 8);
            dirty = true;
        }

        if (WebcamHandThreads is < 1 or > 2)
        {
            WebcamHandThreads = Math.Clamp(WebcamHandThreads, 1, 2);
            dirty = true;
        }

        if (!float.IsFinite(HandsGain) || HandsGain is < 0.0f or > 1.5f)
        {
            HandsGain = float.IsFinite(HandsGain) ? Math.Clamp(HandsGain, 0.0f, 1.5f) : 1.0f;
            dirty = true;
        }

        if (!float.IsFinite(HandSmoothing) || HandSmoothing is < 0.0f or > 1.0f)
        {
            HandSmoothing = float.IsFinite(HandSmoothing) ? Math.Clamp(HandSmoothing, 0.0f, 1.0f) : 0.5f;
            dirty = true;
        }

        if (!float.IsFinite(HandDropFadeSeconds) || HandDropFadeSeconds is < 0.3f or > 3.0f)
        {
            HandDropFadeSeconds = float.IsFinite(HandDropFadeSeconds) ? Math.Clamp(HandDropFadeSeconds, 0.3f, 3.0f) : 1.4f;
            dirty = true;
        }

        WebcamDeviceSymbolicLink ??= string.Empty;
        WebcamPreferredModeKey ??= string.Empty;
        ActiveProfileId = string.IsNullOrWhiteSpace(ActiveProfileId) ? "dawntrail_base_template" : ActiveProfileId;
        CalibrateHotkey ??= new HotkeyBinding();
        FreezePoseHotkey ??= new HotkeyBinding();
        StreamRigSettings ??= new StreamRigSettings();

        return dirty;
    }

    public void Save(IDalamudPluginInterface pluginInterface)
    {
        ArgumentNullException.ThrowIfNull(pluginInterface);
        pluginInterface.SavePluginConfig(this);
    }
}
