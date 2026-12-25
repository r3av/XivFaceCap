using Dalamud.Configuration;
using Dalamud.Plugin;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;

namespace XivFaceCap.Plugin;

[Serializable]
public sealed class HotkeyBinding
{
    public int VirtualKey { get; set; }

    public bool Ctrl { get; set; }

    public bool Shift { get; set; }

    public bool Alt { get; set; }
}

public enum StreamRigCorner
{
    BottomLeft = 0,
    BottomRight = 1,
}

[Serializable]
public sealed class StreamRigConfiguration
{
    public bool Enabled { get; set; }

    public StreamRigCorner Corner { get; set; } = StreamRigCorner.BottomRight;

    public bool HorizontalMirror { get; set; }

    public int FpsCap { get; set; } = 30;

    public bool UseChromaKey { get; set; } = true;

    public string ChromaKeyHex { get; set; } = "#00FF00";
}

/// <summary>
/// Persisted Dalamud configuration for XivFaceCap.
/// </summary>
[Serializable]
public sealed class Configuration : IPluginConfiguration
{
    public int Version { get; set; } = 6;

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

    public bool EnableBody { get; set; } = true;

    public bool EnableHands { get; set; } = true;

    public bool EnableSpineTracking { get; set; } = true;

    public bool EnableArmTracking { get; set; } = true;

    public float BodyGain { get; set; } = 1.0f;

    public float HandsGain { get; set; } = 1.0f;

    public bool SideFaceSymmetry { get; set; } = true;

    public float SideFaceSymmetryYawDegrees { get; set; } = 25.0f;

    public TrackingSourceKind ActiveSource { get; set; } = TrackingSourceKind.BrowserWebcam;

    public string PhoneIpAddress { get; set; } = string.Empty;

    public int VTubeStudioIosPhonePort { get; set; } = 21412;

    public int VTubeStudioIosListenPort { get; set; } = 11125;

    public string VTubeStudioDesktopHost { get; set; } = "127.0.0.1";

    public int VTubeStudioDesktopPort { get; set; } = 8001;

    public string VTubeStudioAuthToken { get; set; } = string.Empty;

    public int IFacialMocapPort { get; set; } = 49983;

    public int VmcOscPort { get; set; } = 39539;

    public int WebTrackerPort { get; set; } = 39540;

    public TrackingLostMode TrackingLostMode { get; set; } = TrackingLostMode.FadeToNeutral;

    public int TrackingLostTimeoutMs { get; set; } = 500;

    public float FadeToNeutralSeconds { get; set; } = 0.5f;

    public BlinkLinkMode BlinkLinkMode { get; set; } = BlinkLinkMode.Auto;

    public float BlinkLinkYawDegrees { get; set; } = 20.0f;

    public MacroSettings MacroSettings { get; set; } = MacroSettings.Default;

    public string ActiveProfileId { get; set; } = "dawntrail_base_template";

    public bool WizardCompleted { get; set; }

    public HotkeyBinding CalibrateHotkey { get; set; } = new();

    public HotkeyBinding FreezePoseHotkey { get; set; } = new();

    public StreamRigConfiguration StreamRig { get; set; } = new();

    public void Save(IDalamudPluginInterface pluginInterface)
    {
        ArgumentNullException.ThrowIfNull(pluginInterface);
        pluginInterface.SavePluginConfig(this);
    }
}
