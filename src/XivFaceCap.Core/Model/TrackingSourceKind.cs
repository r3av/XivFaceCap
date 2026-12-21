namespace XivFaceCap.Core.Model;

/// <summary>
/// Identifies the active facial tracking input provider.
/// </summary>
public enum TrackingSourceKind
{
    None = 0,
    IFacialMocap = 1,
    VmcOsc = 2,
    BrowserWebcam = 3,
    VTubeStudioIos = 4,
    VTubeStudioDesktop = 5,
}
