namespace XivFaceCap.Core.Model;

/// <summary>
/// Identifies the active facial tracking input provider.
/// </summary>
public enum TrackingSourceKind
{
    NativeWebcam = 0,
    IFacialMocap = 1,
    VmcOsc = 2,
}
