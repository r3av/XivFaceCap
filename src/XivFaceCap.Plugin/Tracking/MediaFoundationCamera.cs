using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using TerraFX.Interop.Windows;
using static TerraFX.Interop.Windows.CameraControlFlags;
using static TerraFX.Interop.Windows.CameraControlProperty;
using static TerraFX.Interop.Windows.COINIT;
using static TerraFX.Interop.Windows.MF;
using static TerraFX.Interop.Windows.MF_SOURCE_READER_FLAG;
using static TerraFX.Interop.Windows.MFVideoFormat;
using static TerraFX.Interop.Windows.Windows;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Metadata for a Windows MediaFoundation video capture device.
/// </summary>
public sealed record CameraDeviceInfo(string FriendlyName, string SymbolicLink);

/// <summary>
/// A native hardware video capture mode exposed by a MediaFoundation camera.
/// </summary>
public sealed record CameraVideoMode(
    int NativeTypeIndex,
    int Width,
    int Height,
    int FpsNumerator,
    int FpsDenominator,
    string SubtypeName,
    Guid SubtypeGuid)
{
    public double Fps => FpsDenominator > 0 ? (double)FpsNumerator / FpsDenominator : 0.0;

    public int RoundedFps => (int)Math.Round(Fps);

    public string DisplayLabel => $"{Width}x{Height} @ {RoundedFps}fps {SubtypeName}";

    public string ModeKey => $"{Width}x{Height}@{RoundedFps}:{SubtypeName}";
}

/// <summary>
/// Hardware exposure range reported by <see cref="IAMCameraControl"/>.
/// </summary>
public readonly record struct CameraExposureRange(
    bool IsSupported,
    int Min,
    int Max,
    int Step,
    int Default,
    bool SupportsAuto,
    bool SupportsManual);

/// <summary>
/// Current hardware exposure and low-light compensation state.
/// </summary>
public readonly record struct CameraExposureState(
    bool IsAuto,
    int Value,
    bool LowLightCompensationDisabled);

/// <summary>
/// Native Windows MediaFoundation webcam capture engine using Dalamud's bundled
/// <c>TerraFX.Interop.Windows</c> COM bindings.
/// </summary>
public sealed unsafe class MediaFoundationCamera : IDisposable
{
    // PROPSETID_VIDCAP_CAMERACONTROL = {C6E13370-30AC-11d0-A18C-00A0C9118956}
    private static readonly Guid PropSetIdVidcapCameraControl = new(
        0xC6E13370, 0x30AC, 0x11D0, 0xA1, 0x8C, 0x00, 0xA0, 0xC9, 0x11, 0x89, 0x56);

    // KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY = 19
    private const uint KsPropertyCameraControlAutoExposurePriority = 19;

    // RPC_E_CHANGED_MODE = 0x80010106
    private const int RpcEChangedMode = unchecked((int)0x80010106);

    private const uint FirstVideoStream = unchecked((uint)MF_SOURCE_READER_FIRST_VIDEO_STREAM);

    [StructLayout(LayoutKind.Sequential)]
    private struct KsProperty
    {
        public Guid Set;
        public uint Id;
        public uint Flags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct KsPropertyCameraControlS
    {
        public KsProperty Property;
        public int Value;
        public uint Flags;
        public uint Capabilities;
    }

    private readonly object _controlLock = new();

    private IMFMediaSource* _mediaSource;
    private IMFSourceReader* _sourceReader;
    private IAMCameraControl* _cameraControl;
    private IKsPropertySet* _ksPropertySet;
    private bool _mfStarted;
    private bool _comInitialized;
    private bool _disposed;

    public bool IsOpen { get; private set; }

    public int Width { get; private set; }

    public int Height { get; private set; }

    public int Stride { get; private set; }

    public bool IsBottomUp { get; private set; }

    public string ActiveModeLabel { get; private set; } = string.Empty;

    public CameraExposureRange ExposureRange { get; private set; }

    public CameraExposureState ExposureState { get; private set; }

    /// <summary>
    /// Enumerates available Windows video capture devices (friendly name + symbolic link).
    /// Returns an empty list on non-Windows platforms.
    /// </summary>
    public static IReadOnlyList<CameraDeviceInfo> EnumerateDevices()
    {
        if (!OperatingSystem.IsWindows())
        {
            return [];
        }

        return EnumerateDevicesWindows();
    }

    /// <summary>
    /// Enumerates native resolution/FPS/format modes supported by the given device symbolic link.
    /// Returns an empty list on non-Windows platforms.
    /// </summary>
    public static IReadOnlyList<CameraVideoMode> EnumerateModes(string symbolicLink)
    {
        if (!OperatingSystem.IsWindows() || string.IsNullOrWhiteSpace(symbolicLink))
        {
            return [];
        }

        return EnumerateModesWindows(symbolicLink);
    }

    /// <summary>
    /// Selects the preferred capture mode, favoring MJPG @ 60 FPS at 640x480 or 1280x720.
    /// </summary>
    public static CameraVideoMode? SelectPreferredMode(
        IReadOnlyList<CameraVideoMode> modes,
        string? preferredModeKey = null)
    {
        if (modes.Count == 0)
        {
            return null;
        }

        if (!string.IsNullOrWhiteSpace(preferredModeKey))
        {
            for (var i = 0; i < modes.Count; i++)
            {
                if (string.Equals(modes[i].ModeKey, preferredModeKey, StringComparison.OrdinalIgnoreCase))
                {
                    return modes[i];
                }
            }
        }

        CameraVideoMode? best = null;
        var bestScore = int.MinValue;
        for (var i = 0; i < modes.Count; i++)
        {
            var mode = modes[i];
            var score = ScoreMode(mode);
            if (score > bestScore)
            {
                bestScore = score;
                best = mode;
            }
        }

        return best;
    }

    /// <summary>
    /// Opens the specified webcam and configures MediaFoundation video processing to output BGRA32 frames.
    /// Call on the dedicated capture thread.
    /// </summary>
    public bool Open(string symbolicLink, string? preferredModeKey, out string? error)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (!OperatingSystem.IsWindows())
        {
            error = "MediaFoundation webcam capture is only supported on Windows.";
            return false;
        }

        if (string.IsNullOrWhiteSpace(symbolicLink))
        {
            error = "No camera device selected.";
            return false;
        }

        Close();
        return OpenWindows(symbolicLink, preferredModeKey, out error);
    }

    /// <summary>
    /// Reads the next video frame synchronously into <paramref name="destinationBgra32"/> as top-down,
    /// tightly packed BGRA32 (<c>width * height * 4</c> bytes).
    /// </summary>
    public bool TryReadFrame(
        byte[] destinationBgra32,
        out int width,
        out int height,
        out bool streamError)
    {
        width = Width;
        height = Height;
        streamError = false;

        if (!OperatingSystem.IsWindows() || !IsOpen || _sourceReader == null)
        {
            streamError = true;
            return false;
        }

        return TryReadFrameWindows(destinationBgra32, out width, out height, out streamError);
    }

    /// <summary>
    /// Applies hardware Auto/Manual Exposure and Low-Light Compensation OFF (<c>AutoExposurePriority = 0</c>)
    /// so webcams maintain locked 60 FPS even in dim rooms.
    /// </summary>
    public bool SetExposure(bool autoExposure, int manualExposureValue, bool disableLowLightCompensation)
    {
        if (!OperatingSystem.IsWindows())
        {
            return false;
        }

        lock (_controlLock)
        {
            if (_disposed || !IsOpen)
            {
                return false;
            }

            return SetExposureWindows(autoExposure, manualExposureValue, disableLowLightCompensation);
        }
    }

    /// <summary>
    /// Closes the active capture session and releases all MediaFoundation COM objects.
    /// </summary>
    public void Close()
    {
        if (!OperatingSystem.IsWindows())
        {
            IsOpen = false;
            return;
        }

        lock (_controlLock)
        {
            CloseWindows();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        Close();
        _disposed = true;
    }

    [SupportedOSPlatform("windows")]
    private static IReadOnlyList<CameraDeviceInfo> EnumerateDevicesWindows()
    {
        var results = new List<CameraDeviceInfo>();
        var comInitialized = InitComMta();
        var mfStarted = SUCCEEDED(MFStartup((uint)MF_VERSION, (uint)MFSTARTUP_NOSOCKET));

        IMFAttributes* attributes = null;
        IMFActivate** devices = null;
        uint count = 0;

        try
        {
            if (!mfStarted)
            {
                return results;
            }

            if (FAILED(MFCreateAttributes(&attributes, 1)))
            {
                return results;
            }

            var sourceTypeKey = MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE;
            var vidcapGuid = MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID;
            if (FAILED(attributes->SetGUID(&sourceTypeKey, &vidcapGuid)))
            {
                return results;
            }

            if (FAILED(MFEnumDeviceSources(attributes, &devices, &count)) || devices == null || count == 0)
            {
                return results;
            }

            for (uint i = 0; i < count; i++)
            {
                var activate = devices[i];
                if (activate == null)
                {
                    continue;
                }

                var friendlyName = GetAllocatedString(activate, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME);
                var symbolicLink = GetAllocatedString(activate, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK);

                if (!string.IsNullOrWhiteSpace(symbolicLink))
                {
                    results.Add(new CameraDeviceInfo(
                        string.IsNullOrWhiteSpace(friendlyName) ? $"Camera {i + 1}" : friendlyName,
                        symbolicLink));
                }
            }
        }
        finally
        {
            if (devices != null)
            {
                for (uint i = 0; i < count; i++)
                {
                    if (devices[i] != null)
                    {
                        devices[i]->Release();
                    }
                }

                CoTaskMemFree(devices);
            }

            if (attributes != null)
            {
                attributes->Release();
            }

            if (mfStarted)
            {
                MFShutdown();
            }

            if (comInitialized)
            {
                CoUninitialize();
            }
        }

        return results;
    }

    [SupportedOSPlatform("windows")]
    private static IReadOnlyList<CameraVideoMode> EnumerateModesWindows(string symbolicLink)
    {
        var results = new List<CameraVideoMode>();
        var comInitialized = InitComMta();
        var mfStarted = SUCCEEDED(MFStartup((uint)MF_VERSION, (uint)MFSTARTUP_NOSOCKET));

        IMFAttributes* deviceAttrs = null;
        IMFMediaSource* mediaSource = null;
        IMFSourceReader* reader = null;

        try
        {
            if (!mfStarted)
            {
                return results;
            }

            if (!TryCreateDeviceSource(symbolicLink, out deviceAttrs, out mediaSource))
            {
                return results;
            }

            if (FAILED(MFCreateSourceReaderFromMediaSource(mediaSource, null, &reader)) || reader == null)
            {
                return results;
            }

            EnumerateNativeModes(reader, results);
        }
        finally
        {
            if (reader != null)
            {
                reader->Release();
            }

            if (mediaSource != null)
            {
                mediaSource->Shutdown();
                mediaSource->Release();
            }

            if (deviceAttrs != null)
            {
                deviceAttrs->Release();
            }

            if (mfStarted)
            {
                MFShutdown();
            }

            if (comInitialized)
            {
                CoUninitialize();
            }
        }

        return results;
    }

    [SupportedOSPlatform("windows")]
    private bool OpenWindows(string symbolicLink, string? preferredModeKey, out string? error)
    {
        error = null;
        _comInitialized = InitComMta();

        var hrStartup = MFStartup((uint)MF_VERSION, (uint)MFSTARTUP_NOSOCKET);
        if (FAILED(hrStartup))
        {
            error = $"MFStartup failed (0x{(uint)hrStartup.Value:X8}).";
            CloseWindows();
            return false;
        }

        _mfStarted = true;

        IMFAttributes* deviceAttrs = null;
        IMFAttributes* readerAttrs = null;
        IMFMediaType* nativeType = null;
        IMFMediaType* outputType = null;
        IMFMediaType* currentType = null;

        try
        {
            if (!TryCreateDeviceSource(symbolicLink, out deviceAttrs, out _mediaSource) || _mediaSource == null)
            {
                error = "Failed to open selected webcam device.";
                CloseWindows();
                return false;
            }

            QueryCameraControls();

            if (FAILED(MFCreateAttributes(&readerAttrs, 2)) || readerAttrs == null)
            {
                error = "MFCreateAttributes failed for source reader.";
                CloseWindows();
                return false;
            }

            var enableVideoProcKey = MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING;
            readerAttrs->SetUINT32(&enableVideoProcKey, 1);

            IMFSourceReader* sourceReader = null;
            var hrReader = MFCreateSourceReaderFromMediaSource(_mediaSource, readerAttrs, &sourceReader);
            if (FAILED(hrReader) || sourceReader == null)
            {
                error = $"MFCreateSourceReaderFromMediaSource failed (0x{(uint)hrReader.Value:X8}).";
                CloseWindows();
                return false;
            }

            _sourceReader = sourceReader;

            var modes = new List<CameraVideoMode>();
            EnumerateNativeModes(_sourceReader, modes);
            var selected = SelectPreferredMode(modes, preferredModeKey);

            if (selected is not null)
            {
                if (SUCCEEDED(_sourceReader->GetNativeMediaType(
                    FirstVideoStream,
                    (uint)selected.NativeTypeIndex,
                    &nativeType)) && nativeType != null)
                {
                    _sourceReader->SetCurrentMediaType(
                        FirstVideoStream,
                        null,
                        nativeType);
                }
            }

            // Configure decoded output format to RGB32 (BGRA32 memory layout)
            if (FAILED(MFCreateMediaType(&outputType)) || outputType == null)
            {
                error = "MFCreateMediaType failed.";
                CloseWindows();
                return false;
            }

            var majorTypeKey = MF_MT_MAJOR_TYPE;
            var videoMajorType = MFMediaType_Video;
            var subtypeKey = MF_MT_SUBTYPE;
            var rgb32Subtype = MFVideoFormat_RGB32;

            outputType->SetGUID(&majorTypeKey, &videoMajorType);
            outputType->SetGUID(&subtypeKey, &rgb32Subtype);

            var hrSetOut = _sourceReader->SetCurrentMediaType(
                FirstVideoStream,
                null,
                outputType);
            if (FAILED(hrSetOut))
            {
                error = $"Failed to negotiate RGB32 output format (0x{(uint)hrSetOut.Value:X8}).";
                CloseWindows();
                return false;
            }

            if (FAILED(_sourceReader->GetCurrentMediaType(
                FirstVideoStream,
                &currentType)) || currentType == null)
            {
                error = "Failed to query active MediaFoundation media type.";
                CloseWindows();
                return false;
            }

            var frameSizeKey = MF_MT_FRAME_SIZE;
            uint w = 0, h = 0;
            if (FAILED(MFGetAttributeSize((IMFAttributes*)currentType, &frameSizeKey, &w, &h)) || w == 0 || h == 0)
            {
                error = "Camera reported invalid frame dimensions.";
                CloseWindows();
                return false;
            }

            Width = (int)w;
            Height = (int)h;

            var defaultStrideKey = MF_MT_DEFAULT_STRIDE;
            uint rawStride = 0;
            if (SUCCEEDED(currentType->GetUINT32(&defaultStrideKey, &rawStride)))
            {
                var signedStride = unchecked((int)rawStride);
                IsBottomUp = signedStride < 0;
                Stride = Math.Abs(signedStride);
            }
            else
            {
                IsBottomUp = false;
                Stride = Width * 4;
            }

            if (Stride < Width * 4)
            {
                Stride = Width * 4;
            }

            ActiveModeLabel = selected is not null
                ? selected.DisplayLabel
                : $"{Width}x{Height}";
            IsOpen = true;
            return true;
        }
        finally
        {
            if (currentType != null)
            {
                currentType->Release();
            }

            if (outputType != null)
            {
                outputType->Release();
            }

            if (nativeType != null)
            {
                nativeType->Release();
            }

            if (readerAttrs != null)
            {
                readerAttrs->Release();
            }

            if (deviceAttrs != null)
            {
                deviceAttrs->Release();
            }
        }
    }

    [SupportedOSPlatform("windows")]
    private bool TryReadFrameWindows(
        byte[] destinationBgra32,
        out int width,
        out int height,
        out bool streamError)
    {
        width = Width;
        height = Height;
        streamError = false;

        var requiredBytes = width * height * 4;
        if (destinationBgra32.Length < requiredBytes)
        {
            throw new ArgumentException($"Destination buffer too small: need {requiredBytes}, got {destinationBgra32.Length}.", nameof(destinationBgra32));
        }

        uint actualStreamIndex = 0;
        uint streamFlags = 0;
        long timestamp = 0;
        IMFSample* sample = null;
        IMFMediaBuffer* mediaBuffer = null;
        IMF2DBuffer* buffer2D = null;
        var locked2D = false;
        var locked1D = false;

        try
        {
            var hr = _sourceReader->ReadSample(
                FirstVideoStream,
                0,
                &actualStreamIndex,
                &streamFlags,
                &timestamp,
                &sample);

            if (FAILED(hr))
            {
                streamError = true;
                return false;
            }

            if ((streamFlags & ((uint)MF_SOURCE_READERF_ERROR | (uint)MF_SOURCE_READERF_ENDOFSTREAM)) != 0)
            {
                streamError = true;
                return false;
            }

            if (sample == null)
            {
                return false;
            }

            if (FAILED(sample->ConvertToContiguousBuffer(&mediaBuffer)) || mediaBuffer == null)
            {
                return false;
            }

            var rowBytes = width * 4;

            // Prefer IMF2DBuffer::Lock2D because scanline0 is always row 0 (top-down),
            // even when pitch is negative for bottom-up RGB32 surfaces.
            var iid2D = __uuidof<IMF2DBuffer>();
            if (SUCCEEDED(mediaBuffer->QueryInterface(iid2D, (void**)&buffer2D)) && buffer2D != null)
            {
                byte* scanline0 = null;
                int pitch = 0;
                if (SUCCEEDED(buffer2D->Lock2D(&scanline0, &pitch)) && scanline0 != null)
                {
                    locked2D = true;
                    CopyRowsToDestination(scanline0, pitch, destinationBgra32, rowBytes, height);
                    return true;
                }
            }

            byte* rawPtr = null;
            uint maxLength = 0;
            uint currentLength = 0;
            if (FAILED(mediaBuffer->Lock(&rawPtr, &maxLength, &currentLength)) || rawPtr == null)
            {
                return false;
            }

            locked1D = true;
            var srcStride = Stride >= rowBytes ? Stride : rowBytes;
            if (currentLength < (uint)(srcStride * (height - 1) + rowBytes))
            {
                return false;
            }

            if (IsBottomUp)
            {
                // Bottom-up buffer: rawPtr points to the bottom row; start at top row with negative pitch.
                var topRowPtr = rawPtr + (nint)(height - 1) * srcStride;
                CopyRowsToDestination(topRowPtr, -srcStride, destinationBgra32, rowBytes, height);
            }
            else
            {
                CopyRowsToDestination(rawPtr, srcStride, destinationBgra32, rowBytes, height);
            }

            return true;
        }
        finally
        {
            if (locked2D && buffer2D != null)
            {
                buffer2D->Unlock2D();
            }

            if (locked1D && mediaBuffer != null)
            {
                mediaBuffer->Unlock();
            }

            if (buffer2D != null)
            {
                buffer2D->Release();
            }

            if (mediaBuffer != null)
            {
                mediaBuffer->Release();
            }

            if (sample != null)
            {
                sample->Release();
            }
        }
    }

    private static void CopyRowsToDestination(
        byte* topRowPtr,
        int srcPitch,
        byte[] destination,
        int rowBytes,
        int height)
    {
        fixed (byte* dstBase = destination)
        {
            if (srcPitch == rowBytes)
            {
                Buffer.MemoryCopy(topRowPtr, dstBase, destination.Length, (long)rowBytes * height);
                return;
            }

            for (var y = 0; y < height; y++)
            {
                var srcRow = topRowPtr + (nint)y * srcPitch;
                var dstRow = dstBase + (nint)y * rowBytes;
                Buffer.MemoryCopy(srcRow, dstRow, rowBytes, rowBytes);
            }
        }
    }

    [SupportedOSPlatform("windows")]
    private void QueryCameraControls()
    {
        ExposureRange = default;
        ExposureState = default;

        if (_mediaSource == null)
        {
            return;
        }

        IAMCameraControl* camCtrl = null;
        if (SUCCEEDED(_mediaSource->QueryInterface(__uuidof<IAMCameraControl>(), (void**)&camCtrl)) && camCtrl != null)
        {
            _cameraControl = camCtrl;

            int min = 0, max = 0, step = 1, def = 0, caps = 0;
            if (SUCCEEDED(_cameraControl->GetRange((int)CameraControl_Exposure, &min, &max, &step, &def, &caps)))
            {
                ExposureRange = new CameraExposureRange(
                    IsSupported: true,
                    Min: min,
                    Max: max,
                    Step: Math.Max(1, step),
                    Default: def,
                    SupportsAuto: (caps & (int)CameraControl_Flags_Auto) != 0,
                    SupportsManual: (caps & (int)CameraControl_Flags_Manual) != 0);

                int currentVal = def;
                int currentFlags = (int)CameraControl_Flags_Auto;
                if (SUCCEEDED(_cameraControl->Get((int)CameraControl_Exposure, &currentVal, &currentFlags)))
                {
                    ExposureState = new CameraExposureState(
                        IsAuto: (currentFlags & (int)CameraControl_Flags_Auto) != 0,
                        Value: currentVal,
                        LowLightCompensationDisabled: false);
                }
            }
        }

        IKsPropertySet* ksProps = null;
        if (SUCCEEDED(_mediaSource->QueryInterface(__uuidof<IKsPropertySet>(), (void**)&ksProps)) && ksProps != null)
        {
            _ksPropertySet = ksProps;
        }
    }

    [SupportedOSPlatform("windows")]
    private bool SetExposureWindows(bool autoExposure, int manualExposureValue, bool disableLowLightCompensation)
    {
        var lowLightDisabled = TrySetAutoExposurePriority(disableLowLightCompensation ? 0 : 1)
            && disableLowLightCompensation;

        if (_cameraControl == null || !ExposureRange.IsSupported)
        {
            ExposureState = new CameraExposureState(autoExposure, manualExposureValue, lowLightDisabled);
            return lowLightDisabled;
        }

        var clamped = Math.Clamp(manualExposureValue, ExposureRange.Min, ExposureRange.Max);
        var flags = autoExposure
            ? (int)CameraControl_Flags_Auto
            : (int)CameraControl_Flags_Manual;

        var hr = _cameraControl->Set((int)CameraControl_Exposure, clamped, flags);
        if (FAILED(hr))
        {
            return false;
        }

        ExposureState = new CameraExposureState(autoExposure, clamped, lowLightDisabled);
        return true;
    }

    [SupportedOSPlatform("windows")]
    private bool TrySetAutoExposurePriority(int priorityValue)
    {
        if (_ksPropertySet != null)
        {
            var propSet = PropSetIdVidcapCameraControl;
            var data = new KsPropertyCameraControlS
            {
                Property = new KsProperty
                {
                    Set = propSet,
                    Id = KsPropertyCameraControlAutoExposurePriority,
                    Flags = 0,
                },
                Value = priorityValue,
                Flags = (uint)CameraControl_Flags_Manual,
                Capabilities = 0,
            };

            if (SUCCEEDED(_ksPropertySet->Set(
                &propSet,
                KsPropertyCameraControlAutoExposurePriority,
                null,
                0,
                &data,
                (uint)sizeof(KsPropertyCameraControlS))))
            {
                return true;
            }
        }

        if (_cameraControl != null)
        {
            if (SUCCEEDED(_cameraControl->Set(
                (int)KsPropertyCameraControlAutoExposurePriority,
                priorityValue,
                (int)CameraControl_Flags_Manual)))
            {
                return true;
            }
        }

        return false;
    }

    [SupportedOSPlatform("windows")]
    private void CloseWindows()
    {
        IsOpen = false;
        Width = 0;
        Height = 0;
        Stride = 0;
        IsBottomUp = false;
        ActiveModeLabel = string.Empty;

        if (_ksPropertySet != null)
        {
            _ksPropertySet->Release();
            _ksPropertySet = null;
        }

        if (_cameraControl != null)
        {
            _cameraControl->Release();
            _cameraControl = null;
        }

        if (_sourceReader != null)
        {
            _sourceReader->Release();
            _sourceReader = null;
        }

        if (_mediaSource != null)
        {
            _mediaSource->Shutdown();
            _mediaSource->Release();
            _mediaSource = null;
        }

        if (_mfStarted)
        {
            MFShutdown();
            _mfStarted = false;
        }

        if (_comInitialized)
        {
            CoUninitialize();
            _comInitialized = false;
        }
    }

    [SupportedOSPlatform("windows")]
    private static bool InitComMta()
    {
        var hr = CoInitializeEx(null, (uint)COINIT_MULTITHREADED);
        if (hr.Value == RpcEChangedMode)
        {
            // Thread already initialized in STA; valid to proceed without balancing CoUninitialize.
            return false;
        }

        return SUCCEEDED(hr);
    }

    [SupportedOSPlatform("windows")]
    private static bool TryCreateDeviceSource(
        string symbolicLink,
        out IMFAttributes* deviceAttrs,
        out IMFMediaSource* mediaSource)
    {
        deviceAttrs = null;
        mediaSource = null;

        IMFAttributes* attrs = null;
        if (FAILED(MFCreateAttributes(&attrs, 2)) || attrs == null)
        {
            return false;
        }

        var sourceTypeKey = MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE;
        var vidcapGuid = MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID;
        if (FAILED(attrs->SetGUID(&sourceTypeKey, &vidcapGuid)))
        {
            attrs->Release();
            return false;
        }

        var symLinkKey = MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK;
        fixed (char* symPtr = symbolicLink)
        {
            if (FAILED(attrs->SetString(&symLinkKey, symPtr)))
            {
                attrs->Release();
                return false;
            }
        }

        IMFMediaSource* source = null;
        if (FAILED(MFCreateDeviceSource(attrs, &source)) || source == null)
        {
            attrs->Release();
            return false;
        }

        deviceAttrs = attrs;
        mediaSource = source;
        return true;
    }

    [SupportedOSPlatform("windows")]
    private static void EnumerateNativeModes(IMFSourceReader* reader, List<CameraVideoMode> results)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        for (uint index = 0; index < 256; index++)
        {
            IMFMediaType* mediaType = null;
            var hr = reader->GetNativeMediaType(FirstVideoStream, index, &mediaType);
            if (FAILED(hr) || mediaType == null)
            {
                break;
            }

            try
            {
                var frameSizeKey = MF_MT_FRAME_SIZE;
                uint w = 0, h = 0;
                if (FAILED(MFGetAttributeSize((IMFAttributes*)mediaType, &frameSizeKey, &w, &h)) || w == 0 || h == 0)
                {
                    continue;
                }

                var frameRateKey = MF_MT_FRAME_RATE;
                uint fpsNum = 30, fpsDen = 1;
                if (FAILED(MFGetAttributeRatio((IMFAttributes*)mediaType, &frameRateKey, &fpsNum, &fpsDen)) || fpsDen == 0)
                {
                    fpsNum = 30;
                    fpsDen = 1;
                }

                var subtypeKey = MF_MT_SUBTYPE;
                Guid subtype = Guid.Empty;
                mediaType->GetGUID(&subtypeKey, &subtype);

                var subtypeName = GetSubtypeShortName(subtype);
                var mode = new CameraVideoMode(
                    NativeTypeIndex: (int)index,
                    Width: (int)w,
                    Height: (int)h,
                    FpsNumerator: (int)fpsNum,
                    FpsDenominator: (int)fpsDen,
                    SubtypeName: subtypeName,
                    SubtypeGuid: subtype);

                if (seen.Add(mode.ModeKey))
                {
                    results.Add(mode);
                }
            }
            finally
            {
                mediaType->Release();
            }
        }

        results.Sort((a, b) => ScoreMode(b).CompareTo(ScoreMode(a)));
    }

    [SupportedOSPlatform("windows")]
    private static string GetAllocatedString(IMFActivate* activate, Guid key)
    {
        char* strPtr = null;
        uint length = 0;
        var hr = activate->GetAllocatedString(&key, &strPtr, &length);
        if (FAILED(hr) || strPtr == null)
        {
            return string.Empty;
        }

        try
        {
            return new string(strPtr, 0, (int)length);
        }
        finally
        {
            CoTaskMemFree(strPtr);
        }
    }

    private static string GetSubtypeShortName(Guid subtype)
    {
        if (subtype == MFVideoFormat_MJPG)
        {
            return "MJPG";
        }

        if (subtype == MFVideoFormat_NV12)
        {
            return "NV12";
        }

        if (subtype == MFVideoFormat_YUY2)
        {
            return "YUY2";
        }

        if (subtype == MFVideoFormat_RGB32)
        {
            return "RGB32";
        }

        if (subtype == MFVideoFormat_RGB24)
        {
            return "RGB24";
        }

        if (subtype == MFVideoFormat_I420)
        {
            return "I420";
        }

        // Decode FourCC from the first 4 bytes of standard video subtype GUIDs
        Span<byte> bytes = stackalloc byte[16];
        if (subtype.TryWriteBytes(bytes))
        {
            var printable = true;
            Span<char> fourCc = stackalloc char[4];
            for (var i = 0; i < 4; i++)
            {
                var b = bytes[i];
                if (b < 32 || b > 126)
                {
                    printable = false;
                    break;
                }

                fourCc[i] = (char)b;
            }

            if (printable)
            {
                return new string(fourCc).Trim();
            }
        }

        return "RAW";
    }

    private static int ScoreMode(CameraVideoMode mode)
    {
        var score = 0;

        // Strongly favor 60+ FPS modes
        if (mode.Fps >= 55.0)
        {
            score += 10_000;
        }
        else if (mode.Fps >= 29.0)
        {
            score += 4_000;
        }
        else
        {
            score += (int)(mode.Fps * 50.0);
        }

        // Prefer MJPG for 60 FPS USB bandwidth headroom, then NV12/YUY2/RGB32
        score += mode.SubtypeName switch
        {
            "MJPG" => 2_500,
            "NV12" => 1_800,
            "YUY2" => 1_200,
            "RGB32" => 1_000,
            _ => 500,
        };

        // Ideal face tracking resolutions: 640x480 (fast crop, low USB load) and 1280x720
        if (mode.Width == 640 && mode.Height == 480)
        {
            score += 2_000;
        }
        else if (mode.Width == 1280 && mode.Height == 720)
        {
            score += 1_800;
        }
        else if (mode.Width >= 640 && mode.Width <= 1280 && mode.Height >= 360 && mode.Height <= 720)
        {
            score += 1_200;
        }
        else if (mode.Width == 1920 && mode.Height == 1080)
        {
            score += 600;
        }
        else if (mode.Width < 320 || mode.Height < 240)
        {
            score -= 3_000;
        }

        return score;
    }
}
