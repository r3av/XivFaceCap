using System.Diagnostics;
using System.Numerics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Providers;
using XivFaceCap.Core.Tracking;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Configuration parameters for <see cref="NativeWebcamProvider"/>.
/// </summary>
public sealed class NativeWebcamOptions
{
    public string DeviceSymbolicLink { get; set; } = string.Empty;

    public string PreferredModeKey { get; set; } = string.Empty;

    public bool AutoExposure { get; set; } = true;

    public int ManualExposure { get; set; } = -6;

    public bool DisableLowLightCompensation { get; set; } = true;

    public int IntraOpThreads { get; set; } = 3;

    public bool EnablePreview { get; set; }

    public bool EnableHandTracking { get; set; }

    public int HandIntraOpThreads { get; set; } = 2;

    public bool EnableHolisticPose { get; set; } = true;
}

/// <summary>
/// In-process native Windows MediaFoundation + ONNX Runtime (CPU) MediaPipe facial tracking provider.
/// Runs camera capture, BlazeFace detection, 478-pt FaceMesh, 52-category blendshapes, PnP head pose,
/// and iris gaze estimation on a dedicated background thread with zero per-frame tensor allocations,
/// while opportunistically feeding a decoupled ~30 FPS <see cref="NativeHandTrackerWorker"/>.
/// </summary>
public sealed class NativeWebcamProvider : IFaceTrackingSource
{
    private const string DefaultDetectorInputName = "input";
    private const string DefaultDetectorBoxesOutputName = "regressors";
    private const string DefaultDetectorScoresOutputName = "classificators";

    private const string DefaultLandmarksInputName = "input_12";
    private const string DefaultLandmarksOutputName = "Identity";
    private const string DefaultLandmarksPresenceOutputName = "Identity_1";

    private const string DefaultBlendshapesInputName = "serving_default_input_points:0";
    private const string DefaultBlendshapesOutputName = "StatefulPartitionedCall:0";

    private const float FacePresenceThreshold = 0.5f;
    private const int LostFramesBeforeRedetect = 3;
    private const int PreviewMaxWidth = 320;
    private const double TelemetryEmaAlpha = 0.15;

    private readonly ModelAssetManager _modelAssetManager;
    private readonly NativeHandTrackerWorker _handWorker;
    private readonly string? _pluginDirectory;
    private readonly object _lifecycleLock = new();
    private readonly object _optionsLock = new();
    private readonly object _previewLock = new();

    private readonly NativeWebcamOptions _options = new();

    private MediaFoundationCamera? _activeCamera;
    private CancellationTokenSource? _cts;
    private Task? _workerTask;
    private bool _disposed;

    // Telemetry state (atomic reads/writes)
    private int _connectionState = (int)TrackingConnectionState.Stopped;
    private string _statusMessage = "Stopped";
    private long _cameraFpsBits;
    private long _inferenceFpsBits;
    private long _inferenceMsBits;
    private string _activeModeLabel = string.Empty;
    private int _isFaceLocked;
    private CameraExposureRange _exposureRange;
    private CameraExposureState _exposureState;

    // Opt-in mirrored RGBA preview buffer (OFF by default)
    private int _enablePreview;
    private byte[]? _previewRgba;
    private int _previewWidth;
    private int _previewHeight;
    private long _previewSequence;

    public NativeWebcamProvider(
        ModelAssetManager modelAssetManager,
        string? pluginDirectory = null,
        FrameMailbox? mailbox = null)
    {
        _modelAssetManager = modelAssetManager ?? throw new ArgumentNullException(nameof(modelAssetManager));
        _pluginDirectory = pluginDirectory;
        _handWorker = new NativeHandTrackerWorker(modelAssetManager, pluginDirectory);
        Mailbox = mailbox ?? new FrameMailbox();
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.NativeWebcam;

    public FrameMailbox Mailbox { get; }

    public double CameraFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _cameraFpsBits));

    public double InferenceFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _inferenceFpsBits));

    public double InferenceMs => BitConverter.Int64BitsToDouble(Volatile.Read(ref _inferenceMsBits));

    public string ActiveModeLabel => Volatile.Read(ref _activeModeLabel);

    public bool IsFaceLocked => Volatile.Read(ref _isFaceLocked) != 0;

    public double HandInferenceFps => _handWorker.HandInferenceFps;

    public double HandInferenceMs => _handWorker.HandInferenceMs;

    public int TrackedHandCount => _handWorker.TrackedHandCount;

    public bool IsLeftHandTracked => _handWorker.IsLeftHandTracked;

    public bool IsRightHandTracked => _handWorker.IsRightHandTracked;

    public bool IsPoseTracked => _handWorker.IsPoseTracked;

    public bool IsHolisticActive => _handWorker.IsHolisticActive;

    public string HandStatusMessage => _handWorker.StatusMessage;

    public string HandLastError => _handWorker.LastError;

    public string HolisticStatusMessage => _handWorker.HolisticStatusMessage;

    public string HolisticLastError => _handWorker.HolisticLastError;

    public ModelDownloadProgress HandModelDownloadProgress => _handWorker.DownloadProgress;

    public ModelDownloadProgress HolisticModelDownloadProgress => _handWorker.HolisticDownloadProgress;

    public CameraExposureRange ExposureRange
    {
        get
        {
            lock (_optionsLock)
            {
                return _exposureRange;
            }
        }
    }

    public CameraExposureState ExposureState
    {
        get
        {
            lock (_optionsLock)
            {
                return _exposureState;
            }
        }
    }

    public ModelDownloadProgress ModelDownloadProgress => _modelAssetManager.Progress;

    public bool EnablePreview
    {
        get => Volatile.Read(ref _enablePreview) != 0;
        set
        {
            Volatile.Write(ref _enablePreview, value ? 1 : 0);
            lock (_optionsLock)
            {
                _options.EnablePreview = value;
            }

            if (!value)
            {
                lock (_previewLock)
                {
                    _previewWidth = 0;
                    _previewHeight = 0;
                }
            }
        }
    }

    /// <summary>
    /// Updates camera device, mode, exposure, face ONNX threads, and optional hand/holistic tracking settings.
    /// Device/mode/thread changes take effect on next <see cref="StartAsync"/>; exposure and hand/holistic enable
    /// changes also apply immediately if the camera is currently running.
    /// </summary>
    public void Configure(
        string deviceSymbolicLink,
        string preferredModeKey,
        bool autoExposure,
        int manualExposure,
        bool disableLowLightCompensation,
        int intraOpThreads = 3,
        bool enableHandTracking = false,
        int handIntraOpThreads = 2,
        bool enableHolisticPose = true)
    {
        lock (_optionsLock)
        {
            _options.DeviceSymbolicLink = deviceSymbolicLink ?? string.Empty;
            _options.PreferredModeKey = preferredModeKey ?? string.Empty;
            _options.AutoExposure = autoExposure;
            _options.ManualExposure = manualExposure;
            _options.DisableLowLightCompensation = disableLowLightCompensation;
            _options.IntraOpThreads = Math.Clamp(intraOpThreads, 1, 4);
            _options.EnableHandTracking = enableHandTracking;
            _options.HandIntraOpThreads = Math.Clamp(handIntraOpThreads, 1, 2);
            _options.EnableHolisticPose = enableHolisticPose;
        }

        _handWorker.Configure(handIntraOpThreads);
        _handWorker.SetHolisticPoseEnabled(enableHolisticPose);
        if (IsTrackerRunning())
        {
            _handWorker.SetEnabled(enableHandTracking);
        }

        ApplyExposure(autoExposure, manualExposure, disableLowLightCompensation);
    }

    /// <summary>
    /// Toggles the decoupled native hand tracker worker live without restarting the webcam stream.
    /// </summary>
    public void SetHandTrackingEnabled(bool enabled)
    {
        lock (_optionsLock)
        {
            _options.EnableHandTracking = enabled;
        }

        if (IsTrackerRunning() || !enabled)
        {
            _handWorker.SetEnabled(enabled);
        }
    }

    /// <summary>
    /// Toggles MediaPipe Holistic pose-guided arm &amp; hand tracking live without restarting the webcam stream.
    /// </summary>
    public void SetHolisticPoseEnabled(bool enabled)
    {
        lock (_optionsLock)
        {
            _options.EnableHolisticPose = enabled;
        }

        _handWorker.SetHolisticPoseEnabled(enabled);
    }

    private bool IsTrackerRunning()
    {
        lock (_lifecycleLock)
        {
            return _workerTask is not null && !_workerTask.IsCompleted;
        }
    }

    /// <summary>
    /// Applies hardware Auto/Manual Exposure and Low-Light Compensation OFF immediately if open,
    /// and saves the values for the next capture start.
    /// </summary>
    public bool ApplyExposure(bool autoExposure, int manualExposure, bool disableLowLightCompensation)
    {
        MediaFoundationCamera? camera;
        lock (_optionsLock)
        {
            _options.AutoExposure = autoExposure;
            _options.ManualExposure = manualExposure;
            _options.DisableLowLightCompensation = disableLowLightCompensation;
            camera = _activeCamera;
        }

        if (camera is null || !camera.IsOpen)
        {
            return false;
        }

        var ok = camera.SetExposure(autoExposure, manualExposure, disableLowLightCompensation);
        lock (_optionsLock)
        {
            _exposureState = camera.ExposureState;
        }

        return ok;
    }

    /// <summary>
    /// Copies the latest mirrored RGBA preview frame into <paramref name="destinationRgba"/> when
    /// <see cref="EnablePreview"/> is enabled. Returns <c>false</c> when preview is disabled or no frame is ready.
    /// </summary>
    public bool TryCopyPreviewRgba(
        ref byte[]? destinationRgba,
        out int width,
        out int height,
        out long frameSequence)
    {
        width = 0;
        height = 0;
        frameSequence = 0;

        if (!EnablePreview)
        {
            return false;
        }

        lock (_previewLock)
        {
            if (_previewRgba is null || _previewWidth <= 0 || _previewHeight <= 0)
            {
                return false;
            }

            var required = _previewWidth * _previewHeight * 4;
            if (destinationRgba is null || destinationRgba.Length < required)
            {
                destinationRgba = new byte[required];
            }

            Buffer.BlockCopy(_previewRgba, 0, destinationRgba, 0, required);
            width = _previewWidth;
            height = _previewHeight;
            frameSequence = _previewSequence;
            return true;
        }
    }

    public TrackingConnectionStatus GetStatus(long nowUtcTicks)
    {
        var state = (TrackingConnectionState)Volatile.Read(ref _connectionState);
        var message = Volatile.Read(ref _statusMessage);
        var lastPacket = Mailbox.LastPacketUtcTicks;

        if (state == TrackingConnectionState.Connected && lastPacket > 0)
        {
            var staleSeconds = (nowUtcTicks - lastPacket) / (double)TimeSpan.TicksPerSecond;
            if (staleSeconds > 2.0)
            {
                state = TrackingConnectionState.Listening;
                message = IsFaceLocked ? "Waiting for camera frame..." : "Searching for face...";
            }
        }

        return new TrackingConnectionStatus(
            state,
            message,
            InferenceFps,
            lastPacket);
    }

    public Task StartAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        lock (_lifecycleLock)
        {
            if (_workerTask is not null && !_workerTask.IsCompleted)
            {
                return Task.CompletedTask;
            }

            _cts?.Dispose();
            _cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var ct = _cts.Token;

            ResetTelemetry();
            SetState(TrackingConnectionState.Listening, "Starting native webcam tracker...");

            _workerTask = Task.Factory.StartNew(
                () => RunWorkerAsync(ct).GetAwaiter().GetResult(),
                ct,
                TaskCreationOptions.LongRunning,
                TaskScheduler.Default);
        }

        return Task.CompletedTask;
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        Task? worker;
        CancellationTokenSource? cts;

        lock (_lifecycleLock)
        {
            worker = _workerTask;
            cts = _cts;
            _workerTask = null;
            _cts = null;
        }

        if (cts is not null)
        {
            try
            {
                await cts.CancelAsync().ConfigureAwait(false);
            }
            catch
            {
                // Ignore cancellation exceptions during teardown.
            }
        }

        if (worker is not null)
        {
            try
            {
                await worker.WaitAsync(TimeSpan.FromSeconds(5), cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Expected on shutdown.
            }
            catch (TimeoutException)
            {
                // Avoid hanging plugin teardown if a camera driver stalls.
            }
            catch
            {
                // Worker faults are already reflected in status.
            }
        }

        _handWorker.Stop();
        cts?.Dispose();
        ResetTelemetry();
        SetState(TrackingConnectionState.Stopped, "Stopped");
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        await StopAsync().ConfigureAwait(false);
        _handWorker.Dispose();
    }

    private async Task RunWorkerAsync(CancellationToken ct)
    {
        InferenceSession? detectorSession = null;
        InferenceSession? landmarksSession = null;
        InferenceSession? blendshapesSession = null;
        MediaFoundationCamera? camera = null;

        try
        {
            if (!OperatingSystem.IsWindows())
            {
                SetState(TrackingConnectionState.Faulted, "Native webcam tracking is only supported on Windows.");
                return;
            }

            SetState(TrackingConnectionState.Listening, "Preparing ONNX face models...");
            var modelPaths = await _modelAssetManager.EnsureModelsReadyAsync(cancellationToken: ct).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();

            OnnxNativeLoader.EnsureRegistered(_pluginDirectory);

            NativeWebcamOptions snapshot;
            lock (_optionsLock)
            {
                snapshot = new NativeWebcamOptions
                {
                    DeviceSymbolicLink = _options.DeviceSymbolicLink,
                    PreferredModeKey = _options.PreferredModeKey,
                    AutoExposure = _options.AutoExposure,
                    ManualExposure = _options.ManualExposure,
                    DisableLowLightCompensation = _options.DisableLowLightCompensation,
                    IntraOpThreads = _options.IntraOpThreads,
                    EnablePreview = _options.EnablePreview,
                    EnableHandTracking = _options.EnableHandTracking,
                    HandIntraOpThreads = _options.HandIntraOpThreads,
                };
            }

            var symbolicLink = snapshot.DeviceSymbolicLink;
            if (string.IsNullOrWhiteSpace(symbolicLink))
            {
                var devices = MediaFoundationCamera.EnumerateDevices();
                if (devices.Count == 0)
                {
                    SetState(TrackingConnectionState.Faulted, "No webcam devices found.");
                    return;
                }

                symbolicLink = devices[0].SymbolicLink;
            }

            SetState(TrackingConnectionState.Listening, "Loading ONNX Runtime CPU sessions...");
            using var sessionOptions = CreateCpuSessionOptions(snapshot.IntraOpThreads);
            detectorSession = new InferenceSession(modelPaths.FaceDetectorPath, sessionOptions);
            landmarksSession = new InferenceSession(modelPaths.FaceLandmarksPath, sessionOptions);
            blendshapesSession = new InferenceSession(modelPaths.FaceBlendshapesPath, sessionOptions);
            ct.ThrowIfCancellationRequested();

            SetState(TrackingConnectionState.Listening, "Opening camera...");
            camera = new MediaFoundationCamera();
            if (!camera.Open(symbolicLink, snapshot.PreferredModeKey, out var openError))
            {
                SetState(TrackingConnectionState.Faulted, openError ?? "Failed to open camera.");
                return;
            }

            camera.SetExposure(snapshot.AutoExposure, snapshot.ManualExposure, snapshot.DisableLowLightCompensation);

            lock (_optionsLock)
            {
                _activeCamera = camera;
                _exposureRange = camera.ExposureRange;
                _exposureState = camera.ExposureState;
            }

            Volatile.Write(ref _activeModeLabel, camera.ActiveModeLabel);
            SetState(TrackingConnectionState.Listening, $"Camera active ({camera.ActiveModeLabel}) — searching for face...");

            _handWorker.Configure(snapshot.HandIntraOpThreads);
            _handWorker.SetEnabled(snapshot.EnableHandTracking);

            RunInferenceLoop(camera, detectorSession, landmarksSession, blendshapesSession, ct);
        }
        catch (OperationCanceledException)
        {
            SetState(TrackingConnectionState.Stopped, "Stopped");
        }
        catch (Exception ex)
        {
            SetState(TrackingConnectionState.Faulted, $"Native tracker error: {ex.Message}");
        }
        finally
        {
            _handWorker.SetEnabled(false);

            lock (_optionsLock)
            {
                if (ReferenceEquals(_activeCamera, camera))
                {
                    _activeCamera = null;
                }
            }

            camera?.Dispose();
            blendshapesSession?.Dispose();
            landmarksSession?.Dispose();
            detectorSession?.Dispose();
            Volatile.Write(ref _isFaceLocked, 0);
        }
    }

    private void RunInferenceLoop(
        MediaFoundationCamera camera,
        InferenceSession detectorSession,
        InferenceSession landmarksSession,
        InferenceSession blendshapesSession,
        CancellationToken ct)
    {
        var detInName = ResolveTensorName(detectorSession.InputMetadata, DefaultDetectorInputName);
        var detBoxesName = ResolveTensorName(detectorSession.OutputMetadata, DefaultDetectorBoxesOutputName);
        var detScoresName = ResolveTensorName(detectorSession.OutputMetadata, DefaultDetectorScoresOutputName, fallbackIndex: 1);

        var lmInName = ResolveTensorName(landmarksSession.InputMetadata, DefaultLandmarksInputName);
        var lmPtsName = ResolveTensorName(landmarksSession.OutputMetadata, DefaultLandmarksOutputName);
        var lmPresenceName = ResolveTensorName(landmarksSession.OutputMetadata, DefaultLandmarksPresenceOutputName, fallbackIndex: 1);

        var bsInName = ResolveTensorName(blendshapesSession.InputMetadata, DefaultBlendshapesInputName);
        var bsOutName = ResolveTensorName(blendshapesSession.OutputMetadata, DefaultBlendshapesOutputName);

        // Pre-allocate all buffers & tensors once (zero per-frame heap allocations in the 60 FPS loop).
        var frameBgra32 = new byte[camera.Width * camera.Height * 4];

        var detectorInputBuf = new float[MediaPipeFaceMath.BlazeFaceInputSize * MediaPipeFaceMath.BlazeFaceInputSize * 3];
        var detectorTensor = new DenseTensor<float>(
            detectorInputBuf,
            [1, MediaPipeFaceMath.BlazeFaceInputSize, MediaPipeFaceMath.BlazeFaceInputSize, 3]);
        var detectorInputs = new[] { NamedOnnxValue.CreateFromTensor(detInName, detectorTensor) };

        var landmarksInputBuf = new float[MediaPipeFaceMath.FaceMeshInputSize * MediaPipeFaceMath.FaceMeshInputSize * 3];
        var landmarksTensor = new DenseTensor<float>(
            landmarksInputBuf,
            [1, MediaPipeFaceMath.FaceMeshInputSize, MediaPipeFaceMath.FaceMeshInputSize, 3]);
        var landmarksInputs = new[] { NamedOnnxValue.CreateFromTensor(lmInName, landmarksTensor) };

        var blendshapesInputBuf = new float[MediaPipeFaceMath.BlendshapeLandmarkCount * 2];
        var blendshapesTensor = new DenseTensor<float>(
            blendshapesInputBuf,
            [1, MediaPipeFaceMath.BlendshapeLandmarkCount, 2]);
        var blendshapesInputs = new[] { NamedOnnxValue.CreateFromTensor(bsInName, blendshapesTensor) };

        var detections = new FaceDetection[4];
        var unprojectedLandmarks = new Vector3[MediaPipeFaceMath.LandmarkCount];
        var arkitWeights = new float[BlendShapeNames.Count];

        var hasRoi = false;
        var lostFrameCount = 0;
        FaceRoi currentRoi = default;
        var lastHeadRotation = Quaternion.Identity;

        long prevCameraTick = 0;
        long prevInferTick = 0;
        var stopwatchFreq = (double)Stopwatch.Frequency;

        while (!ct.IsCancellationRequested)
        {
            if (!camera.TryReadFrame(frameBgra32, out var width, out var height, out var streamError))
            {
                if (streamError)
                {
                    SetState(TrackingConnectionState.Faulted, "Camera stream ended or disconnected.");
                    break;
                }

                continue;
            }

            var camTick = Stopwatch.GetTimestamp();
            if (prevCameraTick > 0)
            {
                var dtCam = (camTick - prevCameraTick) / stopwatchFreq;
                if (dtCam > 1e-5 && dtCam < 5.0)
                {
                    UpdateEma(ref _cameraFpsBits, 1.0 / dtCam);
                }
            }

            prevCameraTick = camTick;

            if (EnablePreview)
            {
                UpdatePreviewBuffer(frameBgra32, width, height);
            }

            var inferStart = Stopwatch.GetTimestamp();
            var stride = width * 4;

            // 1. Run BlazeFace detector only on startup or after 3 consecutive lost frames.
            if (!hasRoi)
            {
                MediaPipeFaceMath.SampleLetterboxRgb(
                    frameBgra32,
                    width,
                    height,
                    stride,
                    detectorInputBuf,
                    MediaPipeFaceMath.BlazeFaceInputSize,
                    out var letterbox,
                    normalizeMinusOneToOne: true);

                using var detResults = detectorSession.Run(detectorInputs);
                var boxesSpan = GetFloatSpan(detResults, detBoxesName, 0);
                var scoresSpan = GetFloatSpan(detResults, detScoresName, 1);

                var count = MediaPipeFaceMath.DecodeBlazeFaceDetections(
                    boxesSpan,
                    scoresSpan,
                    in letterbox,
                    detections);

                if (count <= 0)
                {
                    Volatile.Write(ref _isFaceLocked, 0);
                    _handWorker.TrySubmitFrame(frameBgra32, width, height, FaceAnchorMetadata.Invalid);
                    SetState(TrackingConnectionState.Listening, $"Camera active ({camera.ActiveModeLabel}) — no face detected");
                    continue;
                }

                currentRoi = MediaPipeFaceMath.ComputeRoiFromDetection(in detections[0]);
                hasRoi = true;
                lostFrameCount = 0;
            }

            // 2. Run 478-point FaceMesh on rotated square ROI (RGB in [0, 1]).
            MediaPipeFaceMath.SampleRotatedCropRgb(
                frameBgra32,
                width,
                height,
                stride,
                in currentRoi,
                landmarksInputBuf,
                MediaPipeFaceMath.FaceMeshInputSize,
                normalizeMinusOneToOne: false);

            using var lmResults = landmarksSession.Run(landmarksInputs);
            var rawLandmarks = GetFloatSpan(lmResults, lmPtsName, 0);
            var rawPresence = GetFloatSpan(lmResults, lmPresenceName, 1);

            var presenceProb = rawPresence.Length > 0 ? Sigmoid(rawPresence[0]) : 0f;
            if (presenceProb < FacePresenceThreshold || rawLandmarks.Length < MediaPipeFaceMath.LandmarkCount * 3)
            {
                lostFrameCount++;
                if (lostFrameCount >= LostFramesBeforeRedetect)
                {
                    hasRoi = false;
                }

                Volatile.Write(ref _isFaceLocked, 0);
                _handWorker.TrySubmitFrame(frameBgra32, width, height, FaceAnchorMetadata.Invalid);
                SetState(TrackingConnectionState.Listening, $"Camera active ({camera.ActiveModeLabel}) — searching for face...");
                continue;
            }

            lostFrameCount = 0;
            Volatile.Write(ref _isFaceLocked, 1);

            MediaPipeFaceMath.UnprojectLandmarks(
                rawLandmarks,
                in currentRoi,
                MediaPipeFaceMath.FaceMeshInputSize,
                unprojectedLandmarks);

            currentRoi = MediaPipeFaceMath.ComputeRoiFromLandmarks(unprojectedLandmarks);

            // 3. Run 52-category Blendshapes MLP on 146 2D landmarks in 256px crop space.
            MediaPipeFaceMath.PackBlendshapeInputFromCrop(
                rawLandmarks,
                modelInputSize: 1f,
                blendshapesInputBuf);

            using var bsResults = blendshapesSession.Run(blendshapesInputs);
            var rawBlendshapes = GetFloatSpan(bsResults, bsOutName, 0);
            if (rawBlendshapes.Length < MediaPipeFaceMath.MediaPipeBlendshapeCount)
            {
                continue;
            }

            MediaPipeFaceMath.MapMediaPipeBlendshapesToArkit(rawBlendshapes, arkitWeights);

            // 4. Solve Head Pose (LM-PnP) & Iris Gaze.
            FaceAnchorMetadata faceAnchor = FaceAnchorMetadata.Invalid;
            if (MediaPipeFaceMath.EstimateHeadPoseWithTranslation(
                unprojectedLandmarks,
                width,
                height,
                lastHeadRotation,
                out var headRotation,
                out var headPosMeters,
                out var effectiveFx))
            {
                lastHeadRotation = headRotation;
                faceAnchor = new FaceAnchorMetadata(true, headPosMeters, effectiveFx, width, height);
            }
            else
            {
                headRotation = lastHeadRotation;
            }

            _handWorker.TrySubmitFrame(frameBgra32, width, height, in faceAnchor);

            if (!MediaPipeFaceMath.EstimateIrisGaze(
                unprojectedLandmarks,
                headRotation,
                out var leftEyeRotation,
                out var rightEyeRotation))
            {
                leftEyeRotation = Quaternion.Identity;
                rightEyeRotation = Quaternion.Identity;
            }

            // 5. Publish lock-free to FrameMailbox.
            var frame = FaceTrackingFrame.Create(
                arkitWeights,
                headRotation,
                leftEyeRotation,
                rightEyeRotation,
                DateTime.UtcNow.Ticks,
                TrackingSourceKind.NativeWebcam,
                _handWorker.LatestSnapshot);
            Mailbox.Publish(frame);

            var inferEnd = Stopwatch.GetTimestamp();
            var inferMs = (inferEnd - inferStart) * 1000.0 / stopwatchFreq;
            UpdateEma(ref _inferenceMsBits, inferMs);

            if (prevInferTick > 0)
            {
                var dtInfer = (inferEnd - prevInferTick) / stopwatchFreq;
                if (dtInfer > 1e-5 && dtInfer < 5.0)
                {
                    UpdateEma(ref _inferenceFpsBits, 1.0 / dtInfer);
                }
            }

            prevInferTick = inferEnd;
            SetState(TrackingConnectionState.Connected, $"Tracking ({camera.ActiveModeLabel})");
        }
    }

    private void UpdatePreviewBuffer(byte[] srcBgra32, int srcWidth, int srcHeight)
    {
        if (srcWidth <= 0 || srcHeight <= 0)
        {
            return;
        }

        var dstWidth = Math.Min(srcWidth, PreviewMaxWidth);
        var dstHeight = Math.Max(1, (int)Math.Round(srcHeight * (dstWidth / (double)srcWidth)));
        var requiredBytes = dstWidth * dstHeight * 4;

        lock (_previewLock)
        {
            if (_previewRgba is null || _previewRgba.Length < requiredBytes)
            {
                _previewRgba = new byte[requiredBytes];
            }

            var dst = _previewRgba;
            var srcStride = srcWidth * 4;
            var dstIdx = 0;

            for (var y = 0; y < dstHeight; y++)
            {
                var sy = Math.Min(srcHeight - 1, (y * srcHeight) / dstHeight);
                var srcRow = sy * srcStride;

                for (var x = 0; x < dstWidth; x++)
                {
                    // Mirror horizontally for natural webcam preview and convert BGRA -> RGBA.
                    var sx = Math.Min(srcWidth - 1, ((dstWidth - 1 - x) * srcWidth) / dstWidth);
                    var srcOff = srcRow + (sx * 4);

                    dst[dstIdx++] = srcBgra32[srcOff + 2]; // R
                    dst[dstIdx++] = srcBgra32[srcOff + 1]; // G
                    dst[dstIdx++] = srcBgra32[srcOff + 0]; // B
                    dst[dstIdx++] = 255;                   // A
                }
            }

            _previewWidth = dstWidth;
            _previewHeight = dstHeight;
            _previewSequence++;
        }
    }

    private static SessionOptions CreateCpuSessionOptions(int intraOpThreads)
    {
        var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Clamp(intraOpThreads, 1, 4),
            InterOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
        };
        return opts;
    }

    private static string ResolveTensorName(
        IReadOnlyDictionary<string, NodeMetadata> metadata,
        string preferredName,
        int fallbackIndex = 0)
    {
        if (metadata.ContainsKey(preferredName))
        {
            return preferredName;
        }

        var index = 0;
        foreach (var key in metadata.Keys)
        {
            if (index == fallbackIndex)
            {
                return key;
            }

            index++;
        }

        return preferredName;
    }

    private static ReadOnlySpan<float> GetFloatSpan(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string expectedName,
        int fallbackIndex)
    {
        DisposableNamedOnnxValue? match = null;
        for (var i = 0; i < results.Count; i++)
        {
            if (string.Equals(results[i].Name, expectedName, StringComparison.Ordinal))
            {
                match = results[i];
                break;
            }
        }

        match ??= (uint)fallbackIndex < (uint)results.Count ? results[fallbackIndex] : null;
        if (match is null)
        {
            return ReadOnlySpan<float>.Empty;
        }

        var tensor = match.AsTensor<float>();
        if (tensor is DenseTensor<float> dense)
        {
            return dense.Buffer.Span;
        }

        return tensor.ToArray();
    }

    private static float Sigmoid(float logit)
    {
        if (!float.IsFinite(logit))
        {
            return 0f;
        }

        var clamped = Math.Clamp(logit, -50f, 50f);
        return 1f / (1f + MathF.Exp(-clamped));
    }

    private static void UpdateEma(ref long targetBits, double sample)
    {
        if (!double.IsFinite(sample) || sample <= 0.0)
        {
            return;
        }

        var prev = BitConverter.Int64BitsToDouble(Volatile.Read(ref targetBits));
        var next = prev <= 0.0
            ? sample
            : (prev * (1.0 - TelemetryEmaAlpha)) + (sample * TelemetryEmaAlpha);
        Volatile.Write(ref targetBits, BitConverter.DoubleToInt64Bits(next));
    }

    private void SetState(TrackingConnectionState state, string message)
    {
        Volatile.Write(ref _connectionState, (int)state);
        Volatile.Write(ref _statusMessage, message);
    }

    private void ResetTelemetry()
    {
        Volatile.Write(ref _cameraFpsBits, 0L);
        Volatile.Write(ref _inferenceFpsBits, 0L);
        Volatile.Write(ref _inferenceMsBits, 0L);
        Volatile.Write(ref _activeModeLabel, string.Empty);
        Volatile.Write(ref _isFaceLocked, 0);
    }
}
