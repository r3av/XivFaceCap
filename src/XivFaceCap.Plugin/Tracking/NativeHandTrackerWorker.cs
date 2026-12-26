using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Tracking;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Decoupled, safe C# background worker running MediaPipe Holistic Pose Landmarker
/// (pose_detector 224x224, pose_landmarks 256x256, hand_roi_refinement 256x256) with
/// Pose-guided anatomical L/R Hand Landmarker (224x224) and automatic Palm Detector
/// (192x192) fallback without blocking the 60 FPS face loop.
/// </summary>
public sealed class NativeHandTrackerWorker : IDisposable
{
    private const string DefaultDetectorInputName = "input_1";
    private const string DefaultDetectorBoxesOutputName = "Identity";
    private const string DefaultDetectorScoresOutputName = "Identity_1";

    private const string DefaultLandmarksInputName = "input_1";
    private const string DefaultLandmarksImageOutputName = "Identity";
    private const string DefaultLandmarksPresenceOutputName = "Identity_1";
    private const string DefaultLandmarksHandednessOutputName = "Identity_2";
    private const string DefaultLandmarksWorldOutputName = "Identity_3";

    private const double TargetFrameIntervalSeconds = 1.0 / 30.0;
    private const int RedetectIntervalFrames = 5;
    private const float DetectionScoreThreshold = 0.5f;
    private const float HandPresenceThreshold = 0.5f;
    private const float PoseDetectionScoreThreshold = 0.5f;
    private const float PosePresenceThreshold = 0.5f;
    private const int LostFramesBeforeDrop = 2;
    private const int PoseLostFramesBeforeRedetect = 3;
    private const int HolisticRetryCooldownSeconds = 15;
    private const double TelemetryEmaAlpha = 0.15;

    private readonly ModelAssetManager _modelAssetManager;
    private readonly string? _pluginDirectory;
    private readonly object _lifecycleLock = new();
    private readonly ManualResetEventSlim _wakeEvent = new(false);

    private CancellationTokenSource? _workerCts;
    private CancellationTokenSource? _sessionCts;
    private CancellationTokenSource? _holisticSessionCts;
    private Task? _workerTask;

    // Single-slot non-blocking frame handoff from the 60 FPS face thread.
    private int _frameBusy;
    private int _hasPendingFrame;
    private byte[]? _pendingFrameBgra32;
    private int _pendingWidth;
    private int _pendingHeight;
    private FaceAnchorMetadata _pendingFaceAnchor;
    private long _lastSubmitTick;

    // Options & state (atomic reads/writes).
    private int _enabled;
    private int _enableHolisticPose = 1;
    private int _intraOpThreads = 2;
    private int _disposed;
    private HandTrackingSnapshot? _latestSnapshot;

    // Telemetry state
    private long _handInferenceFpsBits;
    private long _handInferenceMsBits;
    private int _trackedHandCount;
    private int _isLeftHandTracked;
    private int _isRightHandTracked;
    private int _isPoseTracked;
    private int _isHolisticActive;
    private string _statusMessage = "Disabled";
    private string _lastError = string.Empty;
    private string _holisticStatusMessage = "Idle";
    private string _holisticLastError = string.Empty;

    public NativeHandTrackerWorker(ModelAssetManager modelAssetManager, string? pluginDirectory = null)
    {
        _modelAssetManager = modelAssetManager ?? throw new ArgumentNullException(nameof(modelAssetManager));
        _pluginDirectory = pluginDirectory;
    }

    public bool IsEnabled => Volatile.Read(ref _enabled) != 0;

    public bool IsHolisticPoseEnabled => Volatile.Read(ref _enableHolisticPose) != 0;

    public HandTrackingSnapshot? LatestSnapshot => Volatile.Read(ref _latestSnapshot);

    public double HandInferenceFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _handInferenceFpsBits));

    public double HandInferenceMs => BitConverter.Int64BitsToDouble(Volatile.Read(ref _handInferenceMsBits));

    public int TrackedHandCount => Volatile.Read(ref _trackedHandCount);

    public bool IsLeftHandTracked => Volatile.Read(ref _isLeftHandTracked) != 0;

    public bool IsRightHandTracked => Volatile.Read(ref _isRightHandTracked) != 0;

    public bool IsPoseTracked => Volatile.Read(ref _isPoseTracked) != 0;

    public bool IsHolisticActive => Volatile.Read(ref _isHolisticActive) != 0;

    public string StatusMessage => Volatile.Read(ref _statusMessage);

    public string LastError => Volatile.Read(ref _lastError);

    public string HolisticStatusMessage => Volatile.Read(ref _holisticStatusMessage);

    public string HolisticLastError => Volatile.Read(ref _holisticLastError);

    public ModelDownloadProgress DownloadProgress => _modelAssetManager.HandProgress;

    public ModelDownloadProgress HolisticDownloadProgress => _modelAssetManager.HolisticProgress;

    public void Configure(int intraOpThreads)
    {
        Volatile.Write(ref _intraOpThreads, Math.Clamp(intraOpThreads, 1, 2));
    }

    public void SetHolisticPoseEnabled(bool enabled)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        bool wasEnabled = Volatile.Read(ref _enableHolisticPose) != 0;
        Volatile.Write(ref _enableHolisticPose, enabled ? 1 : 0);

        if (!enabled && wasEnabled)
        {
            CancelQuietly(_holisticSessionCts);
            Volatile.Write(ref _isPoseTracked, 0);
            Volatile.Write(ref _isHolisticActive, 0);
            Volatile.Write(ref _holisticStatusMessage, "Disabled");
            Volatile.Write(ref _holisticLastError, string.Empty);
        }
        else if (enabled && !wasEnabled)
        {
            Volatile.Write(ref _holisticLastError, string.Empty);
            Volatile.Write(ref _holisticStatusMessage, "Pending");
        }

        _wakeEvent.Set();
    }

    public void SetEnabled(bool enabled)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        lock (_lifecycleLock)
        {
            if (Volatile.Read(ref _disposed) != 0)
            {
                return;
            }

            bool wasEnabled = Volatile.Read(ref _enabled) != 0;
            Volatile.Write(ref _enabled, enabled ? 1 : 0);

            if (enabled)
            {
                Volatile.Write(ref _lastError, string.Empty);
                EnsureWorkerStartedLocked();
                _wakeEvent.Set();
            }
            else if (wasEnabled)
            {
                _holisticSessionCts?.Cancel();
                _sessionCts?.Cancel();
                ClearPublishedState();
                Volatile.Write(ref _statusMessage, "Disabled");
                _wakeEvent.Set();
            }
        }
    }

    /// <summary>
    /// Opportunistically copies the latest BGRA32 camera frame into the single-slot worker buffer.
    /// Returns immediately without blocking if hand tracking is disabled, busy, or inside the 30 FPS rate limit.
    /// </summary>
    public void TrySubmitFrame(
        ReadOnlySpan<byte> bgra32,
        int width,
        int height,
        in FaceAnchorMetadata faceAnchor)
    {
        if (Volatile.Read(ref _disposed) != 0
            || Volatile.Read(ref _enabled) == 0
            || width <= 0
            || height <= 0)
        {
            return;
        }

        int requiredBytes = width * height * 4;
        if (bgra32.Length < requiredBytes)
        {
            return;
        }

        long nowTick = Stopwatch.GetTimestamp();
        long prevTick = Volatile.Read(ref _lastSubmitTick);
        if (prevTick > 0)
        {
            double elapsed = (nowTick - prevTick) / (double)Stopwatch.Frequency;
            if (elapsed < TargetFrameIntervalSeconds)
            {
                return;
            }
        }

        if (Interlocked.CompareExchange(ref _frameBusy, 1, 0) != 0)
        {
            return;
        }

        try
        {
            if (_pendingFrameBgra32 is null || _pendingFrameBgra32.Length < requiredBytes)
            {
                _pendingFrameBgra32 = new byte[requiredBytes];
            }

            bgra32[..requiredBytes].CopyTo(_pendingFrameBgra32);
            _pendingWidth = width;
            _pendingHeight = height;
            _pendingFaceAnchor = faceAnchor;
            Volatile.Write(ref _lastSubmitTick, nowTick);
            Volatile.Write(ref _hasPendingFrame, 1);
            _wakeEvent.Set();
        }
        catch
        {
            Volatile.Write(ref _hasPendingFrame, 0);
            Interlocked.Exchange(ref _frameBusy, 0);
        }
    }

    public void Stop()
    {
        Task? worker;
        CancellationTokenSource? cts;
        CancellationTokenSource? sessionCts;
        CancellationTokenSource? holisticCts;

        lock (_lifecycleLock)
        {
            Volatile.Write(ref _enabled, 0);
            worker = _workerTask;
            cts = _workerCts;
            sessionCts = _sessionCts;
            holisticCts = _holisticSessionCts;
            _workerTask = null;
            _workerCts = null;
            _sessionCts = null;
            _holisticSessionCts = null;
        }

        CancelQuietly(holisticCts);
        CancelQuietly(sessionCts);
        CancelQuietly(cts);
        _wakeEvent.Set();

        if (worker is not null)
        {
            try
            {
                worker.Wait(TimeSpan.FromSeconds(5));
            }
            catch
            {
                // Avoid stalling plugin shutdown if ORT or HTTP teardown times out.
            }
        }

        holisticCts?.Dispose();
        sessionCts?.Dispose();
        cts?.Dispose();
        ClearPublishedState();
        Volatile.Write(ref _statusMessage, "Disabled");
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        Stop();
        _wakeEvent.Dispose();
    }

    private void EnsureWorkerStartedLocked()
    {
        if (_workerTask is not null && !_workerTask.IsCompleted)
        {
            return;
        }

        _workerCts?.Dispose();
        _workerCts = new CancellationTokenSource();
        CancellationToken ct = _workerCts.Token;

        Volatile.Write(ref _statusMessage, "Starting hand tracker...");
        _workerTask = Task.Factory.StartNew(
            () => RunWorkerLoop(ct),
            ct,
            TaskCreationOptions.LongRunning,
            TaskScheduler.Default);
    }

    private void RunWorkerLoop(CancellationToken workerCt)
    {
        InferenceSession? detectorSession = null;
        InferenceSession? landmarksSession = null;
        HandSessionBuffers? buffers = null;

        InferenceSession? poseDetectorSession = null;
        InferenceSession? poseLandmarksSession = null;
        InferenceSession? handRecropSession = null;
        HolisticSessionBuffers? holisticBuffers = null;
        long nextHolisticRetryUtcTicks = 0L;

        // Palm-detector fallback tracking state
        var slotActive = new bool[MediaPipeHandMath.MaxTrackedHands];
        var slotRois = new HandRoi[MediaPipeHandMath.MaxTrackedHands];
        var slotLostFrames = new int[MediaPipeHandMath.MaxTrackedHands];
        var slotHasPalmMetrics = new bool[MediaPipeHandMath.MaxTrackedHands];
        var slotPalmCenters = new Vector2[MediaPipeHandMath.MaxTrackedHands];
        var slotBaselineSpans = new float[MediaPipeHandMath.MaxTrackedHands];
        var slotImageLandmarks = new[]
        {
            new Vector3[MediaPipeHandMath.HandLandmarkCount],
            new Vector3[MediaPipeHandMath.HandLandmarkCount],
        };
        var slotEvaluatedValid = new bool[MediaPipeHandMath.MaxTrackedHands];
        var slotPresences = new float[MediaPipeHandMath.MaxTrackedHands];
        var slotCandidatesBySlot = new HandSlotCandidate?[MediaPipeHandMath.MaxTrackedHands];
        var palmDetections = new PalmDetection[4];
        var worldLandmarks = new Vector3[MediaPipeHandMath.HandLandmarkCount];
        var slotCandidates = new List<HandSlotCandidate>(MediaPipeHandMath.MaxTrackedHands);
        int frameCounter = 0;

        // Holistic pose & pose-guided hand tracking state
        bool poseActive = false;
        PoseRoi poseRoi = default;
        int poseLostFrames = 0;
        bool hasPrevAux = false;
        Vector2 prevAuxCenter = Vector2.Zero;
        Vector2 prevAuxScale = Vector2.Zero;
        var poseDetections = new PoseDetection[2];
        var poseImageLandmarks = new PoseImageLandmark[MediaPipePoseMath.PoseLandmarkCount];
        var poseWorldLandmarks = new PoseLandmark3D[MediaPipePoseMath.PoseLandmarkCount];

        var holisticHandActive = new bool[MediaPipeHandMath.MaxTrackedHands];
        var holisticHandRois = new HandRoi[MediaPipeHandMath.MaxTrackedHands];
        var holisticHandLostFrames = new int[MediaPipeHandMath.MaxTrackedHands];
        var holisticHandPresences = new float[MediaPipeHandMath.MaxTrackedHands];
        var holisticHandFrames = new SingleHandFrame?[MediaPipeHandMath.MaxTrackedHands];
        var holisticHandImageLandmarks = new[]
        {
            new Vector3[MediaPipeHandMath.HandLandmarkCount],
            new Vector3[MediaPipeHandMath.HandLandmarkCount],
        };

        void ResetHolisticState()
        {
            poseActive = false;
            poseLostFrames = 0;
            hasPrevAux = false;
            Array.Clear(holisticHandActive);
            Array.Clear(holisticHandLostFrames);
            Array.Clear(holisticHandPresences);
            Array.Clear(holisticHandFrames);
            Volatile.Write(ref _isPoseTracked, 0);
        }

        long prevInferTick = 0;
        double stopwatchFreq = Stopwatch.Frequency;

        try
        {
            while (!workerCt.IsCancellationRequested)
            {
                if (Volatile.Read(ref _enabled) == 0)
                {
                    DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref holisticBuffers);
                    DisposeSessions(ref detectorSession, ref landmarksSession);
                    ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);
                    ResetHolisticState();
                    frameCounter = 0;
                    prevInferTick = 0;
                    nextHolisticRetryUtcTicks = 0L;
                    ClearPublishedState();
                    _wakeEvent.Wait(workerCt);
                    _wakeEvent.Reset();
                    continue;
                }

                if (detectorSession is null || landmarksSession is null)
                {
                    if (!TryLoadSessions(workerCt, out detectorSession, out landmarksSession, out buffers))
                    {
                        DisposeSessions(ref detectorSession, ref landmarksSession);
                        if (workerCt.IsCancellationRequested || Volatile.Read(ref _enabled) == 0)
                        {
                            continue;
                        }

                        _wakeEvent.Reset();
                        _wakeEvent.Wait(TimeSpan.FromSeconds(3), workerCt);
                        continue;
                    }

                    ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);
                    frameCounter = 0;
                    prevInferTick = 0;
                }

                // Manage optional Holistic Pose sessions with graceful fallback to Palm Detector.
                bool wantHolistic = Volatile.Read(ref _enableHolisticPose) != 0;
                if (!wantHolistic)
                {
                    if (poseDetectorSession is not null || poseLandmarksSession is not null || handRecropSession is not null)
                    {
                        DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref holisticBuffers);
                        ResetHolisticState();
                    }

                    Volatile.Write(ref _isHolisticActive, 0);
                }
                else if (poseDetectorSession is null || poseLandmarksSession is null || handRecropSession is null || holisticBuffers is null)
                {
                    long nowUtc = DateTime.UtcNow.Ticks;
                    if (nowUtc >= nextHolisticRetryUtcTicks)
                    {
                        if (TryLoadHolisticSessions(workerCt, out poseDetectorSession, out poseLandmarksSession, out handRecropSession, out holisticBuffers))
                        {
                            ResetHolisticState();
                            Volatile.Write(ref _isHolisticActive, 1);
                            Volatile.Write(ref _holisticStatusMessage, "Holistic ready");
                            nextHolisticRetryUtcTicks = 0L;
                        }
                        else
                        {
                            DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref holisticBuffers);
                            Volatile.Write(ref _isHolisticActive, 0);
                            nextHolisticRetryUtcTicks = nowUtc + TimeSpan.FromSeconds(HolisticRetryCooldownSeconds).Ticks;
                        }
                    }
                }

                if (Volatile.Read(ref _hasPendingFrame) == 0)
                {
                    _wakeEvent.Reset();
                    if (Volatile.Read(ref _hasPendingFrame) == 0 && Volatile.Read(ref _enabled) != 0)
                    {
                        _wakeEvent.Wait(TimeSpan.FromMilliseconds(250), workerCt);
                    }

                    continue;
                }

                byte[]? frameBytes = _pendingFrameBgra32;
                int width = _pendingWidth;
                int height = _pendingHeight;
                FaceAnchorMetadata faceAnchor = _pendingFaceAnchor;

                try
                {
                    if (frameBytes is null
                        || width <= 0
                        || height <= 0
                        || detectorSession is null
                        || landmarksSession is null
                        || buffers is null)
                    {
                        continue;
                    }

                    long inferStart = Stopwatch.GetTimestamp();
                    bool holisticReady = wantHolistic
                        && poseDetectorSession is not null
                        && poseLandmarksSession is not null
                        && handRecropSession is not null
                        && holisticBuffers is not null;

                    if (holisticReady)
                    {
                        ProcessHolisticAndHandFrame(
                            frameBytes,
                            width,
                            height,
                            in faceAnchor,
                            poseDetectorSession!,
                            poseLandmarksSession!,
                            handRecropSession!,
                            holisticBuffers!,
                            detectorSession,
                            landmarksSession,
                            buffers,
                            ref poseActive,
                            ref poseRoi,
                            ref poseLostFrames,
                            ref hasPrevAux,
                            ref prevAuxCenter,
                            ref prevAuxScale,
                            poseDetections,
                            poseImageLandmarks,
                            poseWorldLandmarks,
                            holisticHandActive,
                            holisticHandRois,
                            holisticHandLostFrames,
                            holisticHandPresences,
                            holisticHandFrames,
                            holisticHandImageLandmarks,
                            slotActive,
                            slotRois,
                            slotLostFrames,
                            slotHasPalmMetrics,
                            slotPalmCenters,
                            slotBaselineSpans,
                            slotImageLandmarks,
                            slotEvaluatedValid,
                            slotPresences,
                            slotCandidatesBySlot,
                            palmDetections,
                            worldLandmarks,
                            slotCandidates,
                            ref frameCounter);
                    }
                    else
                    {
                        Volatile.Write(ref _isPoseTracked, 0);
                        ProcessPalmFallbackFrame(
                            frameBytes,
                            width,
                            height,
                            in faceAnchor,
                            poseFrame: null,
                            detectorSession,
                            landmarksSession,
                            buffers,
                            slotActive,
                            slotRois,
                            slotLostFrames,
                            slotHasPalmMetrics,
                            slotPalmCenters,
                            slotBaselineSpans,
                            slotImageLandmarks,
                            slotEvaluatedValid,
                            slotPresences,
                            slotCandidatesBySlot,
                            palmDetections,
                            worldLandmarks,
                            slotCandidates,
                            ref frameCounter);
                    }

                    long inferEnd = Stopwatch.GetTimestamp();

                    double inferMs = (inferEnd - inferStart) * 1000.0 / stopwatchFreq;
                    UpdateEma(ref _handInferenceMsBits, inferMs);
                    if (prevInferTick > 0)
                    {
                        double dt = (inferEnd - prevInferTick) / stopwatchFreq;
                        if (dt > 1e-5 && dt < 5.0)
                        {
                            UpdateEma(ref _handInferenceFpsBits, 1.0 / dt);
                        }
                    }

                    prevInferTick = inferEnd;
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    Volatile.Write(ref _lastError, $"Hand inference error: {ex.Message}");
                    Volatile.Write(ref _statusMessage, "Hand inference error");
                    ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);
                    ResetHolisticState();
                }
                finally
                {
                    Volatile.Write(ref _hasPendingFrame, 0);
                    Interlocked.Exchange(ref _frameBusy, 0);
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Clean shutdown.
        }
        finally
        {
            Volatile.Write(ref _hasPendingFrame, 0);
            Interlocked.Exchange(ref _frameBusy, 0);
            DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref holisticBuffers);
            DisposeSessions(ref detectorSession, ref landmarksSession);
            ClearPublishedState();
        }
    }

    private bool TryLoadSessions(
        CancellationToken workerCt,
        out InferenceSession? detectorSession,
        out InferenceSession? landmarksSession,
        out HandSessionBuffers? buffers)
    {
        detectorSession = null;
        landmarksSession = null;
        buffers = null;

        if (!OperatingSystem.IsWindows())
        {
            Volatile.Write(ref _lastError, "Native hand tracking is only supported on Windows.");
            Volatile.Write(ref _statusMessage, "Windows required");
            return false;
        }

        CancellationTokenSource? sessionCts;
        lock (_lifecycleLock)
        {
            if (Volatile.Read(ref _enabled) == 0 || workerCt.IsCancellationRequested)
            {
                return false;
            }

            _sessionCts?.Dispose();
            _sessionCts = CancellationTokenSource.CreateLinkedTokenSource(workerCt);
            sessionCts = _sessionCts;
        }

        try
        {
            Volatile.Write(ref _statusMessage, "Preparing ONNX hand models...");
            ResolvedHandModelPaths paths = _modelAssetManager
                .EnsureHandModelsReadyAsync(cancellationToken: sessionCts.Token)
                .GetAwaiter()
                .GetResult();
            sessionCts.Token.ThrowIfCancellationRequested();

            OnnxNativeLoader.EnsureRegistered(_pluginDirectory);

            Volatile.Write(ref _statusMessage, "Loading hand ONNX sessions...");
            int threads = Math.Clamp(Volatile.Read(ref _intraOpThreads), 1, 2);
            using var opts = CreateSessionOptions(threads);

            detectorSession = new InferenceSession(paths.HandDetectorPath, opts);
            landmarksSession = new InferenceSession(paths.HandLandmarksPath, opts);
            buffers = HandSessionBuffers.Create(detectorSession, landmarksSession);

            Volatile.Write(ref _lastError, string.Empty);
            Volatile.Write(ref _statusMessage, "Searching for hands...");
            return true;
        }
        catch (OperationCanceledException)
        {
            DisposeSessions(ref detectorSession, ref landmarksSession);
            return false;
        }
        catch (Exception ex)
        {
            DisposeSessions(ref detectorSession, ref landmarksSession);
            Volatile.Write(ref _lastError, ex.Message);
            Volatile.Write(ref _statusMessage, "Hand model load failed");
            return false;
        }
    }

    private bool TryLoadHolisticSessions(
        CancellationToken workerCt,
        out InferenceSession? poseDetectorSession,
        out InferenceSession? poseLandmarksSession,
        out InferenceSession? handRecropSession,
        out HolisticSessionBuffers? buffers)
    {
        poseDetectorSession = null;
        poseLandmarksSession = null;
        handRecropSession = null;
        buffers = null;

        if (!OperatingSystem.IsWindows())
        {
            Volatile.Write(ref _holisticLastError, "Native holistic tracking is only supported on Windows.");
            Volatile.Write(ref _holisticStatusMessage, "Windows required");
            return false;
        }

        CancellationTokenSource? holisticCts;
        lock (_lifecycleLock)
        {
            if (Volatile.Read(ref _enabled) == 0 || Volatile.Read(ref _enableHolisticPose) == 0 || workerCt.IsCancellationRequested)
            {
                return false;
            }

            _holisticSessionCts?.Dispose();
            _holisticSessionCts = CancellationTokenSource.CreateLinkedTokenSource(workerCt);
            holisticCts = _holisticSessionCts;
        }

        try
        {
            Volatile.Write(ref _holisticStatusMessage, "Preparing holistic pose models...");
            ResolvedHolisticModelPaths paths = _modelAssetManager
                .EnsureHolisticModelsReadyAsync(cancellationToken: holisticCts.Token)
                .GetAwaiter()
                .GetResult();
            holisticCts.Token.ThrowIfCancellationRequested();

            OnnxNativeLoader.EnsureRegistered(_pluginDirectory);

            Volatile.Write(ref _holisticStatusMessage, "Loading holistic ONNX sessions...");
            int threads = Math.Clamp(Volatile.Read(ref _intraOpThreads), 1, 2);
            using var opts = CreateSessionOptions(threads);

            poseDetectorSession = new InferenceSession(paths.PoseDetectorPath, opts);
            poseLandmarksSession = new InferenceSession(paths.PoseLandmarksPath, opts);
            handRecropSession = new InferenceSession(paths.HandRoiRefinementPath, opts);
            buffers = HolisticSessionBuffers.Create(poseDetectorSession, poseLandmarksSession, handRecropSession);

            Volatile.Write(ref _holisticLastError, string.Empty);
            Volatile.Write(ref _holisticStatusMessage, "Searching for pose...");
            return true;
        }
        catch (OperationCanceledException)
        {
            DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref buffers);
            return false;
        }
        catch (Exception ex)
        {
            DisposeHolisticSessions(ref poseDetectorSession, ref poseLandmarksSession, ref handRecropSession, ref buffers);
            Volatile.Write(ref _holisticLastError, ex.Message);
            Volatile.Write(ref _holisticStatusMessage, "Fallback: Palm detector");
            return false;
        }
    }

    private void ProcessHolisticAndHandFrame(
        byte[] bgra32,
        int width,
        int height,
        in FaceAnchorMetadata faceAnchor,
        InferenceSession poseDetectorSession,
        InferenceSession poseLandmarksSession,
        InferenceSession handRecropSession,
        HolisticSessionBuffers holisticBuffers,
        InferenceSession handDetectorSession,
        InferenceSession handLandmarksSession,
        HandSessionBuffers handBuffers,
        ref bool poseActive,
        ref PoseRoi poseRoi,
        ref int poseLostFrames,
        ref bool hasPrevAux,
        ref Vector2 prevAuxCenter,
        ref Vector2 prevAuxScale,
        PoseDetection[] poseDetections,
        PoseImageLandmark[] poseImageLandmarks,
        PoseLandmark3D[] poseWorldLandmarks,
        bool[] holisticHandActive,
        HandRoi[] holisticHandRois,
        int[] holisticHandLostFrames,
        float[] holisticHandPresences,
        SingleHandFrame?[] holisticHandFrames,
        Vector3[][] holisticHandImageLandmarks,
        bool[] slotActive,
        HandRoi[] slotRois,
        int[] slotLostFrames,
        bool[] slotHasPalmMetrics,
        Vector2[] slotPalmCenters,
        float[] slotBaselineSpans,
        Vector3[][] slotImageLandmarks,
        bool[] slotEvaluatedValid,
        float[] slotPresences,
        HandSlotCandidate?[] slotCandidatesBySlot,
        PalmDetection[] palmDetections,
        Vector3[] worldLandmarks,
        List<HandSlotCandidate> candidates,
        ref int frameCounter)
    {
        int stride = width * 4;

        // 1. Run Pose Detector only when no pose lock is held.
        if (!poseActive)
        {
            MediaPipePoseMath.SamplePoseDetectorRgb(
                bgra32,
                width,
                height,
                stride,
                holisticBuffers.PoseDetectorInputBuf,
                out LetterboxTransform letterbox);

            using var detResults = poseDetectorSession.Run(holisticBuffers.PoseDetectorInputs);
            ReadOnlySpan<float> boxes = GetFloatSpan(detResults, holisticBuffers.PoseDetectorBoxesName, 0);
            ReadOnlySpan<float> scores = GetFloatSpan(detResults, holisticBuffers.PoseDetectorScoresName, 1);

            int detCount = MediaPipePoseMath.DecodePoseDetections(
                boxes,
                scores,
                in letterbox,
                poseDetections,
                PoseDetectionScoreThreshold);
            if (detCount > 0)
            {
                poseRoi = MediaPipePoseMath.ComputeRoiFromPoseDetection(in poseDetections[0]);
                poseActive = true;
                poseLostFrames = 0;
                hasPrevAux = false;
            }
        }

        // 2. Run Pose Landmarker on the active ROI.
        PoseTrackingFrame? poseFrame = null;
        if (poseActive)
        {
            MediaPipePoseMath.SamplePoseCropRgb(
                bgra32,
                width,
                height,
                stride,
                in poseRoi,
                holisticBuffers.PoseLandmarksInputBuf);

            using var poseResults = poseLandmarksSession.Run(holisticBuffers.PoseLandmarksInputs);
            ReadOnlySpan<float> rawLm = GetFloatSpan(poseResults, holisticBuffers.PoseLandmarksImageName, 0);
            ReadOnlySpan<float> rawPresence = GetFloatSpan(poseResults, holisticBuffers.PoseLandmarksPresenceName, 1);
            ReadOnlySpan<float> rawHeatmap = GetFloatSpan(poseResults, holisticBuffers.PoseLandmarksHeatmapName, 3);
            ReadOnlySpan<float> rawWorld = GetFloatSpan(poseResults, holisticBuffers.PoseLandmarksWorldName, 4);

            float posePresence = rawPresence.Length > 0 ? MediaPipePoseMath.DecodePosePresence(rawPresence[0]) : 0f;
            if (posePresence >= PosePresenceThreshold
                && rawLm.Length >= MediaPipePoseMath.PoseTotalLandmarkCount * 5
                && rawWorld.Length >= MediaPipePoseMath.PoseLandmarkCount * 3)
            {
                poseLostFrames = 0;
                MediaPipePoseMath.DecodeAndUnprojectPoseLandmarks(
                    rawLm,
                    rawHeatmap,
                    in poseRoi,
                    poseImageLandmarks,
                    out Vector2 auxCenter,
                    out Vector2 auxScale);
                MediaPipePoseMath.UnprojectPoseWorldLandmarks(
                    rawWorld,
                    poseImageLandmarks,
                    in poseRoi,
                    poseWorldLandmarks);

                // Smooth auxiliary ROI points to suppress crop jitter while snapping on fast moves.
                if (hasPrevAux && poseRoi.Width > 1f)
                {
                    float deltaCenter = Vector2.Distance(auxCenter, prevAuxCenter);
                    float alpha = deltaCenter > (0.12f * poseRoi.Width) ? 1.0f : 0.5f;
                    auxCenter = Vector2.Lerp(prevAuxCenter, auxCenter, alpha);
                    auxScale = Vector2.Lerp(prevAuxScale, auxScale, alpha);
                }

                prevAuxCenter = auxCenter;
                prevAuxScale = auxScale;
                hasPrevAux = true;
                poseRoi = MediaPipePoseMath.ComputeRoiFromAuxiliaryLandmarks(auxCenter, auxScale);

                PoseTrackingFrame.TryCreate(poseWorldLandmarks, posePresence, out poseFrame);
            }
            else
            {
                poseLostFrames++;
                if (poseLostFrames >= PoseLostFramesBeforeRedetect)
                {
                    poseActive = false;
                    hasPrevAux = false;
                }
            }
        }

        // 3. Automatic Palm-Detector fallback if pose is out of view / lost.
        if (poseFrame is null)
        {
            Volatile.Write(ref _isPoseTracked, 0);
            Volatile.Write(ref _holisticStatusMessage, "Searching for pose (Palm fallback)");
            Array.Clear(holisticHandActive);
            Array.Clear(holisticHandLostFrames);
            ProcessPalmFallbackFrame(
                bgra32,
                width,
                height,
                in faceAnchor,
                poseFrame: null,
                handDetectorSession,
                handLandmarksSession,
                handBuffers,
                slotActive,
                slotRois,
                slotLostFrames,
                slotHasPalmMetrics,
                slotPalmCenters,
                slotBaselineSpans,
                slotImageLandmarks,
                slotEvaluatedValid,
                slotPresences,
                slotCandidatesBySlot,
                palmDetections,
                worldLandmarks,
                candidates,
                ref frameCounter);
            return;
        }

        // Clear stale palm slots when Pose takes over cleanly.
        ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);

        // 4. Pose-guided anatomical Left/Right hand tracking with recrop refinement.
        Volatile.Write(ref _isPoseTracked, 1);
        Array.Clear(holisticHandFrames);
        Array.Clear(holisticHandPresences);

        float focalLength = faceAnchor.IsValid && float.IsFinite(faceAnchor.FocalLengthPixels) && faceAnchor.FocalLengthPixels > 1f
            ? faceAnchor.FocalLengthPixels
            : MathF.Max(width, height);

        for (int side = 0; side < MediaPipeHandMath.MaxTrackedHands; side++)
        {
            bool isLeft = side == 0;
            if (!MediaPipePoseMath.TryComputeHandRoiFromPose(poseImageLandmarks, isLeft, width, height, out HandRoi coarseRoi))
            {
                holisticHandLostFrames[side]++;
                if (holisticHandLostFrames[side] >= LostFramesBeforeDrop)
                {
                    holisticHandActive[side] = false;
                }

                continue;
            }

            HandRoi candidateRoi = coarseRoi;
            MediaPipePoseMath.SampleHandRecropRgb(bgra32, width, height, stride, in coarseRoi, holisticBuffers.HandRecropInputBuf);
            using (var recropResults = handRecropSession.Run(holisticBuffers.HandRecropInputs))
            {
                ReadOnlySpan<float> rawRecrop = GetFloatSpan(recropResults, holisticBuffers.HandRecropOutputName, 0);
                if (MediaPipePoseMath.TryDecodeRefinedHandRoi(rawRecrop, in coarseRoi, out HandRoi refined))
                {
                    candidateRoi = refined;
                }
            }

            HandRoi activeRoi = holisticHandActive[side]
                && MediaPipePoseMath.ShouldKeepPreviousHandRoi(holisticHandRois[side], holisticHandImageLandmarks[side], in candidateRoi)
                ? holisticHandRois[side]
                : candidateRoi;

            MediaPipeHandMath.SampleHandCropRgb(bgra32, width, height, stride, in activeRoi, handBuffers.LandmarksInputBuf);
            using var lmResults = handLandmarksSession.Run(handBuffers.LandmarksInputs);
            ReadOnlySpan<float> rawImage = GetFloatSpan(lmResults, handBuffers.LandmarksImageName, 0);
            ReadOnlySpan<float> rawPresence = GetFloatSpan(lmResults, handBuffers.LandmarksPresenceName, 1);
            ReadOnlySpan<float> rawWorld = GetFloatSpan(lmResults, handBuffers.LandmarksWorldName, 3);

            float presence = rawPresence.Length > 0 ? MediaPipeHandMath.DecodeHandPresence(rawPresence[0]) : 0f;
            if (presence < HandPresenceThreshold
                || rawImage.Length < MediaPipeHandMath.HandLandmarkCount * 3
                || rawWorld.Length < MediaPipeHandMath.HandLandmarkCount * 3)
            {
                holisticHandLostFrames[side]++;
                if (holisticHandLostFrames[side] >= LostFramesBeforeDrop)
                {
                    holisticHandActive[side] = false;
                }

                continue;
            }

            holisticHandLostFrames[side] = 0;
            Vector3[] imgLm = holisticHandImageLandmarks[side];
            MediaPipeHandMath.UnprojectHandLandmarks(rawImage, in activeRoi, imgLm);
            MediaPipeHandMath.UnprojectWorldLandmarks(rawWorld, in activeRoi, worldLandmarks);
            holisticHandRois[side] = MediaPipeHandMath.ComputeRoiFromHandLandmarks(imgLm);
            holisticHandActive[side] = true;

            float depthMeters = MediaPipeHandMath.EstimateHandDepthMeters(imgLm, worldLandmarks, focalLength);
            Vector2 wristNorm = new(imgLm[0].X / width, imgLm[0].Y / height);
            if (SingleHandFrame.TryCreate(worldLandmarks, wristNorm, depthMeters, presence, out SingleHandFrame? handFrame)
                && handFrame is not null)
            {
                holisticHandFrames[side] = handFrame;
                holisticHandPresences[side] = presence;
            }
        }

        // Clasped-hands duplicate guard: keep whichever side's Pose wrist is closer if both crops lock onto one hand.
        if (holisticHandFrames[0] is not null && holisticHandFrames[1] is not null)
        {
            if (MediaPipeHandMath.AreLandmarksDuplicateHand(
                holisticHandImageLandmarks[0],
                holisticHandImageLandmarks[1],
                sameHandedness: true))
            {
                PoseImageLandmark poseLeftWrist = poseImageLandmarks[MediaPipePoseMath.LeftWrist];
                PoseImageLandmark poseRightWrist = poseImageLandmarks[MediaPipePoseMath.RightWrist];
                float distLeft = Vector2.Distance(
                    new Vector2(holisticHandImageLandmarks[0][0].X, holisticHandImageLandmarks[0][0].Y),
                    new Vector2(poseLeftWrist.X, poseLeftWrist.Y));
                float distRight = Vector2.Distance(
                    new Vector2(holisticHandImageLandmarks[1][0].X, holisticHandImageLandmarks[1][0].Y),
                    new Vector2(poseRightWrist.X, poseRightWrist.Y));

                int drop = MathF.Abs(distLeft - distRight) > 1e-2f
                    ? (distLeft <= distRight ? 1 : 0)
                    : (holisticHandPresences[1] > holisticHandPresences[0] ? 0 : 1);

                holisticHandFrames[drop] = null;
                holisticHandActive[drop] = false;
                holisticHandLostFrames[drop] = 0;
            }
        }

        SingleHandFrame? left = holisticHandFrames[0];
        SingleHandFrame? right = holisticHandFrames[1];
        int count = (left is not null ? 1 : 0) + (right is not null ? 1 : 0);

        Volatile.Write(ref _trackedHandCount, count);
        Volatile.Write(ref _isLeftHandTracked, left is not null ? 1 : 0);
        Volatile.Write(ref _isRightHandTracked, right is not null ? 1 : 0);

        var snapshot = new HandTrackingSnapshot(
            LeftHand: left,
            RightHand: right,
            VmcLeftHand: null,
            VmcRightHand: null,
            FaceAnchor: faceAnchor,
            TimestampUtcTicks: DateTime.UtcNow.Ticks,
            Pose: poseFrame);
        Volatile.Write(ref _latestSnapshot, snapshot);

        string handLabel = count == 2 ? "L+R" : (left is not null ? "L" : (right is not null ? "R" : "only"));
        string status = count > 0 ? $"Holistic: Pose + {handLabel}" : "Holistic: Pose only";
        Volatile.Write(ref _statusMessage, status);
        Volatile.Write(ref _holisticStatusMessage, status);
    }

    private void ProcessPalmFallbackFrame(
        byte[] bgra32,
        int width,
        int height,
        in FaceAnchorMetadata faceAnchor,
        PoseTrackingFrame? poseFrame,
        InferenceSession detectorSession,
        InferenceSession landmarksSession,
        HandSessionBuffers buffers,
        bool[] slotActive,
        HandRoi[] slotRois,
        int[] slotLostFrames,
        bool[] slotHasPalmMetrics,
        Vector2[] slotPalmCenters,
        float[] slotBaselineSpans,
        Vector3[][] slotImageLandmarks,
        bool[] slotEvaluatedValid,
        float[] slotPresences,
        HandSlotCandidate?[] slotCandidatesBySlot,
        PalmDetection[] palmDetections,
        Vector3[] worldLandmarks,
        List<HandSlotCandidate> candidates,
        ref int frameCounter)
    {
        int stride = width * 4;
        int activeCount = 0;
        for (int s = 0; s < MediaPipeHandMath.MaxTrackedHands; s++)
        {
            if (slotActive[s]) activeCount++;
        }

        // Run throttled palm detection when fewer than 2 hands are currently locked.
        if (activeCount < MediaPipeHandMath.MaxTrackedHands
            && (activeCount == 0 || (frameCounter % RedetectIntervalFrames) == 0))
        {
            MediaPipeHandMath.SamplePalmDetectorRgb(
                bgra32,
                width,
                height,
                stride,
                buffers.DetectorInputBuf,
                out LetterboxTransform letterbox);

            using var detResults = detectorSession.Run(buffers.DetectorInputs);
            ReadOnlySpan<float> boxes = GetFloatSpan(detResults, buffers.DetectorBoxesName, 0);
            ReadOnlySpan<float> scores = GetFloatSpan(detResults, buffers.DetectorScoresName, 1);

            int detCount = MediaPipeHandMath.DecodePalmDetections(
                boxes,
                scores,
                in letterbox,
                palmDetections,
                DetectionScoreThreshold);

            for (int d = 0; d < detCount; d++)
            {
                ref readonly PalmDetection det = ref palmDetections[d];
                HandRoi candidateRoi = MediaPipeHandMath.ComputeRoiFromPalmDetection(in det);
                bool duplicatesExisting = false;
                for (int s = 0; s < MediaPipeHandMath.MaxTrackedHands; s++)
                {
                    if (slotActive[s] && MediaPipeHandMath.IsPalmDetectionDuplicateOfSlot(
                        in det,
                        in candidateRoi,
                        in slotRois[s],
                        slotHasPalmMetrics[s],
                        slotPalmCenters[s],
                        slotBaselineSpans[s]))
                    {
                        duplicatesExisting = true;
                        break;
                    }
                }

                if (duplicatesExisting)
                {
                    continue;
                }

                for (int s = 0; s < MediaPipeHandMath.MaxTrackedHands; s++)
                {
                    if (!slotActive[s])
                    {
                        slotActive[s] = true;
                        slotRois[s] = candidateRoi;
                        slotLostFrames[s] = 0;
                        slotHasPalmMetrics[s] = true;
                        slotPalmCenters[s] = float.IsFinite(det.WristCenter.X)
                            && float.IsFinite(det.WristCenter.Y)
                            && float.IsFinite(det.MiddleMcp.X)
                            && float.IsFinite(det.MiddleMcp.Y)
                            ? 0.5f * (det.WristCenter + det.MiddleMcp)
                            : new Vector2(det.CenterX, det.CenterY);
                        slotBaselineSpans[s] = MathF.Max(det.Width, det.Height);
                        break;
                    }
                }
            }
        }

        frameCounter++;
        Array.Clear(slotEvaluatedValid);
        Array.Clear(slotPresences);
        Array.Clear(slotCandidatesBySlot);
        candidates.Clear();

        float focalLength = faceAnchor.IsValid && float.IsFinite(faceAnchor.FocalLengthPixels) && faceAnchor.FocalLengthPixels > 1f
            ? faceAnchor.FocalLengthPixels
            : MathF.Max(width, height);

        for (int s = 0; s < MediaPipeHandMath.MaxTrackedHands; s++)
        {
            if (!slotActive[s])
            {
                continue;
            }

            HandRoi roi = slotRois[s];
            MediaPipeHandMath.SampleHandCropRgb(bgra32, width, height, stride, in roi, buffers.LandmarksInputBuf);

            using var lmResults = landmarksSession.Run(buffers.LandmarksInputs);
            ReadOnlySpan<float> rawImage = GetFloatSpan(lmResults, buffers.LandmarksImageName, 0);
            ReadOnlySpan<float> rawPresence = GetFloatSpan(lmResults, buffers.LandmarksPresenceName, 1);
            ReadOnlySpan<float> rawHandedness = GetFloatSpan(lmResults, buffers.LandmarksHandednessName, 2);
            ReadOnlySpan<float> rawWorld = GetFloatSpan(lmResults, buffers.LandmarksWorldName, 3);

            float presence = rawPresence.Length > 0 ? MediaPipeHandMath.DecodeHandPresence(rawPresence[0]) : 0f;
            if (presence < HandPresenceThreshold
                || rawImage.Length < MediaPipeHandMath.HandLandmarkCount * 3
                || rawWorld.Length < MediaPipeHandMath.HandLandmarkCount * 3)
            {
                slotLostFrames[s]++;
                if (slotLostFrames[s] >= LostFramesBeforeDrop)
                {
                    slotActive[s] = false;
                    slotHasPalmMetrics[s] = false;
                }

                continue;
            }

            slotLostFrames[s] = 0;

            Vector3[] imageLandmarks = slotImageLandmarks[s];
            MediaPipeHandMath.UnprojectHandLandmarks(rawImage, in roi, imageLandmarks);
            MediaPipeHandMath.UnprojectWorldLandmarks(rawWorld, in roi, worldLandmarks);
            slotRois[s] = MediaPipeHandMath.ComputeRoiFromHandLandmarks(imageLandmarks);
            slotHasPalmMetrics[s] = MediaPipeHandMath.ComputeHandPalmMetrics(
                imageLandmarks,
                out slotPalmCenters[s],
                out slotBaselineSpans[s]);

            (bool isSubjectLeft, float handednessConf) = rawHandedness.Length > 0
                ? MediaPipeHandMath.DecodeHandedness(rawHandedness[0], inputIsMirrored: false)
                : (imageLandmarks[0].X >= width * 0.5f, 0.5f);

            float depthMeters = MediaPipeHandMath.EstimateHandDepthMeters(imageLandmarks, worldLandmarks, focalLength);
            Vector2 wristNorm = new(imageLandmarks[0].X / width, imageLandmarks[0].Y / height);

            if (SingleHandFrame.TryCreate(worldLandmarks, wristNorm, depthMeters, presence, out SingleHandFrame? handFrame)
                && handFrame is not null)
            {
                slotEvaluatedValid[s] = true;
                slotPresences[s] = presence;
                slotCandidatesBySlot[s] = new HandSlotCandidate(handFrame, isSubjectLeft, handednessConf, imageLandmarks[9].X);
            }
        }

        // Post-landmark slot deduplication matching MediaPipe HandLandmarksDeduplicationCalculator.
        if (slotEvaluatedValid[0]
            && slotEvaluatedValid[1]
            && slotCandidatesBySlot[0] is { } cand0
            && slotCandidatesBySlot[1] is { } cand1)
        {
            int keep = slotPresences[1] > slotPresences[0] ? 1 : 0;
            int other = 1 - keep;
            bool sameHandedness = cand0.IsSubjectLeft == cand1.IsSubjectLeft;
            if (MediaPipeHandMath.AreLandmarksDuplicateHand(
                slotImageLandmarks[keep],
                slotImageLandmarks[other],
                sameHandedness))
            {
                slotEvaluatedValid[other] = false;
                slotActive[other] = false;
                slotHasPalmMetrics[other] = false;
                slotLostFrames[other] = 0;
                slotCandidatesBySlot[other] = null;
            }
        }

        for (int s = 0; s < MediaPipeHandMath.MaxTrackedHands; s++)
        {
            if (slotEvaluatedValid[s] && slotCandidatesBySlot[s] is { } candidate)
            {
                candidates.Add(candidate);
            }
        }

        (SingleHandFrame? left, SingleHandFrame? right) = MediaPipeHandMath.AssignHandsToLeftRight(
            CollectionsMarshal.AsSpan(candidates));

        int count = (left is not null ? 1 : 0) + (right is not null ? 1 : 0);
        Volatile.Write(ref _trackedHandCount, count);
        Volatile.Write(ref _isLeftHandTracked, left is not null ? 1 : 0);
        Volatile.Write(ref _isRightHandTracked, right is not null ? 1 : 0);

        if (count > 0 || poseFrame is not null)
        {
            var snapshot = new HandTrackingSnapshot(
                LeftHand: left,
                RightHand: right,
                VmcLeftHand: null,
                VmcRightHand: null,
                FaceAnchor: faceAnchor,
                TimestampUtcTicks: DateTime.UtcNow.Ticks,
                Pose: poseFrame);
            Volatile.Write(ref _latestSnapshot, snapshot);
            Volatile.Write(ref _statusMessage, count == 2 ? "Palm: Tracking L+R" : (left is not null ? "Palm: Tracking L" : "Palm: Tracking R"));
        }
        else
        {
            Volatile.Write(ref _latestSnapshot, null);
            Volatile.Write(ref _statusMessage, "Searching for hands...");
        }
    }

    private void ClearPublishedState()
    {
        Volatile.Write(ref _latestSnapshot, null);
        Volatile.Write(ref _trackedHandCount, 0);
        Volatile.Write(ref _isLeftHandTracked, 0);
        Volatile.Write(ref _isRightHandTracked, 0);
        Volatile.Write(ref _isPoseTracked, 0);
        Volatile.Write(ref _isHolisticActive, 0);
        Volatile.Write(ref _handInferenceFpsBits, 0L);
        Volatile.Write(ref _handInferenceMsBits, 0L);
    }

    private static SessionOptions CreateSessionOptions(int threads)
    {
        return new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = threads,
            InterOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
        };
    }

    private static void ResetSlots(bool[] slotActive, int[] slotLostFrames, bool[] slotHasPalmMetrics)
    {
        Array.Clear(slotActive);
        Array.Clear(slotLostFrames);
        Array.Clear(slotHasPalmMetrics);
    }

    private static void DisposeSessions(ref InferenceSession? detector, ref InferenceSession? landmarks)
    {
        landmarks?.Dispose();
        landmarks = null;
        detector?.Dispose();
        detector = null;
    }

    private static void DisposeHolisticSessions(
        ref InferenceSession? poseDetector,
        ref InferenceSession? poseLandmarks,
        ref InferenceSession? handRecrop,
        ref HolisticSessionBuffers? buffers)
    {
        buffers = null;
        handRecrop?.Dispose();
        handRecrop = null;
        poseLandmarks?.Dispose();
        poseLandmarks = null;
        poseDetector?.Dispose();
        poseDetector = null;
    }

    private static void CancelQuietly(CancellationTokenSource? cts)
    {
        if (cts is null) return;
        try
        {
            cts.Cancel();
        }
        catch
        {
            // Ignore cancellation races during shutdown.
        }
    }

    private static void UpdateEma(ref long targetBits, double sample)
    {
        if (!double.IsFinite(sample) || sample <= 0.0)
        {
            return;
        }

        double current = BitConverter.Int64BitsToDouble(Volatile.Read(ref targetBits));
        double updated = current <= 0.0
            ? sample
            : ((1.0 - TelemetryEmaAlpha) * current) + (TelemetryEmaAlpha * sample);
        Volatile.Write(ref targetBits, BitConverter.DoubleToInt64Bits(updated));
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

        int index = 0;
        foreach (string key in metadata.Keys)
        {
            if (index == fallbackIndex)
            {
                return key;
            }

            index++;
        }

        return preferredName;
    }

    private static string ResolveTensorNameByElementCount(
        IReadOnlyDictionary<string, NodeMetadata> metadata,
        long expectedElementCount,
        string preferredName,
        int fallbackIndex)
    {
        foreach ((string name, NodeMetadata meta) in metadata)
        {
            int[] dims = meta.Dimensions;
            if (dims is null || dims.Length == 0)
            {
                continue;
            }

            long prod = 1;
            bool allPositive = true;
            for (int i = 0; i < dims.Length; i++)
            {
                if (dims[i] <= 0)
                {
                    allPositive = false;
                    break;
                }

                prod *= dims[i];
            }

            if (allPositive && prod == expectedElementCount)
            {
                return name;
            }
        }

        return ResolveTensorName(metadata, preferredName, fallbackIndex);
    }

    private static ReadOnlySpan<float> GetFloatSpan(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string expectedName,
        int fallbackIndex)
    {
        DisposableNamedOnnxValue? match = null;
        for (int i = 0; i < results.Count; i++)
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

        Tensor<float> tensor = match.AsTensor<float>();
        if (tensor is DenseTensor<float> dense)
        {
            return dense.Buffer.Span;
        }

        return tensor.ToArray();
    }

    private sealed class HandSessionBuffers
    {
        public required float[] DetectorInputBuf { get; init; }

        public required NamedOnnxValue[] DetectorInputs { get; init; }

        public required string DetectorBoxesName { get; init; }

        public required string DetectorScoresName { get; init; }

        public required float[] LandmarksInputBuf { get; init; }

        public required NamedOnnxValue[] LandmarksInputs { get; init; }

        public required string LandmarksImageName { get; init; }

        public required string LandmarksPresenceName { get; init; }

        public required string LandmarksHandednessName { get; init; }

        public required string LandmarksWorldName { get; init; }

        public static HandSessionBuffers Create(InferenceSession detector, InferenceSession landmarks)
        {
            string detIn = ResolveTensorName(detector.InputMetadata, DefaultDetectorInputName);
            var detBuf = new float[MediaPipeHandMath.PalmDetectorInputSize * MediaPipeHandMath.PalmDetectorInputSize * 3];
            var detTensor = new DenseTensor<float>(
                detBuf,
                [1, MediaPipeHandMath.PalmDetectorInputSize, MediaPipeHandMath.PalmDetectorInputSize, 3]);

            string lmIn = ResolveTensorName(landmarks.InputMetadata, DefaultLandmarksInputName);
            var lmBuf = new float[MediaPipeHandMath.HandLandmarksInputSize * MediaPipeHandMath.HandLandmarksInputSize * 3];
            var lmTensor = new DenseTensor<float>(
                lmBuf,
                [1, MediaPipeHandMath.HandLandmarksInputSize, MediaPipeHandMath.HandLandmarksInputSize, 3]);

            return new HandSessionBuffers
            {
                DetectorInputBuf = detBuf,
                DetectorInputs = [NamedOnnxValue.CreateFromTensor(detIn, detTensor)],
                DetectorBoxesName = ResolveTensorName(detector.OutputMetadata, DefaultDetectorBoxesOutputName, 0),
                DetectorScoresName = ResolveTensorName(detector.OutputMetadata, DefaultDetectorScoresOutputName, 1),
                LandmarksInputBuf = lmBuf,
                LandmarksInputs = [NamedOnnxValue.CreateFromTensor(lmIn, lmTensor)],
                LandmarksImageName = ResolveTensorName(landmarks.OutputMetadata, DefaultLandmarksImageOutputName, 0),
                LandmarksPresenceName = ResolveTensorName(landmarks.OutputMetadata, DefaultLandmarksPresenceOutputName, 1),
                LandmarksHandednessName = ResolveTensorName(landmarks.OutputMetadata, DefaultLandmarksHandednessOutputName, 2),
                LandmarksWorldName = ResolveTensorName(landmarks.OutputMetadata, DefaultLandmarksWorldOutputName, 3),
            };
        }
    }

    private sealed class HolisticSessionBuffers
    {
        public required float[] PoseDetectorInputBuf { get; init; }

        public required NamedOnnxValue[] PoseDetectorInputs { get; init; }

        public required string PoseDetectorBoxesName { get; init; }

        public required string PoseDetectorScoresName { get; init; }

        public required float[] PoseLandmarksInputBuf { get; init; }

        public required NamedOnnxValue[] PoseLandmarksInputs { get; init; }

        public required string PoseLandmarksImageName { get; init; }

        public required string PoseLandmarksPresenceName { get; init; }

        public required string PoseLandmarksHeatmapName { get; init; }

        public required string PoseLandmarksWorldName { get; init; }

        public required float[] HandRecropInputBuf { get; init; }

        public required NamedOnnxValue[] HandRecropInputs { get; init; }

        public required string HandRecropOutputName { get; init; }

        public static HolisticSessionBuffers Create(
            InferenceSession poseDetector,
            InferenceSession poseLandmarks,
            InferenceSession handRecrop)
        {
            string pdIn = ResolveTensorName(poseDetector.InputMetadata, DefaultDetectorInputName);
            var pdBuf = new float[MediaPipePoseMath.PoseDetectorInputSize * MediaPipePoseMath.PoseDetectorInputSize * 3];
            var pdTensor = new DenseTensor<float>(
                pdBuf,
                [1, MediaPipePoseMath.PoseDetectorInputSize, MediaPipePoseMath.PoseDetectorInputSize, 3]);

            string plIn = ResolveTensorName(poseLandmarks.InputMetadata, DefaultLandmarksInputName);
            var plBuf = new float[MediaPipePoseMath.PoseLandmarksInputSize * MediaPipePoseMath.PoseLandmarksInputSize * 3];
            var plTensor = new DenseTensor<float>(
                plBuf,
                [1, MediaPipePoseMath.PoseLandmarksInputSize, MediaPipePoseMath.PoseLandmarksInputSize, 3]);

            string rcIn = ResolveTensorName(handRecrop.InputMetadata, DefaultLandmarksInputName);
            var rcBuf = new float[MediaPipePoseMath.HandRecropInputSize * MediaPipePoseMath.HandRecropInputSize * 3];
            var rcTensor = new DenseTensor<float>(
                rcBuf,
                [1, MediaPipePoseMath.HandRecropInputSize, MediaPipePoseMath.HandRecropInputSize, 3]);

            return new HolisticSessionBuffers
            {
                PoseDetectorInputBuf = pdBuf,
                PoseDetectorInputs = [NamedOnnxValue.CreateFromTensor(pdIn, pdTensor)],
                PoseDetectorBoxesName = ResolveTensorNameByElementCount(
                    poseDetector.OutputMetadata,
                    MediaPipePoseMath.PoseAnchorCount * MediaPipePoseMath.PoseBoxStride,
                    DefaultDetectorBoxesOutputName,
                    0),
                PoseDetectorScoresName = ResolveTensorNameByElementCount(
                    poseDetector.OutputMetadata,
                    MediaPipePoseMath.PoseAnchorCount,
                    DefaultDetectorScoresOutputName,
                    1),
                PoseLandmarksInputBuf = plBuf,
                PoseLandmarksInputs = [NamedOnnxValue.CreateFromTensor(plIn, plTensor)],
                PoseLandmarksImageName = ResolveTensorNameByElementCount(
                    poseLandmarks.OutputMetadata,
                    MediaPipePoseMath.PoseTotalLandmarkCount * 5,
                    "Identity",
                    0),
                PoseLandmarksPresenceName = ResolveTensorNameByElementCount(
                    poseLandmarks.OutputMetadata,
                    1,
                    "Identity_1",
                    1),
                PoseLandmarksHeatmapName = ResolveTensorNameByElementCount(
                    poseLandmarks.OutputMetadata,
                    MediaPipePoseMath.PoseHeatmapSize * MediaPipePoseMath.PoseHeatmapSize * MediaPipePoseMath.PoseTotalLandmarkCount,
                    "Identity_3",
                    3),
                PoseLandmarksWorldName = ResolveTensorNameByElementCount(
                    poseLandmarks.OutputMetadata,
                    MediaPipePoseMath.PoseTotalLandmarkCount * 3,
                    "Identity_4",
                    4),
                HandRecropInputBuf = rcBuf,
                HandRecropInputs = [NamedOnnxValue.CreateFromTensor(rcIn, rcTensor)],
                HandRecropOutputName = ResolveTensorName(handRecrop.OutputMetadata, "Identity", 0),
            };
        }
    }
}
