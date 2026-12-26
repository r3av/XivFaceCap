using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Tracking;

namespace XivFaceCap.Plugin.Tracking;

/// <summary>
/// Decoupled, safe C# background worker running MediaPipe Palm Detector (192x192) and
/// Hand Landmarker (224x224) ONNX Runtime CPU sessions without blocking the 60 FPS face loop.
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
    private const int LostFramesBeforeDrop = 2;
    private const double TelemetryEmaAlpha = 0.15;

    private readonly ModelAssetManager _modelAssetManager;
    private readonly string? _pluginDirectory;
    private readonly object _lifecycleLock = new();
    private readonly ManualResetEventSlim _wakeEvent = new(false);

    private CancellationTokenSource? _workerCts;
    private CancellationTokenSource? _sessionCts;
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
    private int _intraOpThreads = 2;
    private int _disposed;
    private HandTrackingSnapshot? _latestSnapshot;

    // Telemetry state
    private long _handInferenceFpsBits;
    private long _handInferenceMsBits;
    private int _trackedHandCount;
    private int _isLeftHandTracked;
    private int _isRightHandTracked;
    private string _statusMessage = "Disabled";
    private string _lastError = string.Empty;

    public NativeHandTrackerWorker(ModelAssetManager modelAssetManager, string? pluginDirectory = null)
    {
        _modelAssetManager = modelAssetManager ?? throw new ArgumentNullException(nameof(modelAssetManager));
        _pluginDirectory = pluginDirectory;
    }

    public bool IsEnabled => Volatile.Read(ref _enabled) != 0;

    public HandTrackingSnapshot? LatestSnapshot => Volatile.Read(ref _latestSnapshot);

    public double HandInferenceFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _handInferenceFpsBits));

    public double HandInferenceMs => BitConverter.Int64BitsToDouble(Volatile.Read(ref _handInferenceMsBits));

    public int TrackedHandCount => Volatile.Read(ref _trackedHandCount);

    public bool IsLeftHandTracked => Volatile.Read(ref _isLeftHandTracked) != 0;

    public bool IsRightHandTracked => Volatile.Read(ref _isRightHandTracked) != 0;

    public string StatusMessage => Volatile.Read(ref _statusMessage);

    public string LastError => Volatile.Read(ref _lastError);

    public ModelDownloadProgress DownloadProgress => _modelAssetManager.HandProgress;

    public void Configure(int intraOpThreads)
    {
        Volatile.Write(ref _intraOpThreads, Math.Clamp(intraOpThreads, 1, 2));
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

        lock (_lifecycleLock)
        {
            Volatile.Write(ref _enabled, 0);
            worker = _workerTask;
            cts = _workerCts;
            sessionCts = _sessionCts;
            _workerTask = null;
            _workerCts = null;
            _sessionCts = null;
        }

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
        long prevInferTick = 0;
        double stopwatchFreq = Stopwatch.Frequency;

        try
        {
            while (!workerCt.IsCancellationRequested)
            {
                if (Volatile.Read(ref _enabled) == 0)
                {
                    DisposeSessions(ref detectorSession, ref landmarksSession);
                    ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);
                    frameCounter = 0;
                    prevInferTick = 0;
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

                        // Wait briefly before retrying if user toggles again or next frame wakes us.
                        _wakeEvent.Reset();
                        _wakeEvent.Wait(TimeSpan.FromSeconds(3), workerCt);
                        continue;
                    }

                    ResetSlots(slotActive, slotLostFrames, slotHasPalmMetrics);
                    frameCounter = 0;
                    prevInferTick = 0;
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
                    ProcessHandFrame(
                        frameBytes,
                        width,
                        height,
                        in faceAnchor,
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
            using var opts = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                IntraOpNumThreads = threads,
                InterOpNumThreads = 1,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                EnableMemoryPattern = true,
                EnableCpuMemArena = true,
            };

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

    private void ProcessHandFrame(
        byte[] bgra32,
        int width,
        int height,
        in FaceAnchorMetadata faceAnchor,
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

        if (count > 0)
        {
            var snapshot = new HandTrackingSnapshot(
                LeftHand: left,
                RightHand: right,
                VmcLeftHand: null,
                VmcRightHand: null,
                FaceAnchor: faceAnchor,
                TimestampUtcTicks: DateTime.UtcNow.Ticks);
            Volatile.Write(ref _latestSnapshot, snapshot);
            Volatile.Write(ref _statusMessage, count == 2 ? "Tracking L+R" : (left is not null ? "Tracking L" : "Tracking R"));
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
        Volatile.Write(ref _handInferenceFpsBits, 0L);
        Volatile.Write(ref _handInferenceMsBits, 0L);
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
}
