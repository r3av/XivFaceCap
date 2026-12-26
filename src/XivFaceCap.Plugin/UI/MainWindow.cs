using System.Globalization;
using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Textures;
using Dalamud.Interface.Textures.TextureWraps;
using Dalamud.Interface.Windowing;
using Dalamud.Plugin.Services;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;
using XivFaceCap.Plugin.StreamRig;
using XivFaceCap.Plugin.Tracking;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Lightweight profile metadata entry displayed in UI profile selectors.
/// </summary>
public sealed record ProfileListEntry(
    string Id,
    string Name,
    byte RaceId,
    byte TribeId,
    byte Gender,
    byte HeadId,
    int EntryCount,
    bool HasFaceRig = false);

/// <summary>
/// Callback bundle supplied by the plugin host to decouple UI views from service lifecycle ownership.
/// </summary>
public sealed record MainWindowCallbacks(
    Action SaveConfiguration,
    Func<Task> StartTrackingSourceAsync,
    Func<Task> StopTrackingSourceAsync,
    Action TriggerCalibrate,
    Action ResetCalibration,
    Action ToggleFreezePose,
    Action<string> SelectProfileById,
    Action ReloadProfiles,
    Action OpenProfilesFolder,
    Func<IReadOnlyList<ProfileListEntry>> GetAvailableProfiles,
    Func<TrackingConnectionStatus> GetConnectionStatus,
    Func<TrackingPipelineResult?> GetLatestPipelineResult,
    Func<NativeWebcamProvider?> GetNativeWebcamProvider,
    Func<bool> IsLiveHookEnabled,
    Action<bool> SetLiveHookEnabled,
    Func<bool> IsPoseLocked,
    Func<bool> IsGposeLookAtCameraActive,
    Func<string> GetActiveHookStage,
    Func<int> GetLastAppliedBoneCount,
    Func<ResolvedGposeActor?, (bool HasConflict, string Message)> GetBrioConflict,
    Func<bool> IsBrioAvailable,
    Func<string> GetBrioStatusMessage,
    Func<ResolvedGposeActor, BrioActionResult> FreezeBrioActor,
    Func<ResolvedGposeActor, BrioActionResult> BakeToBrio,
    Func<bool> IsStreamRigWindowOpen,
    Action<bool> SetStreamRigWindowOpen,
    Action<bool> SetHandTrackingEnabled,
    Action<bool> SetHolisticPoseEnabled);

/// <summary>
/// Primary XivFaceCap v2.2 control window with 5 streamlined tabs:
/// Capture, Rig &amp; Calibration, Tuning, Stream Rig (OBS), and Debug.
/// </summary>
public sealed class MainWindow : Window, IDisposable
{
    private const int MinPort = 1;
    private const int MaxPort = 65535;

    private static readonly Vector4 FreezeActiveButtonColor = new(0.84f, 0.44f, 0.12f, 1.0f);
    private static readonly Vector4 FreezeActiveButtonHovered = new(0.92f, 0.52f, 0.18f, 1.0f);
    private static readonly Vector4 FreezeActiveButtonActive = new(0.74f, 0.36f, 0.08f, 1.0f);
    private static readonly Vector4 WarningBannerBg = new(0.96f, 0.56f, 0.18f, 0.14f);
    private static readonly Vector4 WarningBannerBorder = new(0.96f, 0.56f, 0.18f, 0.65f);

    private static readonly string[] SourceLabels =
    [
        "Native Webcam (60 FPS)",
        "iFacialMocap (iPhone)",
        "VMC OSC",
    ];

    private static readonly string[] ChromaPresetLabels =
    [
        "Chroma Green (#00FF00)",
        "Chroma Magenta (#FF00FF)",
        "Chroma Blue (#0000FF)",
        "Custom Color",
    ];

    private static readonly string[] BlinkLinkLabels =
    [
        "Independent",
        "Auto (Yaw-Linked)",
        "Always Linked",
    ];

    private static readonly string[] TrackingLostLabels =
    [
        "Freeze Last Pose",
        "Fade to Neutral",
    ];

    private static readonly string[] HandDropLabels =
    [
        "Smooth Ease to Idle",
        "Hold Last Pose",
        "Natural Relaxed Rest",
    ];

    private static readonly HotkeyOption[] HotkeyOptions =
    [
        new("None", 0x00),
        new("F1", 0x70),
        new("F2", 0x71),
        new("F3", 0x72),
        new("F4", 0x73),
        new("F5", 0x74),
        new("F6", 0x75),
        new("F7", 0x76),
        new("F8", 0x77),
        new("F9", 0x78),
        new("F10", 0x79),
        new("F11", 0x7A),
        new("F12", 0x7B),
        new("Home", 0x24),
        new("End", 0x23),
        new("Insert", 0x2D),
        new("Delete", 0x2E),
        new("PageUp", 0x21),
        new("PageDown", 0x22),
        new("Pause", 0x13),
        new("Numpad0", 0x60),
        new("Numpad1", 0x61),
        new("Numpad2", 0x62),
        new("Numpad3", 0x63),
        new("Numpad4", 0x64),
        new("Numpad5", 0x65),
        new("Numpad6", 0x66),
        new("Numpad7", 0x67),
        new("Numpad8", 0x68),
        new("Numpad9", 0x69),
    ];

    private static readonly string HotkeyItemsString = BuildHotkeyItems();

    private readonly Configuration _configuration;
    private readonly GposeActorService _gposeActorService;
    private readonly PosegraphRigBuilder _rigBuilder;
    private readonly CharaViewRigService _charaViewRigService;
    private readonly DebugTab _debugTab;
    private readonly NetworkDiagnostics _networkDiagnostics;
    private readonly ITextureProvider _textureProvider;
    private readonly MainWindowCallbacks _callbacks;

    private IReadOnlyList<CameraDeviceInfo> _cameraDevices = [];
    private IReadOnlyList<CameraVideoMode> _cameraModes = [];
    private string _modesLoadedForSymbolicLink = string.Empty;
    private bool _camerasInitialized;

    private bool _isBusy;
    private bool _showCameraPreview;
    private byte[]? _previewRgbaBuffer;
    private long _lastPreviewSequence = -1;
    private IDalamudTextureWrap? _previewTexture;

    private string _statusNotice = string.Empty;
    private string _statusError = string.Empty;
    private string _copyNotice = string.Empty;
    private string _brioActionMessage = string.Empty;
    private bool _brioActionSuccess;

    public MainWindow(
        Configuration configuration,
        GposeActorService gposeActorService,
        PosegraphRigBuilder rigBuilder,
        CharaViewRigService charaViewRigService,
        DebugTab debugTab,
        NetworkDiagnostics networkDiagnostics,
        ITextureProvider textureProvider,
        MainWindowCallbacks callbacks)
        : base("XivFaceCap v2.2###XivFaceCapMain")
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(gposeActorService);
        ArgumentNullException.ThrowIfNull(rigBuilder);
        ArgumentNullException.ThrowIfNull(charaViewRigService);
        ArgumentNullException.ThrowIfNull(debugTab);
        ArgumentNullException.ThrowIfNull(networkDiagnostics);
        ArgumentNullException.ThrowIfNull(textureProvider);
        ArgumentNullException.ThrowIfNull(callbacks);

        _configuration = configuration;
        _gposeActorService = gposeActorService;
        _rigBuilder = rigBuilder;
        _charaViewRigService = charaViewRigService;
        _debugTab = debugTab;
        _networkDiagnostics = networkDiagnostics;
        _textureProvider = textureProvider;
        _callbacks = callbacks;

        Size = new Vector2(580f, 640f);
        SizeCondition = ImGuiCond.FirstUseEver;
        SizeConstraints = new WindowSizeConstraints
        {
            MinimumSize = new Vector2(480f, 460f),
            MaximumSize = new Vector2(1920f, 1440f),
        };
        RespectCloseHotkey = false;
    }

    public override void Draw()
    {
        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        TrackingConnectionStatus status = _callbacks.GetConnectionStatus();
        TrackingPipelineResult? pipelineResult = _callbacks.GetLatestPipelineResult();

        DrawCompactHeader(actor, status);
        DrawConflictBanners(actor);

        ImGui.Spacing();
        if (ImGui.BeginTabBar("##xivFaceCapV2Tabs", ImGuiTabBarFlags.None))
        {
            if (ImGui.BeginTabItem("Capture", ImGuiTabItemFlags.None))
            {
                DrawCaptureTab(status, pipelineResult);
                ImGui.EndTabItem();
            }

            if (ImGui.BeginTabItem("Rig & Calibration", ImGuiTabItemFlags.None))
            {
                DrawRigAndCalibrationTab(actor, pipelineResult);
                ImGui.EndTabItem();
            }

            if (ImGui.BeginTabItem("Tuning", ImGuiTabItemFlags.None))
            {
                DrawTuningTab();
                ImGui.EndTabItem();
            }

            if (ImGui.BeginTabItem("Stream Rig (OBS)", ImGuiTabItemFlags.None))
            {
                DrawStreamRigTab();
                ImGui.EndTabItem();
            }

            if (ImGui.BeginTabItem("Debug", ImGuiTabItemFlags.None))
            {
                _debugTab.Draw();
                ImGui.EndTabItem();
            }

            ImGui.EndTabBar();
        }
    }

    public void Dispose()
    {
        ReleasePreviewTexture();
    }

    private void DrawCompactHeader(ResolvedGposeActor? actor, TrackingConnectionStatus status)
    {
        bool trackerConnected = status.State == TrackingConnectionState.Connected;
        IReadOnlyList<ProfileListEntry> profiles = _callbacks.GetAvailableProfiles();
        bool hasFaceRig = false;
        for (int i = 0; i < profiles.Count; i++)
        {
            if (string.Equals(profiles[i].Id, _configuration.ActiveProfileId, StringComparison.OrdinalIgnoreCase)
                && profiles[i].HasFaceRig)
            {
                hasFaceRig = true;
                break;
            }
        }

        // Compact 2-step workflow header replacing the legacy onboarding wizard.
        UiHelpers.StatusPill(
            trackerConnected ? "1. Tracker Active" : "1. Start Tracker",
            trackerConnected ? StatusColors.Connected : UiHelpers.GetConnectionColor(status.State));
        ImGui.SameLine();
        UiHelpers.ColoredText(StatusColors.Muted, "->");
        ImGui.SameLine();
        UiHelpers.StatusPill(
            hasFaceRig ? "2. Posegraph Rig Ready" : "2. Build Posegraph Rig",
            hasFaceRig ? StatusColors.Connected : StatusColors.Warning);

        ImGui.SameLine();
        UiHelpers.ColoredText(StatusColors.Muted, "|");
        ImGui.SameLine();
        bool streamRigOpen = _callbacks.IsStreamRigWindowOpen();
        if (streamRigOpen)
        {
            UiHelpers.StatusPill("Stream Rig ON", StatusColors.Info);
        }
        else
        {
            UiHelpers.StatusPill(
                _gposeActorService.IsGPosing ? (actor is not null ? $"GPose: {actor.Name}" : "GPose") : "Outside GPose",
                _gposeActorService.IsGPosing ? StatusColors.Connected : StatusColors.Muted);
        }
    }

    private void DrawConflictBanners(ResolvedGposeActor? actor)
    {
        if (_callbacks.IsGposeLookAtCameraActive())
        {
            DrawWarningBanner("GPose 'Face Camera' / 'Look at Camera' is enabled and may fight tracked head & eye gaze.");
        }

        (bool hasBrioConflict, string brioConflictMsg) = _callbacks.GetBrioConflict(actor);
        if (hasBrioConflict && !string.IsNullOrWhiteSpace(brioConflictMsg))
        {
            DrawWarningBanner(brioConflictMsg);
        }
    }

    private void DrawCaptureTab(TrackingConnectionStatus status, TrackingPipelineResult? pipelineResult)
    {
        ImGui.Spacing();

        int sourceIndex = (int)_configuration.ActiveSource;
        if (sourceIndex < 0 || sourceIndex >= SourceLabels.Length)
        {
            sourceIndex = 0;
        }

        ImGui.SetNextItemWidth(260f);
        if (ImGui.Combo("Tracking Source", ref sourceIndex, SourceLabels, SourceLabels.Length))
        {
            _configuration.ActiveSource = (TrackingSourceKind)sourceIndex;
            _callbacks.SaveConfiguration();
            if (_configuration.ActiveSource != TrackingSourceKind.NativeWebcam)
            {
                SetCameraPreviewEnabled(false);
            }
        }

        ImGui.Spacing();
        if (_configuration.ActiveSource == TrackingSourceKind.NativeWebcam)
        {
            DrawNativeWebcamControls(status);
        }
        else
        {
            DrawExternalUdpControls(status, pipelineResult);
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        // Start / Stop + Live Hook + Freeze controls
        bool isRunning = status.State is TrackingConnectionState.Connected or TrackingConnectionState.Listening;
        ImGui.BeginDisabled(_isBusy);
        if (ImGui.Button(isRunning ? "Restart Tracker" : "Start Tracker", Vector2.Zero))
        {
            RunAsyncAction(_callbacks.StartTrackingSourceAsync, "Tracker started.");
        }

        ImGui.SameLine();
        ImGui.BeginDisabled(!isRunning);
        if (ImGui.Button("Stop Tracker", Vector2.Zero))
        {
            RunAsyncAction(_callbacks.StopTrackingSourceAsync, "Tracker stopped.");
        }

        ImGui.EndDisabled();
        ImGui.EndDisabled();

        ImGui.SameLine();
        bool liveHook = _callbacks.IsLiveHookEnabled();
        if (ImGui.Checkbox("Apply to Avatar", ref liveHook))
        {
            _callbacks.SetLiveHookEnabled(liveHook);
        }

        ImGui.SameLine();
        bool poseLocked = _callbacks.IsPoseLocked();
        if (poseLocked)
        {
            ImGui.PushStyleColor(ImGuiCol.Button, FreezeActiveButtonColor);
            ImGui.PushStyleColor(ImGuiCol.ButtonHovered, FreezeActiveButtonHovered);
            ImGui.PushStyleColor(ImGuiCol.ButtonActive, FreezeActiveButtonActive);
        }

        if (ImGui.Button(poseLocked ? "Unfreeze Pose" : "Freeze Pose", Vector2.Zero))
        {
            _callbacks.ToggleFreezePose();
        }

        if (poseLocked)
        {
            ImGui.PopStyleColor(3);
        }

        if (!string.IsNullOrWhiteSpace(_statusError))
        {
            UiHelpers.ColoredText(StatusColors.Error, _statusError);
        }
        else if (!string.IsNullOrWhiteSpace(_statusNotice))
        {
            UiHelpers.ColoredText(StatusColors.Connected, _statusNotice);
        }

        int activePort = _configuration.ActiveSource == TrackingSourceKind.IFacialMocap
            ? _configuration.IFacialMocapPort
            : _configuration.VmcOscPort;
        string hint = _networkDiagnostics.GetConnectionHint(_configuration.ActiveSource, status, activePort);
        ImGui.Spacing();
        ImGui.PushTextWrapPos(0f);
        UiHelpers.ColoredText(StatusColors.Muted, hint);
        ImGui.PopTextWrapPos();
    }

    private void DrawNativeWebcamControls(TrackingConnectionStatus status)
    {
        EnsureCamerasEnumerated();
        NativeWebcamProvider? webcam = _callbacks.GetNativeWebcamProvider();

        // Camera selector
        int selectedCamIdx = ResolveSelectedCameraIndex();
        string camPreview = _cameraDevices.Count > 0 && selectedCamIdx >= 0
            ? _cameraDevices[selectedCamIdx].FriendlyName
            : (OperatingSystem.IsWindows() ? "No webcams detected" : "Windows MediaFoundation required");

        ImGui.SetNextItemWidth(300f);
        if (ImGui.BeginCombo("Camera", camPreview))
        {
            for (int i = 0; i < _cameraDevices.Count; i++)
            {
                bool isSelected = i == selectedCamIdx;
                if (ImGui.Selectable($"{_cameraDevices[i].FriendlyName}##cam{i}", isSelected))
                {
                    _configuration.WebcamDeviceSymbolicLink = _cameraDevices[i].SymbolicLink;
                    _configuration.WebcamPreferredModeKey = string.Empty;
                    RefreshModesForCurrentCamera();
                    _callbacks.SaveConfiguration();
                }

                if (isSelected)
                {
                    ImGui.SetItemDefaultFocus();
                }
            }

            ImGui.EndCombo();
        }

        ImGui.SameLine();
        if (ImGui.Button("Refresh##cams", Vector2.Zero))
        {
            RefreshCameras();
        }

        // Mode (Resolution / FPS) selector
        int selectedModeIdx = ResolveSelectedModeIndex();
        string modePreview = _cameraModes.Count > 0 && selectedModeIdx >= 0
            ? _cameraModes[selectedModeIdx].DisplayLabel
            : "Auto (Best 60 FPS MJPG)";

        ImGui.SetNextItemWidth(300f);
        if (ImGui.BeginCombo("Resolution & FPS", modePreview))
        {
            if (ImGui.Selectable("Auto (Best 60 FPS MJPG)##modeAuto", string.IsNullOrEmpty(_configuration.WebcamPreferredModeKey)))
            {
                _configuration.WebcamPreferredModeKey = string.Empty;
                _callbacks.SaveConfiguration();
            }

            for (int i = 0; i < _cameraModes.Count; i++)
            {
                CameraVideoMode mode = _cameraModes[i];
                bool isSelected = i == selectedModeIdx && !string.IsNullOrEmpty(_configuration.WebcamPreferredModeKey);
                if (ImGui.Selectable($"{mode.DisplayLabel}##mode{i}", isSelected))
                {
                    _configuration.WebcamPreferredModeKey = mode.ModeKey;
                    _callbacks.SaveConfiguration();
                }

                if (isSelected)
                {
                    ImGui.SetItemDefaultFocus();
                }
            }

            ImGui.EndCombo();
        }

        // Hardware Exposure & Low-Light Control
        ImGui.Spacing();
        ImGui.TextUnformatted("Hardware Exposure & Low-Light Control");
        ImGui.SameLine();
        UiHelpers.HelpMarker("Uncheck Auto Exposure and lower Manual Exposure (e.g. -6 or -7) in dim rooms to prevent webcams from dropping to 15 FPS.");

        bool autoExp = _configuration.WebcamAutoExposure;
        bool exposureChanged = ImGui.Checkbox("Auto Exposure", ref autoExp);

        ImGui.SameLine();
        bool disableLowLight = _configuration.WebcamDisableLowLightCompensation;
        exposureChanged |= ImGui.Checkbox("Low-Light Comp OFF (Lock 60 FPS)", ref disableLowLight);

        CameraExposureRange range = webcam?.ExposureRange ?? default;
        int minExp = range.IsSupported && range.Min < range.Max ? range.Min : -11;
        int maxExp = range.IsSupported && range.Min < range.Max ? range.Max : -1;
        int manualExp = Math.Clamp(_configuration.WebcamManualExposure, minExp, maxExp);

        ImGui.BeginDisabled(autoExp);
        ImGui.SetNextItemWidth(260f);
        if (ImGui.SliderInt("Manual Exposure (EV)", ref manualExp, minExp, maxExp))
        {
            exposureChanged = true;
        }

        ImGui.EndDisabled();

        if (exposureChanged)
        {
            _configuration.WebcamAutoExposure = autoExp;
            _configuration.WebcamManualExposure = manualExp;
            _configuration.WebcamDisableLowLightCompensation = disableLowLight;
            _callbacks.SaveConfiguration();
            webcam?.ApplyExposure(autoExp, manualExp, disableLowLight);
        }

        int threads = _configuration.WebcamIntraOpThreads;
        ImGui.SetNextItemWidth(160f);
        if (ImGui.SliderInt("ONNX CPU Threads", ref threads, 1, 8))
        {
            _configuration.WebcamIntraOpThreads = threads;
            _callbacks.SaveConfiguration();
        }

        // Live telemetry pills
        ImGui.Spacing();
        double camFps = webcam?.CameraFps ?? 0.0;
        double trackFps = webcam?.InferenceFps ?? status.FramesPerSecond;
        double inferMs = webcam?.InferenceMs ?? 0.0;
        bool faceLocked = webcam?.IsFaceLocked ?? false;
        string activeMode = webcam?.ActiveModeLabel ?? string.Empty;

        UiHelpers.StatusPill(
            string.Create(CultureInfo.InvariantCulture, $"Cam: {camFps:0.0} FPS"),
            camFps >= 45.0 ? StatusColors.Connected : (camFps > 0.5 ? StatusColors.Listening : StatusColors.Muted));
        ImGui.SameLine();
        UiHelpers.StatusPill(
            string.Create(CultureInfo.InvariantCulture, $"Track: {trackFps:0.0} FPS"),
            trackFps >= 45.0 ? StatusColors.Connected : (trackFps > 0.5 ? StatusColors.Listening : StatusColors.Muted));
        ImGui.SameLine();
        UiHelpers.StatusPill(
            string.Create(CultureInfo.InvariantCulture, $"Infer: {inferMs:0.0} ms"),
            inferMs > 0.0 && inferMs <= 12.0 ? StatusColors.Connected : (inferMs > 12.0 ? StatusColors.Warning : StatusColors.Muted));
        ImGui.SameLine();
        UiHelpers.StatusPill(
            faceLocked ? "Face Locked" : "No Face",
            faceLocked ? StatusColors.Connected : StatusColors.Muted);

        if (!string.IsNullOrWhiteSpace(activeMode))
        {
            UiHelpers.ColoredText(StatusColors.Muted, $"Active Mode: {activeMode}");
        }

        // Model download progress bar
        if (webcam is not null)
        {
            ModelDownloadProgress dl = webcam.ModelDownloadProgress;
            if (dl.IsDownloading)
            {
                ImGui.Spacing();
                string overlay = string.Create(
                    CultureInfo.InvariantCulture,
                    $"Downloading {dl.CurrentFileName} ({dl.CompletedFiles}/{dl.TotalFiles})");
                ImGui.ProgressBar(dl.Fraction, new Vector2(-1f, 0f), overlay);
            }
            else if (!string.IsNullOrWhiteSpace(dl.ErrorMessage))
            {
                UiHelpers.ColoredText(StatusColors.Error, $"Model Asset Error: {dl.ErrorMessage}");
            }
        }

        // Hand Tracking (Native ONNX, decoupled ~30 FPS worker)
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Hand Tracking");

        bool enableHands = _configuration.EnableHands;
        if (ImGui.Checkbox("Enable Hand Tracking (Native ONNX)", ref enableHands))
        {
            _callbacks.SetHandTrackingEnabled(enableHands);
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Runs MediaPipe Hand Landmarker on a separate ~30 FPS background thread without slowing down 60 FPS face tracking. Downloads ~8 MB Apache-2.0 ONNX models on first enable.");

        ImGui.BeginDisabled(!_configuration.EnableHands);
        bool enableHolistic = _configuration.EnableHolisticPose;
        if (ImGui.Checkbox("Holistic Pose Tracking (Arms & Body)", ref enableHolistic))
        {
            _callbacks.SetHolisticPoseEnabled(enableHolistic);
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Adds MediaPipe Pose Landmarker (arms, shoulders, elbows, optional spine lean) and anatomical L/R hand lock so arms stay smooth even if fine fingers drop or blur. Falls back automatically to Palm Detector when pose is out of view.");

        int handThreads = Math.Clamp(_configuration.WebcamHandThreads, 1, 2);
        ImGui.SetNextItemWidth(160f);
        if (ImGui.SliderInt("Hand CPU Threads", ref handThreads, 1, 2))
        {
            _configuration.WebcamHandThreads = handThreads;
            _callbacks.SaveConfiguration();
        }

        ImGui.EndDisabled();

        if (_configuration.EnableHands && webcam is not null)
        {
            bool leftTracked = webcam.IsLeftHandTracked;
            bool rightTracked = webcam.IsRightHandTracked;
            string handLabel = (leftTracked, rightTracked) switch
            {
                (true, true) => "Hands: L+R",
                (true, false) => "Hands: L",
                (false, true) => "Hands: R",
                _ => "No Hands",
            };
            double handFps = webcam.HandInferenceFps;
            double handMs = webcam.HandInferenceMs;

            UiHelpers.StatusPill(handLabel, (leftTracked || rightTracked) ? StatusColors.Connected : StatusColors.Muted);
            if (_configuration.EnableHolisticPose)
            {
                ImGui.SameLine();
                bool poseLocked = webcam.IsPoseTracked;
                bool holisticReady = webcam.IsHolisticActive;
                string poseLabel = poseLocked
                    ? "Pose Locked"
                    : (holisticReady ? "Palm Fallback" : "No Pose");
                UiHelpers.StatusPill(
                    poseLabel,
                    poseLocked ? StatusColors.Connected : (holisticReady ? StatusColors.Listening : StatusColors.Muted));
            }

            ImGui.SameLine();
            UiHelpers.StatusPill(
                string.Create(CultureInfo.InvariantCulture, $"Hand: {handFps:0.0} FPS"),
                handFps >= 20.0 ? StatusColors.Connected : (handFps > 0.5 ? StatusColors.Listening : StatusColors.Muted));
            ImGui.SameLine();
            UiHelpers.StatusPill(
                string.Create(CultureInfo.InvariantCulture, $"Hand Infer: {handMs:0.0} ms"),
                handMs > 0.0 && handMs <= 30.0 ? StatusColors.Connected : (handMs > 30.0 ? StatusColors.Warning : StatusColors.Muted));

            ModelDownloadProgress handDl = webcam.HandModelDownloadProgress;
            if (handDl.IsDownloading)
            {
                ImGui.Spacing();
                string overlay = string.Create(
                    CultureInfo.InvariantCulture,
                    $"Downloading {handDl.CurrentFileName} ({handDl.CompletedFiles}/{handDl.TotalFiles})");
                ImGui.ProgressBar(handDl.Fraction, new Vector2(-1f, 0f), overlay);
            }
            else if (!string.IsNullOrWhiteSpace(handDl.ErrorMessage))
            {
                UiHelpers.ColoredText(StatusColors.Error, $"Hand Model Error: {handDl.ErrorMessage}");
            }
            else if (!string.IsNullOrWhiteSpace(webcam.HandLastError))
            {
                UiHelpers.ColoredText(StatusColors.Error, $"Hand Tracker Error: {webcam.HandLastError}");
            }

            if (_configuration.EnableHolisticPose)
            {
                ModelDownloadProgress holisticDl = webcam.HolisticModelDownloadProgress;
                if (holisticDl.IsDownloading)
                {
                    ImGui.Spacing();
                    string overlay = string.Create(
                        CultureInfo.InvariantCulture,
                        $"Downloading {holisticDl.CurrentFileName} ({holisticDl.CompletedFiles}/{holisticDl.TotalFiles})");
                    ImGui.ProgressBar(holisticDl.Fraction, new Vector2(-1f, 0f), overlay);
                }
                else if (!string.IsNullOrWhiteSpace(holisticDl.ErrorMessage))
                {
                    UiHelpers.ColoredText(StatusColors.Warning, $"Holistic Pose Fallback: {holisticDl.ErrorMessage}");
                }
                else if (!string.IsNullOrWhiteSpace(webcam.HolisticLastError))
                {
                    UiHelpers.ColoredText(StatusColors.Warning, $"Holistic Pose Fallback: {webcam.HolisticLastError}");
                }
            }
        }

        // Optional mirrored camera preview (OFF by default)
        ImGui.Spacing();
        bool showPreview = _showCameraPreview;
        if (ImGui.Checkbox("Show Mirrored Camera Preview (OFF by default)", ref showPreview))
        {
            SetCameraPreviewEnabled(showPreview);
        }

        if (_showCameraPreview && webcam is not null)
        {
            DrawMirroredCameraPreview(webcam);
        }
    }

    private void DrawMirroredCameraPreview(NativeWebcamProvider webcam)
    {
        if (webcam.TryCopyPreviewRgba(ref _previewRgbaBuffer, out int width, out int height, out long seq)
            && seq != _lastPreviewSequence
            && _previewRgbaBuffer is not null
            && width > 0
            && height > 0)
        {
            int expectedBytes = width * height * 4;
            if (_previewRgbaBuffer.Length >= expectedBytes)
            {
                IDalamudTextureWrap? previous = _previewTexture;
                try
                {
                    RawImageSpecification spec = RawImageSpecification.Rgba32(width, height);
                    _previewTexture = _textureProvider.CreateFromRaw(
                        spec,
                        _previewRgbaBuffer.AsSpan(0, expectedBytes),
                        "XivFaceCap.WebcamPreview");
                    _lastPreviewSequence = seq;
                    previous?.Dispose();
                }
                catch
                {
                    // Keep previous texture if upload transiently fails.
                }
            }
        }

        if (_previewTexture is not null)
        {
            float previewWidth = MathF.Min(320f, ImGui.GetContentRegionAvail().X);
            float aspect = _previewTexture.Height > 0 ? (float)_previewTexture.Width / _previewTexture.Height : (4f / 3f);
            Vector2 drawSize = new(previewWidth, previewWidth / MathF.Max(aspect, 0.1f));
            // Flip horizontally (uv0=(1,0), uv1=(0,1)) for natural mirror preview.
            ImGui.Image(_previewTexture.Handle, drawSize, new Vector2(1f, 0f), new Vector2(0f, 1f));
        }
        else
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Waiting for webcam frames...");
        }
    }

    private void DrawExternalUdpControls(TrackingConnectionStatus status, TrackingPipelineResult? pipelineResult)
    {
        bool isIFacial = _configuration.ActiveSource == TrackingSourceKind.IFacialMocap;
        int port = isIFacial ? _configuration.IFacialMocapPort : _configuration.VmcOscPort;

        ImGui.SetNextItemWidth(140f);
        if (ImGui.InputInt(isIFacial ? "iFacialMocap UDP Port" : "VMC OSC UDP Port", ref port))
        {
            port = Math.Clamp(port, MinPort, MaxPort);
            if (isIFacial)
            {
                _configuration.IFacialMocapPort = port;
            }
            else
            {
                _configuration.VmcOscPort = port;
            }

            _callbacks.SaveConfiguration();
        }

        UiHelpers.StatusPill(
            string.Create(CultureInfo.InvariantCulture, $"{status.State} ({status.FramesPerSecond:0.0} FPS)"),
            UiHelpers.GetConnectionColor(status.State));

        if (!isIFacial)
        {
            ImGui.Spacing();
            bool enableHands = _configuration.EnableHands;
            if (ImGui.Checkbox("Enable VMC Hand & Arm Tracking", ref enableHands))
            {
                _callbacks.SetHandTrackingEnabled(enableHands);
            }

            if (_configuration.EnableHands)
            {
                HandPoseOutput? handPose = pipelineResult?.HandPose;
                bool leftActive = handPose is not null
                    && (handPose.LeftHand.Weight > 0.01f
                        || handPose.LeftArm.ArmWeight > 0.01f
                        || handPose.LeftArm.WristWeight > 0.01f);
                bool rightActive = handPose is not null
                    && (handPose.RightHand.Weight > 0.01f
                        || handPose.RightArm.ArmWeight > 0.01f
                        || handPose.RightArm.WristWeight > 0.01f);
                string vmcLabel = (leftActive, rightActive) switch
                {
                    (true, true) => "VMC Hands: L+R",
                    (true, false) => "VMC Hands: L",
                    (false, true) => "VMC Hands: R",
                    _ => "VMC Hands: No Hands",
                };
                ImGui.SameLine();
                UiHelpers.StatusPill(
                    vmcLabel,
                    (leftActive || rightActive) ? StatusColors.Connected : StatusColors.Muted);
            }
        }

        ImGui.Spacing();
        ImGui.TextUnformatted("Local PC IPv4 Addresses");
        ImGui.SameLine();
        if (ImGui.SmallButton("Refresh##net"))
        {
            _networkDiagnostics.Refresh();
        }

        IReadOnlyList<LocalNetworkAddress> addresses = _networkDiagnostics.GetLocalIpv4Addresses();
        for (int i = 0; i < addresses.Count; i++)
        {
            LocalNetworkAddress addr = addresses[i];
            ImGui.TextUnformatted($"  {addr.IpAddress}  ({addr.InterfaceName})");
            ImGui.SameLine();
            if (ImGui.SmallButton($"Copy##ip{i}"))
            {
                ImGui.SetClipboardText(addr.IpAddress);
                _copyNotice = $"Copied {addr.IpAddress}";
            }
        }

        if (!string.IsNullOrWhiteSpace(_copyNotice))
        {
            UiHelpers.ColoredText(StatusColors.Connected, _copyNotice);
        }
    }

    private void DrawRigAndCalibrationTab(ResolvedGposeActor? actor, TrackingPipelineResult? pipelineResult)
    {
        ImGui.Spacing();
        ImGui.TextUnformatted("Posegraph Facial Rig Builder (.pap Scan)");
        ImGui.SameLine();
        UiHelpers.HelpMarker("Scans your character's Havok .pap facial animations directly from game data to compute exact bone extremes, coupling, and legal bounds.");

        RigBuildStatus buildStatus = _rigBuilder.Status;
        bool isBuilding = buildStatus.State == RigBuildState.Running;

        ImGui.BeginDisabled(actor is null || isBuilding);
        if (ImGui.Button("Build Posegraph Rig (.pap Scan)", Vector2.Zero) && actor is not null)
        {
            _rigBuilder.StartBuild(actor);
        }

        ImGui.EndDisabled();

        if (isBuilding)
        {
            ImGui.SameLine();
            if (ImGui.Button("Cancel Build", Vector2.Zero))
            {
                _rigBuilder.CancelBuild();
            }

            float progress = buildStatus.TotalSteps > 0
                ? Math.Clamp((float)buildStatus.CompletedSteps / buildStatus.TotalSteps, 0f, 1f)
                : 0f;
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), buildStatus.CurrentStep);
        }
        else if (actor is null)
        {
            UiHelpers.ColoredText(StatusColors.Muted, "Enter GPose (or target your character) to build a Posegraph rig for this face.");
        }

        if (!string.IsNullOrWhiteSpace(buildStatus.Message))
        {
            Vector4 color = buildStatus.State switch
            {
                RigBuildState.Completed => StatusColors.Connected,
                RigBuildState.Failed => StatusColors.Error,
                RigBuildState.Cancelled => StatusColors.Warning,
                _ => StatusColors.Info,
            };
            UiHelpers.ColoredText(color, buildStatus.Message);
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        // Profile selector
        ImGui.TextUnformatted("Active Facial Rig Profile");
        IReadOnlyList<ProfileListEntry> profiles = _callbacks.GetAvailableProfiles();
        string currentLabel = _configuration.ActiveProfileId;
        for (int i = 0; i < profiles.Count; i++)
        {
            if (string.Equals(profiles[i].Id, _configuration.ActiveProfileId, StringComparison.OrdinalIgnoreCase))
            {
                currentLabel = FormatProfileLabel(profiles[i]);
                break;
            }
        }

        ImGui.SetNextItemWidth(320f);
        if (ImGui.BeginCombo("##profileCombo", currentLabel))
        {
            for (int i = 0; i < profiles.Count; i++)
            {
                ProfileListEntry entry = profiles[i];
                bool selected = string.Equals(entry.Id, _configuration.ActiveProfileId, StringComparison.OrdinalIgnoreCase);
                if (ImGui.Selectable($"{FormatProfileLabel(entry)}##prof{i}", selected))
                {
                    _callbacks.SelectProfileById(entry.Id);
                }

                if (selected)
                {
                    ImGui.SetItemDefaultFocus();
                }
            }

            ImGui.EndCombo();
        }

        ImGui.SameLine();
        if (ImGui.Button("Reload", Vector2.Zero))
        {
            _callbacks.ReloadProfiles();
        }

        ImGui.SameLine();
        if (ImGui.Button("Open Folder", Vector2.Zero))
        {
            _callbacks.OpenProfilesFolder();
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        // Neutral Calibration & Mirror Mode
        ImGui.TextUnformatted("Neutral Calibration & Mirroring");
        bool isCalibrating = pipelineResult?.IsCalibrating ?? false;
        ImGui.BeginDisabled(isCalibrating);
        if (ImGui.Button("Calibrate Neutral (1.5s)", Vector2.Zero))
        {
            _callbacks.TriggerCalibrate();
        }

        ImGui.EndDisabled();

        ImGui.SameLine();
        if (ImGui.Button("Reset Neutral", Vector2.Zero))
        {
            _callbacks.ResetCalibration();
        }

        ImGui.SameLine();
        bool mirror = _configuration.MirrorMode;
        if (ImGui.Checkbox("Mirror Mode", ref mirror))
        {
            _configuration.MirrorMode = mirror;
            _callbacks.SaveConfiguration();
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Mirrors face and hands like a reflection (your left eye/hand drives the character's right eye/hand on the left side of the screen). Uncheck for 1:1 anatomical matching (your left = character's left).");

        if (isCalibrating && pipelineResult is not null)
        {
            ImGui.ProgressBar(pipelineResult.CalibrationProgress, new Vector2(-1f, 0f), "Hold a relaxed neutral expression...");
        }

        // Brio IPC section
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Brio GPose Integration");
        bool brioAvailable = _callbacks.IsBrioAvailable();
        UiHelpers.StatusPill(
            brioAvailable ? "Brio IPC Ready" : "Brio Not Detected",
            brioAvailable ? StatusColors.Connected : StatusColors.Muted);

        ImGui.BeginDisabled(!brioAvailable || actor is null);
        if (ImGui.Button("Freeze Actor in Brio", Vector2.Zero) && actor is not null)
        {
            BrioActionResult res = _callbacks.FreezeBrioActor(actor);
            _brioActionSuccess = res.Success;
            _brioActionMessage = res.Message;
        }

        ImGui.SameLine();
        if (ImGui.Button("Bake Current Expression to Brio", Vector2.Zero) && actor is not null)
        {
            BrioActionResult res = _callbacks.BakeToBrio(actor);
            _brioActionSuccess = res.Success;
            _brioActionMessage = res.Message;
        }

        ImGui.EndDisabled();

        if (!string.IsNullOrWhiteSpace(_brioActionMessage))
        {
            UiHelpers.ColoredText(_brioActionSuccess ? StatusColors.Connected : StatusColors.Warning, _brioActionMessage);
        }

        // Hotkeys
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Hotkeys");
        DrawHotkeySelector("Calibrate Neutral", _configuration.CalibrateHotkey);
        DrawHotkeySelector("Freeze / Unfreeze Pose", _configuration.FreezePoseHotkey);
    }

    private void DrawTuningTab()
    {
        ImGui.Spacing();
        bool changed = false;

        ImGui.TextUnformatted("Expression Gains & Region Toggles");
        float strength = _configuration.ExpressionStrength;
        if (ImGui.SliderFloat("Expression Strength", ref strength, 0.2f, 2.0f, "%.2fx"))
        {
            _configuration.ExpressionStrength = strength;
            changed = true;
        }

        changed |= DrawRegionGainRow("Eyes", _configuration.EnableEyes, _configuration.EyesGain, v => _configuration.EnableEyes = v, v => _configuration.EyesGain = v);
        changed |= DrawRegionGainRow("Brows", _configuration.EnableBrows, _configuration.BrowsGain, v => _configuration.EnableBrows = v, v => _configuration.BrowsGain = v);
        changed |= DrawRegionGainRow("Mouth", _configuration.EnableMouth, _configuration.MouthGain, v => _configuration.EnableMouth = v, v => _configuration.MouthGain = v);
        changed |= DrawRegionGainRow("Jaw", _configuration.EnableJaw, _configuration.JawGain, v => _configuration.EnableJaw = v, v => _configuration.JawGain = v);
        changed |= DrawRegionGainRow("Eye Gaze", _configuration.EnableGaze, _configuration.GazeGain, v => _configuration.EnableGaze = v, v => _configuration.GazeGain = v);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Smoothing, Deadzone & Signal Shaping");

        MacroSettings macro = _configuration.MacroSettings;
        float smoothing = macro.Smoothing;
        float deadzone = macro.NeutralDeadzone;
        float mouthOpen = macro.MouthOpenThreshold;
        float eyeBlink = macro.EyeBlinkOffset;
        float smileBrow = macro.SmileBrowSensitivity;
        float headFollow = macro.HeadBodyFollow;

        if (ImGui.SliderFloat("Smoothing", ref smoothing, 0.0f, 1.0f, "%.2f"))
        {
            macro = macro with { Smoothing = smoothing };
            changed = true;
        }

        if (ImGui.SliderFloat("Neutral Deadzone", ref deadzone, 0.0f, 0.15f, "%.3f"))
        {
            macro = macro with { NeutralDeadzone = deadzone };
            changed = true;
        }

        if (ImGui.SliderFloat("Mouth Open Threshold", ref mouthOpen, 0.0f, 1.0f, "%.2f"))
        {
            macro = macro with { MouthOpenThreshold = mouthOpen };
            changed = true;
        }

        if (ImGui.SliderFloat("Eye Blink Offset", ref eyeBlink, 0.0f, 1.0f, "%.2f"))
        {
            macro = macro with { EyeBlinkOffset = eyeBlink };
            changed = true;
        }

        if (ImGui.SliderFloat("Smile & Brow Sensitivity", ref smileBrow, 0.0f, 1.0f, "%.2f"))
        {
            macro = macro with { SmileBrowSensitivity = smileBrow };
            changed = true;
        }

        if (ImGui.SliderFloat("Head & Neck Follow", ref headFollow, 0.0f, 1.0f, "%.2f"))
        {
            macro = macro with { HeadBodyFollow = headFollow };
            changed = true;
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Blink Link, Symmetry & Head Axes");

        int blinkLink = (int)_configuration.BlinkLinkMode;
        ImGui.SetNextItemWidth(220f);
        if (ImGui.Combo("Blink Link Mode", ref blinkLink, BlinkLinkLabels, BlinkLinkLabels.Length))
        {
            _configuration.BlinkLinkMode = (BlinkLinkMode)blinkLink;
            changed = true;
        }

        bool symmetry = _configuration.SideFaceSymmetry;
        if (ImGui.Checkbox("Side-Face Symmetry", ref symmetry))
        {
            _configuration.SideFaceSymmetry = symmetry;
            changed = true;
        }

        ImGui.SameLine();
        float symYaw = _configuration.SideFaceSymmetryYawDegrees;
        ImGui.SetNextItemWidth(140f);
        if (ImGui.SliderFloat("Yaw Deg##sym", ref symYaw, 5f, 60f, "%.0f°"))
        {
            _configuration.SideFaceSymmetryYawDegrees = symYaw;
            changed = true;
        }

        int lostMode = (int)_configuration.TrackingLostMode;
        ImGui.SetNextItemWidth(220f);
        if (ImGui.Combo("When Tracking Lost", ref lostMode, TrackingLostLabels, TrackingLostLabels.Length))
        {
            _configuration.TrackingLostMode = (TrackingLostMode)lostMode;
            changed = true;
        }

        bool invPitch = _configuration.InvertPitch;
        bool invYaw = _configuration.InvertYaw;
        bool invRoll = _configuration.InvertRoll;
        if (ImGui.Checkbox("Invert Pitch", ref invPitch))
        {
            _configuration.InvertPitch = invPitch;
            changed = true;
        }

        ImGui.SameLine();
        if (ImGui.Checkbox("Invert Yaw", ref invYaw))
        {
            _configuration.InvertYaw = invYaw;
            changed = true;
        }

        ImGui.SameLine();
        if (ImGui.Checkbox("Invert Roll", ref invRoll))
        {
            _configuration.InvertRoll = invRoll;
            changed = true;
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Hand Tracking");

        bool enableHands = _configuration.EnableHands;
        if (ImGui.Checkbox("Enable Hand Tracking##tuning", ref enableHands))
        {
            macro = macro with { EnableHands = enableHands };
            _configuration.MacroSettings = macro;
            _callbacks.SetHandTrackingEnabled(enableHands);
        }

        ImGui.BeginDisabled(!_configuration.EnableHands);

        float handsGain = _configuration.HandsGain;
        if (ImGui.SliderFloat("Hands Gain", ref handsGain, 0.0f, 1.5f, "%.2fx"))
        {
            _configuration.HandsGain = handsGain;
            changed = true;
        }

        bool enableArmFollow = _configuration.EnableArmFollow;
        if (ImGui.Checkbox("Arm Follow (Pose / 2-Bone IK)", ref enableArmFollow))
        {
            _configuration.EnableArmFollow = enableArmFollow;
            changed = true;
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Animates clavicles, upper arms, and forearms using Holistic Pose landmarks (falling back to 2-Bone IK). Uncheck to keep custom GPose/Brio arm poses while still animating wrists & fingers.");

        ImGui.BeginDisabled(!_configuration.EnableHolisticPose);
        bool enableUpperBodyLean = _configuration.EnableUpperBodyLean;
        if (ImGui.Checkbox("Upper Body / Spine Lean", ref enableUpperBodyLean))
        {
            _configuration.EnableUpperBodyLean = enableUpperBodyLean;
            changed = true;
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Subtly leans and twists the character's spine (j_sebo_a/b/c) to match your torso posture. Click Calibrate Neutral to zero a slightly angled chair or webcam.");
        ImGui.EndDisabled();

        bool enableWristRotation = _configuration.EnableWristRotation;
        if (ImGui.Checkbox("Wrist Rotation", ref enableWristRotation))
        {
            _configuration.EnableWristRotation = enableWristRotation;
            changed = true;
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Rotates wrists to match tracked hand orientation (clamped within ±75° of the forearm when Arm Follow is OFF).");

        float handSmoothing = _configuration.HandSmoothing;
        if (ImGui.SliderFloat("Hand Smoothing", ref handSmoothing, 0.0f, 1.0f, "%.2f"))
        {
            _configuration.HandSmoothing = handSmoothing;
            changed = true;
        }

        int dropMode = Math.Clamp((int)_configuration.HandDropMode, 0, HandDropLabels.Length - 1);
        ImGui.SetNextItemWidth(220f);
        if (ImGui.Combo("When Hands Drop", ref dropMode, HandDropLabels, HandDropLabels.Length))
        {
            _configuration.HandDropMode = (HandDropMode)dropMode;
            changed = true;
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Eliminates jarring snaps when hands leave frame or are occluded. While Pose sees your arms, fingers gently relax into a natural curve instead of resetting. Smooth Ease to Idle gently blends back; Hold Last Pose freezes arms and softens fingers; Natural Relaxed Rest lowers arms to relaxed sides.");

        ImGui.BeginDisabled(_configuration.HandDropMode == HandDropMode.HoldLastPose);
        float dropFadeSeconds = _configuration.HandDropFadeSeconds;
        ImGui.SetNextItemWidth(180f);
        if (ImGui.SliderFloat("Drop Transition Time", ref dropFadeSeconds, 0.3f, 3.0f, "%.2f s"))
        {
            _configuration.HandDropFadeSeconds = dropFadeSeconds;
            changed = true;
        }

        ImGui.EndDisabled();

        ImGui.EndDisabled();

        ImGui.Spacing();
        if (ImGui.Button("Reset Tuning Defaults", Vector2.Zero))
        {
            _configuration.ExpressionStrength = 1.0f;
            _configuration.EyesGain = 1.0f;
            _configuration.BrowsGain = 1.0f;
            _configuration.MouthGain = 1.0f;
            _configuration.JawGain = 1.0f;
            _configuration.GazeGain = 1.0f;
            _configuration.EnableEyes = true;
            _configuration.EnableBrows = true;
            _configuration.EnableMouth = true;
            _configuration.EnableJaw = true;
            _configuration.EnableGaze = true;
            _configuration.SideFaceSymmetry = true;
            _configuration.SideFaceSymmetryYawDegrees = 25.0f;
            _configuration.BlinkLinkMode = BlinkLinkMode.Auto;
            _configuration.TrackingLostMode = TrackingLostMode.FadeToNeutral;
            _configuration.InvertPitch = false;
            _configuration.InvertYaw = false;
            _configuration.InvertRoll = false;
            _configuration.HandsGain = 1.0f;
            _configuration.HandSmoothing = 0.5f;
            _configuration.EnableWristRotation = true;
            _configuration.EnableArmFollow = true;
            _configuration.EnableUpperBodyLean = true;
            _configuration.HandDropMode = HandDropMode.SmoothReturn;
            _configuration.HandDropFadeSeconds = 1.4f;
            macro = MacroSettings.Default with
            {
                EnableHands = _configuration.EnableHands,
                EnableHolisticPose = _configuration.EnableHolisticPose,
            };
            changed = true;
        }

        if (changed)
        {
            _configuration.MacroSettings = macro;
            _callbacks.SaveConfiguration();
        }
    }

    private void DrawStreamRigTab()
    {
        ImGui.Spacing();
        StreamRigSettings settings = _charaViewRigService.Settings;
        bool isOpen = _callbacks.IsStreamRigWindowOpen();

        if (ImGui.Button(isOpen ? "Close OBS Stream Rig Window" : "Open OBS Stream Rig Window", Vector2.Zero))
        {
            _callbacks.SetStreamRigWindowOpen(!isOpen);
        }

        ImGui.SameLine();
        if (ImGui.Button("Sync Local Player Gear", Vector2.Zero))
        {
            _charaViewRigService.RequestAppearanceSync();
        }

        ImGui.SameLine();
        UiHelpers.StatusPill(
            _charaViewRigService.IsCharacterReady ? "CharaView Ready" : _charaViewRigService.StatusMessage,
            _charaViewRigService.IsCharacterReady ? StatusColors.Connected : StatusColors.Muted);

        if (!string.IsNullOrWhiteSpace(_charaViewRigService.LastError))
        {
            UiHelpers.ColoredText(StatusColors.Error, _charaViewRigService.LastError);
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        bool changed = false;
        ImGui.TextUnformatted("OBS Cutout Window & Chroma-Key");

        bool borderless = settings.Borderless;
        if (ImGui.Checkbox("Borderless Window (Right-click window for menu)", ref borderless))
        {
            settings.Borderless = borderless;
            changed = true;
        }

        bool lockWindow = settings.LockWindow;
        if (ImGui.Checkbox("Lock Window Position & Size", ref lockWindow))
        {
            settings.LockWindow = lockWindow;
            changed = true;
        }

        bool hideWeapon = settings.HideWeapon;
        if (ImGui.Checkbox("Hide Weapon", ref hideWeapon))
        {
            settings.HideWeapon = hideWeapon;
            _charaViewRigService.MarkVisualSettingsDirty();
            changed = true;
        }

        int chromaPreset = (int)settings.ChromaPreset;
        ImGui.SetNextItemWidth(240f);
        if (ImGui.Combo("Chroma-Key Backdrop", ref chromaPreset, ChromaPresetLabels, ChromaPresetLabels.Length))
        {
            settings.ChromaPreset = (ChromaKeyPreset)chromaPreset;
            changed = true;
        }

        if (settings.ChromaPreset == ChromaKeyPreset.Custom)
        {
            Vector4 customColor = settings.CustomChromaColor;
            if (ImGui.ColorEdit4("Custom Chroma Color", ref customColor))
            {
                settings.CustomChromaColor = customColor;
                changed = true;
            }
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Camera Framing");
        ImGui.SameLine();
        if (ImGui.SmallButton("Reset##camReset"))
        {
            settings.ResetCameraDefaults();
            _charaViewRigService.RequestCameraReset();
            changed = true;
        }

        bool visualDirty = false;
        float zoom = settings.CameraZoom;
        if (ImGui.SliderFloat("Zoom", ref zoom, -1.5f, 1.5f, "%.2f"))
        {
            settings.CameraZoom = zoom;
            visualDirty = true;
        }

        float yaw = settings.CameraYawDegrees;
        if (ImGui.SliderFloat("Camera Yaw", ref yaw, -180f, 180f, "%.0f°"))
        {
            settings.CameraYawDegrees = yaw;
            visualDirty = true;
        }

        float pitch = settings.CameraPitchDegrees;
        if (ImGui.SliderFloat("Camera Pitch", ref pitch, -45f, 45f, "%.0f°"))
        {
            settings.CameraPitchDegrees = pitch;
            visualDirty = true;
        }

        float offX = settings.CameraOffsetX;
        if (ImGui.SliderFloat("Horizontal Offset", ref offX, -0.5f, 0.5f, "%.2f"))
        {
            settings.CameraOffsetX = offX;
            visualDirty = true;
        }

        float offY = settings.CameraOffsetY;
        if (ImGui.SliderFloat("Vertical Offset", ref offY, -0.5f, 0.5f, "%.2f"))
        {
            settings.CameraOffsetY = offY;
            visualDirty = true;
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();
        ImGui.TextUnformatted("Studio Lighting");
        ImGui.SameLine();
        if (ImGui.SmallButton("Reset##lightReset"))
        {
            settings.ResetLightingDefaults();
            visualDirty = true;
        }

        Vector3 dirColor = settings.DirectionalLightColor;
        if (ImGui.ColorEdit3("Directional Light", ref dirColor))
        {
            settings.DirectionalLightColor = dirColor;
            visualDirty = true;
        }

        float dirBright = settings.DirectionalLightBrightness;
        if (ImGui.SliderFloat("Directional Brightness", ref dirBright, 0f, 3f, "%.2f"))
        {
            settings.DirectionalLightBrightness = dirBright;
            visualDirty = true;
        }

        int dirVert = settings.DirectionalLightVerticalAngle;
        if (ImGui.SliderInt("Light Vertical Angle", ref dirVert, -90, 90, "%d°"))
        {
            settings.DirectionalLightVerticalAngle = dirVert;
            visualDirty = true;
        }

        int dirHoriz = settings.DirectionalLightHorizontalAngle;
        if (ImGui.SliderInt("Light Horizontal Angle", ref dirHoriz, -180, 180, "%d°"))
        {
            settings.DirectionalLightHorizontalAngle = dirHoriz;
            visualDirty = true;
        }

        Vector3 ambColor = settings.AmbientLightColor;
        if (ImGui.ColorEdit3("Ambient Light", ref ambColor))
        {
            settings.AmbientLightColor = ambColor;
            visualDirty = true;
        }

        float ambBright = settings.AmbientLightBrightness;
        if (ImGui.SliderFloat("Ambient Brightness", ref ambBright, 0f, 2f, "%.2f"))
        {
            settings.AmbientLightBrightness = ambBright;
            visualDirty = true;
        }

        if (visualDirty)
        {
            _charaViewRigService.MarkVisualSettingsDirty();
            changed = true;
        }

        if (changed)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private static bool DrawRegionGainRow(
        string label,
        bool enabled,
        float gain,
        Action<bool> setEnabled,
        Action<float> setGain)
    {
        bool changed = false;
        bool isEnabled = enabled;
        if (ImGui.Checkbox($"##en{label}", ref isEnabled))
        {
            setEnabled(isEnabled);
            enabled = isEnabled;
            changed = true;
        }

        ImGui.SameLine();
        ImGui.BeginDisabled(!enabled);
        float value = gain;
        if (ImGui.SliderFloat($"{label} Gain", ref value, 0.0f, 2.0f, "%.2fx"))
        {
            setGain(value);
            changed = true;
        }

        ImGui.EndDisabled();
        return changed;
    }

    private void DrawHotkeySelector(string label, HotkeyBinding binding)
    {
        int keyIndex = 0;
        for (int i = 0; i < HotkeyOptions.Length; i++)
        {
            if (HotkeyOptions[i].VirtualKey == binding.VirtualKey)
            {
                keyIndex = i;
                break;
            }
        }

        bool changed = false;
        ImGui.SetNextItemWidth(110f);
        if (ImGui.Combo($"{label}##hk{label}", ref keyIndex, HotkeyItemsString))
        {
            binding.VirtualKey = HotkeyOptions[keyIndex].VirtualKey;
            changed = true;
        }

        ImGui.SameLine();
        bool ctrl = binding.Ctrl;
        if (ImGui.Checkbox($"Ctrl##ctrl{label}", ref ctrl))
        {
            binding.Ctrl = ctrl;
            changed = true;
        }

        ImGui.SameLine();
        bool shift = binding.Shift;
        if (ImGui.Checkbox($"Shift##shift{label}", ref shift))
        {
            binding.Shift = shift;
            changed = true;
        }

        ImGui.SameLine();
        bool alt = binding.Alt;
        if (ImGui.Checkbox($"Alt##alt{label}", ref alt))
        {
            binding.Alt = alt;
            changed = true;
        }

        if (changed)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private void EnsureCamerasEnumerated()
    {
        if (!_camerasInitialized)
        {
            RefreshCameras();
        }
    }

    private void RefreshCameras()
    {
        _camerasInitialized = true;
        _cameraDevices = MediaFoundationCamera.EnumerateDevices();
        if (_cameraDevices.Count > 0 && string.IsNullOrWhiteSpace(_configuration.WebcamDeviceSymbolicLink))
        {
            _configuration.WebcamDeviceSymbolicLink = _cameraDevices[0].SymbolicLink;
        }

        RefreshModesForCurrentCamera();
    }

    private void RefreshModesForCurrentCamera()
    {
        string link = _configuration.WebcamDeviceSymbolicLink;
        if (string.IsNullOrWhiteSpace(link) && _cameraDevices.Count > 0)
        {
            link = _cameraDevices[0].SymbolicLink;
        }

        if (string.IsNullOrWhiteSpace(link))
        {
            _cameraModes = [];
            _modesLoadedForSymbolicLink = string.Empty;
            return;
        }

        _modesLoadedForSymbolicLink = link;
        _cameraModes = MediaFoundationCamera.EnumerateModes(link);
    }

    private int ResolveSelectedCameraIndex()
    {
        if (_cameraDevices.Count == 0)
        {
            return -1;
        }

        for (int i = 0; i < _cameraDevices.Count; i++)
        {
            if (string.Equals(_cameraDevices[i].SymbolicLink, _configuration.WebcamDeviceSymbolicLink, StringComparison.OrdinalIgnoreCase))
            {
                if (!string.Equals(_modesLoadedForSymbolicLink, _cameraDevices[i].SymbolicLink, StringComparison.OrdinalIgnoreCase))
                {
                    RefreshModesForCurrentCamera();
                }

                return i;
            }
        }

        return 0;
    }

    private int ResolveSelectedModeIndex()
    {
        if (_cameraModes.Count == 0 || string.IsNullOrWhiteSpace(_configuration.WebcamPreferredModeKey))
        {
            return -1;
        }

        for (int i = 0; i < _cameraModes.Count; i++)
        {
            if (string.Equals(_cameraModes[i].ModeKey, _configuration.WebcamPreferredModeKey, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }

    private void SetCameraPreviewEnabled(bool enabled)
    {
        _showCameraPreview = enabled;
        NativeWebcamProvider? webcam = _callbacks.GetNativeWebcamProvider();
        if (webcam is not null)
        {
            webcam.EnablePreview = enabled;
        }

        if (!enabled)
        {
            ReleasePreviewTexture();
        }
    }

    private void ReleasePreviewTexture()
    {
        _previewTexture?.Dispose();
        _previewTexture = null;
        _lastPreviewSequence = -1;
    }

    private void RunAsyncAction(Func<Task> action, string successMessage)
    {
        _isBusy = true;
        _statusNotice = string.Empty;
        _statusError = string.Empty;

        _ = Task.Run(async () =>
        {
            try
            {
                await action().ConfigureAwait(false);
                _statusNotice = successMessage;
            }
            catch (Exception ex)
            {
                _statusError = ex.Message;
            }
            finally
            {
                _isBusy = false;
            }
        });
    }

    private static string FormatProfileLabel(ProfileListEntry entry)
    {
        string kindTag = entry.HasFaceRig ? "Posegraph Rig" : "Template";
        return $"{entry.Name} [{kindTag}]";
    }

    private static void DrawWarningBanner(string message)
    {
        ImGui.PushStyleColor(ImGuiCol.ChildBg, WarningBannerBg);
        ImGui.PushStyleColor(ImGuiCol.Border, WarningBannerBorder);
        if (ImGui.BeginChild($"##warn{message.GetHashCode()}", new Vector2(0f, 34f), true, ImGuiWindowFlags.NoScrollbar))
        {
            UiHelpers.ColoredText(StatusColors.Warning, $"! {message}");
        }

        ImGui.EndChild();
        ImGui.PopStyleColor(2);
    }

    private static string BuildHotkeyItems()
    {
        var sb = new System.Text.StringBuilder();
        for (int i = 0; i < HotkeyOptions.Length; i++)
        {
            sb.Append(HotkeyOptions[i].Label).Append('\0');
        }

        sb.Append('\0');
        return sb.ToString();
    }

    private readonly record struct HotkeyOption(string Label, int VirtualKey);
}
