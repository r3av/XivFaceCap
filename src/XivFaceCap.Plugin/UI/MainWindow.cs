using System.Globalization;
using System.Numerics;
using System.Text;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Windowing;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Lightweight profile metadata entry displayed in UI profile selectors and onboarding matching.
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
    Func<Task> RestartTrackingSourceAsync,
    Action TriggerCalibrate,
    Action ResetCalibration,
    Action ToggleFreezePose,
    Action<string> SelectProfileById,
    Action ReloadProfiles,
    Action OpenProfilesFolder,
    Action OpenWebTrackerInBrowser,
    Func<IReadOnlyList<ProfileListEntry>> GetAvailableProfiles,
    Func<TrackingConnectionStatus> GetConnectionStatus,
    Func<TrackingPipelineResult?> GetLatestPipelineResult,
    Func<bool> IsLiveHookEnabled,
    Action<bool> SetLiveHookEnabled,
    Func<bool> IsJawOnlyTestMode,
    Action<bool> SetJawOnlyTestMode,
    Func<bool> IsPoseLocked,
    Func<bool> IsGposeLookAtCameraActive,
    Func<bool> IsActiveProfileLegacyDirty,
    Func<string> GetActiveHookStage,
    Func<int> GetLastAppliedBoneCount,
    Func<ResolvedGposeActor?, (bool HasConflict, string Message)> GetBrioConflict,
    Func<bool> IsBrioAvailable,
    Func<string> GetBrioStatusMessage,
    Func<ResolvedGposeActor, BrioActionResult> FreezeBrioActor,
    Func<ResolvedGposeActor, BrioActionResult> BakeToBrio);

/// <summary>
/// Primary compact VTuber control window hosting the first-run wizard, Live controls,
/// Connection diagnostics, and Debug tab.
/// </summary>
public sealed class MainWindow : Window
{
    private const int MinPort = 1;
    private const int MaxPort = 65535;
    private const float IndicatorRadius = 5.5f;

    private static readonly Vector4 FreezeActiveButtonColor = new(0.84f, 0.44f, 0.12f, 1.0f);
    private static readonly Vector4 FreezeActiveButtonHovered = new(0.92f, 0.52f, 0.18f, 1.0f);
    private static readonly Vector4 FreezeActiveButtonActive = new(0.74f, 0.36f, 0.08f, 1.0f);
    private static readonly Vector4 IndicatorBgColor = new(0.16f, 0.18f, 0.22f, 1.0f);
    private static readonly Vector4 IndicatorOutlineColor = new(0.45f, 0.48f, 0.54f, 0.85f);
    private static readonly Vector4 WarningBannerBg = new(0.96f, 0.56f, 0.18f, 0.14f);
    private static readonly Vector4 WarningBannerBorder = new(0.96f, 0.56f, 0.18f, 0.65f);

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

    private static readonly ImGuiTableFlags MacroTableFlags =
        ImGuiTableFlags.NoSavedSettings |
        ImGuiTableFlags.SizingStretchProp;

    private readonly Configuration _configuration;
    private readonly GposeActorService _gposeActorService;
    private readonly SkeletonScanner _skeletonScanner;
    private readonly DebugTab _debugTab;
    private readonly NetworkDiagnostics _networkDiagnostics;
    private readonly OnboardingWizard _onboardingWizard;
    private readonly MainWindowCallbacks _callbacks;

    private bool _forceWizard;
    private bool _isRestarting;
    private string _connectionNotice = string.Empty;
    private string _connectionError = string.Empty;
    private string _copyNotice = string.Empty;
    private string _brioActionMessage = string.Empty;
    private bool _brioActionSuccess;

    public MainWindow(
        Configuration configuration,
        GposeActorService gposeActorService,
        SkeletonScanner skeletonScanner,
        DebugTab debugTab,
        NetworkDiagnostics networkDiagnostics,
        OnboardingWizard onboardingWizard,
        MainWindowCallbacks callbacks)
        : base("XivFaceCap###XivFaceCapMain")
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(gposeActorService);
        ArgumentNullException.ThrowIfNull(skeletonScanner);
        ArgumentNullException.ThrowIfNull(debugTab);
        ArgumentNullException.ThrowIfNull(networkDiagnostics);
        ArgumentNullException.ThrowIfNull(onboardingWizard);
        ArgumentNullException.ThrowIfNull(callbacks);

        _configuration = configuration;
        _gposeActorService = gposeActorService;
        _skeletonScanner = skeletonScanner;
        _debugTab = debugTab;
        _networkDiagnostics = networkDiagnostics;
        _onboardingWizard = onboardingWizard;
        _callbacks = callbacks;

        Size = new Vector2(560f, 620f);
        SizeCondition = ImGuiCond.FirstUseEver;
        SizeConstraints = new WindowSizeConstraints
        {
            MinimumSize = new Vector2(460f, 440f),
            MaximumSize = new Vector2(1920f, 1440f),
        };
        RespectCloseHotkey = false;
    }

    public override void Draw()
    {
        if (!_configuration.WizardCompleted || _forceWizard)
        {
            _onboardingWizard.Draw(() => _forceWizard = false);
            return;
        }

        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        TrackingConnectionStatus status = _callbacks.GetConnectionStatus();
        TrackingPipelineResult? pipelineResult = _callbacks.GetLatestPipelineResult();

        DrawHeader(actor, status, pipelineResult);
        DrawConflictBanners(actor);

        ImGui.Spacing();
        if (ImGui.BeginTabBar("##xivFaceCapMainTabs", ImGuiTabBarFlags.None))
        {
            if (ImGui.BeginTabItem("Live", ImGuiTabItemFlags.None))
            {
                DrawLiveTab(actor, pipelineResult);
                ImGui.EndTabItem();
            }

            if (ImGui.BeginTabItem("Webcam", ImGuiTabItemFlags.None))
            {
                DrawWebcamTab(status);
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

    internal static string FormatConnectionLabel(TrackingConnectionStatus status)
    {
        return status.State switch
        {
            TrackingConnectionState.Connected =>
                string.Create(CultureInfo.InvariantCulture, $"Connected · {status.FramesPerSecond:0} FPS"),
            TrackingConnectionState.Listening => "Waiting…",
            TrackingConnectionState.Faulted => "Error",
            TrackingConnectionState.Stopped => "Stopped",
            _ => "Stopped",
        };
    }

    internal static int GetActivePort(Configuration configuration)
    {
        return Math.Clamp(configuration.WebTrackerPort, MinPort, MaxPort);
    }

    internal static void ClampActiveSourceInputs(Configuration configuration)
    {
        configuration.WebTrackerPort = Math.Clamp(configuration.WebTrackerPort, MinPort, MaxPort);
    }

    internal static string FormatHotkey(HotkeyBinding binding)
    {
        if (binding.VirtualKey <= 0)
        {
            return string.Empty;
        }

        var builder = new StringBuilder();
        if (binding.Ctrl)
        {
            builder.Append("Ctrl+");
        }

        if (binding.Shift)
        {
            builder.Append("Shift+");
        }

        if (binding.Alt)
        {
            builder.Append("Alt+");
        }

        builder.Append(GetVirtualKeyLabel(binding.VirtualKey));
        return builder.ToString();
    }

    private void DrawHeader(
        ResolvedGposeActor? actor,
        TrackingConnectionStatus status,
        TrackingPipelineResult? pipelineResult)
    {
        UiHelpers.StatusPill(FormatConnectionLabel(status), UiHelpers.GetConnectionColor(status.State));
        ImGui.SameLine();
        UiHelpers.ColoredText(StatusColors.Muted, "|");
        ImGui.SameLine();

        bool isGPosing = _gposeActorService.IsGPosing;
        UiHelpers.StatusPill(
            isGPosing ? "In GPose" : "Not in GPose",
            isGPosing ? StatusColors.Connected : StatusColors.Muted);

        if (actor is not null && !string.IsNullOrWhiteSpace(actor.Name))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Muted, $"({actor.Name})");
        }

        if (_skeletonScanner.BootstrapStatus.State == AutoBootstrapState.Running)
        {
            ImGui.SameLine();
            UiHelpers.StatusPill("Bootstrapping…", StatusColors.Listening);
        }

        ImGui.Spacing();

        string calibHotkey = FormatHotkey(_configuration.CalibrateHotkey);
        string calibLabel = string.IsNullOrEmpty(calibHotkey)
            ? "Calibrate###headerCalibrate"
            : $"Calibrate [{calibHotkey}]###headerCalibrate";
        if (ImGui.Button(calibLabel, Vector2.Zero))
        {
            _callbacks.TriggerCalibrate();
        }

        ImGui.SameLine();

        bool isLocked = _callbacks.IsPoseLocked();
        string freezeHotkey = FormatHotkey(_configuration.FreezePoseHotkey);
        string freezePrefix = isLocked ? "Unlock Pose" : "Freeze Pose";
        string freezeLabel = string.IsNullOrEmpty(freezeHotkey)
            ? $"{freezePrefix}###headerFreeze"
            : $"{freezePrefix} [{freezeHotkey}]###headerFreeze";

        if (isLocked)
        {
            ImGui.PushStyleColor(ImGuiCol.Button, FreezeActiveButtonColor);
            ImGui.PushStyleColor(ImGuiCol.ButtonHovered, FreezeActiveButtonHovered);
            ImGui.PushStyleColor(ImGuiCol.ButtonActive, FreezeActiveButtonActive);
        }

        if (ImGui.Button(freezeLabel, Vector2.Zero))
        {
            _callbacks.ToggleFreezePose();
        }

        if (isLocked)
        {
            ImGui.PopStyleColor(3);
        }

        ImGui.SameLine();
        if (ImGui.Button("Open Profiles Folder", Vector2.Zero))
        {
            _callbacks.OpenProfilesFolder();
        }

        if (pipelineResult is { IsCalibrating: true })
        {
            float progress = ClampUnit(pipelineResult.CalibrationProgress);
            string overlay = string.Create(CultureInfo.InvariantCulture, $"Calibrating neutral pose… {progress * 100f:0}%");
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), overlay);
        }

        DrawBrioRow(actor);
    }

    private void DrawBrioRow(ResolvedGposeActor? actor)
    {
        bool brioAvailable = _callbacks.IsBrioAvailable();
        string brioStatus = _callbacks.GetBrioStatusMessage();
        bool canRunAction = brioAvailable && actor is not null;

        ImGui.AlignTextToFramePadding();
        UiHelpers.ColoredText(StatusColors.Muted, "Brio:");
        ImGui.SameLine();

        ImGui.BeginDisabled(!canRunAction);
        if (ImGui.Button("Bake Expression to Brio", Vector2.Zero) && actor is not null)
        {
            BrioActionResult result = _callbacks.BakeToBrio(actor);
            _brioActionSuccess = result.Success;
            _brioActionMessage = result.Message;
        }

        ShowBrioTooltip(brioAvailable, actor is not null, brioStatus, "Writes a one-shot snapshot of the current facial expression into Brio.");

        ImGui.SameLine();
        if (ImGui.Button("Freeze Actor", Vector2.Zero) && actor is not null)
        {
            BrioActionResult result = _callbacks.FreezeBrioActor(actor);
            _brioActionSuccess = result.Success;
            _brioActionMessage = result.Message;
        }

        ShowBrioTooltip(brioAvailable, actor is not null, brioStatus, "Asks Brio to freeze the active GPose actor.");
        ImGui.EndDisabled();

        if (!string.IsNullOrWhiteSpace(brioStatus))
        {
            ImGui.SameLine();
            UiHelpers.HelpMarker(brioStatus);
        }

        if (!string.IsNullOrWhiteSpace(_brioActionMessage))
        {
            UiHelpers.ColoredText(
                _brioActionSuccess ? StatusColors.Connected : StatusColors.Warning,
                _brioActionMessage);
        }
    }

    private void DrawConflictBanners(ResolvedGposeActor? actor)
    {
        bool lookAtCamera = _callbacks.IsGposeLookAtCameraActive();
        (bool hasBrioConflict, string brioConflictMessage) = _callbacks.GetBrioConflict(actor);

        if (!lookAtCamera && !hasBrioConflict)
        {
            return;
        }

        ImGui.Spacing();
        if (lookAtCamera)
        {
            DrawWarningBanner(
                "lookAtCam",
                "GPose \"Look at camera\" / \"Face camera\" is active. Disable it in GPose Camera Settings so head tracking is not overridden.");
        }

        if (hasBrioConflict)
        {
            string message = string.IsNullOrWhiteSpace(brioConflictMessage)
                ? "Brio posing or face control conflict detected. Disable overlapping Brio face controls if expressions jitter."
                : brioConflictMessage;
            DrawWarningBanner("brioConflict", message);
        }
    }

    private void DrawLiveTab(ResolvedGposeActor? actor, TrackingPipelineResult? pipelineResult)
    {
        ImGui.Spacing();

        bool liveHookEnabled = _callbacks.IsLiveHookEnabled();
        if (ImGui.Checkbox("Enable Live GPose Tracking", ref liveHookEnabled))
        {
            _callbacks.SetLiveHookEnabled(liveHookEnabled);
        }

        bool mirrorMode = _configuration.MirrorMode;
        if (ImGui.Checkbox("Mirror Mode (Character mirrors you)", ref mirrorMode))
        {
            _configuration.MirrorMode = mirrorMode;
            _configuration.MacroSettings = (_configuration.MacroSettings with { MirrorMode = mirrorMode }).Clamp();
            _callbacks.SaveConfiguration();
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("When enabled, turning, winking, raising arms, or moving hands behaves like looking into a mirror (pitch stays natural; yaw, roll, gaze, expressions, and left/right limbs mirror).");

        bool invertPitch = _configuration.InvertPitch;
        if (ImGui.Checkbox("Invert Pitch", ref invertPitch))
        {
            _configuration.InvertPitch = invertPitch;
            _callbacks.SaveConfiguration();
        }

        ImGui.SameLine();
        bool invertYaw = _configuration.InvertYaw;
        if (ImGui.Checkbox("Invert Yaw", ref invertYaw))
        {
            _configuration.InvertYaw = invertYaw;
            _callbacks.SaveConfiguration();
        }

        ImGui.SameLine();
        bool invertRoll = _configuration.InvertRoll;
        if (ImGui.Checkbox("Invert Roll", ref invertRoll))
        {
            _configuration.InvertRoll = invertRoll;
            _callbacks.SaveConfiguration();
        }

        bool jawOnly = _callbacks.IsJawOnlyTestMode();
        if (ImGui.Checkbox("Jaw-Only Test Mode (j_f_ago)", ref jawOnly))
        {
            _callbacks.SetJawOnlyTestMode(jawOnly);
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("Limits live pose writes to the jaw bone (j_f_ago) for safe incremental orientation and hook verification.");

        ImGui.Spacing();
        DrawProfileSelectorRow(actor);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawMacroSliders(pipelineResult);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawExpressionGainsSection();

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawBodyAndHandSection(pipelineResult);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawEyeBlinkLinkerSection(pipelineResult);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawTrackingLostSection(pipelineResult);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawHotkeysSection();
    }

    private void DrawExpressionGainsSection()
    {
        if (!ImGui.CollapsingHeader("Expression Strength & Region Gains", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        bool changed = false;

        float strength = _configuration.ExpressionStrength;
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Overall Strength:");
        ImGui.SameLine(145f);
        ImGui.SetNextItemWidth(Math.Max(120f, ImGui.GetContentRegionAvail().X - 10f));
        if (ImGui.SliderFloat("##exprStrengthOverall", ref strength, 0.0f, 2.0f, "%.2fx"))
        {
            _configuration.ExpressionStrength = strength;
            changed = true;
        }

        if (ImGui.IsItemClicked(ImGuiMouseButton.Right))
        {
            _configuration.ExpressionStrength = 1.0f;
            changed = true;
        }

        if (ImGui.IsItemHovered())
        {
            ImGui.SetTooltip("Multiplies all expression regions (right-click any gain slider to reset to 1.00x).");
        }

        ImGui.Spacing();
        if (ImGui.BeginTable("##exprRegionGainsTable", 3, MacroTableFlags))
        {
            ImGui.TableSetupColumn("Enable", ImGuiTableColumnFlags.WidthFixed, 92f);
            ImGui.TableSetupColumn("Gain", ImGuiTableColumnFlags.WidthStretch, 1.0f);
            ImGui.TableSetupColumn("Reset", ImGuiTableColumnFlags.WidthFixed, 48f);

            changed |= DrawRegionGainRow("Eyes", "eyelids/blinks/squint", _configuration.EnableEyes, v => _configuration.EnableEyes = v, _configuration.EyesGain, v => _configuration.EyesGain = v);
            changed |= DrawRegionGainRow("Brows", "inner/outer/down", _configuration.EnableBrows, v => _configuration.EnableBrows = v, _configuration.BrowsGain, v => _configuration.BrowsGain = v);
            changed |= DrawRegionGainRow("Mouth", "lips/smile/frown/cheek/nose", _configuration.EnableMouth, v => _configuration.EnableMouth = v, _configuration.MouthGain, v => _configuration.MouthGain = v);
            changed |= DrawRegionGainRow("Jaw", "jaw open/shift", _configuration.EnableJaw, v => _configuration.EnableJaw = v, _configuration.JawGain, v => _configuration.JawGain = v);
            changed |= DrawRegionGainRow("Gaze", "eyeball rotation", _configuration.EnableGaze, v => _configuration.EnableGaze = v, _configuration.GazeGain, v => _configuration.GazeGain = v);

            ImGui.EndTable();
        }

        ImGui.Spacing();
        bool symmetry = _configuration.SideFaceSymmetry;
        if (ImGui.Checkbox("Side-Face Symmetry Completion", ref symmetry))
        {
            _configuration.SideFaceSymmetry = symmetry;
            changed = true;
        }

        ImGui.SameLine();
        UiHelpers.HelpMarker("When your head turns sideways past the yaw threshold, mirrors the camera-facing side onto the occluded side so smiles and brows stay balanced.");

        if (_configuration.SideFaceSymmetry)
        {
            float yawThreshold = _configuration.SideFaceSymmetryYawDegrees;
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted("Symmetry Yaw:");
            ImGui.SameLine(145f);
            ImGui.SetNextItemWidth(Math.Max(120f, ImGui.GetContentRegionAvail().X - 10f));
            if (ImGui.SliderFloat("##sideFaceSymYaw", ref yawThreshold, 10.0f, 60.0f, "%.0f°"))
            {
                _configuration.SideFaceSymmetryYawDegrees = yawThreshold;
                changed = true;
            }
        }

        if (changed)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private static bool DrawRegionGainRow(
        string label,
        string tooltip,
        bool enabled,
        Action<bool> setEnabled,
        float gain,
        Action<float> setGain)
    {
        bool changed = false;
        ImGui.TableNextRow();

        ImGui.TableNextColumn();
        bool localEnabled = enabled;
        if (ImGui.Checkbox($"{label}##regionEn_{label}", ref localEnabled))
        {
            setEnabled(localEnabled);
            changed = true;
        }

        if (ImGui.IsItemHovered())
        {
            ImGui.SetTooltip($"Enable or mute {tooltip}.");
        }

        ImGui.TableNextColumn();
        ImGui.BeginDisabled(!localEnabled);
        ImGui.SetNextItemWidth(-1f);
        float localGain = gain;
        if (ImGui.SliderFloat($"##regionGain_{label}", ref localGain, 0.0f, 2.0f, "%.2fx"))
        {
            setGain(localGain);
            changed = true;
        }

        if (ImGui.IsItemClicked(ImGuiMouseButton.Right))
        {
            setGain(1.0f);
            changed = true;
        }

        ImGui.EndDisabled();

        ImGui.TableNextColumn();
        if (ImGui.SmallButton($"1.0x##regionRst_{label}"))
        {
            setGain(1.0f);
            changed = true;
        }

        return changed;
    }

    private void DrawBodyAndHandSection(TrackingPipelineResult? pipelineResult)
    {
        if (!ImGui.CollapsingHeader("Body & Hand Tracking (MediaPipe)", ImGuiTreeNodeFlags.DefaultOpen))
        {
            return;
        }

        BodyPoseOutput? body = pipelineResult?.BodyPose;
        bool bodyTracked = body is not null && (body.SpineWeight > 0.05f || body.LeftArm.UpperArmWeight > 0.05f || body.RightArm.UpperArmWeight > 0.05f);
        bool leftHandTracked = body is { LeftHand.Weight: > 0.05f };
        bool rightHandTracked = body is { RightHand.Weight: > 0.05f };

        UiHelpers.StatusPill(
            bodyTracked ? "Body: Tracked" : (_configuration.EnableBody ? "Body: Waiting" : "Body: Off"),
            bodyTracked ? StatusColors.Connected : (_configuration.EnableBody ? StatusColors.Listening : StatusColors.Muted));
        ImGui.SameLine();
        string handsLabel = (leftHandTracked, rightHandTracked) switch
        {
            (true, true) => "Hands: L + R",
            (true, false) => "Hands: Left",
            (false, true) => "Hands: Right",
            _ => _configuration.EnableHands ? "Hands: Waiting" : "Hands: Off",
        };
        UiHelpers.StatusPill(
            handsLabel,
            (leftHandTracked || rightHandTracked) ? StatusColors.Connected : (_configuration.EnableHands ? StatusColors.Listening : StatusColors.Muted));

        ImGui.Spacing();
        bool changed = false;

        if (ImGui.BeginTable("##bodyHandGainsTable", 3, MacroTableFlags))
        {
            ImGui.TableSetupColumn("Enable", ImGuiTableColumnFlags.WidthFixed, 92f);
            ImGui.TableSetupColumn("Gain", ImGuiTableColumnFlags.WidthStretch, 1.0f);
            ImGui.TableSetupColumn("Reset", ImGuiTableColumnFlags.WidthFixed, 48f);

            changed |= DrawClampedRegionGainRow(
                "Body",
                "spine, clavicles, upper arms, forearms",
                _configuration.EnableBody,
                v => _configuration.EnableBody = v,
                _configuration.BodyGain,
                v => _configuration.BodyGain = v,
                maxGain: 1.5f);
            changed |= DrawClampedRegionGainRow(
                "Hands",
                "wrists and articulated fingers",
                _configuration.EnableHands,
                v => _configuration.EnableHands = v,
                _configuration.HandsGain,
                v => _configuration.HandsGain = v,
                maxGain: 1.5f);

            ImGui.EndTable();
        }

        ImGui.BeginDisabled(!_configuration.EnableBody);
        bool spine = _configuration.EnableSpineTracking;
        if (ImGui.Checkbox("Spine / Torso", ref spine))
        {
            _configuration.EnableSpineTracking = spine;
            changed = true;
        }

        ImGui.SameLine();
        bool arms = _configuration.EnableArmTracking;
        if (ImGui.Checkbox("Arms & Forearms", ref arms))
        {
            _configuration.EnableArmTracking = arms;
            changed = true;
        }

        ImGui.EndDisabled();
        ImGui.SameLine();
        UiHelpers.HelpMarker("Disable Arms & Forearms to animate fingers only while keeping a custom GPose arm pose.");

        if (changed)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private static bool DrawClampedRegionGainRow(
        string label,
        string tooltip,
        bool enabled,
        Action<bool> setEnabled,
        float gain,
        Action<float> setGain,
        float maxGain)
    {
        bool changed = false;
        ImGui.TableNextRow();

        ImGui.TableNextColumn();
        bool localEnabled = enabled;
        if (ImGui.Checkbox($"{label}##bodyEn_{label}", ref localEnabled))
        {
            setEnabled(localEnabled);
            changed = true;
        }

        if (ImGui.IsItemHovered())
        {
            ImGui.SetTooltip($"Enable or mute {tooltip}.");
        }

        ImGui.TableNextColumn();
        ImGui.BeginDisabled(!localEnabled);
        ImGui.SetNextItemWidth(-1f);
        float localGain = Math.Clamp(gain, 0.0f, maxGain);
        if (ImGui.SliderFloat($"##bodyGain_{label}", ref localGain, 0.0f, maxGain, "%.2fx"))
        {
            setGain(localGain);
            changed = true;
        }

        if (ImGui.IsItemClicked(ImGuiMouseButton.Right))
        {
            setGain(1.0f);
            changed = true;
        }

        ImGui.EndDisabled();

        ImGui.TableNextColumn();
        if (ImGui.SmallButton($"1.0x##bodyRst_{label}"))
        {
            setGain(1.0f);
            changed = true;
        }

        return changed;
    }

    private void DrawProfileSelectorRow(ResolvedGposeActor? actor)
    {
        IReadOnlyList<ProfileListEntry> profiles = _callbacks.GetAvailableProfiles();
        ProfileListEntry? activeEntry = FindActiveProfileEntry(profiles, _configuration.ActiveProfileId);
        bool hasLoadedExpressions = activeEntry is { EntryCount: > 0 };
        bool legacyDirty = _callbacks.IsActiveProfileLegacyDirty();

        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Profile:");
        ImGui.SameLine();

        ImGui.SetNextItemWidth(Math.Max(140f, ImGui.GetContentRegionAvail().X - 210f));
        if (profiles.Count == 0)
        {
            int emptyIndex = 0;
            ImGui.BeginDisabled(true);
            ImGui.Combo("##activeProfileCombo", ref emptyIndex, "(No profiles found)\0\0");
            ImGui.EndDisabled();
        }
        else
        {
            int selectedIndex = FindProfileIndex(profiles, _configuration.ActiveProfileId);
            string items = BuildNullSeparatedItems(profiles);
            if (ImGui.Combo("##activeProfileCombo", ref selectedIndex, items)
                && selectedIndex >= 0
                && selectedIndex < profiles.Count)
            {
                string selectedId = profiles[selectedIndex].Id;
                _configuration.ActiveProfileId = selectedId;
                _callbacks.SelectProfileById(selectedId);
                _callbacks.SaveConfiguration();
            }
        }

        ImGui.SameLine();
        if (ImGui.Button("Reload", Vector2.Zero))
        {
            _callbacks.ReloadProfiles();
        }

        ImGui.SameLine();
        if (ImGui.Button("Re-run Setup Wizard", Vector2.Zero))
        {
            _onboardingWizard.Reset();
            _forceWizard = true;
        }

        AutoBootstrapStatus status = _skeletonScanner.BootstrapStatus;
        bool isRunning = status.State == AutoBootstrapState.Running;

        if (activeEntry is { HasFaceRig: true })
        {
            UiHelpers.StatusPill("Posegraph Geometric Rig", StatusColors.Connected);
        }

        if (legacyDirty)
        {
            ImGui.Spacing();
            DrawWarningBanner(
                "legacyProfileWarn",
                "Active profile contains legacy non-facial bones (e.g., head/neck). XivFaceCap is ignoring them automatically for safety, but please click \"Re-scan Face\" in GPose for clean bone matching.");
        }
        else if (!hasLoadedExpressions)
        {
            ImGui.Spacing();
            DrawWarningBanner(
                "emptyProfileWarn",
                "Active profile has 0 facial expression mappings. Head tracking still works, but mouth, jaw, blinking, and smiles require running \"Scan Face (Posegraph)\" in GPose.");
        }

        ImGui.Spacing();
        string scanButtonLabel = hasLoadedExpressions ? "Re-scan Face" : "Scan Face (Posegraph)";
        ImGui.BeginDisabled(actor is null || isRunning);
        if (ImGui.Button($"{scanButtonLabel}###liveScanFaceBtn", Vector2.Zero) && actor is not null)
        {
            _skeletonScanner.StartAutoBootstrap(actor);
        }

        ImGui.EndDisabled();
        if (actor is null)
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Muted, "Enter GPose and select a character to scan.");
        }
        else if (isRunning)
        {
            ImGui.SameLine();
            if (ImGui.Button("Cancel Scan###liveCancelScanBtn", Vector2.Zero))
            {
                _skeletonScanner.CancelAutoBootstrap();
            }
        }

        if (status.State is AutoBootstrapState.Running or AutoBootstrapState.Completed)
        {
            float progress = status.TotalSteps > 0
                ? Math.Clamp((float)status.CompletedSteps / status.TotalSteps, 0f, 1f)
                : (status.State == AutoBootstrapState.Completed ? 1f : 0f);
            string overlay = status.TotalSteps > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{status.CompletedSteps} / {status.TotalSteps}")
                : status.State.ToString();
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), overlay);
        }

        if (status.State != AutoBootstrapState.Idle && !string.IsNullOrWhiteSpace(status.Message))
        {
            Vector4 color = status.State switch
            {
                AutoBootstrapState.Running => StatusColors.Listening,
                AutoBootstrapState.Completed => StatusColors.Connected,
                AutoBootstrapState.Failed => StatusColors.Error,
                AutoBootstrapState.Cancelled => StatusColors.Warning,
                _ => StatusColors.Muted,
            };
            UiHelpers.StatusPill(status.Message, color);
        }
    }

    private static ProfileListEntry? FindActiveProfileEntry(IReadOnlyList<ProfileListEntry> profiles, string activeProfileId)
    {
        for (int i = 0; i < profiles.Count; i++)
        {
            if (string.Equals(profiles[i].Id, activeProfileId, StringComparison.OrdinalIgnoreCase))
            {
                return profiles[i];
            }
        }

        return null;
    }

    private void DrawMacroSliders(TrackingPipelineResult? result)
    {
        ImGui.TextUnformatted("VTuber Macro Controls");
        ImGui.SameLine();
        UiHelpers.HelpMarker("Each row shows live IN (left dot) → OUT (right dot) activity after conditioning.");
        ImGui.Spacing();

        MacroSettings settings = _configuration.MacroSettings.Clamp();
        bool anyChanged = false;
        bool saveRequested = false;

        if (ImGui.BeginTable("##macroSlidersTable", 3, MacroTableFlags, Vector2.Zero, 0f))
        {
            ImGui.TableSetupColumn("Control", ImGuiTableColumnFlags.WidthFixed, 174f, 0u);
            ImGui.TableSetupColumn("Value", ImGuiTableColumnFlags.WidthStretch, 1.0f, 0u);
            ImGui.TableSetupColumn("Activity", ImGuiTableColumnFlags.WidthFixed, 86f, 0u);

            float mouthOpen = settings.MouthOpenThreshold;
            DrawMacroSliderRow(
                "Mouth Open Threshold",
                "mouthOpen",
                ref mouthOpen,
                0.00f,
                0.50f,
                "%.2f",
                result?.MouthOpenIn ?? 0f,
                result?.MouthOpenOut ?? 0f,
                "Minimum jaw-open input before lips part. Raise to filter slight mouth noise.",
                out bool mouthChanged,
                out bool mouthSave);
            if (mouthChanged)
            {
                settings = settings with { MouthOpenThreshold = mouthOpen };
                anyChanged = true;
            }

            saveRequested |= mouthSave;

            float eyeBlink = settings.EyeBlinkOffset;
            DrawMacroSliderRow(
                "Eye Blink Offset",
                "eyeBlink",
                ref eyeBlink,
                -0.50f,
                0.50f,
                "%+.2f",
                result?.EyeBlinkIn ?? 0f,
                result?.EyeBlinkOut ?? 0f,
                "Bias added to eyelid closure. Lower if eyes squint when relaxed; raise to make blinks snappier.",
                out bool blinkChanged,
                out bool blinkSave);
            if (blinkChanged)
            {
                settings = settings with { EyeBlinkOffset = eyeBlink };
                anyChanged = true;
            }

            saveRequested |= blinkSave;

            float smileBrow = settings.SmileBrowSensitivity;
            DrawMacroSliderRow(
                "Smile / Brow Sensitivity",
                "smileBrow",
                ref smileBrow,
                0.10f,
                2.50f,
                "%.2f",
                result?.SmileBrowIn ?? 0f,
                result?.SmileBrowOut ?? 0f,
                "Gain applied to smile and eyebrow expressions.",
                out bool smileChanged,
                out bool smileSave);
            if (smileChanged)
            {
                settings = settings with { SmileBrowSensitivity = smileBrow };
                anyChanged = true;
            }

            saveRequested |= smileSave;

            float smoothing = settings.Smoothing;
            DrawMacroSliderRow(
                "Smoothing",
                "smoothing",
                ref smoothing,
                0.00f,
                1.00f,
                "%.2f",
                result?.SmoothingIn ?? 0f,
                result?.SmoothingOut ?? 0f,
                "Controls One-Euro low-pass filtering strength. Higher values reduce jitter at slight latency cost.",
                out bool smoothChanged,
                out bool smoothSave);
            if (smoothChanged)
            {
                settings = settings with { Smoothing = smoothing };
                anyChanged = true;
            }

            saveRequested |= smoothSave;

            float headFollow = settings.HeadBodyFollow;
            DrawMacroSliderRow(
                "Head / Body Follow",
                "headFollow",
                ref headFollow,
                0.00f,
                1.00f,
                "%.2f",
                result?.HeadFollowIn ?? 0f,
                result?.HeadFollowOut ?? 0f,
                "Scales head rotation follow strength (0 freezes head rotation; 1 tracks full range).",
                out bool headChanged,
                out bool headSave);
            if (headChanged)
            {
                settings = settings with { HeadBodyFollow = headFollow };
                anyChanged = true;
            }

            saveRequested |= headSave;

            ImGui.EndTable();
        }

        if (anyChanged)
        {
            _configuration.MacroSettings = settings.Clamp();
        }

        if (saveRequested)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private void DrawEyeBlinkLinkerSection(TrackingPipelineResult? result)
    {
        ImGui.TextUnformatted("Eye Blink Linker");
        ImGui.SameLine();
        UiHelpers.HelpMarker("Links left/right blinks during side turns to suppress far-eye flutter.");

        int modeIndex = _configuration.BlinkLinkMode switch
        {
            BlinkLinkMode.Auto => 0,
            BlinkLinkMode.Always => 1,
            BlinkLinkMode.Off => 2,
            _ => 0,
        };

        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Mode:");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(130f);
        if (ImGui.Combo("##blinkLinkMode", ref modeIndex, "Auto\0Always\0Off\0\0"))
        {
            BlinkLinkMode mode = modeIndex switch
            {
                1 => BlinkLinkMode.Always,
                2 => BlinkLinkMode.Off,
                _ => BlinkLinkMode.Auto,
            };
            _configuration.BlinkLinkMode = mode;
            _configuration.MacroSettings = (_configuration.MacroSettings with { BlinkLinkMode = mode }).Clamp();
            _callbacks.SaveConfiguration();
        }

        if (_configuration.BlinkLinkMode == BlinkLinkMode.Auto)
        {
            float yawThreshold = Math.Clamp(_configuration.BlinkLinkYawDegrees, 0.0f, 90.0f);
            ImGui.SameLine();
            ImGui.TextUnformatted("Yaw:");
            ImGui.SameLine();
            ImGui.SetNextItemWidth(120f);
            if (ImGui.SliderFloat("##blinkLinkYaw", ref yawThreshold, 0.0f, 90.0f, "%.0f°", ImGuiSliderFlags.AlwaysClamp))
            {
                _configuration.BlinkLinkYawDegrees = yawThreshold;
                _configuration.MacroSettings = (_configuration.MacroSettings with { BlinkLinkYawDegrees = yawThreshold }).Clamp();
            }

            if (ImGui.IsItemDeactivatedAfterEdit())
            {
                _callbacks.SaveConfiguration();
            }

            if (result is not null)
            {
                ImGui.SameLine();
                UiHelpers.ColoredText(
                    StatusColors.Muted,
                    string.Create(CultureInfo.InvariantCulture, $"({MathF.Abs(result.HeadYawDegrees):0.0}°)"));
            }
        }
    }

    private void DrawTrackingLostSection(TrackingPipelineResult? result)
    {
        ImGui.TextUnformatted("Tracking-Lost Fallback");
        if (result is { IsTrackingLost: true })
        {
            ImGui.SameLine();
            UiHelpers.StatusPill("Fallback Active", StatusColors.Warning);
        }

        int modeIndex = _configuration.TrackingLostMode == TrackingLostMode.Freeze ? 1 : 0;
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Action:");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(160f);
        if (ImGui.Combo("##trackingLostMode", ref modeIndex, "Fade to Neutral\0Freeze Last Pose\0\0"))
        {
            TrackingLostMode mode = modeIndex == 1 ? TrackingLostMode.Freeze : TrackingLostMode.FadeToNeutral;
            _configuration.TrackingLostMode = mode;
            _configuration.MacroSettings = (_configuration.MacroSettings with { TrackingLostMode = mode }).Clamp();
            _callbacks.SaveConfiguration();
        }

        int timeoutMs = Math.Clamp(_configuration.TrackingLostTimeoutMs, 100, 5000);
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted("Timeout (ms):");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(180f);
        if (ImGui.SliderInt("##trackingLostTimeout", ref timeoutMs, 100, 5000, "%d ms", ImGuiSliderFlags.AlwaysClamp))
        {
            _configuration.TrackingLostTimeoutMs = timeoutMs;
            _configuration.MacroSettings = (_configuration.MacroSettings with { TrackingLostTimeoutMs = timeoutMs }).Clamp();
        }

        if (ImGui.IsItemDeactivatedAfterEdit())
        {
            _callbacks.SaveConfiguration();
        }

        if (_configuration.TrackingLostMode == TrackingLostMode.FadeToNeutral)
        {
            float fadeSeconds = Math.Clamp(_configuration.FadeToNeutralSeconds, 0.05f, 5.0f);
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted("Fade Duration (s):");
            ImGui.SameLine();
            ImGui.SetNextItemWidth(160f);
            if (ImGui.SliderFloat("##fadeDurationSeconds", ref fadeSeconds, 0.05f, 5.0f, "%.2f s", ImGuiSliderFlags.AlwaysClamp))
            {
                _configuration.FadeToNeutralSeconds = fadeSeconds;
                _configuration.MacroSettings = (_configuration.MacroSettings with { FadeToNeutralSeconds = fadeSeconds }).Clamp();
            }

            if (ImGui.IsItemDeactivatedAfterEdit())
            {
                _callbacks.SaveConfiguration();
            }
        }
    }

    private void DrawHotkeysSection()
    {
        ImGui.TextUnformatted("Hotkey Bindings");
        ImGui.Spacing();

        DrawHotkeyRow("Calibrate", "calibHotkey", _configuration.CalibrateHotkey);
        DrawHotkeyRow("Lock / Freeze Pose", "freezeHotkey", _configuration.FreezePoseHotkey);
    }

    private void DrawHotkeyRow(string label, string id, HotkeyBinding binding)
    {
        bool changed = false;

        ImGui.PushID(id);
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted($"{label}:");
        ImGui.SameLine(148f);

        int matchedIndex = FindHotkeyOptionIndex(binding.VirtualKey);
        int currentIndex = matchedIndex;
        ImGui.SetNextItemWidth(112f);
        if (ImGui.Combo("##key", ref currentIndex, HotkeyItemsString) && currentIndex >= 0 && currentIndex < HotkeyOptions.Length)
        {
            binding.VirtualKey = HotkeyOptions[currentIndex].VirtualKey;
            matchedIndex = currentIndex;
            changed = true;
        }

        if (matchedIndex < 0 && binding.VirtualKey > 0)
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(CultureInfo.InvariantCulture, $"(0x{binding.VirtualKey:X2})"));
        }

        ImGui.SameLine();
        bool ctrl = binding.Ctrl;
        if (ImGui.Checkbox("Ctrl", ref ctrl))
        {
            binding.Ctrl = ctrl;
            changed = true;
        }

        ImGui.SameLine();
        bool shift = binding.Shift;
        if (ImGui.Checkbox("Shift", ref shift))
        {
            binding.Shift = shift;
            changed = true;
        }

        ImGui.SameLine();
        bool alt = binding.Alt;
        if (ImGui.Checkbox("Alt", ref alt))
        {
            binding.Alt = alt;
            changed = true;
        }

        ImGui.PopID();

        if (changed)
        {
            _callbacks.SaveConfiguration();
        }
    }

    private void DrawWebcamTab(TrackingConnectionStatus status)
    {
        ImGui.Spacing();
        ImGui.TextUnformatted("Local Webcam Tracker");
        ImGui.SameLine();
        UiHelpers.StatusPill("MediaPipe Face + Pose + Hands (60 FPS)", StatusColors.Info);

        ImGui.Spacing();
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Muted);
        ImGui.TextWrapped(
            "One unified 60 FPS stack: your browser runs Google MediaPipe Face in a dedicated worker " +
            "and Pose & Hands in a parallel worker, streaming compact binary packets strictly over 127.0.0.1 loopback.");
        ImGui.PopStyleColor();

        ImGui.Spacing();
        int activePort = GetActivePort(_configuration);
        string trackerUrl = $"http://127.0.0.1:{activePort}/";

        if (ImGui.Button("Open Webcam Tracker in Browser###webcamLaunchBtn", Vector2.Zero))
        {
            _callbacks.OpenWebTrackerInBrowser();
        }

        ImGui.SameLine();
        if (ImGui.Button("Copy URL###webcamCopyUrlBtn", Vector2.Zero))
        {
            try
            {
                ImGui.SetClipboardText(trackerUrl);
                _copyNotice = $"Copied {trackerUrl}";
            }
            catch (Exception ex)
            {
                _copyNotice = $"Copy failed: {ex.Message}";
            }
        }

        if (!string.IsNullOrEmpty(_copyNotice))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Connected, _copyNotice);
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        UiHelpers.StatusPill(FormatConnectionLabel(status), UiHelpers.GetConnectionColor(status.State));
        if (!string.IsNullOrWhiteSpace(status.Message))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Muted, $"- {status.Message}");
        }

        string hint = _networkDiagnostics.GetConnectionHint(TrackingSourceKind.BrowserWebcam, status, activePort);
        ImGui.Spacing();
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Muted);
        ImGui.TextWrapped(hint);
        ImGui.PopStyleColor();

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        ImGui.TextUnformatted("Tips");
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Muted);
        ImGui.BulletText("Camera preview defaults to OFF for privacy — tracking runs at full 60 FPS while hidden.");
        ImGui.BulletText("A silent background keepalive keeps Chrome/Edge at 60 FPS even when behind fullscreen FFXIV.");
        ImGui.BulletText("MediaPipe models (~3.7 MB Face, ~5.5 MB Pose, ~7.5 MB Hands) download once and cache locally.");
        ImGui.BulletText("Chromium browsers (Chrome, Edge, Brave) use direct camera-track workers for lowest latency.");
        ImGui.PopStyleColor();

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawPortInput("Local Tracker Port:", "##connWebPort", () => _configuration.WebTrackerPort, value => _configuration.WebTrackerPort = value);

        ImGui.Spacing();
        bool isRestarting = Volatile.Read(ref _isRestarting);
        ImGui.BeginDisabled(isRestarting);
        if (ImGui.Button(isRestarting ? "Restarting…###applyRestartBtn" : "Apply & Restart Server###applyRestartBtn", Vector2.Zero))
        {
            TriggerRestartSource();
        }

        ImGui.EndDisabled();

        string notice = Volatile.Read(ref _connectionNotice);
        if (!string.IsNullOrEmpty(notice))
        {
            UiHelpers.ColoredText(StatusColors.Connected, notice);
        }

        string error = Volatile.Read(ref _connectionError);
        if (!string.IsNullOrEmpty(error))
        {
            UiHelpers.ColoredText(StatusColors.Error, error);
        }
    }

    private void DrawPortInput(string label, string id, Func<int> getter, Action<int> setter)
    {
        int port = Math.Clamp(getter(), MinPort, MaxPort);
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted(label);
        ImGui.SameLine(196f);
        ImGui.SetNextItemWidth(130f);
        if (ImGui.InputInt(id, ref port, 1, 10, "%d", ImGuiInputTextFlags.None))
        {
            setter(Math.Clamp(port, MinPort, MaxPort));
        }

        if (ImGui.IsItemDeactivatedAfterEdit())
        {
            _callbacks.SaveConfiguration();
        }
    }

    private void TriggerRestartSource()
    {
        if (Volatile.Read(ref _isRestarting))
        {
            return;
        }

        ClampActiveSourceInputs(_configuration);
        Volatile.Write(ref _isRestarting, true);
        Volatile.Write(ref _connectionError, string.Empty);
        Volatile.Write(ref _connectionNotice, "Restarting tracking source…");
        _callbacks.SaveConfiguration();

        _ = RestartSourceCoreAsync();
    }

    private async Task RestartSourceCoreAsync()
    {
        try
        {
            await _callbacks.RestartTrackingSourceAsync().ConfigureAwait(false);
            Volatile.Write(ref _connectionNotice, "Tracking source restarted.");
            Volatile.Write(ref _connectionError, string.Empty);
        }
        catch (Exception ex)
        {
            Volatile.Write(ref _connectionNotice, string.Empty);
            Volatile.Write(ref _connectionError, $"Failed to restart source: {ex.Message}");
        }
        finally
        {
            Volatile.Write(ref _isRestarting, false);
        }
    }

    private static void DrawMacroSliderRow(
        string label,
        string id,
        ref float value,
        float min,
        float max,
        string format,
        float inActivity,
        float outActivity,
        string tooltip,
        out bool changed,
        out bool saveRequested)
    {
        ImGui.TableNextRow();

        ImGui.TableNextColumn();
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted(label);
        if (ImGui.IsItemHovered())
        {
            ImGui.BeginTooltip();
            ImGui.TextUnformatted(tooltip);
            ImGui.EndTooltip();
        }

        ImGui.TableNextColumn();
        ImGui.SetNextItemWidth(-1f);
        changed = ImGui.SliderFloat($"##macro_{id}", ref value, min, max, format, ImGuiSliderFlags.AlwaysClamp);
        saveRequested = ImGui.IsItemDeactivatedAfterEdit();

        ImGui.TableNextColumn();
        DrawInOutDots(inActivity, outActivity);
    }

    private static void DrawInOutDots(float rawIn, float rawOut)
    {
        float inLevel = ClampUnit(rawIn);
        float outLevel = ClampUnit(rawOut);
        float frameHeight = ImGui.GetFrameHeight();
        const float totalWidth = 78f;

        Vector2 start = ImGui.GetCursorScreenPos();
        float centerY = start.Y + (frameHeight * 0.5f);
        var inCenter = new Vector2(start.X + 18f, centerY);
        var outCenter = new Vector2(start.X + 58f, centerY);

        ImDrawListPtr drawList = ImGui.GetWindowDrawList();
        DrawActivityDot(drawList, inCenter, inLevel, StatusColors.Info);
        DrawArrow(drawList, new Vector2(start.X + 29f, centerY), new Vector2(start.X + 47f, centerY));
        DrawActivityDot(drawList, outCenter, outLevel, StatusColors.Connected);

        ImGui.Dummy(new Vector2(totalWidth, frameHeight));
        if (ImGui.IsItemHovered())
        {
            ImGui.BeginTooltip();
            ImGui.TextUnformatted(string.Create(CultureInfo.InvariantCulture, $"IN: {inLevel:0.00} → OUT: {outLevel:0.00}"));
            ImGui.EndTooltip();
        }
    }

    private static void DrawActivityDot(ImDrawListPtr drawList, Vector2 center, float level, Vector4 activeColor)
    {
        uint bgCol = ImGui.ColorConvertFloat4ToU32(IndicatorBgColor);
        uint outlineCol = ImGui.ColorConvertFloat4ToU32(
            level > 0.01f ? Vector4.Lerp(IndicatorOutlineColor, activeColor, 0.7f) : IndicatorOutlineColor);

        drawList.AddCircleFilled(center, IndicatorRadius, bgCol, 16);
        drawList.AddCircle(center, IndicatorRadius, outlineCol, 16, 1.0f);

        if (level > 0.005f)
        {
            float fillRadius = 1.6f + ((IndicatorRadius - 2.1f) * MathF.Sqrt(level));
            Vector4 fillVec = Vector4.Lerp(StatusColors.Muted, activeColor, Math.Clamp(0.35f + (level * 0.65f), 0f, 1f));
            drawList.AddCircleFilled(center, fillRadius, ImGui.ColorConvertFloat4ToU32(fillVec), 16);
        }
    }

    private static void DrawArrow(ImDrawListPtr drawList, Vector2 left, Vector2 right)
    {
        uint arrowCol = ImGui.ColorConvertFloat4ToU32(StatusColors.Muted);
        drawList.AddLine(left, right, arrowCol, 1.25f);
        drawList.AddLine(new Vector2(right.X - 4f, right.Y - 3.5f), right, arrowCol, 1.25f);
        drawList.AddLine(new Vector2(right.X - 4f, right.Y + 3.5f), right, arrowCol, 1.25f);
    }

    private static void DrawWarningBanner(string id, string message)
    {
        Vector2 start = ImGui.GetCursorScreenPos();
        float availWidth = Math.Max(120f, ImGui.GetContentRegionAvail().X);
        const float accentWidth = 3f;
        const float padX = 10f;
        const float padY = 6f;
        float wrapWidth = Math.Max(60f, availWidth - accentWidth - padX - 4f);
        Vector2 textSize = ImGui.CalcTextSize(message, hideTextAfterDoubleHash: false, wrapWidth: wrapWidth);
        float height = textSize.Y + (padY * 2f);

        ImDrawListPtr drawList = ImGui.GetWindowDrawList();
        var rectMax = new Vector2(start.X + availWidth, start.Y + height);
        drawList.AddRectFilled(start, rectMax, ImGui.ColorConvertFloat4ToU32(WarningBannerBg), 4f);
        drawList.AddRect(start, rectMax, ImGui.ColorConvertFloat4ToU32(WarningBannerBorder), 4f);
        drawList.AddRectFilled(start, new Vector2(start.X + accentWidth, rectMax.Y), ImGui.ColorConvertFloat4ToU32(StatusColors.Warning), 2f);

        ImGui.Dummy(new Vector2(availWidth, height));
        ImGui.SetCursorScreenPos(new Vector2(start.X + accentWidth + padX, start.Y + padY));
        ImGui.PushID(id);
        ImGui.PushTextWrapPos(0f);
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Warning);
        ImGui.TextUnformatted(message);
        ImGui.PopStyleColor();
        ImGui.PopTextWrapPos();
        ImGui.PopID();
        ImGui.SetCursorScreenPos(new Vector2(start.X, start.Y + height));
        ImGui.Spacing();
    }

    private static void ShowBrioTooltip(bool brioAvailable, bool hasActor, string statusMessage, string readyTooltip)
    {
        if (!ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
        {
            return;
        }

        string text = !brioAvailable
            ? (string.IsNullOrWhiteSpace(statusMessage) ? "Brio IPC is not available." : statusMessage)
            : (!hasActor ? "Enter GPose and select a target actor first." : readyTooltip);

        ImGui.BeginTooltip();
        ImGui.TextUnformatted(text);
        ImGui.EndTooltip();
    }

    private static int FindProfileIndex(IReadOnlyList<ProfileListEntry> profiles, string activeProfileId)
    {
        for (int i = 0; i < profiles.Count; i++)
        {
            if (string.Equals(profiles[i].Id, activeProfileId, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return 0;
    }

    private static string BuildNullSeparatedItems(IReadOnlyList<ProfileListEntry> profiles)
    {
        var builder = new StringBuilder();
        for (int i = 0; i < profiles.Count; i++)
        {
            string label = string.IsNullOrWhiteSpace(profiles[i].Name) ? profiles[i].Id : profiles[i].Name;
            builder.Append(label.Replace('\0', ' '));
            builder.Append('\0');
        }

        builder.Append('\0');
        return builder.ToString();
    }

    private static int FindHotkeyOptionIndex(int virtualKey)
    {
        for (int i = 0; i < HotkeyOptions.Length; i++)
        {
            if (HotkeyOptions[i].VirtualKey == virtualKey)
            {
                return i;
            }
        }

        return -1;
    }

    private static string BuildHotkeyItems()
    {
        var builder = new StringBuilder();
        for (int i = 0; i < HotkeyOptions.Length; i++)
        {
            builder.Append(HotkeyOptions[i].Label);
            builder.Append('\0');
        }

        builder.Append('\0');
        return builder.ToString();
    }

    private static string GetVirtualKeyLabel(int virtualKey)
    {
        int index = FindHotkeyOptionIndex(virtualKey);
        return index >= 0
            ? HotkeyOptions[index].Label
            : string.Create(CultureInfo.InvariantCulture, $"0x{virtualKey:X2}");
    }

    private static float ClampUnit(float value)
    {
        return float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
    }

    private readonly record struct HotkeyOption(string Label, int VirtualKey);
}
