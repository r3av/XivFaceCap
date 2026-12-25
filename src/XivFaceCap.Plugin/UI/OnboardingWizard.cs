using System.Globalization;
using System.Numerics;
using Dalamud.Bindings.ImGui;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// First-run 3-step onboarding wizard guiding users through source selection,
/// GPose race/profile matching or auto-bootstrapping, and neutral calibration.
/// </summary>
public sealed class OnboardingWizard
{
    private const int PhoneIpMaxLength = 64;
    private const int MinPort = 1;
    private const int MaxPort = 65535;
    private const int StepCount = 3;

    private static readonly string[] StepLabels = ["1. Pick Source", "2. Teach Face", "3. Calibrate"];

    private readonly Configuration _configuration;
    private readonly GposeActorService _gposeActorService;
    private readonly SkeletonScanner _skeletonScanner;
    private readonly NetworkDiagnostics _networkDiagnostics;
    private readonly MainWindowCallbacks _callbacks;

    private int _step;
    private bool _isRestarting;
    private bool _calibrationStarted;
    private string _connectionNotice = string.Empty;
    private string _connectionError = string.Empty;
    private string _copyNotice = string.Empty;
    private string _profileNotice = string.Empty;
    private string _profileError = string.Empty;
    private RigPoseProfile? _lastAutoExportedProfile;

    public OnboardingWizard(
        Configuration configuration,
        GposeActorService gposeActorService,
        SkeletonScanner skeletonScanner,
        NetworkDiagnostics networkDiagnostics,
        string profilesDirectory,
        MainWindowCallbacks callbacks)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(gposeActorService);
        ArgumentNullException.ThrowIfNull(skeletonScanner);
        ArgumentNullException.ThrowIfNull(networkDiagnostics);
        ArgumentNullException.ThrowIfNull(profilesDirectory);
        ArgumentNullException.ThrowIfNull(callbacks);

        _configuration = configuration;
        _gposeActorService = gposeActorService;
        _skeletonScanner = skeletonScanner;
        _networkDiagnostics = networkDiagnostics;
        _callbacks = callbacks;
    }

    public void Reset()
    {
        _step = 0;
        _calibrationStarted = false;
        Volatile.Write(ref _connectionNotice, string.Empty);
        Volatile.Write(ref _connectionError, string.Empty);
        _copyNotice = string.Empty;
        _profileNotice = string.Empty;
        _profileError = string.Empty;
        // Avoid re-exporting a profile generated prior to entering the wizard.
        _lastAutoExportedProfile = _skeletonScanner.BootstrapStatus.GeneratedProfile;
    }

    public void Draw(Action onCompleted)
    {
        ArgumentNullException.ThrowIfNull(onCompleted);

        HandleCompletedAutoBootstrap();
        DrawStepHeader();

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        switch (_step)
        {
            case 0:
                DrawPickSourceStep();
                break;
            case 1:
                DrawProfileStep();
                break;
            default:
                DrawCalibrateStep(onCompleted);
                break;
        }

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawNavigationFooter(onCompleted);
    }

    private void DrawStepHeader()
    {
        UiHelpers.ColoredText(StatusColors.Info, "XivFaceCap Setup Wizard");
        ImGui.Spacing();

        for (int i = 0; i < StepLabels.Length; i++)
        {
            if (i > 0)
            {
                ImGui.SameLine();
                UiHelpers.ColoredText(StatusColors.Muted, " > ");
                ImGui.SameLine();
            }

            Vector4 color = i == _step
                ? StatusColors.Info
                : (i < _step ? StatusColors.Connected : StatusColors.Muted);

            ImGui.PushStyleColor(ImGuiCol.Text, color);
            if (ImGui.Selectable($"{StepLabels[i]}##wizStep{i}", i == _step, ImGuiSelectableFlags.None, ImGui.CalcTextSize(StepLabels[i])))
            {
                _step = i;
            }

            ImGui.PopStyleColor();
        }
    }

    private void DrawPickSourceStep()
    {
        ImGui.TextUnformatted("Choose how you want to send facial tracking data:");
        ImGui.Spacing();

        MainWindow.DrawSourceRadioSelector(_configuration, () =>
        {
            Volatile.Write(ref _connectionNotice, string.Empty);
            Volatile.Write(ref _connectionError, string.Empty);
            _callbacks.SaveConfiguration();
        });

        ImGui.Spacing();

        if (_configuration.ActiveSource == TrackingSourceKind.VTubeStudioIos)
        {
            string phoneIp = _configuration.PhoneIpAddress;
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted("iPhone IP Address:");
            ImGui.SameLine(176f);
            ImGui.SetNextItemWidth(190f);
            if (ImGui.InputText("##wizPhoneIp", ref phoneIp, PhoneIpMaxLength))
            {
                _configuration.PhoneIpAddress = phoneIp;
            }

            if (ImGui.IsItemDeactivatedAfterEdit())
            {
                _callbacks.SaveConfiguration();
            }
        }
        else if (_configuration.ActiveSource == TrackingSourceKind.VTubeStudioDesktop)
        {
            string host = _configuration.VTubeStudioDesktopHost;
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted("VTS Desktop Host:");
            ImGui.SameLine(176f);
            ImGui.SetNextItemWidth(190f);
            if (ImGui.InputText("##wizVtsHost", ref host, PhoneIpMaxLength))
            {
                _configuration.VTubeStudioDesktopHost = host;
            }

            if (ImGui.IsItemDeactivatedAfterEdit())
            {
                _callbacks.SaveConfiguration();
            }
        }

        DrawActiveSourcePortInput();

        ImGui.Spacing();
        bool isRestarting = Volatile.Read(ref _isRestarting);
        ImGui.BeginDisabled(isRestarting);
        if (ImGui.Button(isRestarting ? "Starting…###wizApplyBtn" : "Apply & Start###wizApplyBtn", Vector2.Zero))
        {
            TriggerRestartSource();
        }

        ImGui.EndDisabled();

        if (_configuration.ActiveSource == TrackingSourceKind.BrowserWebcam)
        {
            ImGui.SameLine();
            if (ImGui.Button("Launch Webcam Tracker", Vector2.Zero))
            {
                _callbacks.OpenWebTrackerInBrowser();
            }
        }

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

        ImGui.Spacing();
        TrackingConnectionStatus status = _callbacks.GetConnectionStatus();
        UiHelpers.StatusPill(MainWindow.FormatConnectionLabel(status), UiHelpers.GetConnectionColor(status.State));
        if (!string.IsNullOrWhiteSpace(status.Message))
        {
            ImGui.SameLine();
            UiHelpers.ColoredText(StatusColors.Muted, $"- {status.Message}");
        }

        int activePort = MainWindow.GetActivePort(_configuration);
        string hint = _networkDiagnostics.GetConnectionHint(_configuration.ActiveSource, status, activePort);
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Muted);
        ImGui.TextWrapped(hint);
        ImGui.PopStyleColor();

        ImGui.Spacing();
        MainWindow.DrawLocalIpv4Table(_networkDiagnostics, "##wizIpv4Table", ref _copyNotice);
    }

    private void DrawActiveSourcePortInput()
    {
        switch (_configuration.ActiveSource)
        {
            case TrackingSourceKind.VTubeStudioIos:
                DrawPortRow("iPhone VTS Port:", "##wizVtsIosPhonePort", _configuration.VTubeStudioIosPhonePort, value => _configuration.VTubeStudioIosPhonePort = value);
                DrawPortRow("PC Listen UDP Port:", "##wizVtsIosListenPort", _configuration.VTubeStudioIosListenPort, value => _configuration.VTubeStudioIosListenPort = value);
                break;
            case TrackingSourceKind.VTubeStudioDesktop:
                DrawPortRow("VTS API Port:", "##wizVtsDesktopPort", _configuration.VTubeStudioDesktopPort, value => _configuration.VTubeStudioDesktopPort = value);
                break;
            case TrackingSourceKind.BrowserWebcam:
                DrawPortRow("Web Tracker Port:", "##wizWebPort", _configuration.WebTrackerPort, value => _configuration.WebTrackerPort = value);
                break;
            case TrackingSourceKind.VmcOsc:
                DrawPortRow("VMC OSC UDP Port:", "##wizVmcPort", _configuration.VmcOscPort, value => _configuration.VmcOscPort = value);
                break;
        }
    }

    private void DrawPortRow(string label, string id, int currentPort, Action<int> setter)
    {
        int port = Math.Clamp(currentPort, MinPort, MaxPort);
        ImGui.AlignTextToFramePadding();
        ImGui.TextUnformatted(label);
        ImGui.SameLine(160f);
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

    private void DrawProfileStep()
    {
        bool isGPosing = _gposeActorService.IsGPosing;
        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        SkeletonScanSnapshot? snapshot = _skeletonScanner.LastSnapshot;

        ImGui.TextUnformatted("Teach XivFaceCap Your Character's Face");
        ImGui.Spacing();
        ImGui.PushStyleColor(ImGuiCol.Text, StatusColors.Muted);
        ImGui.TextWrapped(
            "FFXIV characters use race- and head-specific facial bones instead of Apple ARKit sliders. " +
            "This 5-second scan briefly cycles built-in expressions (smile, blink, frown, open mouth) in GPose so XivFaceCap can learn your character's face automatically. " +
            "Make sure GPose Motion Freeze (Spacebar) and Brio Actor Freeze are OFF during the scan.");
        ImGui.PopStyleColor();
        ImGui.Spacing();

        UiHelpers.StatusPill(
            isGPosing ? "In GPose" : "Not in GPose",
            isGPosing ? StatusColors.Connected : StatusColors.Muted);

        ImGui.Spacing();

        if (actor is null)
        {
            UiHelpers.ColoredText(
                StatusColors.Warning,
                "Enter GPose and select your character, then click \"Scan My Character's Face (Instant)\" below.");
        }
        else
        {
            ActorFaceMetadata meta = actor.Metadata;
            float headScale = snapshot is not null && snapshot.Actor.ObjectId == actor.EntityId
                ? snapshot.Actor.HeadScale
                : meta.HeadScale;

            ImGui.TextUnformatted($"Target Character: {actor.Name}");
            UiHelpers.ColoredText(
                StatusColors.Muted,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Race {meta.RaceId} / Tribe {meta.TribeId} / Sex {meta.Gender} / Head {meta.HeadId} | HeadScale {headScale:0.000}"));
        }

        ImGui.Spacing();
        bool hasSavedScan = DrawBestProfileMatchSection(actor);

        ImGui.Spacing();
        ImGui.Separator();
        ImGui.Spacing();

        DrawAutoBootstrapSection(actor, hasSavedScan);
    }

    private bool DrawBestProfileMatchSection(ResolvedGposeActor? actor)
    {
        IReadOnlyList<ProfileListEntry> profiles = _callbacks.GetAvailableProfiles();
        var savedScans = new List<ProfileListEntry>(profiles.Count);
        for (int i = 0; i < profiles.Count; i++)
        {
            if (profiles[i].EntryCount > 0)
            {
                savedScans.Add(profiles[i]);
            }
        }

        if (savedScans.Count == 0)
        {
            UiHelpers.ColoredText(
                StatusColors.Warning,
                "No saved face scan yet. Without one, only head movement works — blinks, mouth, and smiles need the instant face scan below.");
            return false;
        }

        (ProfileListEntry best, string matchLabel, Vector4 matchColor) = FindBestProfileMatch(savedScans, actor?.Metadata);

        ImGui.TextUnformatted("Saved face scan found");
        ImGui.TextUnformatted($"{best.Name} ({best.Id})");
        ImGui.SameLine();
        UiHelpers.StatusPill(matchLabel, matchColor);
        UiHelpers.ColoredText(
            StatusColors.Muted,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Race {best.RaceId} / Tribe {best.TribeId} / Sex {best.Gender} / Head {best.HeadId} · {best.EntryCount} bone mappings"));

        if (ImGui.Button("Use Saved Face Scan", Vector2.Zero))
        {
            _configuration.ActiveProfileId = best.Id;
            _callbacks.SelectProfileById(best.Id);
            _callbacks.SaveConfiguration();
            _profileError = string.Empty;
            _profileNotice = $"Selected saved face scan '{best.Name}'.";
        }

        return true;
    }

    private void DrawAutoBootstrapSection(ResolvedGposeActor? actor, bool hasSavedScan)
    {
        AutoBootstrapStatus status = _skeletonScanner.BootstrapStatus;
        bool isRunning = status.State == AutoBootstrapState.Running;

        string buttonLabel = hasSavedScan
            ? "Re-scan Face"
            : "Scan My Character's Face (Instant)";

        ImGui.BeginDisabled(actor is null || isRunning);
        if (ImGui.Button(buttonLabel, Vector2.Zero) && actor is not null)
        {
            _profileNotice = string.Empty;
            _profileError = string.Empty;
            _lastAutoExportedProfile = null;
            try
            {
                _skeletonScanner.StartAutoBootstrap(actor);
            }
            catch (Exception ex)
            {
                _profileError = $"Failed to start face scan: {ex.Message}";
            }
        }

        ImGui.EndDisabled();

        if (isRunning)
        {
            ImGui.SameLine();
            if (ImGui.Button("Cancel", Vector2.Zero))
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

        if (!string.IsNullOrEmpty(_profileNotice))
        {
            UiHelpers.ColoredText(StatusColors.Connected, _profileNotice);
        }

        if (!string.IsNullOrEmpty(_profileError))
        {
            UiHelpers.ColoredText(StatusColors.Error, _profileError);
        }
    }

    private void DrawCalibrateStep(Action onCompleted)
    {
        ImGui.TextUnformatted("Look Straight & Calibrate");
        ImGui.Spacing();
        ImGui.TextWrapped("Look straight at your camera or screen with a relaxed, neutral expression (eyes open, mouth closed). Then click Calibrate Neutral (1.5s) to capture your baseline.");
        ImGui.Spacing();

        TrackingConnectionStatus status = _callbacks.GetConnectionStatus();
        UiHelpers.StatusPill(MainWindow.FormatConnectionLabel(status), UiHelpers.GetConnectionColor(status.State));
        ImGui.SameLine();
        UiHelpers.ColoredText(StatusColors.Muted, $"| Active Profile: {_configuration.ActiveProfileId}");

        ImGui.Spacing();

        TrackingPipelineResult? pipelineResult = _callbacks.GetLatestPipelineResult();
        bool isCalibrating = pipelineResult is { IsCalibrating: true };

        ImGui.BeginDisabled(isCalibrating);
        if (ImGui.Button("Calibrate Neutral (1.5s)", Vector2.Zero))
        {
            _calibrationStarted = true;
            _callbacks.TriggerCalibrate();
        }

        ImGui.EndDisabled();

        ImGui.SameLine();
        if (ImGui.Button("Reset Calibration", Vector2.Zero))
        {
            _calibrationStarted = false;
            _callbacks.ResetCalibration();
        }

        if (isCalibrating && pipelineResult is not null)
        {
            float progress = float.IsFinite(pipelineResult.CalibrationProgress)
                ? Math.Clamp(pipelineResult.CalibrationProgress, 0f, 1f)
                : 0f;
            string overlay = string.Create(CultureInfo.InvariantCulture, $"Hold neutral pose… {progress * 100f:0}%");
            ImGui.ProgressBar(progress, new Vector2(-1f, 0f), overlay);
        }
        else if (_calibrationStarted)
        {
            UiHelpers.StatusPill("Calibration complete! You're ready to go.", StatusColors.Connected);
        }

        ImGui.Spacing();
        if (ImGui.Button("Finish Setup", Vector2.Zero))
        {
            CompleteWizard(onCompleted);
        }
    }

    private void DrawNavigationFooter(Action onCompleted)
    {
        ImGui.BeginDisabled(_step <= 0);
        if (ImGui.Button("Back", Vector2.Zero))
        {
            _step = Math.Max(0, _step - 1);
        }

        ImGui.EndDisabled();

        ImGui.SameLine();
        if (_step < StepCount - 1)
        {
            if (ImGui.Button("Next", Vector2.Zero))
            {
                _step = Math.Min(StepCount - 1, _step + 1);
            }
        }
        else
        {
            if (ImGui.Button("Finish Setup##footerFinish", Vector2.Zero))
            {
                CompleteWizard(onCompleted);
            }
        }

        ImGui.SameLine();
        float skipWidth = ImGui.CalcTextSize("Skip Setup").X + 26f;
        float availX = ImGui.GetContentRegionAvail().X;
        if (availX > skipWidth)
        {
            ImGui.Dummy(new Vector2(availX - skipWidth, 0f));
            ImGui.SameLine();
        }

        if (ImGui.Button("Skip Setup", Vector2.Zero))
        {
            CompleteWizard(onCompleted);
        }
    }

    private void HandleCompletedAutoBootstrap()
    {
        AutoBootstrapStatus status = _skeletonScanner.BootstrapStatus;
        if (status.State != AutoBootstrapState.Completed
            || status.GeneratedProfile is not { } profile
            || (!profile.HasFaceRig && profile.Entries.Count == 0)
            || ReferenceEquals(profile, _lastAutoExportedProfile))
        {
            return;
        }

        _lastAutoExportedProfile = profile;
        _profileError = string.Empty;
        _profileNotice = profile.HasFaceRig
            ? string.Create(
                CultureInfo.InvariantCulture,
                $"Saved and activated Posegraph face rig '{profile.Id}' ({profile.FaceRig!.Bones.Count} bones, {profile.FaceRig.AnimationsSampled} anims).")
            : string.Create(
                CultureInfo.InvariantCulture,
                $"Saved and activated your face scan '{profile.Id}' ({profile.Entries.Count} expressions).");
    }

    private void CompleteWizard(Action onCompleted)
    {
        _configuration.WizardCompleted = true;
        _callbacks.SaveConfiguration();
        onCompleted();
    }

    private void TriggerRestartSource()
    {
        if (Volatile.Read(ref _isRestarting))
        {
            return;
        }

        MainWindow.ClampActiveSourceInputs(_configuration);
        Volatile.Write(ref _isRestarting, true);
        Volatile.Write(ref _connectionError, string.Empty);
        Volatile.Write(ref _connectionNotice, "Starting tracking source…");
        _callbacks.SaveConfiguration();

        _ = RestartSourceCoreAsync();
    }

    private async Task RestartSourceCoreAsync()
    {
        try
        {
            await _callbacks.RestartTrackingSourceAsync().ConfigureAwait(false);
            Volatile.Write(ref _connectionNotice, "Tracking source started.");
            Volatile.Write(ref _connectionError, string.Empty);
        }
        catch (Exception ex)
        {
            Volatile.Write(ref _connectionNotice, string.Empty);
            Volatile.Write(ref _connectionError, $"Failed to start source: {ex.Message}");
        }
        finally
        {
            Volatile.Write(ref _isRestarting, false);
        }
    }

    private static (ProfileListEntry Entry, string Label, Vector4 Color) FindBestProfileMatch(
        IReadOnlyList<ProfileListEntry> profiles,
        ActorFaceMetadata? metadata)
    {
        ProfileListEntry best = profiles[0];
        int bestScore = int.MinValue;

        for (int i = 0; i < profiles.Count; i++)
        {
            ProfileListEntry entry = profiles[i];
            int score = ScoreProfile(entry, metadata);
            if (score > bestScore)
            {
                bestScore = score;
                best = entry;
            }
        }

        if (metadata is { RaceId: > 0 } m)
        {
            if (best.RaceId == m.RaceId
                && best.TribeId == m.TribeId
                && best.Gender == m.Gender
                && best.HeadId == m.HeadId)
            {
                return (best, "Exact Match", StatusColors.Connected);
            }

            if (best.RaceId == m.RaceId)
            {
                return (best, "Partial Match", StatusColors.Listening);
            }
        }

        if (best.RaceId == 0)
        {
            return (best, "Generic Template", StatusColors.Muted);
        }

        return (best, "Fallback Profile", StatusColors.Muted);
    }

    private static int ScoreProfile(ProfileListEntry entry, ActorFaceMetadata? metadata)
    {
        int score = entry.EntryCount > 0 ? 1 : 0;

        if (metadata is { RaceId: > 0 } m)
        {
            if (entry.RaceId == m.RaceId)
            {
                score += 8;
                if (entry.Gender == m.Gender)
                {
                    score += 4;
                }

                if (entry.TribeId == m.TribeId)
                {
                    score += 4;
                }

                if (entry.HeadId == m.HeadId)
                {
                    score += 8;
                }
            }
            else if (entry.RaceId == 0)
            {
                score += 2;
            }
        }
        else if (entry.RaceId == 0)
        {
            score += 4;
        }

        return score;
    }
}
