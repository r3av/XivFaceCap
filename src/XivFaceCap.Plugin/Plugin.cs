using System.Diagnostics;
using Dalamud.Game.ClientState.Keys;
using Dalamud.Game.Command;
using Dalamud.Interface.Windowing;
using Dalamud.IoC;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using XivFaceCap.Core.Providers;
using XivFaceCap.Plugin.Game;
using XivFaceCap.Plugin.UI;

namespace XivFaceCap.Plugin;

/// <summary>
/// Dalamud API 15 async plugin entry point for XivFaceCap.
/// </summary>
public sealed class Plugin : IAsyncDalamudPlugin
{
    private const string CommandName = "/facecap";
    private const string TemplateProfileFileName = "dawntrail_base_template.json";

    private readonly WindowSystem _windowSystem = new("XivFaceCap");
    private readonly SemaphoreSlim _sourceLock = new(1, 1);

    private GposeActorService? _gposeActorService;
    private SkeletonScanner? _skeletonScanner;
    private PoseHookService? _poseHookService;
    private BrioIpcBridge? _brioIpcBridge;
    private TrackingPipeline? _trackingPipeline;
    private IFaceTrackingSource? _activeSource;
    private TrackingPipelineResult? _latestPipelineResult;
    private RigPoseProfile? _activeProfile;
    private RigPoseProfile? _lastAutoActivatedProfile;
    private bool _activeProfileNeedsRescan;
    private NetworkDiagnostics? _networkDiagnostics;
    private DebugTab? _debugTab;
    private OnboardingWizard? _onboardingWizard;
    private MainWindow? _mainWindow;
    private IReadOnlyList<ProfileListEntry> _availableProfiles = [];
    private string _profilesDirectory = string.Empty;
    private string _webTrackerDirectory = string.Empty;
    private bool _calibrateHotkeyWasDown;
    private bool _freezeHotkeyWasDown;
    private bool _uiRegistered;
    private int _disposed;

    [PluginService]
    private IDalamudPluginInterface PluginInterface { get; set; } = null!;

    [PluginService]
    private ICommandManager CommandManager { get; set; } = null!;

    [PluginService]
    private IClientState ClientState { get; set; } = null!;

    [PluginService]
    private ITargetManager TargetManager { get; set; } = null!;

    [PluginService]
    private IObjectTable ObjectTable { get; set; } = null!;

    [PluginService]
    private IPlayerState PlayerState { get; set; } = null!;

    [PluginService]
    private IFramework Framework { get; set; } = null!;

    [PluginService]
    private IDataManager DataManager { get; set; } = null!;

    [PluginService]
    private IGameInteropProvider GameInteropProvider { get; set; } = null!;

    [PluginService]
    private ISigScanner SigScanner { get; set; } = null!;

    [PluginService]
    private IKeyState KeyState { get; set; } = null!;

    [PluginService]
    private IPluginLog Log { get; set; } = null!;

    public Configuration Configuration { get; private set; } = new();

    public async Task LoadAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Configuration = PluginInterface.GetPluginConfig() as Configuration ?? new Configuration();
        bool configDirty = false;
        if (Configuration.Version < 2)
        {
            Configuration.MirrorMode = true;
            Configuration.Version = 2;
            configDirty = true;
        }

        if (Configuration.Version < 3)
        {
            if (Configuration.ActiveSource == TrackingSourceKind.IFacialMocap)
            {
                Configuration.ActiveSource = TrackingSourceKind.VTubeStudioIos;
            }

            if (Configuration.VTubeStudioIosPhonePort is < 1 or > 65535)
            {
                Configuration.VTubeStudioIosPhonePort = VTubeStudioIosProvider.DefaultPhonePort;
            }

            if (Configuration.VTubeStudioIosListenPort is < 1 or > 65535)
            {
                Configuration.VTubeStudioIosListenPort = VTubeStudioIosProvider.DefaultListenPort;
            }

            if (string.IsNullOrWhiteSpace(Configuration.VTubeStudioDesktopHost))
            {
                Configuration.VTubeStudioDesktopHost = VTubeStudioDesktopProvider.DefaultHost;
            }

            if (Configuration.VTubeStudioDesktopPort is < 1 or > 65535)
            {
                Configuration.VTubeStudioDesktopPort = VTubeStudioDesktopProvider.DefaultPort;
            }

            Configuration.VTubeStudioAuthToken ??= string.Empty;
            Configuration.Version = 3;
            configDirty = true;
        }

        if (Configuration.Version < 4)
        {
            Configuration.ExpressionStrength = 1.0f;
            Configuration.EyesGain = 1.0f;
            Configuration.BrowsGain = 1.0f;
            Configuration.MouthGain = 1.0f;
            Configuration.JawGain = 1.0f;
            Configuration.GazeGain = 1.0f;
            Configuration.EnableEyes = true;
            Configuration.EnableBrows = true;
            Configuration.EnableMouth = true;
            Configuration.EnableJaw = true;
            Configuration.EnableGaze = true;
            Configuration.SideFaceSymmetry = true;
            Configuration.SideFaceSymmetryYawDegrees = 25.0f;
            Configuration.Version = 4;
            configDirty = true;
        }

        Configuration.MacroSettings = BuildSyncedMacroSettings();
        if (configDirty)
        {
            SaveConfiguration();
        }

        string assemblyDir = PluginInterface.AssemblyLocation.DirectoryName ?? AppContext.BaseDirectory;
        _profilesDirectory = Path.Combine(PluginInterface.ConfigDirectory.FullName, "profiles");
        Directory.CreateDirectory(_profilesDirectory);
        EnsureTemplateProfileCopied(assemblyDir, _profilesDirectory);

        _webTrackerDirectory = ResolveWebTrackerDirectory(assemblyDir);

        _gposeActorService = new GposeActorService(ClientState, TargetManager, ObjectTable, PlayerState);
        _skeletonScanner = new SkeletonScanner(DataManager, Log);
        _poseHookService = new PoseHookService(GameInteropProvider, SigScanner, Log);
        _brioIpcBridge = new BrioIpcBridge(PluginInterface, ObjectTable, TargetManager, Log);
        _networkDiagnostics = new NetworkDiagnostics();

        ReloadProfiles();
        RigPoseProfile? initialProfile = TryLoadActiveProfile(_profilesDirectory, Configuration.ActiveProfileId);
        Volatile.Write(ref _activeProfile, initialProfile);
        Volatile.Write(ref _activeProfileNeedsRescan, DawntrailFacialBones.ProfileContainsNonFacialBones(initialProfile));
        _trackingPipeline = new TrackingPipeline(initialProfile, Configuration.MacroSettings);

        await RestartTrackingSourceAsync(cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        _debugTab = new DebugTab(
            _gposeActorService,
            _skeletonScanner,
            GetLatestFrame,
            GetConnectionStatus,
            _profilesDirectory,
            OnProfileExported,
            GetLatestPipelineResult,
            () => _poseHookService?.ActiveHookStage ?? "Unavailable",
            () => _poseHookService?.LastAppliedBoneCount ?? 0,
            () => Volatile.Read(ref _activeProfile),
            () => _poseHookService?.GetActiveDeltasSnapshot() ?? []);

        var callbacks = new MainWindowCallbacks(
            SaveConfiguration: SaveConfiguration,
            RestartTrackingSourceAsync: () => RestartTrackingSourceAsync(CancellationToken.None),
            TriggerCalibrate: TriggerCalibrate,
            ResetCalibration: ResetCalibration,
            ToggleFreezePose: ToggleFreezePose,
            SelectProfileById: SelectProfileById,
            ReloadProfiles: ReloadProfiles,
            OpenProfilesFolder: OpenProfilesFolder,
            OpenWebTrackerInBrowser: OpenWebTrackerInBrowser,
            GetAvailableProfiles: GetAvailableProfiles,
            GetConnectionStatus: GetConnectionStatus,
            GetLatestPipelineResult: GetLatestPipelineResult,
            IsLiveHookEnabled: () => _poseHookService?.IsEnabled ?? false,
            SetLiveHookEnabled: SetLiveHookEnabled,
            IsJawOnlyTestMode: () => _poseHookService?.JawOnlyTestMode ?? false,
            SetJawOnlyTestMode: SetJawOnlyTestMode,
            IsPoseLocked: () => _poseHookService?.IsPoseLocked ?? false,
            IsGposeLookAtCameraActive: () => _poseHookService?.IsGposeLookAtCameraActive ?? false,
            IsActiveProfileLegacyDirty: () => Volatile.Read(ref _activeProfileNeedsRescan),
            ClearVTubeStudioAuthToken: ClearVTubeStudioAuthToken,
            GetActiveHookStage: () => _poseHookService?.ActiveHookStage ?? "Unavailable",
            GetLastAppliedBoneCount: () => _poseHookService?.LastAppliedBoneCount ?? 0,
            GetBrioConflict: GetBrioConflict,
            IsBrioAvailable: () => _brioIpcBridge?.IsAvailable ?? false,
            GetBrioStatusMessage: () => _brioIpcBridge?.StatusMessage ?? "Brio IPC not initialized.",
            FreezeBrioActor: FreezeBrioActor,
            BakeToBrio: BakeToBrio);

        _onboardingWizard = new OnboardingWizard(
            Configuration,
            _gposeActorService,
            _skeletonScanner,
            _networkDiagnostics,
            _profilesDirectory,
            callbacks);

        _mainWindow = new MainWindow(
            Configuration,
            _gposeActorService,
            _skeletonScanner,
            _debugTab,
            _networkDiagnostics,
            _onboardingWizard,
            callbacks);

        await Framework.RunOnFrameworkThread(() =>
        {
            if (Volatile.Read(ref _disposed) != 0 || _mainWindow is null)
            {
                return;
            }

            _windowSystem.AddWindow(_mainWindow);
            CommandManager.AddHandler(CommandName, new CommandInfo(OnCommand)
            {
                HelpMessage = "Toggle the XivFaceCap window.",
            });

            PluginInterface.UiBuilder.DisableGposeUiHide = true;
            PluginInterface.UiBuilder.Draw += _windowSystem.Draw;
            PluginInterface.UiBuilder.OpenMainUi += OnOpenUi;
            PluginInterface.UiBuilder.OpenConfigUi += OnOpenUi;
            Framework.Update += OnFrameworkUpdate;
            _uiRegistered = true;
        }).ConfigureAwait(false);

        Log.Information(
            "XivFaceCap loaded (source: {SourceKind}, hook: {HookReady}, brio: {BrioReady}, profiles: {ProfileCount}).",
            Configuration.ActiveSource,
            _poseHookService.IsHookInitialized,
            _brioIpcBridge.IsAvailable,
            _availableProfiles.Count);
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _skeletonScanner?.CancelAutoBootstrap();

        if (_uiRegistered)
        {
            try
            {
                await Framework.RunOnFrameworkThread(UnregisterUiAndHandlers).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                Log.Warning(ex, "Failed to unregister UI handlers on framework thread during shutdown.");
            }
        }

        _poseHookService?.Dispose();
        _poseHookService = null;

        await _sourceLock.WaitAsync().ConfigureAwait(false);
        try
        {
            await StopAndDisposeSourceAsync().ConfigureAwait(false);
        }
        finally
        {
            _sourceLock.Release();
        }

        _brioIpcBridge?.Dispose();
        _brioIpcBridge = null;

        _skeletonScanner?.Dispose();
        _skeletonScanner = null;

        _sourceLock.Dispose();
        Log.Information("XivFaceCap disposed.");
    }

    private void UnregisterUiAndHandlers()
    {
        if (!_uiRegistered)
        {
            return;
        }

        _uiRegistered = false;
        Framework.Update -= OnFrameworkUpdate;
        PluginInterface.UiBuilder.DisableGposeUiHide = false;
        PluginInterface.UiBuilder.Draw -= _windowSystem.Draw;
        PluginInterface.UiBuilder.OpenMainUi -= OnOpenUi;
        PluginInterface.UiBuilder.OpenConfigUi -= OnOpenUi;
        CommandManager.RemoveHandler(CommandName);
        _windowSystem.RemoveAllWindows();
    }

    private void OnFrameworkUpdate(IFramework framework)
    {
        if (Volatile.Read(ref _disposed) != 0
            || _gposeActorService is null
            || _skeletonScanner is null
            || _trackingPipeline is null
            || _poseHookService is null)
        {
            return;
        }

        PollHotkeys();

        float deltaSeconds = (float)framework.UpdateDelta.TotalSeconds;
        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        _skeletonScanner.TickAutoBootstrap(actor, deltaSeconds);

        AutoBootstrapStatus bootstrapStatus = _skeletonScanner.BootstrapStatus;
        if (bootstrapStatus is { State: AutoBootstrapState.Completed, GeneratedProfile: { } generated }
            && (generated.HasFaceRig || generated.Entries.Count > 0)
            && !ReferenceEquals(generated, _lastAutoActivatedProfile))
        {
            _lastAutoActivatedProfile = generated;
            Volatile.Write(ref _activeProfile, generated);
            Volatile.Write(ref _activeProfileNeedsRescan, DawntrailFacialBones.ProfileContainsNonFacialBones(generated));
            _trackingPipeline.SetProfile(generated);
            _ = PersistGeneratedProfileAsync(generated);
        }

        IFaceTrackingSource? source = Volatile.Read(ref _activeSource);
        FaceTrackingFrame? latestFrame = null;
        long lastPacketUtcTicks = 0L;
        if (source is not null)
        {
            source.Mailbox.TryReadLatest(out latestFrame);
            lastPacketUtcTicks = source.Mailbox.LastPacketUtcTicks;
        }

        float actorHeadScale = ResolveActorHeadScale(actor);
        MacroSettings syncedSettings = BuildSyncedMacroSettings();
        Configuration.MacroSettings = syncedSettings;
        _trackingPipeline.UpdateSettings(syncedSettings);
        TrackingPipelineResult result = _trackingPipeline.Process(
            latestFrame,
            lastPacketUtcTicks,
            DateTime.UtcNow.Ticks,
            deltaSeconds,
            actorHeadScale);
        Volatile.Write(ref _latestPipelineResult, result);

        bool suspendForBootstrap = bootstrapStatus.State == AutoBootstrapState.Running;
        _poseHookService.UpdateFrameState(
            _gposeActorService.IsGPosing,
            actor,
            result.BoneDeltas,
            result.ConditionedFrame.HeadRotation,
            result.ConditionedFrame.LeftEyeRotation,
            result.ConditionedFrame.RightEyeRotation,
            suspendForBootstrap);
    }

    private void PollHotkeys()
    {
        if (IsHotkeyTriggered(Configuration.CalibrateHotkey, ref _calibrateHotkeyWasDown))
        {
            TriggerCalibrate();
        }

        if (IsHotkeyTriggered(Configuration.FreezePoseHotkey, ref _freezeHotkeyWasDown))
        {
            ToggleFreezePose();
        }
    }

    private bool IsHotkeyTriggered(HotkeyBinding binding, ref bool wasDown)
    {
        if (binding.VirtualKey == 0 || !KeyState.IsVirtualKeyValid(binding.VirtualKey))
        {
            wasDown = false;
            return false;
        }

        bool keyDown = KeyState[(VirtualKey)binding.VirtualKey];
        bool ctrlDown = KeyState[VirtualKey.CONTROL] || KeyState[VirtualKey.LCONTROL] || KeyState[VirtualKey.RCONTROL];
        bool shiftDown = KeyState[VirtualKey.SHIFT] || KeyState[VirtualKey.LSHIFT] || KeyState[VirtualKey.RSHIFT];
        bool altDown = KeyState[VirtualKey.MENU] || KeyState[VirtualKey.LMENU] || KeyState[VirtualKey.RMENU];

        bool match = keyDown
            && (ctrlDown == binding.Ctrl)
            && (shiftDown == binding.Shift)
            && (altDown == binding.Alt);

        bool triggered = match && !wasDown;
        wasDown = match;
        return triggered;
    }

    private float ResolveActorHeadScale(ResolvedGposeActor? actor)
    {
        if (actor is null)
        {
            return 1.0f;
        }

        SkeletonScanSnapshot? snapshot = _skeletonScanner?.LastSnapshot;
        if (snapshot is not null
            && snapshot.Actor.ObjectId == actor.EntityId
            && float.IsFinite(snapshot.Actor.HeadScale)
            && snapshot.Actor.HeadScale > 0.05f)
        {
            return snapshot.Actor.HeadScale;
        }

        return float.IsFinite(actor.Metadata.HeadScale) && actor.Metadata.HeadScale > 0.05f
            ? actor.Metadata.HeadScale
            : 1.0f;
    }

    private void OnCommand(string command, string arguments)
    {
        _mainWindow?.Toggle();
    }

    private void OnOpenUi()
    {
        if (_mainWindow is not null)
        {
            _mainWindow.IsOpen = true;
        }
    }

    private void SaveConfiguration()
    {
        Configuration.MacroSettings = BuildSyncedMacroSettings();
        _trackingPipeline?.UpdateSettings(Configuration.MacroSettings);
        try
        {
            Configuration.Save(PluginInterface);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to save XivFaceCap configuration.");
        }
    }

    private MacroSettings BuildSyncedMacroSettings()
    {
        return (Configuration.MacroSettings with
        {
            MirrorMode = Configuration.MirrorMode,
            InvertPitch = Configuration.InvertPitch,
            InvertYaw = Configuration.InvertYaw,
            InvertRoll = Configuration.InvertRoll,
            ExpressionStrength = Configuration.ExpressionStrength,
            EyesGain = Configuration.EyesGain,
            BrowsGain = Configuration.BrowsGain,
            MouthGain = Configuration.MouthGain,
            JawGain = Configuration.JawGain,
            GazeGain = Configuration.GazeGain,
            EnableEyes = Configuration.EnableEyes,
            EnableBrows = Configuration.EnableBrows,
            EnableMouth = Configuration.EnableMouth,
            EnableJaw = Configuration.EnableJaw,
            EnableGaze = Configuration.EnableGaze,
            SideFaceSymmetry = Configuration.SideFaceSymmetry,
            SideFaceSymmetryYawDegrees = Configuration.SideFaceSymmetryYawDegrees,
        }).Clamp();
    }

    private Task PersistGeneratedProfileAsync(RigPoseProfile profile)
    {
        return Task.Run(async () =>
        {
            try
            {
                if (Volatile.Read(ref _disposed) != 0 || _skeletonScanner is null)
                {
                    return;
                }

                string savedPath = _skeletonScanner.ExportProfileToDirectory(profile, _profilesDirectory);
                ReloadProfiles();

                await Framework.RunOnFrameworkThread(() =>
                {
                    if (Volatile.Read(ref _disposed) != 0)
                    {
                        return;
                    }

                    Configuration.ActiveProfileId = profile.Id;
                    SaveConfiguration();
                }).ConfigureAwait(false);

                Log.Information("Saved auto-bootstrapped profile '{ProfileId}' to '{SavedPath}'.", profile.Id, savedPath);
            }
            catch (Exception ex)
            {
                Log.Warning(ex, "Failed to persist auto-bootstrapped profile '{ProfileId}'.", profile.Id);
            }
        });
    }

    private async Task RestartTrackingSourceAsync(CancellationToken cancellationToken)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        await _sourceLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (Volatile.Read(ref _disposed) != 0)
            {
                return;
            }

            await StopAndDisposeSourceAsync().ConfigureAwait(false);

            IFaceTrackingSource? newSource = CreateTrackingSource(Configuration, _webTrackerDirectory, OnVTubeStudioAuthTokenIssued);
            Volatile.Write(ref _activeSource, newSource);

            if (newSource is not null)
            {
                try
                {
                    await newSource.StartAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    Log.Error(ex, "Failed to start tracking source {SourceKind}.", newSource.SourceKind);
                }
            }
        }
        finally
        {
            _sourceLock.Release();
        }
    }

    private async Task StopAndDisposeSourceAsync()
    {
        IFaceTrackingSource? source = Interlocked.Exchange(ref _activeSource, null);
        if (source is null)
        {
            return;
        }

        try
        {
            await source.StopAsync().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Error while stopping tracking source {SourceKind}.", source.SourceKind);
        }

        try
        {
            await source.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Error while disposing tracking source {SourceKind}.", source.SourceKind);
        }
    }

    private void TriggerCalibrate()
    {
        _trackingPipeline?.BeginCalibration(1.5);
    }

    private void ResetCalibration()
    {
        _trackingPipeline?.ResetCalibration();
    }

    private void ToggleFreezePose()
    {
        _poseHookService?.TogglePoseLock();
    }

    private void SetLiveHookEnabled(bool enabled)
    {
        if (_poseHookService is not null)
        {
            _poseHookService.IsEnabled = enabled;
        }
    }

    private void SetJawOnlyTestMode(bool jawOnly)
    {
        if (_poseHookService is not null)
        {
            _poseHookService.JawOnlyTestMode = jawOnly;
        }
    }

    private (bool HasConflict, string Message) GetBrioConflict(ResolvedGposeActor? actor)
    {
        if (_brioIpcBridge is null)
        {
            return (false, string.Empty);
        }

        return _brioIpcBridge.HasPotentialConflict(actor, out string message)
            ? (true, message)
            : (false, string.Empty);
    }

    private BrioActionResult FreezeBrioActor(ResolvedGposeActor actor)
    {
        return _brioIpcBridge is not null
            ? _brioIpcBridge.FreezeActor(actor)
            : new BrioActionResult(false, "Brio IPC bridge is not initialized.");
    }

    private BrioActionResult BakeToBrio(ResolvedGposeActor actor)
    {
        return _brioIpcBridge is not null
            ? _brioIpcBridge.BakeExpressionToBrio(actor)
            : new BrioActionResult(false, "Brio IPC bridge is not initialized.");
    }

    private FaceTrackingFrame GetLatestFrame()
    {
        return Volatile.Read(ref _activeSource)?.Mailbox.ReadLatestOrNeutral() ?? FaceTrackingFrame.Neutral;
    }

    private TrackingConnectionStatus GetConnectionStatus()
    {
        IFaceTrackingSource? source = Volatile.Read(ref _activeSource);
        return source is not null
            ? source.GetStatus(DateTime.UtcNow.Ticks)
            : new TrackingConnectionStatus(TrackingConnectionState.Stopped, "No tracking source active.", 0.0, 0L);
    }

    private TrackingPipelineResult? GetLatestPipelineResult()
    {
        return Volatile.Read(ref _latestPipelineResult);
    }

    private IReadOnlyList<ProfileListEntry> GetAvailableProfiles()
    {
        return Volatile.Read(ref _availableProfiles);
    }

    private void ReloadProfiles()
    {
        var entries = new List<ProfileListEntry>();
        if (Directory.Exists(_profilesDirectory))
        {
            foreach (string filePath in Directory.EnumerateFiles(_profilesDirectory, "*.json"))
            {
                try
                {
                    RigPoseProfile profile = ProfileSerializer.LoadFromFile(filePath);
                    int entryCount = profile.HasFaceRig
                        ? profile.FaceRig!.Bones.Count
                        : DawntrailFacialBones.CountGenuineExpressionEntries(profile);

                    entries.Add(new ProfileListEntry(
                        profile.Id,
                        string.IsNullOrWhiteSpace(profile.Name) ? profile.Id : profile.Name,
                        profile.RaceId,
                        profile.TribeId,
                        profile.Gender,
                        profile.HeadId,
                        entryCount,
                        profile.HasFaceRig));
                }
                catch (Exception ex)
                {
                    Log.Warning(ex, "Skipping invalid profile file '{ProfilePath}'.", filePath);
                }
            }
        }

        entries.Sort(static (a, b) =>
        {
            int byName = string.Compare(a.Name, b.Name, StringComparison.OrdinalIgnoreCase);
            return byName != 0 ? byName : string.Compare(a.Id, b.Id, StringComparison.OrdinalIgnoreCase);
        });

        Volatile.Write(ref _availableProfiles, entries);
    }

    private void SelectProfileById(string profileId)
    {
        RigPoseProfile? loaded = TryLoadActiveProfile(_profilesDirectory, profileId);
        if (loaded is null)
        {
            return;
        }

        Volatile.Write(ref _activeProfile, loaded);
        Volatile.Write(ref _activeProfileNeedsRescan, DawntrailFacialBones.ProfileContainsNonFacialBones(loaded));
        _trackingPipeline?.SetProfile(loaded);
        Configuration.ActiveProfileId = loaded.Id;
        SaveConfiguration();
    }

    private void OnProfileExported(RigPoseProfile profile)
    {
        ReloadProfiles();
        Volatile.Write(ref _activeProfile, profile);
        Volatile.Write(ref _activeProfileNeedsRescan, DawntrailFacialBones.ProfileContainsNonFacialBones(profile));
        _trackingPipeline?.SetProfile(profile);
        Configuration.ActiveProfileId = profile.Id;
        SaveConfiguration();
    }

    private void ClearVTubeStudioAuthToken()
    {
        Configuration.VTubeStudioAuthToken = string.Empty;
        SaveConfiguration();
    }

    private void OnVTubeStudioAuthTokenIssued(string token)
    {
        if (Volatile.Read(ref _disposed) != 0 || string.IsNullOrWhiteSpace(token))
        {
            return;
        }

        _ = Framework.RunOnFrameworkThread(() =>
        {
            if (Volatile.Read(ref _disposed) != 0)
            {
                return;
            }

            Configuration.VTubeStudioAuthToken = token;
            SaveConfiguration();
            Log.Information("Saved VTube Studio Desktop API authentication token.");
        });
    }

    private void OpenProfilesFolder()
    {
        try
        {
            Directory.CreateDirectory(_profilesDirectory);
            Process.Start(new ProcessStartInfo
            {
                FileName = _profilesDirectory,
                UseShellExecute = true,
            });
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to open profiles folder '{ProfilesDir}'.", _profilesDirectory);
        }
    }

    private void OpenWebTrackerInBrowser()
    {
        int port = Configuration.WebTrackerPort;
        if (Volatile.Read(ref _activeSource) is WebSocketTrackerServer ws && ws.BoundPort > 0)
        {
            port = ws.BoundPort;
        }

        string url = $"http://127.0.0.1:{port}/";
        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = url,
                UseShellExecute = true,
            });
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to launch webcam tracker URL '{Url}'.", url);
        }
    }

    private static IFaceTrackingSource? CreateTrackingSource(
        Configuration configuration,
        string webTrackerDir,
        Action<string> onVtsTokenIssued)
    {
        return configuration.ActiveSource switch
        {
            TrackingSourceKind.VTubeStudioIos => new VTubeStudioIosProvider(
                configuration.PhoneIpAddress,
                configuration.VTubeStudioIosListenPort,
                configuration.VTubeStudioIosPhonePort),
            TrackingSourceKind.VTubeStudioDesktop => new VTubeStudioDesktopProvider(
                configuration.VTubeStudioDesktopHost,
                configuration.VTubeStudioDesktopPort,
                configuration.VTubeStudioAuthToken,
                onVtsTokenIssued),
            TrackingSourceKind.BrowserWebcam => new WebSocketTrackerServer(configuration.WebTrackerPort, webTrackerDir),
            TrackingSourceKind.IFacialMocap => new VTubeStudioIosProvider(
                configuration.PhoneIpAddress,
                configuration.VTubeStudioIosListenPort,
                configuration.VTubeStudioIosPhonePort),
            TrackingSourceKind.VmcOsc => new VmcOscProvider(configuration.VmcOscPort),
            _ => null,
        };
    }

    private void EnsureTemplateProfileCopied(string assemblyDir, string profilesDir)
    {
        try
        {
            string sourcePath = Path.Combine(assemblyDir, "Profiles", TemplateProfileFileName);
            string destinationPath = Path.Combine(profilesDir, TemplateProfileFileName);
            if (File.Exists(sourcePath) && !File.Exists(destinationPath))
            {
                File.Copy(sourcePath, destinationPath, overwrite: false);
            }
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to copy template profile into '{ProfilesDir}'.", profilesDir);
        }
    }

    private RigPoseProfile? TryLoadActiveProfile(string profilesDir, string activeProfileId)
    {
        string? primaryPath = ResolveProfilePath(profilesDir, activeProfileId);
        string? candidatePath = primaryPath is not null && File.Exists(primaryPath)
            ? primaryPath
            : ResolveProfilePath(profilesDir, Path.GetFileNameWithoutExtension(TemplateProfileFileName));
        if (candidatePath is null || !File.Exists(candidatePath))
        {
            return null;
        }

        try
        {
            return ProfileSerializer.LoadFromFile(candidatePath);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to load profile from '{ProfilePath}'.", candidatePath);
            return null;
        }
    }

    private static string? ResolveProfilePath(string profilesDir, string profileId)
    {
        if (string.IsNullOrWhiteSpace(profileId))
        {
            return null;
        }

        string fileName = profileId.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? profileId
            : $"{profileId}.json";

        if (fileName.Contains(Path.DirectorySeparatorChar)
            || fileName.Contains(Path.AltDirectorySeparatorChar)
            || !string.Equals(Path.GetFileName(fileName), fileName, StringComparison.Ordinal))
        {
            return null;
        }

        string rootFull = Path.GetFullPath(profilesDir);
        string candidateFull = Path.GetFullPath(Path.Combine(rootFull, fileName));
        string rootWithSeparator = rootFull.EndsWith(Path.DirectorySeparatorChar)
            ? rootFull
            : rootFull + Path.DirectorySeparatorChar;

        return candidateFull.StartsWith(rootWithSeparator, StringComparison.OrdinalIgnoreCase)
            ? candidateFull
            : null;
    }

    private static string ResolveWebTrackerDirectory(string assemblyDir)
    {
        string localCandidate = Path.Combine(assemblyDir, "web-tracker");
        if (File.Exists(Path.Combine(localCandidate, "index.html")))
        {
            return localCandidate;
        }

        DirectoryInfo? cursor = Directory.Exists(assemblyDir) ? new DirectoryInfo(assemblyDir) : null;
        while (cursor is not null)
        {
            string repoCandidate = Path.Combine(cursor.FullName, "src", "web-tracker");
            if (File.Exists(Path.Combine(repoCandidate, "index.html")))
            {
                return repoCandidate;
            }

            cursor = cursor.Parent;
        }

        return localCandidate;
    }
}
