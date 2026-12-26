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
using XivFaceCap.Plugin.StreamRig;
using XivFaceCap.Plugin.Tracking;
using XivFaceCap.Plugin.UI;

namespace XivFaceCap.Plugin;

/// <summary>
/// Dalamud API 15 async plugin entry point for XivFaceCap v2.0.
/// </summary>
public sealed class Plugin : IAsyncDalamudPlugin
{
    private const string CommandName = "/facecap";
    private const string TemplateProfileFileName = "dawntrail_base_template.json";

    private readonly WindowSystem _windowSystem = new("XivFaceCap");
    private readonly SemaphoreSlim _sourceLock = new(1, 1);

    private ModelAssetManager? _modelAssetManager;
    private GposeActorService? _gposeActorService;
    private PosegraphRigBuilder? _rigBuilder;
    private PoseHookService? _poseHookService;
    private BrioIpcBridge? _brioIpcBridge;
    private CharaViewRigService? _charaViewRigService;
    private StreamRigWindow? _streamRigWindow;
    private TrackingPipeline? _trackingPipeline;
    private IFaceTrackingSource? _activeSource;
    private TrackingPipelineResult? _latestPipelineResult;
    private RigPoseProfile? _activeProfile;
    private RigPoseProfile? _lastAutoActivatedProfile;
    private NetworkDiagnostics? _networkDiagnostics;
    private DebugTab? _debugTab;
    private MainWindow? _mainWindow;
    private IReadOnlyList<ProfileListEntry> _availableProfiles = [];
    private string _assemblyDirectory = string.Empty;
    private string _profilesDirectory = string.Empty;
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
    private ITextureProvider TextureProvider { get; set; } = null!;

    [PluginService]
    private IPluginLog Log { get; set; } = null!;

    public Configuration Configuration { get; private set; } = new();

    public async Task LoadAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Configuration = PluginInterface.GetPluginConfig() as Configuration ?? new Configuration();
        bool configDirty = Configuration.MigrateAndSanitize();
        Configuration.MacroSettings = BuildSyncedMacroSettings();
        if (configDirty)
        {
            SaveConfiguration();
        }

        _assemblyDirectory = PluginInterface.AssemblyLocation.DirectoryName ?? AppContext.BaseDirectory;
        OnnxNativeLoader.EnsureRegistered(_assemblyDirectory);

        _profilesDirectory = Path.Combine(PluginInterface.ConfigDirectory.FullName, "profiles");
        Directory.CreateDirectory(_profilesDirectory);
        EnsureTemplateProfileCopied(_assemblyDirectory, _profilesDirectory);

        _modelAssetManager = new ModelAssetManager(PluginInterface.GetPluginConfigDirectory());
        _gposeActorService = new GposeActorService(ClientState, TargetManager, ObjectTable, PlayerState);
        _rigBuilder = new PosegraphRigBuilder(DataManager, Log);
        _poseHookService = new PoseHookService(GameInteropProvider, SigScanner, Log);
        _brioIpcBridge = new BrioIpcBridge(PluginInterface, ObjectTable, TargetManager, Log);
        _charaViewRigService = new CharaViewRigService(
            ClientState,
            ObjectTable,
            PlayerState,
            Log,
            Configuration.StreamRigSettings);
        _streamRigWindow = new StreamRigWindow(_charaViewRigService, SaveConfiguration);
        _networkDiagnostics = new NetworkDiagnostics();

        ReloadProfiles();
        RigPoseProfile? initialProfile = TryLoadActiveProfile(_profilesDirectory, Configuration.ActiveProfileId);
        Volatile.Write(ref _activeProfile, initialProfile);
        _trackingPipeline = new TrackingPipeline(initialProfile, Configuration.MacroSettings);

        // Start passive UDP listeners automatically; keep NativeWebcam stopped until the user clicks Start Tracker.
        if (Configuration.ActiveSource != TrackingSourceKind.NativeWebcam)
        {
            await StartTrackingSourceAsync(cancellationToken).ConfigureAwait(false);
        }

        cancellationToken.ThrowIfCancellationRequested();

        _debugTab = new DebugTab(
            _gposeActorService,
            _rigBuilder,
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
            StartTrackingSourceAsync: () => StartTrackingSourceAsync(CancellationToken.None),
            StopTrackingSourceAsync: StopTrackingSourceAsync,
            TriggerCalibrate: TriggerCalibrate,
            ResetCalibration: ResetCalibration,
            ToggleFreezePose: ToggleFreezePose,
            SelectProfileById: SelectProfileById,
            ReloadProfiles: ReloadProfiles,
            OpenProfilesFolder: OpenProfilesFolder,
            GetAvailableProfiles: GetAvailableProfiles,
            GetConnectionStatus: GetConnectionStatus,
            GetLatestPipelineResult: GetLatestPipelineResult,
            GetNativeWebcamProvider: GetNativeWebcamProvider,
            IsLiveHookEnabled: () => _poseHookService?.IsEnabled ?? false,
            SetLiveHookEnabled: SetLiveHookEnabled,
            IsPoseLocked: () => _poseHookService?.IsPoseLocked ?? false,
            IsGposeLookAtCameraActive: () => _poseHookService?.IsGposeLookAtCameraActive ?? false,
            GetActiveHookStage: () => _poseHookService?.ActiveHookStage ?? "Unavailable",
            GetLastAppliedBoneCount: () => _poseHookService?.LastAppliedBoneCount ?? 0,
            GetBrioConflict: GetBrioConflict,
            IsBrioAvailable: () => _brioIpcBridge?.IsAvailable ?? false,
            GetBrioStatusMessage: () => _brioIpcBridge?.StatusMessage ?? "Brio IPC not initialized.",
            FreezeBrioActor: FreezeBrioActor,
            BakeToBrio: BakeToBrio,
            IsStreamRigWindowOpen: () => _streamRigWindow?.IsOpen ?? false,
            SetStreamRigWindowOpen: SetStreamRigWindowOpen,
            SetHandTrackingEnabled: SetHandTrackingEnabled,
            SetHolisticPoseEnabled: SetHolisticPoseEnabled);

        _mainWindow = new MainWindow(
            Configuration,
            _gposeActorService,
            _rigBuilder,
            _charaViewRigService,
            _debugTab,
            _networkDiagnostics,
            TextureProvider,
            callbacks);

        await Framework.RunOnFrameworkThread(() =>
        {
            if (Volatile.Read(ref _disposed) != 0 || _mainWindow is null || _streamRigWindow is null)
            {
                return;
            }

            _windowSystem.AddWindow(_mainWindow);
            _windowSystem.AddWindow(_streamRigWindow);
            CommandManager.AddHandler(CommandName, new CommandInfo(OnCommand)
            {
                HelpMessage = "Toggle XivFaceCap window. Use '/facecap rig' or '/facecap stream' to toggle the OBS Stream Rig window.",
            });

            PluginInterface.UiBuilder.DisableGposeUiHide = true;
            PluginInterface.UiBuilder.Draw += _windowSystem.Draw;
            PluginInterface.UiBuilder.OpenMainUi += OnOpenUi;
            PluginInterface.UiBuilder.OpenConfigUi += OnOpenUi;
            Framework.Update += OnFrameworkUpdate;
            _uiRegistered = true;
        }).ConfigureAwait(false);

        Log.Information(
            "XivFaceCap v2.0 loaded (source: {SourceKind}, hook: {HookReady}, brio: {BrioReady}, profiles: {ProfileCount}).",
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

        _rigBuilder?.CancelBuild();

        if (_uiRegistered)
        {
            try
            {
                await Framework.RunOnFrameworkThread(UnregisterUiAndDisposeFrameworkResources).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                Log.Warning(ex, "Failed to unregister UI handlers on framework thread during shutdown.");
            }
        }
        else
        {
            _charaViewRigService?.Dispose();
            _charaViewRigService = null;
            _mainWindow?.Dispose();
            _mainWindow = null;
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

        _rigBuilder?.Dispose();
        _rigBuilder = null;

        _modelAssetManager?.Dispose();
        _modelAssetManager = null;

        _sourceLock.Dispose();
        Log.Information("XivFaceCap v2.0 disposed.");
    }

    private void UnregisterUiAndDisposeFrameworkResources()
    {
        if (_uiRegistered)
        {
            _uiRegistered = false;
            Framework.Update -= OnFrameworkUpdate;
            PluginInterface.UiBuilder.DisableGposeUiHide = false;
            PluginInterface.UiBuilder.Draw -= _windowSystem.Draw;
            PluginInterface.UiBuilder.OpenMainUi -= OnOpenUi;
            PluginInterface.UiBuilder.OpenConfigUi -= OnOpenUi;
            CommandManager.RemoveHandler(CommandName);
            _windowSystem.RemoveAllWindows();
        }

        _mainWindow?.Dispose();
        _mainWindow = null;
        _streamRigWindow = null;

        // Dispose CharaViewRigService on the framework thread before PoseHookService.
        _charaViewRigService?.Dispose();
        _charaViewRigService = null;
    }

    private void OnFrameworkUpdate(IFramework framework)
    {
        if (Volatile.Read(ref _disposed) != 0
            || _gposeActorService is null
            || _rigBuilder is null
            || _trackingPipeline is null
            || _poseHookService is null)
        {
            return;
        }

        PollHotkeys();

        // Update CharaView Stream Rig BEFORE PoseHookService so ActiveCharacterBaseAddress is fresh on this frame.
        bool isStreamRigOpen = _streamRigWindow?.IsOpen ?? false;
        _charaViewRigService?.Update(isStreamRigOpen);
        nint streamRigCharacterBase = _charaViewRigService?.ActiveCharacterBaseAddress ?? nint.Zero;

        float deltaSeconds = (float)framework.UpdateDelta.TotalSeconds;
        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        _rigBuilder.TickBuild(actor);

        RigBuildStatus buildStatus = _rigBuilder.Status;
        if (buildStatus is { State: RigBuildState.Completed, GeneratedProfile: { } generated }
            && (generated.HasFaceRig || generated.Entries.Count > 0)
            && !ReferenceEquals(generated, _lastAutoActivatedProfile))
        {
            _lastAutoActivatedProfile = generated;
            Volatile.Write(ref _activeProfile, generated);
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

        bool suspendForBootstrap = buildStatus.State == RigBuildState.Running;
        _poseHookService.UpdateFrameState(
            _gposeActorService.IsGPosing,
            actor,
            result.BoneDeltas,
            result.ConditionedFrame.HeadRotation,
            result.ConditionedFrame.LeftEyeRotation,
            result.ConditionedFrame.RightEyeRotation,
            suspendForBootstrap,
            streamRigCharacterBase,
            result.HandPose);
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

        SkeletonScanSnapshot? snapshot = _rigBuilder?.LastSnapshot;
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
        string arg = arguments.Trim();
        if (string.Equals(arg, "rig", StringComparison.OrdinalIgnoreCase)
            || string.Equals(arg, "stream", StringComparison.OrdinalIgnoreCase))
        {
            if (_streamRigWindow is not null)
            {
                _streamRigWindow.Toggle();
            }

            return;
        }

        _mainWindow?.Toggle();
    }

    private void OnOpenUi()
    {
        if (_mainWindow is not null)
        {
            _mainWindow.IsOpen = true;
        }
    }

    private void SetStreamRigWindowOpen(bool open)
    {
        if (_streamRigWindow is not null)
        {
            _streamRigWindow.IsOpen = open;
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
            BlinkLinkMode = Configuration.BlinkLinkMode,
            BlinkLinkYawDegrees = Configuration.BlinkLinkYawDegrees,
            TrackingLostMode = Configuration.TrackingLostMode,
            TrackingLostTimeoutMs = Configuration.TrackingLostTimeoutMs,
            FadeToNeutralSeconds = Configuration.FadeToNeutralSeconds,
            SideFaceSymmetry = Configuration.SideFaceSymmetry,
            SideFaceSymmetryYawDegrees = Configuration.SideFaceSymmetryYawDegrees,
            EnableHands = Configuration.EnableHands,
            EnableHolisticPose = Configuration.EnableHolisticPose,
            EnableUpperBodyLean = Configuration.EnableUpperBodyLean,
            EnableWristRotation = Configuration.EnableWristRotation,
            EnableArmFollow = Configuration.EnableArmFollow,
            HandsGain = Configuration.HandsGain,
            HandSmoothing = Configuration.HandSmoothing,
            HandDropMode = Configuration.HandDropMode,
            HandDropFadeSeconds = Configuration.HandDropFadeSeconds,
        }).Clamp();
    }

    private Task PersistGeneratedProfileAsync(RigPoseProfile profile)
    {
        return Task.Run(async () =>
        {
            try
            {
                if (Volatile.Read(ref _disposed) != 0 || _rigBuilder is null)
                {
                    return;
                }

                string savedPath = _rigBuilder.ExportProfileToDirectory(profile, _profilesDirectory);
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

                Log.Information("Saved Posegraph profile '{ProfileId}' to '{SavedPath}'.", profile.Id, savedPath);
            }
            catch (Exception ex)
            {
                Log.Warning(ex, "Failed to persist Posegraph profile '{ProfileId}'.", profile.Id);
            }
        });
    }

    private async Task StartTrackingSourceAsync(CancellationToken cancellationToken)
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

            IFaceTrackingSource newSource = CreateTrackingSource();
            Volatile.Write(ref _activeSource, newSource);

            try
            {
                await newSource.StartAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                Log.Error(ex, "Failed to start tracking source {SourceKind}.", newSource.SourceKind);
                throw;
            }
        }
        finally
        {
            _sourceLock.Release();
        }
    }

    private async Task StopTrackingSourceAsync()
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        await _sourceLock.WaitAsync().ConfigureAwait(false);
        try
        {
            await StopAndDisposeSourceAsync().ConfigureAwait(false);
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

    private IFaceTrackingSource CreateTrackingSource()
    {
        return Configuration.ActiveSource switch
        {
            TrackingSourceKind.IFacialMocap => new IFacialMocapProvider(port: Configuration.IFacialMocapPort),
            TrackingSourceKind.VmcOsc => new VmcOscProvider(Configuration.VmcOscPort),
            _ => CreateNativeWebcamProvider(),
        };
    }

    private NativeWebcamProvider CreateNativeWebcamProvider()
    {
        var provider = new NativeWebcamProvider(_modelAssetManager!, _assemblyDirectory);
        provider.Configure(
            Configuration.WebcamDeviceSymbolicLink,
            Configuration.WebcamPreferredModeKey,
            Configuration.WebcamAutoExposure,
            Configuration.WebcamManualExposure,
            Configuration.WebcamDisableLowLightCompensation,
            Configuration.WebcamIntraOpThreads,
            Configuration.EnableHands,
            Configuration.WebcamHandThreads,
            Configuration.EnableHolisticPose);
        return provider;
    }

    private NativeWebcamProvider? GetNativeWebcamProvider()
    {
        return Volatile.Read(ref _activeSource) as NativeWebcamProvider;
    }

    private void SetHandTrackingEnabled(bool enabled)
    {
        Configuration.EnableHands = enabled;
        SaveConfiguration();
        GetNativeWebcamProvider()?.SetHandTrackingEnabled(enabled);
    }

    private void SetHolisticPoseEnabled(bool enabled)
    {
        Configuration.EnableHolisticPose = enabled;
        SaveConfiguration();
        GetNativeWebcamProvider()?.SetHolisticPoseEnabled(enabled);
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
            : new TrackingConnectionStatus(TrackingConnectionState.Stopped, "Tracker stopped.", 0.0, 0L);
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
        _trackingPipeline?.SetProfile(loaded);
        Configuration.ActiveProfileId = loaded.Id;
        SaveConfiguration();
    }

    private void OnProfileExported(RigPoseProfile profile)
    {
        ReloadProfiles();
        Volatile.Write(ref _activeProfile, profile);
        _trackingPipeline?.SetProfile(profile);
        Configuration.ActiveProfileId = profile.Id;
        SaveConfiguration();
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
}
