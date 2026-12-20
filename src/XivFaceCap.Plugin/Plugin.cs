using System.Numerics;
using Dalamud.Bindings.ImGui;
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

    private GposeActorService? _gposeActorService;
    private SkeletonScanner? _skeletonScanner;
    private TrackingPipeline? _trackingPipeline;
    private IFaceTrackingSource? _activeSource;
    private DebugTab? _debugTab;
    private XivFaceCapDebugWindow? _debugWindow;
    private string _profilesDirectory = string.Empty;
    private bool _uiRegistered;
    private bool _disposed;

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
    private IPluginLog Log { get; set; } = null!;

    public Configuration Configuration { get; private set; } = new();

    public async Task LoadAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Configuration = PluginInterface.GetPluginConfig() as Configuration ?? new Configuration();

        string assemblyDir = PluginInterface.AssemblyLocation.DirectoryName ?? AppContext.BaseDirectory;
        _profilesDirectory = Path.Combine(PluginInterface.ConfigDirectory.FullName, "profiles");
        Directory.CreateDirectory(_profilesDirectory);
        EnsureTemplateProfileCopied(assemblyDir, _profilesDirectory);

        string webTrackerDir = ResolveWebTrackerDirectory(assemblyDir);

        _gposeActorService = new GposeActorService(ClientState, TargetManager, ObjectTable, PlayerState);
        _skeletonScanner = new SkeletonScanner(DataManager, Log);

        RigPoseProfile? initialProfile = TryLoadActiveProfile(_profilesDirectory, Configuration.ActiveProfileId);
        _trackingPipeline = new TrackingPipeline(initialProfile, Configuration.MacroSettings);

        _activeSource = CreateTrackingSource(Configuration, webTrackerDir);
        if (_activeSource is not null)
        {
            try
            {
                await _activeSource.StartAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                Log.Error(ex, "Failed to start tracking source {SourceKind}.", _activeSource.SourceKind);
            }
        }

        cancellationToken.ThrowIfCancellationRequested();

        _debugTab = new DebugTab(
            _gposeActorService,
            _skeletonScanner,
            GetLatestFrame,
            GetConnectionStatus,
            _profilesDirectory,
            OnProfileExported);
        _debugWindow = new XivFaceCapDebugWindow(_debugTab);

        await Framework.RunOnFrameworkThread(() =>
        {
            if (_disposed || _debugWindow is null)
            {
                return;
            }

            _windowSystem.AddWindow(_debugWindow);
            CommandManager.AddHandler(CommandName, new CommandInfo(OnCommand)
            {
                HelpMessage = "Toggle the XivFaceCap debug window.",
            });

            PluginInterface.UiBuilder.Draw += _windowSystem.Draw;
            PluginInterface.UiBuilder.OpenMainUi += OnOpenUi;
            PluginInterface.UiBuilder.OpenConfigUi += OnOpenUi;
            Framework.Update += OnFrameworkUpdate;
            _uiRegistered = true;
        }).ConfigureAwait(false);

        Log.Information(
            "XivFaceCap Wave 2 loaded (source: {SourceKind}, profiles: {ProfilesDir}).",
            Configuration.ActiveSource,
            _profilesDirectory);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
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

        IFaceTrackingSource? source = _activeSource;
        _activeSource = null;
        if (source is not null)
        {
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

        _skeletonScanner?.Dispose();
        _skeletonScanner = null;

        Log.Information("XivFaceCap Wave 2 disposed.");
    }

    private void UnregisterUiAndHandlers()
    {
        if (!_uiRegistered)
        {
            return;
        }

        _uiRegistered = false;
        Framework.Update -= OnFrameworkUpdate;
        PluginInterface.UiBuilder.Draw -= _windowSystem.Draw;
        PluginInterface.UiBuilder.OpenMainUi -= OnOpenUi;
        PluginInterface.UiBuilder.OpenConfigUi -= OnOpenUi;
        CommandManager.RemoveHandler(CommandName);
        _windowSystem.RemoveAllWindows();
    }

    private void OnFrameworkUpdate(IFramework framework)
    {
        if (_gposeActorService is null || _skeletonScanner is null)
        {
            return;
        }

        ResolvedGposeActor? actor = _gposeActorService.GetTargetActor();
        _skeletonScanner.TickAutoBootstrap(actor, (float)framework.UpdateDelta.TotalSeconds);
    }

    private void OnCommand(string command, string arguments)
    {
        _debugWindow?.Toggle();
    }

    private void OnOpenUi()
    {
        if (_debugWindow is not null)
        {
            _debugWindow.IsOpen = true;
        }
    }

    private FaceTrackingFrame GetLatestFrame()
    {
        return _activeSource?.Mailbox.ReadLatestOrNeutral() ?? FaceTrackingFrame.Neutral;
    }

    private TrackingConnectionStatus GetConnectionStatus()
    {
        return _activeSource is not null
            ? _activeSource.GetStatus(DateTime.UtcNow.Ticks)
            : new TrackingConnectionStatus(TrackingConnectionState.Stopped, "No tracking source active.", 0.0, 0L);
    }

    private void OnProfileExported(RigPoseProfile profile)
    {
        _trackingPipeline?.SetProfile(profile);
        Configuration.ActiveProfileId = profile.Id;

        try
        {
            Configuration.Save(PluginInterface);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "Failed to save configuration after exporting profile '{ProfileId}'.", profile.Id);
        }
    }

    private static IFaceTrackingSource? CreateTrackingSource(Configuration configuration, string webTrackerDir)
    {
        return configuration.ActiveSource switch
        {
            TrackingSourceKind.BrowserWebcam => new WebSocketTrackerServer(configuration.WebTrackerPort, webTrackerDir),
            TrackingSourceKind.IFacialMocap => new IFacialMocapProvider(configuration.PhoneIpAddress, configuration.IFacialMocapPort),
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

    private sealed class XivFaceCapDebugWindow : Window
    {
        private readonly DebugTab _debugTab;

        public XivFaceCapDebugWindow(DebugTab debugTab)
            : base("XivFaceCap Debug###XivFaceCapDebug")
        {
            _debugTab = debugTab;
            Size = new Vector2(680f, 560f);
            SizeCondition = ImGuiCond.FirstUseEver;
            SizeConstraints = new WindowSizeConstraints
            {
                MinimumSize = new Vector2(480f, 360f),
                MaximumSize = new Vector2(1920f, 1440f),
            };
        }

        public override void Draw()
        {
            _debugTab.Draw();
        }
    }
}
