using Dalamud.Game.ClientState.Objects.Types;
using Dalamud.Plugin;
using Dalamud.Plugin.Ipc;
using Dalamud.Plugin.Ipc.Exceptions;
using Dalamud.Plugin.Services;

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Result of an explicit, user-triggered Brio IPC operation.
/// </summary>
public sealed record BrioActionResult(bool Success, string Message);

/// <summary>
/// Runtime-discovered IPC bridge for optional Etheirys/Brio integration.
/// Never writes to Brio per frame; pose baking is strictly one-shot when explicitly requested.
/// </summary>
public sealed class BrioIpcBridge : IDisposable
{
    private const string BrioInternalName = "Brio";
    private const string ApiVersionChannel = "Brio.ApiVersion";
    private const string IsAvailableChannel = "Brio.IsAvailable";
    private const string IsValidGposeSessionChannel = "Brio.IsValidGPoseSession";
    private const string FreezeActorChannel = "Brio.Actor.Freeze";
    private const string UnfreezeActorChannel = "Brio.Actor.UnFreeze";
    private const string GetSpeedChannel = "Brio.Actor.GetSpeed";
    private const string GetPoseAsJsonChannel = "Brio.Actor.Pose.GetPoseAsJson";
    private const string LoadPoseFromJsonChannel = "Brio.Actor.Pose.LoadFromJson";

    private const long ConflictPollIntervalMs = 500L;
    private const float FrozenSpeedEpsilon = 0.001f;
    private const string FrozenConflictWarning =
        "Brio appears to have frozen this actor's animation. Disable Brio Face Control while live-tracking, or use 'Bake Expression to Brio' for a one-shot snapshot.";

    private readonly IDalamudPluginInterface _pluginInterface;
    private readonly IObjectTable _objectTable;
    private readonly ITargetManager _targetManager;
    private readonly IPluginLog _log;
    private readonly object _sync = new();

    private ICallGateSubscriber<bool>? _isValidGposeSessionSubscriber;
    private ICallGateSubscriber<IGameObject, bool>? _freezeSubscriber;
    private ICallGateSubscriber<IGameObject, bool>? _unfreezeSubscriber;
    private ICallGateSubscriber<IGameObject, float>? _getSpeedSubscriber;
    private ICallGateSubscriber<IGameObject, string?>? _getPoseAsJsonSubscriber;

    private bool _isBrioInstalled;
    private bool _isAvailable;
    private (int Major, int Minor)? _apiVersion;
    private string _statusMessage = "Brio availability has not been checked yet.";
    private bool _disposed;

    private bool _hasConflictCache;
    private long _lastConflictPollTickMs;
    private uint _lastConflictEntityId;
    private nint _lastConflictAddress;
    private bool _lastConflictResult;
    private string _lastConflictWarning = string.Empty;

    public BrioIpcBridge(
        IDalamudPluginInterface pluginInterface,
        IObjectTable objectTable,
        ITargetManager targetManager,
        IPluginLog log)
    {
        ArgumentNullException.ThrowIfNull(pluginInterface);
        ArgumentNullException.ThrowIfNull(objectTable);
        ArgumentNullException.ThrowIfNull(targetManager);
        ArgumentNullException.ThrowIfNull(log);

        _pluginInterface = pluginInterface;
        _objectTable = objectTable;
        _targetManager = targetManager;
        _log = log;

        RefreshAvailability();
    }

    public bool IsBrioInstalled
    {
        get
        {
            lock (_sync)
            {
                return _isBrioInstalled;
            }
        }
    }

    public bool IsAvailable
    {
        get
        {
            lock (_sync)
            {
                return _isAvailable;
            }
        }
    }

    public (int Major, int Minor)? ApiVersion
    {
        get
        {
            lock (_sync)
            {
                return _apiVersion;
            }
        }
    }

    public string StatusMessage
    {
        get
        {
            lock (_sync)
            {
                return _statusMessage;
            }
        }
    }

    public void RefreshAvailability()
    {
        lock (_sync)
        {
            ClearCachedSubscribersAndConflictState();

            if (_disposed)
            {
                _isBrioInstalled = false;
                _isAvailable = false;
                _apiVersion = null;
                _statusMessage = "Brio IPC bridge has been disposed.";
                return;
            }
        }

        bool installed = IsBrioPluginLoaded();
        if (!installed)
        {
            SetState(
                isInstalled: false,
                isAvailable: false,
                apiVersion: null,
                statusMessage: "Brio is not installed or loaded.");
            return;
        }

        ICallGateSubscriber<(int, int)>? apiVersionSubscriber =
            TryGetSubscriber<(int, int)>(ApiVersionChannel);
        if (apiVersionSubscriber is null || !HasFunctionSafe(apiVersionSubscriber, ApiVersionChannel))
        {
            SetState(
                isInstalled: true,
                isAvailable: false,
                apiVersion: null,
                statusMessage: $"Brio is loaded, but IPC channel '{ApiVersionChannel}' is unavailable.");
            return;
        }

        (int Major, int Minor) apiVersion;
        try
        {
            apiVersion = apiVersionSubscriber.InvokeFunc();
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Brio IPC channel '{Channel}' failed during availability check.", ApiVersionChannel);
            SetState(
                isInstalled: true,
                isAvailable: false,
                apiVersion: null,
                statusMessage: $"Brio IPC error while querying API version: {ex.Message}");
            return;
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Unexpected error while querying Brio IPC channel '{Channel}'.", ApiVersionChannel);
            SetState(
                isInstalled: true,
                isAvailable: false,
                apiVersion: null,
                statusMessage: "Failed to query Brio API version.");
            return;
        }

        ICallGateSubscriber<bool>? isAvailableSubscriber = TryGetSubscriber<bool>(IsAvailableChannel);
        if (isAvailableSubscriber is not null && HasFunctionSafe(isAvailableSubscriber, IsAvailableChannel))
        {
            try
            {
                if (!isAvailableSubscriber.InvokeFunc())
                {
                    SetState(
                        isInstalled: true,
                        isAvailable: false,
                        apiVersion: apiVersion,
                        statusMessage: $"Brio v{apiVersion.Major}.{apiVersion.Minor} is loaded, but currently reports IPC unavailable.");
                    return;
                }
            }
            catch (IpcTypeMismatchError ex)
            {
                _log.Debug(ex, "Optional Brio IPC channel '{Channel}' had an unexpected signature; continuing.", IsAvailableChannel);
            }
            catch (IpcError ex)
            {
                _log.Debug(ex, "Optional Brio IPC channel '{Channel}' failed; marking Brio unavailable.", IsAvailableChannel);
                SetState(
                    isInstalled: true,
                    isAvailable: false,
                    apiVersion: apiVersion,
                    statusMessage: $"Brio v{apiVersion.Major}.{apiVersion.Minor} IPC is not ready yet.");
                return;
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Unexpected error invoking optional Brio IPC channel '{Channel}'.", IsAvailableChannel);
            }
        }

        ICallGateSubscriber<bool>? isValidGposeSessionSubscriber = TryGetSubscriber<bool>(IsValidGposeSessionChannel);
        ICallGateSubscriber<IGameObject, bool>? freezeSubscriber =
            TryGetSubscriber<IGameObject, bool>(FreezeActorChannel);
        ICallGateSubscriber<IGameObject, bool>? unfreezeSubscriber =
            TryGetSubscriber<IGameObject, bool>(UnfreezeActorChannel);
        ICallGateSubscriber<IGameObject, float>? getSpeedSubscriber =
            TryGetSubscriber<IGameObject, float>(GetSpeedChannel);
        ICallGateSubscriber<IGameObject, string?>? getPoseAsJsonSubscriber =
            TryGetSubscriber<IGameObject, string?>(GetPoseAsJsonChannel);

        lock (_sync)
        {
            if (_disposed)
            {
                ClearCachedSubscribersAndConflictState();
                _isBrioInstalled = false;
                _isAvailable = false;
                _apiVersion = null;
                _statusMessage = "Brio IPC bridge has been disposed.";
                return;
            }

            _isValidGposeSessionSubscriber = isValidGposeSessionSubscriber;
            _freezeSubscriber = freezeSubscriber;
            _unfreezeSubscriber = unfreezeSubscriber;
            _getSpeedSubscriber = getSpeedSubscriber;
            _getPoseAsJsonSubscriber = getPoseAsJsonSubscriber;
            _isBrioInstalled = true;
            _isAvailable = true;
            _apiVersion = apiVersion;
            _statusMessage = $"Brio IPC ready (API v{apiVersion.Major}.{apiVersion.Minor}).";
        }
    }

    public bool HasPotentialConflict(ResolvedGposeActor? actor, out string warningMessage)
    {
        warningMessage = string.Empty;
        if (actor is null)
        {
            return false;
        }

        ICallGateSubscriber<bool>? isValidGposeSessionSubscriber;
        ICallGateSubscriber<IGameObject, float>? getSpeedSubscriber;
        long nowMs = Environment.TickCount64;

        lock (_sync)
        {
            if (_disposed || !_isAvailable)
            {
                return false;
            }

            if (_hasConflictCache
                && _lastConflictEntityId == actor.EntityId
                && _lastConflictAddress == actor.Address
                && nowMs - _lastConflictPollTickMs < ConflictPollIntervalMs)
            {
                warningMessage = _lastConflictWarning;
                return _lastConflictResult;
            }

            isValidGposeSessionSubscriber = _isValidGposeSessionSubscriber;
            getSpeedSubscriber = _getSpeedSubscriber;
        }

        bool hasConflict = false;
        string warning = string.Empty;

        if (isValidGposeSessionSubscriber is not null
            && HasFunctionSafe(isValidGposeSessionSubscriber, IsValidGposeSessionChannel))
        {
            try
            {
                if (!isValidGposeSessionSubscriber.InvokeFunc())
                {
                    StoreConflictCache(actor, hasConflict: false, warning: string.Empty);
                    return false;
                }
            }
            catch (IpcError ex)
            {
                _log.Debug(ex, "Brio IPC channel '{Channel}' failed during conflict check.", IsValidGposeSessionChannel);
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Unexpected error invoking Brio IPC channel '{Channel}'.", IsValidGposeSessionChannel);
            }
        }

        if (getSpeedSubscriber is not null && HasFunctionSafe(getSpeedSubscriber, GetSpeedChannel))
        {
            IGameObject? gameObject = ResolveManagedGameObject(actor);
            if (gameObject is not null)
            {
                try
                {
                    float speed = getSpeedSubscriber.InvokeFunc(gameObject);
                    if (!float.IsNaN(speed) && speed <= FrozenSpeedEpsilon)
                    {
                        hasConflict = true;
                        warning = FrozenConflictWarning;
                    }
                }
                catch (IpcError ex)
                {
                    _log.Debug(ex, "Brio IPC channel '{Channel}' failed during conflict check.", GetSpeedChannel);
                }
                catch (Exception ex)
                {
                    _log.Debug(ex, "Unexpected error invoking Brio IPC channel '{Channel}'.", GetSpeedChannel);
                }
            }
        }

        StoreConflictCache(actor, hasConflict, warning);
        warningMessage = warning;
        return hasConflict;
    }

    public BrioActionResult FreezeActor(ResolvedGposeActor actor)
    {
        ArgumentNullException.ThrowIfNull(actor);
        return InvokeFreezeToggle(actor, freeze: true);
    }

    public BrioActionResult UnfreezeActor(ResolvedGposeActor actor)
    {
        ArgumentNullException.ThrowIfNull(actor);
        return InvokeFreezeToggle(actor, freeze: false);
    }

    public BrioActionResult BakeExpressionToBrio(ResolvedGposeActor actor)
    {
        ArgumentNullException.ThrowIfNull(actor);

        if (!EnsureAvailable(out string unavailableMessage))
        {
            return new BrioActionResult(false, unavailableMessage);
        }

        ICallGateSubscriber<bool>? isValidGposeSessionSubscriber;
        ICallGateSubscriber<IGameObject, string?>? getPoseAsJsonSubscriber;
        (int Major, int Minor)? apiVersion;

        lock (_sync)
        {
            if (_disposed)
            {
                return new BrioActionResult(false, "Brio IPC bridge has been disposed.");
            }

            isValidGposeSessionSubscriber = _isValidGposeSessionSubscriber;
            getPoseAsJsonSubscriber = _getPoseAsJsonSubscriber;
            apiVersion = _apiVersion;
        }

        if (isValidGposeSessionSubscriber is not null
            && HasFunctionSafe(isValidGposeSessionSubscriber, IsValidGposeSessionChannel))
        {
            try
            {
                if (!isValidGposeSessionSubscriber.InvokeFunc())
                {
                    return new BrioActionResult(false, "Brio reports no valid GPose session is active.");
                }
            }
            catch (IpcError ex)
            {
                _log.Debug(ex, "Optional Brio IPC channel '{Channel}' failed during bake; continuing.", IsValidGposeSessionChannel);
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Unexpected error invoking '{Channel}' during bake; continuing.", IsValidGposeSessionChannel);
            }
        }

        if (getPoseAsJsonSubscriber is null || !HasFunctionSafe(getPoseAsJsonSubscriber, GetPoseAsJsonChannel))
        {
            return new BrioActionResult(false, $"Brio IPC channel '{GetPoseAsJsonChannel}' is unavailable.");
        }

        IGameObject? gameObject = ResolveManagedGameObject(actor);
        if (gameObject is null)
        {
            return new BrioActionResult(false, $"Could not resolve active game object for '{FormatActorLabel(actor)}'.");
        }

        string? poseJson;
        try
        {
            poseJson = getPoseAsJsonSubscriber.InvokeFunc(gameObject);
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Brio IPC channel '{Channel}' failed during expression bake.", GetPoseAsJsonChannel);
            return new BrioActionResult(false, $"Brio IPC error while reading pose JSON: {ex.Message}");
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Unexpected error while invoking Brio IPC channel '{Channel}'.", GetPoseAsJsonChannel);
            return new BrioActionResult(false, $"Failed to read pose JSON from Brio: {ex.Message}");
        }

        if (string.IsNullOrWhiteSpace(poseJson))
        {
            return new BrioActionResult(false, "Brio returned an empty pose snapshot.");
        }

        bool preferV3 = apiVersion is { Major: >= 3 };
        return LoadPoseFromJsonWithFallback(gameObject, poseJson, preferV3);
    }

    public void Dispose()
    {
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            ClearCachedSubscribersAndConflictState();
            _isBrioInstalled = false;
            _isAvailable = false;
            _apiVersion = null;
            _statusMessage = "Brio IPC bridge has been disposed.";
        }
    }

    private BrioActionResult InvokeFreezeToggle(ResolvedGposeActor actor, bool freeze)
    {
        if (!EnsureAvailable(out string unavailableMessage))
        {
            return new BrioActionResult(false, unavailableMessage);
        }

        string channelName = freeze ? FreezeActorChannel : UnfreezeActorChannel;
        ICallGateSubscriber<IGameObject, bool>? subscriber;

        lock (_sync)
        {
            if (_disposed)
            {
                return new BrioActionResult(false, "Brio IPC bridge has been disposed.");
            }

            subscriber = freeze ? _freezeSubscriber : _unfreezeSubscriber;
        }

        if (subscriber is null || !HasFunctionSafe(subscriber, channelName))
        {
            return new BrioActionResult(false, $"Brio IPC channel '{channelName}' is unavailable.");
        }

        IGameObject? gameObject = ResolveManagedGameObject(actor);
        if (gameObject is null)
        {
            return new BrioActionResult(false, $"Could not resolve active game object for '{FormatActorLabel(actor)}'.");
        }

        try
        {
            bool succeeded = subscriber.InvokeFunc(gameObject);
            if (!succeeded)
            {
                return new BrioActionResult(
                    false,
                    freeze ? "Brio failed to freeze the actor." : "Brio failed to unfreeze the actor.");
            }

            lock (_sync)
            {
                ClearConflictCache();
            }

            return new BrioActionResult(
                true,
                freeze ? "Froze actor animation in Brio." : "Unfroze actor animation in Brio.");
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Brio IPC channel '{Channel}' failed.", channelName);
            return new BrioActionResult(false, $"Brio IPC error: {ex.Message}");
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Unexpected error while invoking Brio IPC channel '{Channel}'.", channelName);
            return new BrioActionResult(
                false,
                freeze
                    ? $"Unexpected error freezing actor in Brio: {ex.Message}"
                    : $"Unexpected error unfreezing actor in Brio: {ex.Message}");
        }
    }

    private BrioActionResult LoadPoseFromJsonWithFallback(IGameObject gameObject, string poseJson, bool preferV3)
    {
        LoadAttemptResult first = preferV3
            ? TryInvokeLoadFromJsonV3(gameObject, poseJson)
            : TryInvokeLoadFromJsonV2(gameObject, poseJson);
        if (first.Outcome is LoadAttemptOutcome.Succeeded or LoadAttemptOutcome.RejectedByBrio)
        {
            return ToActionResult(first);
        }

        LoadAttemptResult second = preferV3
            ? TryInvokeLoadFromJsonV2(gameObject, poseJson)
            : TryInvokeLoadFromJsonV3(gameObject, poseJson);
        if (second.Outcome is LoadAttemptOutcome.Succeeded or LoadAttemptOutcome.RejectedByBrio)
        {
            return ToActionResult(second);
        }

        string failureMessage = second.ErrorMessage ?? first.ErrorMessage
            ?? $"Brio IPC channel '{LoadPoseFromJsonChannel}' is unavailable or incompatible.";
        return new BrioActionResult(false, failureMessage);
    }

    private LoadAttemptResult TryInvokeLoadFromJsonV3(IGameObject gameObject, string poseJson)
    {
        // Brio V3 (PosingAPI.cs): (IGameObject actor, bool isLegacyCMToolPose, string poseJson) -> bool
        ICallGateSubscriber<IGameObject, bool, string, bool>? subscriber =
            TryGetSubscriber<IGameObject, bool, string, bool>(LoadPoseFromJsonChannel);
        if (subscriber is null || !HasFunctionSafe(subscriber, LoadPoseFromJsonChannel))
        {
            return new LoadAttemptResult(
                LoadAttemptOutcome.Unavailable,
                $"Brio IPC channel '{LoadPoseFromJsonChannel}' (V3 signature) is unavailable.");
        }

        try
        {
            bool loaded = subscriber.InvokeFunc(gameObject, false, poseJson);
            return loaded
                ? new LoadAttemptResult(LoadAttemptOutcome.Succeeded, null)
                : new LoadAttemptResult(
                    LoadAttemptOutcome.RejectedByBrio,
                    "Brio rejected the pose snapshot (LoadFromJson returned false).");
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Brio V3 '{Channel}' invocation failed.", LoadPoseFromJsonChannel);
            return new LoadAttemptResult(
                LoadAttemptOutcome.IpcFailure,
                $"Brio IPC error while loading pose snapshot: {ex.Message}");
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Unexpected error invoking Brio V3 '{Channel}'.", LoadPoseFromJsonChannel);
            return new LoadAttemptResult(
                LoadAttemptOutcome.IpcFailure,
                $"Failed to load pose snapshot into Brio: {ex.Message}");
        }
    }

    private LoadAttemptResult TryInvokeLoadFromJsonV2(IGameObject gameObject, string poseJson)
    {
        // Brio V2 (BrioAPI_V2.cs): (IGameObject actor, string poseJson, bool isLegacyCMToolPose) -> bool
        ICallGateSubscriber<IGameObject, string, bool, bool>? subscriber =
            TryGetSubscriber<IGameObject, string, bool, bool>(LoadPoseFromJsonChannel);
        if (subscriber is null || !HasFunctionSafe(subscriber, LoadPoseFromJsonChannel))
        {
            return new LoadAttemptResult(
                LoadAttemptOutcome.Unavailable,
                $"Brio IPC channel '{LoadPoseFromJsonChannel}' (V2 signature) is unavailable.");
        }

        try
        {
            bool loaded = subscriber.InvokeFunc(gameObject, poseJson, false);
            return loaded
                ? new LoadAttemptResult(LoadAttemptOutcome.Succeeded, null)
                : new LoadAttemptResult(
                    LoadAttemptOutcome.RejectedByBrio,
                    "Brio rejected the pose snapshot (LoadFromJson returned false).");
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Brio V2 '{Channel}' invocation failed.", LoadPoseFromJsonChannel);
            return new LoadAttemptResult(
                LoadAttemptOutcome.IpcFailure,
                $"Brio IPC error while loading pose snapshot: {ex.Message}");
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Unexpected error invoking Brio V2 '{Channel}'.", LoadPoseFromJsonChannel);
            return new LoadAttemptResult(
                LoadAttemptOutcome.IpcFailure,
                $"Failed to load pose snapshot into Brio: {ex.Message}");
        }
    }

    private bool EnsureAvailable(out string unavailableMessage)
    {
        lock (_sync)
        {
            if (_disposed)
            {
                unavailableMessage = "Brio IPC bridge has been disposed.";
                return false;
            }

            if (_isAvailable)
            {
                unavailableMessage = string.Empty;
                return true;
            }
        }

        RefreshAvailability();

        lock (_sync)
        {
            if (_isAvailable)
            {
                unavailableMessage = string.Empty;
                return true;
            }

            unavailableMessage = _statusMessage;
            return false;
        }
    }

    private bool IsBrioPluginLoaded()
    {
        try
        {
            return _pluginInterface.InstalledPlugins.Any(plugin =>
                plugin.IsLoaded
                && string.Equals(plugin.InternalName, BrioInternalName, StringComparison.OrdinalIgnoreCase));
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Failed to enumerate installed plugins while checking for Brio.");
            return false;
        }
    }

    private IGameObject? ResolveManagedGameObject(ResolvedGposeActor actor)
    {
        IGameObject? gposeTarget = _targetManager.GPoseTarget;
        if (MatchesActor(gposeTarget, actor))
        {
            return gposeTarget;
        }

        IGameObject? target = _targetManager.Target;
        if (MatchesActor(target, actor))
        {
            return target;
        }

        if (actor.EntityId != 0)
        {
            IGameObject? byEntityId = _objectTable.SearchByEntityId(actor.EntityId);
            if (byEntityId is not null && byEntityId.IsValid() && byEntityId.Address != nint.Zero)
            {
                return byEntityId;
            }
        }

        if (actor.Address != nint.Zero)
        {
            try
            {
                IGameObject? byAddress = _objectTable.CreateObjectReference(actor.Address);
                if (byAddress is not null
                    && byAddress.IsValid()
                    && (actor.EntityId == 0 || byAddress.EntityId == actor.EntityId))
                {
                    return byAddress;
                }
            }
            catch (Exception ex)
            {
                _log.Debug(
                    ex,
                    "Failed to resolve actor object reference for address 0x{Address:X}.",
                    actor.Address.ToInt64());
            }
        }

        return null;
    }

    private ICallGateSubscriber<TRet>? TryGetSubscriber<TRet>(string channelName)
    {
        try
        {
            return _pluginInterface.GetIpcSubscriber<TRet>(channelName);
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Failed to acquire Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Unexpected error acquiring Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
    }

    private ICallGateSubscriber<T1, TRet>? TryGetSubscriber<T1, TRet>(string channelName)
    {
        try
        {
            return _pluginInterface.GetIpcSubscriber<T1, TRet>(channelName);
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Failed to acquire Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Unexpected error acquiring Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
    }

    private ICallGateSubscriber<T1, T2, T3, TRet>? TryGetSubscriber<T1, T2, T3, TRet>(string channelName)
    {
        try
        {
            return _pluginInterface.GetIpcSubscriber<T1, T2, T3, TRet>(channelName);
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "Failed to acquire Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Unexpected error acquiring Brio IPC subscriber '{Channel}'.", channelName);
            return null;
        }
    }

    private bool HasFunctionSafe(ICallGateSubscriber subscriber, string channelName)
    {
        try
        {
            return subscriber.HasFunction;
        }
        catch (IpcError ex)
        {
            _log.Debug(ex, "IPC error checking availability for '{Channel}'.", channelName);
            return false;
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Unexpected error checking availability for '{Channel}'.", channelName);
            return false;
        }
    }

    private void SetState(
        bool isInstalled,
        bool isAvailable,
        (int Major, int Minor)? apiVersion,
        string statusMessage)
    {
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }

            ClearCachedSubscribersAndConflictState();
            _isBrioInstalled = isInstalled;
            _isAvailable = isAvailable;
            _apiVersion = apiVersion;
            _statusMessage = statusMessage;
        }
    }

    private void StoreConflictCache(ResolvedGposeActor actor, bool hasConflict, string warning)
    {
        lock (_sync)
        {
            if (_disposed || !_isAvailable)
            {
                return;
            }

            _hasConflictCache = true;
            _lastConflictPollTickMs = Environment.TickCount64;
            _lastConflictEntityId = actor.EntityId;
            _lastConflictAddress = actor.Address;
            _lastConflictResult = hasConflict;
            _lastConflictWarning = warning;
        }
    }

    private void ClearCachedSubscribersAndConflictState()
    {
        _isValidGposeSessionSubscriber = null;
        _freezeSubscriber = null;
        _unfreezeSubscriber = null;
        _getSpeedSubscriber = null;
        _getPoseAsJsonSubscriber = null;
        ClearConflictCache();
    }

    private void ClearConflictCache()
    {
        _hasConflictCache = false;
        _lastConflictPollTickMs = 0L;
        _lastConflictEntityId = 0U;
        _lastConflictAddress = nint.Zero;
        _lastConflictResult = false;
        _lastConflictWarning = string.Empty;
    }

    private static bool MatchesActor(IGameObject? candidate, ResolvedGposeActor actor)
    {
        if (candidate is null || !candidate.IsValid() || candidate.Address == nint.Zero)
        {
            return false;
        }

        if (actor.Address != nint.Zero && candidate.Address == actor.Address)
        {
            return actor.EntityId == 0 || candidate.EntityId == actor.EntityId;
        }

        return actor.EntityId != 0 && candidate.EntityId == actor.EntityId;
    }

    private static string FormatActorLabel(ResolvedGposeActor actor)
    {
        return string.IsNullOrWhiteSpace(actor.Name)
            ? $"Entity 0x{actor.EntityId:X}"
            : actor.Name;
    }

    private static BrioActionResult ToActionResult(LoadAttemptResult result)
    {
        return result.Outcome == LoadAttemptOutcome.Succeeded
            ? new BrioActionResult(true, "Baked current expression snapshot to Brio.")
            : new BrioActionResult(false, result.ErrorMessage ?? "Brio rejected the pose snapshot.");
    }

    private enum LoadAttemptOutcome
    {
        Succeeded,
        RejectedByBrio,
        Unavailable,
        IpcFailure,
    }

    private readonly record struct LoadAttemptResult(LoadAttemptOutcome Outcome, string? ErrorMessage);
}
