using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Game.ClientState.Objects.SubKinds;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game.Character;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using FFXIVClientStructs.FFXIV.Client.System.Memory;
using FFXIVClientStructs.FFXIV.Client.UI.Misc;

namespace XivFaceCap.Plugin.StreamRig;

/// <summary>
/// Built-in chroma-key backdrop presets for the OBS Stream Rig cutout window.
/// </summary>
public enum ChromaKeyPreset
{
    Green = 0,
    Magenta = 1,
    Blue = 2,
    Custom = 3,
}

/// <summary>
/// Mutable framing, studio lighting, and chroma-key settings shared between
/// <see cref="CharaViewRigService"/>, <see cref="StreamRigWindow"/>, and the main Stream Rig tab.
/// </summary>
public sealed class StreamRigSettings
{
    public ChromaKeyPreset ChromaPreset { get; set; } = ChromaKeyPreset.Green;

    public Vector4 CustomChromaColor { get; set; } = new(0.0f, 1.0f, 0.0f, 1.0f);

    public bool Borderless { get; set; } = true;

    public bool LockWindow { get; set; }

    public bool HideWeapon { get; set; } = true;

    /// <summary>Normalized portrait zoom [0..1] mapped to CharaViewPortrait zoom [0..100].</summary>
    public float CameraZoom { get; set; } = 0.78f;

    /// <summary>Horizontal camera orbit yaw in degrees [-180..180].</summary>
    public float CameraYawDegrees { get; set; }

    /// <summary>Vertical camera orbit pitch in degrees [-45..45].</summary>
    public float CameraPitchDegrees { get; set; }

    /// <summary>Horizontal camera pan offset [-1..1].</summary>
    public float CameraOffsetX { get; set; }

    /// <summary>Vertical camera pan offset [-1..1].</summary>
    public float CameraOffsetY { get; set; }

    /// <summary>Directional key-light RGB color [0..1].</summary>
    public Vector3 DirectionalLightColor { get; set; } = Vector3.One;

    /// <summary>Directional key-light brightness [0..1].</summary>
    public float DirectionalLightBrightness { get; set; } = 0.75f;

    /// <summary>Directional key-light vertical angle in degrees [-180..180].</summary>
    public int DirectionalLightVerticalAngle { get; set; } = 20;

    /// <summary>Directional key-light horizontal angle in degrees [-180..180].</summary>
    public int DirectionalLightHorizontalAngle { get; set; } = 25;

    /// <summary>Ambient fill-light RGB color [0..1].</summary>
    public Vector3 AmbientLightColor { get; set; } = Vector3.One;

    /// <summary>Ambient fill-light brightness [0..1].</summary>
    public float AmbientLightBrightness { get; set; } = 0.65f;

    public Vector4 GetEffectiveChromaColor()
    {
        return ChromaPreset switch
        {
            ChromaKeyPreset.Green => new Vector4(0.0f, 1.0f, 0.0f, 1.0f),
            ChromaKeyPreset.Magenta => new Vector4(1.0f, 0.0f, 1.0f, 1.0f),
            ChromaKeyPreset.Blue => new Vector4(0.0f, 0.0f, 1.0f, 1.0f),
            _ => new Vector4(
                Math.Clamp(CustomChromaColor.X, 0f, 1f),
                Math.Clamp(CustomChromaColor.Y, 0f, 1f),
                Math.Clamp(CustomChromaColor.Z, 0f, 1f),
                Math.Clamp(CustomChromaColor.W, 0f, 1f)),
        };
    }

    public void ResetCameraDefaults()
    {
        CameraZoom = 0.78f;
        CameraYawDegrees = 0.0f;
        CameraPitchDegrees = 0.0f;
        CameraOffsetX = 0.0f;
        CameraOffsetY = 0.0f;
    }

    public void ResetLightingDefaults()
    {
        DirectionalLightColor = Vector3.One;
        DirectionalLightBrightness = 0.75f;
        DirectionalLightVerticalAngle = 20;
        DirectionalLightHorizontalAngle = 25;
        AmbientLightColor = Vector3.One;
        AmbientLightBrightness = 0.65f;
    }
}

/// <summary>
/// Manages an offscreen <see cref="CharaViewPortrait"/> instance that clones the local player's
/// appearance and glamour, renders live outside GPose via <see cref="CharaView.Render"/>,
/// exposes the offscreen <see cref="CharacterBase"/> pointer for <see cref="XivFaceCap.Plugin.Game.PoseHookService"/>,
/// and surfaces the D3D11 SRV as an <see cref="ImTextureID"/> for <see cref="StreamRigWindow"/>.
/// Raw pointer access is quarantined to this file alongside <see cref="XivFaceCap.Plugin.Game.PosegraphRigBuilder"/>
/// and <see cref="XivFaceCap.Plugin.Game.PoseHookService"/>.
/// </summary>
public sealed unsafe class CharaViewRigService : IDisposable
{
    /// <summary>
    /// Default CharaView client object slot (index 7 of 0..7) to avoid colliding with
    /// Character (0), Try-On (1), Glamour (2), and Portrait (3) UI windows.
    /// </summary>
    public const uint DefaultClientObjectId = 7;

    private const float DegreesToRadians = MathF.PI / 180.0f;
    private const float CameraDeltaEpsilon = 1e-4f;

    private readonly IClientState _clientState;
    private readonly IObjectTable _objectTable;
    private readonly IPlayerState _playerState;
    private readonly IPluginLog _log;
    private readonly uint _clientObjectId;

    private CharaViewPortrait* _view;
    private uint _frameIndex;
    private uint _syncedPlayerEntityId;
    private bool _isEnabled;
    private bool _needsAppearanceSync = true;
    private bool _needsCameraReset;
    private bool _visualSettingsDirty = true;
    private bool _teardownRequested;
    private bool _lastHideWeapon = true;

    private byte _appliedZoomByte = byte.MaxValue;
    private float _appliedYawRadians;
    private float _appliedPitchRadians;
    private float _appliedOffsetX;
    private float _appliedOffsetY;

    private nint _activeCharacterAddress;
    private nint _activeCharacterBaseAddress;
    private ulong _textureHandle;
    private Vector2 _textureSize = Vector2.Zero;
    private int _disposed;

    public CharaViewRigService(
        IClientState clientState,
        IObjectTable objectTable,
        IPlayerState playerState,
        IPluginLog log,
        StreamRigSettings? settings = null,
        uint clientObjectId = DefaultClientObjectId)
    {
        ArgumentNullException.ThrowIfNull(clientState);
        ArgumentNullException.ThrowIfNull(objectTable);
        ArgumentNullException.ThrowIfNull(playerState);
        ArgumentNullException.ThrowIfNull(log);

        _clientState = clientState;
        _objectTable = objectTable;
        _playerState = playerState;
        _log = log;
        _clientObjectId = clientObjectId;
        Settings = settings ?? new StreamRigSettings();

        _clientState.Logout += OnLogout;
        _clientState.TerritoryChanged += OnTerritoryChanged;
    }

    public StreamRigSettings Settings { get; }

    public bool IsEnabled => Volatile.Read(ref _isEnabled);

    public bool IsActive => _view != null;

    public bool IsCharacterReady => Volatile.Read(ref _activeCharacterBaseAddress) != nint.Zero;

    /// <summary>
    /// Pointer to the offscreen CharaView <see cref="Character"/> when active and loaded, or <see cref="nint.Zero"/>.
    /// </summary>
    public nint ActiveCharacterAddress => Volatile.Read(ref _activeCharacterAddress);

    /// <summary>
    /// Pointer to the offscreen CharaView <see cref="CharacterBase"/> DrawObject when active and loaded,
    /// or <see cref="nint.Zero"/>. Consumed by <see cref="XivFaceCap.Plugin.Game.PoseHookService"/> so the
    /// single <c>WriteFaceDeltas</c> pose writer drives the Stream Rig avatar.
    /// </summary>
    public nint ActiveCharacterBaseAddress => Volatile.Read(ref _activeCharacterBaseAddress);

    /// <summary>
    /// Live D3D11 ShaderResourceView texture handle for zero-copy <see cref="ImGui.Image(ImTextureID, Vector2)"/> rendering.
    /// </summary>
    public ImTextureID TextureId => new(Volatile.Read(ref _textureHandle));

    public Vector2 TextureSize => _textureSize;

    public string StatusMessage { get; private set; } = "Stream Rig idle.";

    public string LastError { get; private set; } = string.Empty;

    /// <summary>
    /// Returns the active offscreen <see cref="CharacterBase"/> pointer for direct unsafe callers,
    /// or <see langword="null"/> if the Stream Rig is inactive or not yet loaded.
    /// </summary>
    public CharacterBase* GetActiveCharacterBase()
    {
        nint addr = Volatile.Read(ref _activeCharacterBaseAddress);
        return addr != nint.Zero ? (CharacterBase*)addr : null;
    }

    public void SetEnabled(bool enabled)
    {
        Volatile.Write(ref _isEnabled, enabled);
        if (!enabled)
        {
            _teardownRequested = true;
            StatusMessage = "Stream Rig disabled.";
        }
        else
        {
            _needsAppearanceSync = true;
            _visualSettingsDirty = true;
        }
    }

    public void RequestAppearanceSync()
    {
        _needsAppearanceSync = true;
    }

    public void RequestCameraReset()
    {
        Settings.ResetCameraDefaults();
        _needsCameraReset = true;
        _visualSettingsDirty = true;
    }

    public void MarkVisualSettingsDirty()
    {
        _visualSettingsDirty = true;
    }

    /// <summary>
    /// Advances the offscreen <see cref="CharaViewPortrait"/> on the Dalamud Framework thread.
    /// Call once per <c>IFramework.Update</c> tick.
    /// </summary>
    public void Update(bool isWindowOpen)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        if (_teardownRequested)
        {
            _teardownRequested = false;
            ReleaseView();
        }

        if (!isWindowOpen || !Volatile.Read(ref _isEnabled))
        {
            if (_view != null)
            {
                ReleaseView();
            }

            StatusMessage = isWindowOpen ? "Stream Rig paused." : "Stream Rig window closed.";
            return;
        }

        if (!_playerState.IsLoaded || !_clientState.IsLoggedIn)
        {
            if (_view != null)
            {
                ReleaseView();
            }

            StatusMessage = "Waiting for local player to load...";
            return;
        }

        IPlayerCharacter? localPlayer = _objectTable.LocalPlayer;
        if (localPlayer is null || !localPlayer.IsValid() || localPlayer.Address == nint.Zero)
        {
            ClearPublishedState();
            StatusMessage = "Waiting for local player object...";
            return;
        }

        GameObject* localGameObject = (GameObject*)localPlayer.Address;
        if (localGameObject == null || !localGameObject->IsCharacter())
        {
            ClearPublishedState();
            StatusMessage = "Local player object is not a valid Character.";
            return;
        }

        Character* localCharacter = localGameObject->GetAsCharacter();
        if (localCharacter == null)
        {
            ClearPublishedState();
            StatusMessage = "Local player Character pointer unavailable.";
            return;
        }

        try
        {
            if (_view == null && !TryInitializeView())
            {
                return;
            }

            if (_syncedPlayerEntityId != localPlayer.EntityId)
            {
                _needsAppearanceSync = true;
            }

            if (_needsAppearanceSync)
            {
                SyncAppearanceFromCharacter(localCharacter, localPlayer.EntityId);
            }

            if (_needsCameraReset)
            {
                _view->ResetCamera();
                ResetAppliedCameraTracking();
                _needsCameraReset = false;
                _visualSettingsDirty = true;
            }

            if (_visualSettingsDirty || _lastHideWeapon != Settings.HideWeapon)
            {
                ApplyVisualSettings();
            }

            _view->Render(_frameIndex++);
            PublishActiveHandles();
        }
        catch (Exception ex)
        {
            LastError = $"Stream Rig update failed: {ex.Message}";
            StatusMessage = LastError;
            _log.Error(ex, "CharaViewRigService update failed; releasing CharaViewPortrait.");
            ReleaseView();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _clientState.Logout -= OnLogout;
        _clientState.TerritoryChanged -= OnTerritoryChanged;
        Volatile.Write(ref _isEnabled, false);
        ReleaseView();
    }

    private void OnLogout(int type, int code)
    {
        _teardownRequested = true;
        _needsAppearanceSync = true;
        ClearPublishedState();
    }

    private void OnTerritoryChanged(uint territoryId)
    {
        _teardownRequested = true;
        _needsAppearanceSync = true;
        ClearPublishedState();
    }

    private bool TryInitializeView()
    {
        IMemorySpace* uiSpace = IMemorySpace.GetUISpace();
        if (uiSpace == null)
        {
            LastError = "IMemorySpace.GetUISpace() returned null.";
            StatusMessage = LastError;
            return false;
        }

        ulong size = (ulong)sizeof(CharaViewPortrait);
        CharaViewPortrait* allocated = (CharaViewPortrait*)uiSpace->Malloc(size, 8);
        if (allocated == null)
        {
            LastError = "Failed to allocate native CharaViewPortrait memory.";
            StatusMessage = LastError;
            return false;
        }

        IMemorySpace.Memset(allocated, 0, size);
        allocated->Ctor();
        allocated->Initialize(null, _clientObjectId, nint.Zero);

        _view = allocated;
        _frameIndex = 0;
        _syncedPlayerEntityId = 0;
        _needsAppearanceSync = true;
        _needsCameraReset = true;
        _visualSettingsDirty = true;
        ResetAppliedCameraTracking();
        LastError = string.Empty;
        StatusMessage = "Initializing offscreen CharaViewPortrait...";
        _log.Information("Initialized CharaViewPortrait Stream Rig on clientObjectId={ClientObjectId}.", _clientObjectId);
        return true;
    }

    private void SyncAppearanceFromCharacter(Character* localCharacter, uint entityId)
    {
        if (_view == null || localCharacter == null)
        {
            return;
        }

        CharaViewModelData modelData = default;
        modelData.CopyFromCharacter(localCharacter);
        modelData.WeaponHidden = Settings.HideWeapon;
        _view->SetModelData(&modelData);
        _view->ToggleCharacterVisibility(true);
        _view->ToggleDrawWeapon(!Settings.HideWeapon);

        _syncedPlayerEntityId = entityId;
        _lastHideWeapon = Settings.HideWeapon;
        _needsAppearanceSync = false;
        _visualSettingsDirty = true;
        StatusMessage = "Syncing character appearance...";
    }

    private void ApplyVisualSettings()
    {
        if (_view == null)
        {
            return;
        }

        if (_lastHideWeapon != Settings.HideWeapon)
        {
            _view->ToggleDrawWeapon(!Settings.HideWeapon);
            _lastHideWeapon = Settings.HideWeapon;
        }

        byte targetZoom = (byte)Math.Clamp(MathF.Round(Settings.CameraZoom * 100.0f), 0.0f, 100.0f);
        if (targetZoom != _appliedZoomByte)
        {
            _view->SetCameraZoom(targetZoom);
            _appliedZoomByte = targetZoom;
        }

        float targetYawRad = Math.Clamp(Settings.CameraYawDegrees, -180.0f, 180.0f) * DegreesToRadians;
        float targetPitchRad = Math.Clamp(Settings.CameraPitchDegrees, -45.0f, 45.0f) * DegreesToRadians;
        float deltaYaw = targetYawRad - _appliedYawRadians;
        float deltaPitch = targetPitchRad - _appliedPitchRadians;
        if (MathF.Abs(deltaYaw) > CameraDeltaEpsilon || MathF.Abs(deltaPitch) > CameraDeltaEpsilon)
        {
            _view->SetCameraYawAndPitch(deltaYaw, deltaPitch);
            _appliedYawRadians = targetYawRad;
            _appliedPitchRadians = targetPitchRad;
        }

        float targetOffsetX = Math.Clamp(Settings.CameraOffsetX, -1.0f, 1.0f);
        float targetOffsetY = Math.Clamp(Settings.CameraOffsetY, -1.0f, 1.0f);
        float deltaX = targetOffsetX - _appliedOffsetX;
        float deltaY = targetOffsetY - _appliedOffsetY;
        if (MathF.Abs(deltaX) > CameraDeltaEpsilon || MathF.Abs(deltaY) > CameraDeltaEpsilon)
        {
            _view->SetCameraXAndY(deltaX, deltaY);
            _appliedOffsetX = targetOffsetX;
            _appliedOffsetY = targetOffsetY;
        }

        uint dirR = ToColorByte(Settings.DirectionalLightColor.X);
        uint dirG = ToColorByte(Settings.DirectionalLightColor.Y);
        uint dirB = ToColorByte(Settings.DirectionalLightColor.Z);
        byte dirBrightness = (byte)Math.Clamp(MathF.Round(Settings.DirectionalLightBrightness * 100.0f), 0.0f, 100.0f);
        short dirV = (short)Math.Clamp(Settings.DirectionalLightVerticalAngle, -180, 180);
        short dirH = (short)Math.Clamp(Settings.DirectionalLightHorizontalAngle, -180, 180);

        _view->SetDirectionalLightingColor(dirR, dirG, dirB);
        _view->SetDirectionalLightingBrightness(dirBrightness);
        _view->SetDirectionalLightingAngle(dirV, dirH);

        uint ambR = ToColorByte(Settings.AmbientLightColor.X);
        uint ambG = ToColorByte(Settings.AmbientLightColor.Y);
        uint ambB = ToColorByte(Settings.AmbientLightColor.Z);
        byte ambBrightness = (byte)Math.Clamp(MathF.Round(Settings.AmbientLightBrightness * 100.0f), 0.0f, 100.0f);

        _view->SetAmbientLightingColor(ambR, ambG, ambB);
        _view->SetAmbientLightingBrightness(ambBrightness);

        _visualSettingsDirty = false;
    }

    private void PublishActiveHandles()
    {
        if (_view == null)
        {
            ClearPublishedState();
            return;
        }

        nint charAddr = nint.Zero;
        nint charBaseAddr = nint.Zero;

        Character* rigCharacter = _view->GetCharacter();
        if (rigCharacter != null)
        {
            charAddr = (nint)rigCharacter;
            DrawObject* drawObject = rigCharacter->DrawObject;
            if (drawObject != null
                && drawObject->GetObjectType() == FFXIVClientStructs.FFXIV.Client.Graphics.Scene.ObjectType.CharacterBase)
            {
                charBaseAddr = (nint)drawObject;
            }
        }

        Volatile.Write(ref _activeCharacterAddress, charAddr);
        Volatile.Write(ref _activeCharacterBaseAddress, charBaseAddr);

        ulong srvHandle = 0;
        Vector2 texSize = Vector2.Zero;

        RenderTargetManager* rtm = RenderTargetManager.Instance();
        if (rtm != null)
        {
            Texture* texture = null;
            uint clientIndex = _view->ClientObjectIndex;
            if (clientIndex != uint.MaxValue)
            {
                texture = rtm->GetCharaViewTexture(clientIndex);
            }

            if (texture == null && _view->ClientObjectId != clientIndex && _view->ClientObjectId != uint.MaxValue)
            {
                texture = rtm->GetCharaViewTexture(_view->ClientObjectId);
            }

            if (texture != null && texture->D3D11ShaderResourceView != null && texture->ActualWidth > 0 && texture->ActualHeight > 0)
            {
                srvHandle = (ulong)texture->D3D11ShaderResourceView;
                texSize = new Vector2(texture->ActualWidth, texture->ActualHeight);
            }
        }

        Volatile.Write(ref _textureHandle, srvHandle);
        _textureSize = texSize;

        if (srvHandle != 0 && charBaseAddr != nint.Zero)
        {
            StatusMessage = "Stream Rig active.";
        }
        else if (srvHandle != 0)
        {
            StatusMessage = "Rendering offscreen preview (loading character skeleton)...";
        }
        else
        {
            StatusMessage = "Waiting for CharaView render target...";
        }
    }

    private void ReleaseView()
    {
        ClearPublishedState();

        CharaViewPortrait* view = _view;
        _view = null;
        _syncedPlayerEntityId = 0;
        _frameIndex = 0;
        ResetAppliedCameraTracking();

        if (view == null)
        {
            return;
        }

        try
        {
            view->Release();
            view->Dtor(0);
            IMemorySpace.Free(view, (ulong)sizeof(CharaViewPortrait));
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Error while releasing native CharaViewPortrait.");
        }
    }

    private void ClearPublishedState()
    {
        Volatile.Write(ref _activeCharacterAddress, nint.Zero);
        Volatile.Write(ref _activeCharacterBaseAddress, nint.Zero);
        Volatile.Write(ref _textureHandle, 0UL);
        _textureSize = Vector2.Zero;
    }

    private void ResetAppliedCameraTracking()
    {
        _appliedZoomByte = byte.MaxValue;
        _appliedYawRadians = 0f;
        _appliedPitchRadians = 0f;
        _appliedOffsetX = 0f;
        _appliedOffsetY = 0f;
    }

    private static uint ToColorByte(float channel)
    {
        return (uint)Math.Clamp(MathF.Round(channel * 255.0f), 0.0f, 255.0f);
    }
}
