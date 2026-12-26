using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Windowing;

namespace XivFaceCap.Plugin.StreamRig;

/// <summary>
/// Clean, borderless-capable Dalamud <see cref="Window"/> rendering a solid chroma-key backdrop
/// and the live offscreen <see cref="CharaViewRigService"/> texture for OBS Window/Game Capture.
/// Right-click anywhere in the window to adjust chroma key, framing, lighting, and lock state.
/// </summary>
public sealed class StreamRigWindow : Window
{
    private const float MinWindowDimension = 200.0f;
    private const float MaxWindowDimension = 2560.0f;
    private const float DefaultWindowDimension = 512.0f;

    private static readonly Vector4 StatusTextColor = new(0.95f, 0.96f, 0.98f, 1.0f);
    private static readonly Vector4 StatusPillBg = new(0.08f, 0.09f, 0.11f, 0.82f);

    private readonly CharaViewRigService _rigService;
    private readonly Action? _onSettingsChanged;

    private int _pushedStyleVars;

    public StreamRigWindow(CharaViewRigService rigService, Action? onSettingsChanged = null)
        : base("XivFaceCap Stream Rig###XivFaceCapStreamRig")
    {
        ArgumentNullException.ThrowIfNull(rigService);

        _rigService = rigService;
        _onSettingsChanged = onSettingsChanged;

        Size = new Vector2(DefaultWindowDimension, DefaultWindowDimension);
        SizeCondition = ImGuiCond.FirstUseEver;
        SizeConstraints = new WindowSizeConstraints
        {
            MinimumSize = new Vector2(MinWindowDimension, MinWindowDimension),
            MaximumSize = new Vector2(MaxWindowDimension, MaxWindowDimension),
        };

        RespectCloseHotkey = false;
    }

    public override void PreDraw()
    {
        StreamRigSettings settings = _rigService.Settings;

        ImGuiWindowFlags flags = ImGuiWindowFlags.NoScrollbar
            | ImGuiWindowFlags.NoScrollWithMouse
            | ImGuiWindowFlags.NoCollapse
            | ImGuiWindowFlags.NoBackground;

        if (settings.Borderless)
        {
            flags |= ImGuiWindowFlags.NoTitleBar;
        }

        if (settings.LockWindow)
        {
            flags |= ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoResize;
        }

        Flags = flags;

        ImGui.PushStyleVar(ImGuiStyleVar.WindowPadding, Vector2.Zero);
        ImGui.PushStyleVar(ImGuiStyleVar.WindowBorderSize, settings.Borderless ? 0.0f : 1.0f);
        _pushedStyleVars = 2;
    }

    public override void PostDraw()
    {
        if (_pushedStyleVars > 0)
        {
            ImGui.PopStyleVar(_pushedStyleVars);
            _pushedStyleVars = 0;
        }
    }

    public override void Draw()
    {
        StreamRigSettings settings = _rigService.Settings;
        Vector2 windowPos = ImGui.GetWindowPos();
        Vector2 windowSize = ImGui.GetWindowSize();
        ImDrawListPtr drawList = ImGui.GetWindowDrawList();

        // Draw solid chroma-key backdrop edge-to-edge behind the alpha-transparent CharaView render target.
        uint chromaColorU32 = ImGui.ColorConvertFloat4ToU32(settings.GetEffectiveChromaColor());
        drawList.AddRectFilled(windowPos, windowPos + windowSize, chromaColorU32);

        ImTextureID textureId = _rigService.TextureId;
        Vector2 textureSize = _rigService.TextureSize;

        if (!textureId.IsNull && textureSize.X > 0.0f && textureSize.Y > 0.0f)
        {
            Vector2 contentRegion = ImGui.GetContentRegionAvail();
            if (contentRegion.X > 1.0f && contentRegion.Y > 1.0f)
            {
                float texAspect = textureSize.X / textureSize.Y;
                float regionAspect = contentRegion.X / contentRegion.Y;

                Vector2 drawSize;
                if (regionAspect > texAspect)
                {
                    drawSize = new Vector2(contentRegion.Y * texAspect, contentRegion.Y);
                }
                else
                {
                    drawSize = new Vector2(contentRegion.X, contentRegion.X / texAspect);
                }

                Vector2 cursorStart = ImGui.GetCursorPos();
                Vector2 centeredOffset = (contentRegion - drawSize) * 0.5f;
                ImGui.SetCursorPos(cursorStart + centeredOffset);
                ImGui.Image(textureId, drawSize);
            }
        }
        else
        {
            DrawCenteredStatusBadge(drawList, windowPos, windowSize, _rigService.StatusMessage);
        }

        DrawContextMenu(settings);
    }

    private void DrawContextMenu(StreamRigSettings settings)
    {
        if (!ImGui.BeginPopupContextWindow("StreamRigContextMenu", ImGuiPopupFlags.MouseButtonRight))
        {
            return;
        }

        bool dirty = false;

        if (ImGui.MenuItem("Sync Local Player Gear"))
        {
            _rigService.RequestAppearanceSync();
        }

        if (ImGui.MenuItem("Reset Camera Framing"))
        {
            _rigService.RequestCameraReset();
            dirty = true;
        }

        ImGui.Separator();

        if (ImGui.BeginMenu("Chroma Key Backdrop"))
        {
            if (ImGui.MenuItem("Green (#00FF00)", string.Empty, settings.ChromaPreset == ChromaKeyPreset.Green))
            {
                settings.ChromaPreset = ChromaKeyPreset.Green;
                dirty = true;
            }

            if (ImGui.MenuItem("Magenta (#FF00FF)", string.Empty, settings.ChromaPreset == ChromaKeyPreset.Magenta))
            {
                settings.ChromaPreset = ChromaKeyPreset.Magenta;
                dirty = true;
            }

            if (ImGui.MenuItem("Blue (#0000FF)", string.Empty, settings.ChromaPreset == ChromaKeyPreset.Blue))
            {
                settings.ChromaPreset = ChromaKeyPreset.Blue;
                dirty = true;
            }

            if (ImGui.MenuItem("Custom RGBA", string.Empty, settings.ChromaPreset == ChromaKeyPreset.Custom))
            {
                settings.ChromaPreset = ChromaKeyPreset.Custom;
                dirty = true;
            }

            if (settings.ChromaPreset == ChromaKeyPreset.Custom)
            {
                ImGui.Separator();
                Vector4 custom = settings.CustomChromaColor;
                if (ImGui.ColorEdit4("Color##StreamRigCustomChroma", ref custom))
                {
                    settings.CustomChromaColor = custom;
                    dirty = true;
                }
            }

            ImGui.EndMenu();
        }

        if (ImGui.BeginMenu("Camera Framing"))
        {
            ImGui.SetNextItemWidth(170.0f);
            float zoom = settings.CameraZoom;
            if (ImGui.SliderFloat("Zoom##StreamRigCtxZoom", ref zoom, 0.0f, 1.0f, "%.2f"))
            {
                settings.CameraZoom = zoom;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            float yaw = settings.CameraYawDegrees;
            if (ImGui.SliderFloat("Yaw##StreamRigCtxYaw", ref yaw, -180.0f, 180.0f, "%.0f deg"))
            {
                settings.CameraYawDegrees = yaw;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            float pitch = settings.CameraPitchDegrees;
            if (ImGui.SliderFloat("Pitch##StreamRigCtxPitch", ref pitch, -45.0f, 45.0f, "%.0f deg"))
            {
                settings.CameraPitchDegrees = pitch;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            float offsetX = settings.CameraOffsetX;
            if (ImGui.SliderFloat("Pan X##StreamRigCtxPanX", ref offsetX, -1.0f, 1.0f, "%.2f"))
            {
                settings.CameraOffsetX = offsetX;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            float offsetY = settings.CameraOffsetY;
            if (ImGui.SliderFloat("Pan Y##StreamRigCtxPanY", ref offsetY, -1.0f, 1.0f, "%.2f"))
            {
                settings.CameraOffsetY = offsetY;
                dirty = true;
            }

            ImGui.EndMenu();
        }

        if (ImGui.BeginMenu("Studio Lighting"))
        {
            ImGui.SetNextItemWidth(170.0f);
            float dirBright = settings.DirectionalLightBrightness;
            if (ImGui.SliderFloat("Key Light##StreamRigCtxDirBright", ref dirBright, 0.0f, 1.0f, "%.2f"))
            {
                settings.DirectionalLightBrightness = dirBright;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            int dirH = settings.DirectionalLightHorizontalAngle;
            if (ImGui.SliderInt("Key H-Angle##StreamRigCtxDirH", ref dirH, -180, 180))
            {
                settings.DirectionalLightHorizontalAngle = dirH;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            int dirV = settings.DirectionalLightVerticalAngle;
            if (ImGui.SliderInt("Key V-Angle##StreamRigCtxDirV", ref dirV, -180, 180))
            {
                settings.DirectionalLightVerticalAngle = dirV;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            Vector3 dirColor = settings.DirectionalLightColor;
            if (ImGui.ColorEdit3("Key Color##StreamRigCtxDirCol", ref dirColor))
            {
                settings.DirectionalLightColor = dirColor;
                dirty = true;
            }

            ImGui.Separator();

            ImGui.SetNextItemWidth(170.0f);
            float ambBright = settings.AmbientLightBrightness;
            if (ImGui.SliderFloat("Ambient##StreamRigCtxAmbBright", ref ambBright, 0.0f, 1.0f, "%.2f"))
            {
                settings.AmbientLightBrightness = ambBright;
                dirty = true;
            }

            ImGui.SetNextItemWidth(170.0f);
            Vector3 ambColor = settings.AmbientLightColor;
            if (ImGui.ColorEdit3("Ambient Color##StreamRigCtxAmbCol", ref ambColor))
            {
                settings.AmbientLightColor = ambColor;
                dirty = true;
            }

            if (ImGui.MenuItem("Reset Studio Lighting"))
            {
                settings.ResetLightingDefaults();
                dirty = true;
            }

            ImGui.EndMenu();
        }

        ImGui.Separator();

        bool borderless = settings.Borderless;
        if (ImGui.Checkbox("Borderless (OBS Mode)", ref borderless))
        {
            settings.Borderless = borderless;
            dirty = true;
        }

        bool lockWindow = settings.LockWindow;
        if (ImGui.Checkbox("Lock Position & Size", ref lockWindow))
        {
            settings.LockWindow = lockWindow;
            dirty = true;
        }

        bool hideWeapon = settings.HideWeapon;
        if (ImGui.Checkbox("Hide Weapon", ref hideWeapon))
        {
            settings.HideWeapon = hideWeapon;
            dirty = true;
        }

        ImGui.Separator();

        if (ImGui.MenuItem("Close Stream Rig Window"))
        {
            IsOpen = false;
            _rigService.SetEnabled(false);
        }

        ImGui.EndPopup();

        if (dirty)
        {
            _rigService.MarkVisualSettingsDirty();
            _onSettingsChanged?.Invoke();
        }
    }

    private static void DrawCenteredStatusBadge(ImDrawListPtr drawList, Vector2 windowPos, Vector2 windowSize, string message)
    {
        string text = string.IsNullOrWhiteSpace(message) ? "Waiting for Stream Rig..." : message;
        Vector2 textSize = ImGui.CalcTextSize(text);
        Vector2 pad = new(12.0f, 8.0f);
        Vector2 boxSize = textSize + (pad * 2.0f);
        Vector2 boxMin = windowPos + ((windowSize - boxSize) * 0.5f);
        Vector2 boxMax = boxMin + boxSize;

        drawList.AddRectFilled(boxMin, boxMax, ImGui.ColorConvertFloat4ToU32(StatusPillBg), 6.0f);
        drawList.AddText(boxMin + pad, ImGui.ColorConvertFloat4ToU32(StatusTextColor), text);
    }
}
