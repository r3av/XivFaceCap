using System.Globalization;
using System.Numerics;
using Dalamud.Bindings.ImGui;
using XivFaceCap.Core.Providers;

namespace XivFaceCap.Plugin.UI;

/// <summary>
/// Semantic status colors shared across XivFaceCap ImGui views.
/// </summary>
public static class StatusColors
{
    public static readonly Vector4 Connected = new(0.28f, 0.82f, 0.45f, 1.0f);
    public static readonly Vector4 Listening = new(0.95f, 0.72f, 0.22f, 1.0f);
    public static readonly Vector4 Warning = new(0.96f, 0.56f, 0.18f, 1.0f);
    public static readonly Vector4 Error = new(0.92f, 0.32f, 0.32f, 1.0f);
    public static readonly Vector4 Muted = new(0.62f, 0.65f, 0.70f, 1.0f);
    public static readonly Vector4 Info = new(0.42f, 0.70f, 0.98f, 1.0f);
}

/// <summary>
/// Shared ImGui rendering and formatting helpers.
/// </summary>
public static class UiHelpers
{
    public static void ColoredText(Vector4 color, string text)
    {
        ImGui.PushStyleColor(ImGuiCol.Text, color);
        ImGui.TextUnformatted(text);
        ImGui.PopStyleColor();
    }

    public static void StatusPill(string label, Vector4 color)
    {
        ColoredText(color, $"● {label}");
    }

    public static void BlendShapeMeter(string name, float value)
    {
        float clamped = float.IsFinite(value) ? Math.Clamp(value, 0f, 1f) : 0f;
        string overlay = string.Create(CultureInfo.InvariantCulture, $"{clamped:0.00}");

        if (!string.IsNullOrEmpty(name))
        {
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted(name);
            ImGui.SameLine();
        }

        ImGui.ProgressBar(clamped, new Vector2(-1f, 0f), overlay);
    }

    public static void HelpMarker(string tooltip)
    {
        ColoredText(StatusColors.Muted, "(?)");
        if (ImGui.IsItemHovered())
        {
            ImGui.BeginTooltip();
            ImGui.TextUnformatted(tooltip);
            ImGui.EndTooltip();
        }
    }

    public static string FormatVector3(Vector3 v)
    {
        float x = NormalizeZero(v.X);
        float y = NormalizeZero(v.Y);
        float z = NormalizeZero(v.Z);
        return string.Create(
            CultureInfo.InvariantCulture,
            $"{x:+0.0000;-0.0000;0.0000}, {y:+0.0000;-0.0000;0.0000}, {z:+0.0000;-0.0000;0.0000}");
    }

    public static string FormatQuaternion(Quaternion q)
    {
        float x = NormalizeZero(q.X);
        float y = NormalizeZero(q.Y);
        float z = NormalizeZero(q.Z);
        float w = NormalizeZero(q.W);
        return string.Create(
            CultureInfo.InvariantCulture,
            $"{x:+0.000;-0.000;0.000}, {y:+0.000;-0.000;0.000}, {z:+0.000;-0.000;0.000}, {w:+0.000;-0.000;0.000}");
    }

    public static Vector4 GetConnectionColor(TrackingConnectionState state)
    {
        return state switch
        {
            TrackingConnectionState.Connected => StatusColors.Connected,
            TrackingConnectionState.Listening => StatusColors.Listening,
            TrackingConnectionState.Faulted => StatusColors.Error,
            TrackingConnectionState.Stopped => StatusColors.Muted,
            _ => StatusColors.Muted,
        };
    }

    private static float NormalizeZero(float value)
    {
        return value == 0f ? 0f : value;
    }
}
