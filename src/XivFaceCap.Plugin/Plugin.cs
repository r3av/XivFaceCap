using Dalamud.IoC;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;

namespace XivFaceCap.Plugin;

/// <summary>
/// Minimal Dalamud API 15 async plugin entry point stub for Wave 0 bootstrap.
/// </summary>
public sealed class Plugin : IAsyncDalamudPlugin
{
    [PluginService]
    private IDalamudPluginInterface PluginInterface { get; set; } = null!;

    [PluginService]
    private IPluginLog Log { get; set; } = null!;

    public Configuration Configuration { get; private set; } = new();

    public Task LoadAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Configuration = PluginInterface.GetPluginConfig() as Configuration ?? new Configuration();
        Log.Information("XivFaceCap Wave 0 stub loaded.");
        return Task.CompletedTask;
    }

    public ValueTask DisposeAsync()
    {
        Log.Information("XivFaceCap Wave 0 stub disposed.");
        return ValueTask.CompletedTask;
    }
}
