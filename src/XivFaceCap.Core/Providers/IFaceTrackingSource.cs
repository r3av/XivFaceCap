using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// Connection lifecycle state reported by a face tracking source.
/// </summary>
public enum TrackingConnectionState
{
    Stopped = 0,
    Listening = 1,
    Connected = 2,
    Faulted = 3,
}

/// <summary>
/// Lightweight status snapshot for UI diagnostics.
/// </summary>
public readonly record struct TrackingConnectionStatus(
    TrackingConnectionState State,
    string Message,
    double FramesPerSecond,
    long LastPacketUtcTicks);

/// <summary>
/// Common contract for background facial tracking input providers.
/// </summary>
public interface IFaceTrackingSource : IAsyncDisposable
{
    TrackingSourceKind SourceKind { get; }

    FrameMailbox Mailbox { get; }

    TrackingConnectionStatus GetStatus(long nowUtcTicks);

    Task StartAsync(CancellationToken cancellationToken = default);

    Task StopAsync(CancellationToken cancellationToken = default);
}
