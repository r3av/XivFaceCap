using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Numerics;
using System.Text;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// UDP provider for iFacialMocap / FaceMotion3D v2 packets.
/// </summary>
public sealed class IFacialMocapProvider : IFaceTrackingSource
{
    public const int DefaultPort = 49983;
    public const int MaxPacketBytes = 65536;
    public const string HandshakePayload = "iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719|sendDataVersion=v2";

    private const float DegreesToRadians = MathF.PI / 180f;
    private static readonly byte[] HandshakeBytes = Encoding.UTF8.GetBytes(HandshakePayload);
    private static readonly TimeSpan KeepaliveInterval = TimeSpan.FromSeconds(5);
    private static readonly long ConnectedTimeoutTicks = 2 * TimeSpan.TicksPerSecond;
    private static readonly char[] SegmentTrimChars = [' ', '\t', '\r', '\n', '\0'];

    private readonly string _targetIpAddress;
    private readonly int _configuredPort;
    private readonly bool _enableBroadcastFallback;
    private readonly Lock _stateLock = new();

    private UdpClient? _udpClient;
    private CancellationTokenSource? _cts;
    private Task? _receiveTask;
    private Task? _keepaliveTask;
    private bool _isRunning;
    private bool _isFaulted;
    private bool _isDisposed;
    private string _statusMessage = "Stopped.";

    public IFacialMocapProvider(
        string targetIpAddress = "",
        int port = DefaultPort,
        bool enableBroadcastFallback = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(port, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(port, 65535);

        _targetIpAddress = targetIpAddress?.Trim() ?? string.Empty;
        _configuredPort = port;
        _enableBroadcastFallback = enableBroadcastFallback;
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.IFacialMocap;

    public FrameMailbox Mailbox { get; } = new();

    public int BoundPort { get; private set; }

    public TrackingConnectionStatus GetStatus(long nowUtcTicks)
    {
        bool isFaulted;
        bool isRunning;
        string statusMessage;
        int boundPort;

        lock (_stateLock)
        {
            isFaulted = _isFaulted;
            isRunning = _isRunning;
            statusMessage = _statusMessage;
            boundPort = BoundPort;
        }

        long lastPacket = Mailbox.LastPacketUtcTicks;
        double fps = Mailbox.EstimatedFps;

        if (isFaulted)
        {
            return new TrackingConnectionStatus(TrackingConnectionState.Faulted, statusMessage, 0.0, lastPacket);
        }

        if (!isRunning)
        {
            return new TrackingConnectionStatus(TrackingConnectionState.Stopped, statusMessage, 0.0, lastPacket);
        }

        if (IsRecentPacket(lastPacket, nowUtcTicks))
        {
            var connectedMessage = string.Create(
                CultureInfo.InvariantCulture,
                $"Connected on UDP port {boundPort} ({fps:0.0} fps).");
            return new TrackingConnectionStatus(TrackingConnectionState.Connected, connectedMessage, fps, lastPacket);
        }

        return new TrackingConnectionStatus(TrackingConnectionState.Listening, $"Listening on UDP port {boundPort}.", fps, lastPacket);
    }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        UdpClient client;
        CancellationTokenSource cts;
        bool hasHandshakeEndpoint;

        lock (_stateLock)
        {
            ObjectDisposedException.ThrowIf(_isDisposed, this);
            if (_isRunning)
            {
                return;
            }

            _isFaulted = false;
            client = new UdpClient(AddressFamily.InterNetwork);
            try
            {
                client.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                if (_enableBroadcastFallback)
                {
                    client.EnableBroadcast = true;
                }

                client.Client.Bind(new IPEndPoint(IPAddress.Any, _configuredPort));
                int boundPort = ((IPEndPoint)client.Client.LocalEndPoint!).Port;

                cts = new CancellationTokenSource();
                _udpClient = client;
                _cts = cts;
                BoundPort = boundPort;
                _isRunning = true;
                _statusMessage = $"Listening on UDP port {boundPort}.";
                hasHandshakeEndpoint = ResolveHandshakeEndpoint() is not null;

                _receiveTask = Task.Run(() => ReceiveLoopAsync(client, cts.Token), CancellationToken.None);
                _keepaliveTask = hasHandshakeEndpoint
                    ? Task.Run(() => KeepaliveLoopAsync(cts.Token), CancellationToken.None)
                    : null;
            }
            catch (SocketException ex)
            {
                client.Dispose();
                _udpClient = null;
                _cts = null;
                _receiveTask = null;
                _keepaliveTask = null;
                BoundPort = 0;
                _isRunning = false;
                _isFaulted = true;
                _statusMessage = $"Failed to bind UDP port {_configuredPort}: {ex.Message}";
                return;
            }
        }

        if (hasHandshakeEndpoint)
        {
            try
            {
                await SendHandshakeAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (SocketException)
            {
                // Keep listening even if the initial handshake cannot reach the remote host yet.
            }
            catch (ObjectDisposedException)
            {
                // Ignore if stopped concurrently during startup.
            }
        }
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        return StopInternalAsync();
    }

    public async ValueTask DisposeAsync()
    {
        lock (_stateLock)
        {
            if (_isDisposed)
            {
                return;
            }

            _isDisposed = true;
        }

        await StopInternalAsync().ConfigureAwait(false);
    }

    public async Task SendHandshakeAsync(CancellationToken cancellationToken = default)
    {
        IPEndPoint? endpoint = ResolveHandshakeEndpoint();
        if (endpoint is null)
        {
            return;
        }

        UdpClient? client;
        lock (_stateLock)
        {
            client = _udpClient;
        }

        if (client is null)
        {
            return;
        }

        try
        {
            await client.SendAsync(HandshakeBytes.AsMemory(), endpoint, cancellationToken).ConfigureAwait(false);
        }
        catch (ObjectDisposedException)
        {
            // Ignore shutdown races.
        }
    }

    public static bool TryParseV2Packet(ReadOnlySpan<byte> payload, long timestampUtcTicks, out FaceTrackingFrame? frame)
    {
        if (payload.IsEmpty || payload.Length > MaxPacketBytes)
        {
            frame = null;
            return false;
        }

        string packet = Encoding.UTF8.GetString(payload);
        return TryParseV2Packet(packet, timestampUtcTicks, out frame);
    }

    public static bool TryParseV2Packet(string? packet, long timestampUtcTicks, out FaceTrackingFrame? frame)
    {
        frame = null;
        if (string.IsNullOrWhiteSpace(packet) || packet.Length > MaxPacketBytes || Encoding.UTF8.GetByteCount(packet) > MaxPacketBytes)
        {
            return false;
        }

        float[] weights = new float[BlendShapeNames.Count];
        Quaternion headRotation = Quaternion.Identity;
        Quaternion leftEyeRotation = Quaternion.Identity;
        Quaternion rightEyeRotation = Quaternion.Identity;
        bool parsedAny = false;

        ReadOnlySpan<char> remaining = packet.AsSpan();
        while (!remaining.IsEmpty)
        {
            int pipeIndex = remaining.IndexOf('|');
            ReadOnlySpan<char> rawSegment;
            if (pipeIndex >= 0)
            {
                rawSegment = remaining[..pipeIndex];
                remaining = remaining[(pipeIndex + 1)..];
            }
            else
            {
                rawSegment = remaining;
                remaining = ReadOnlySpan<char>.Empty;
            }

            ReadOnlySpan<char> segment = rawSegment.Trim(SegmentTrimChars);
            if (segment.IsEmpty)
            {
                continue;
            }

            if (TryParsePoseSegment(segment, "=head#", out Quaternion parsedHead) ||
                TryParsePoseSegment(segment, "head#", out parsedHead))
            {
                headRotation = parsedHead;
                parsedAny = true;
                continue;
            }

            if (TryParsePoseSegment(segment, "rightEye#", out Quaternion parsedRightEye))
            {
                rightEyeRotation = parsedRightEye;
                parsedAny = true;
                continue;
            }

            if (TryParsePoseSegment(segment, "leftEye#", out Quaternion parsedLeftEye))
            {
                leftEyeRotation = parsedLeftEye;
                parsedAny = true;
                continue;
            }

            // Split strictly on '&' so negative FaceMotion3D values (e.g. jawOpen&-2.5) stay intact.
            int separatorIndex = segment.IndexOf('&');
            if (separatorIndex <= 0 || separatorIndex >= segment.Length - 1)
            {
                continue;
            }

            ReadOnlySpan<char> rawName = segment[..separatorIndex].Trim();
            ReadOnlySpan<char> rawValue = segment[(separatorIndex + 1)..].Trim();
            if (!TryResolveBlendShape(rawName, out BlendShapeId id))
            {
                continue;
            }

            if (!float.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out float rawPercent) ||
                !float.IsFinite(rawPercent))
            {
                continue;
            }

            weights[(int)id] = Math.Clamp(rawPercent / 100f, 0f, 1f);
            parsedAny = true;
        }

        if (!parsedAny)
        {
            return false;
        }

        frame = FaceTrackingFrame.Create(
            weights,
            headRotation,
            leftEyeRotation,
            rightEyeRotation,
            timestampUtcTicks,
            TrackingSourceKind.IFacialMocap);
        return true;
    }

    private async Task StopInternalAsync()
    {
        UdpClient? client;
        CancellationTokenSource? cts;
        Task? receiveTask;
        Task? keepaliveTask;

        lock (_stateLock)
        {
            client = _udpClient;
            cts = _cts;
            receiveTask = _receiveTask;
            keepaliveTask = _keepaliveTask;

            _udpClient = null;
            _cts = null;
            _receiveTask = null;
            _keepaliveTask = null;
            _isRunning = false;
            _isFaulted = false;
            BoundPort = 0;
            _statusMessage = "Stopped.";
        }

        if (cts is not null)
        {
            await cts.CancelAsync().ConfigureAwait(false);
        }

        client?.Dispose();

        await AwaitBackgroundTaskAsync(receiveTask).ConfigureAwait(false);
        await AwaitBackgroundTaskAsync(keepaliveTask).ConfigureAwait(false);

        cts?.Dispose();
    }

    private async Task ReceiveLoopAsync(UdpClient client, CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                UdpReceiveResult result = await client.ReceiveAsync(cancellationToken).ConfigureAwait(false);
                if (result.Buffer.Length is 0 or > MaxPacketBytes)
                {
                    continue;
                }

                if (TryParseV2Packet(result.Buffer, DateTime.UtcNow.Ticks, out FaceTrackingFrame? frame) && frame is not null)
                {
                    Mailbox.Publish(frame);
                }
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch (SocketException ex) when (ex.SocketErrorCode is SocketError.ConnectionReset or SocketError.MessageSize)
            {
                continue;
            }
            catch (SocketException) when (cancellationToken.IsCancellationRequested)
            {
                break;
            }
            catch (SocketException ex)
            {
                lock (_stateLock)
                {
                    if (_isRunning)
                    {
                        _isRunning = false;
                        _isFaulted = true;
                        _statusMessage = $"UDP receive error: {ex.Message}";
                    }
                }

                break;
            }
        }
    }

    private async Task KeepaliveLoopAsync(CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(KeepaliveInterval);
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
            {
                try
                {
                    await SendHandshakeAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (SocketException)
                {
                    // Transient network errors should not terminate keepalives.
                }
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // Normal shutdown.
        }
    }

    private IPEndPoint? ResolveHandshakeEndpoint()
    {
        if (IPAddress.TryParse(_targetIpAddress, out IPAddress? targetAddress) &&
            targetAddress.AddressFamily == AddressFamily.InterNetwork)
        {
            return new IPEndPoint(targetAddress, DefaultPort);
        }

        if (_enableBroadcastFallback)
        {
            return new IPEndPoint(IPAddress.Broadcast, DefaultPort);
        }

        return null;
    }

    private static bool TryParsePoseSegment(ReadOnlySpan<char> segment, string prefix, out Quaternion rotation)
    {
        rotation = Quaternion.Identity;
        if (!segment.StartsWith(prefix.AsSpan(), StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        ReadOnlySpan<char> csv = segment[prefix.Length..];
        if (!TryReadCommaFloat(ref csv, out float rx) ||
            !TryReadCommaFloat(ref csv, out float ry) ||
            !TryReadCommaFloat(ref csv, out float rz))
        {
            return false;
        }

        float pitch = rx * DegreesToRadians;
        float yaw = ry * DegreesToRadians;
        float roll = rz * DegreesToRadians;
        rotation = Quaternion.CreateFromYawPitchRoll(yaw, pitch, roll);
        return true;
    }

    private static bool TryReadCommaFloat(ref ReadOnlySpan<char> csv, out float value)
    {
        value = 0f;
        if (csv.IsEmpty)
        {
            return false;
        }

        int commaIndex = csv.IndexOf(',');
        ReadOnlySpan<char> token;
        if (commaIndex >= 0)
        {
            token = csv[..commaIndex];
            csv = csv[(commaIndex + 1)..];
        }
        else
        {
            token = csv;
            csv = ReadOnlySpan<char>.Empty;
        }

        return float.TryParse(token.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out value) &&
               float.IsFinite(value);
    }

    private static bool TryResolveBlendShape(ReadOnlySpan<char> rawName, out BlendShapeId id)
    {
        string name = rawName.ToString();
        if (BlendShapeNames.TryParseIgnoreCase(name, out id))
        {
            return true;
        }

        if (name.EndsWith("_L", StringComparison.OrdinalIgnoreCase))
        {
            return BlendShapeNames.TryParseIgnoreCase(string.Concat(name.AsSpan(0, name.Length - 2), "Left"), out id);
        }

        if (name.EndsWith("_R", StringComparison.OrdinalIgnoreCase))
        {
            return BlendShapeNames.TryParseIgnoreCase(string.Concat(name.AsSpan(0, name.Length - 2), "Right"), out id);
        }

        return false;
    }

    private static bool IsRecentPacket(long lastPacketUtcTicks, long nowUtcTicks)
    {
        if (lastPacketUtcTicks <= 0)
        {
            return false;
        }

        return lastPacketUtcTicks <= nowUtcTicks
            ? nowUtcTicks - lastPacketUtcTicks <= ConnectedTimeoutTicks
            : lastPacketUtcTicks - nowUtcTicks <= TimeSpan.TicksPerSecond;
    }

    private static async Task AwaitBackgroundTaskAsync(Task? task)
    {
        if (task is null)
        {
            return;
        }

        try
        {
            await task.ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Expected on shutdown.
        }
        catch (ObjectDisposedException)
        {
            // Expected on shutdown.
        }
        catch (SocketException)
        {
            // Expected when closing socket during shutdown.
        }
    }
}
