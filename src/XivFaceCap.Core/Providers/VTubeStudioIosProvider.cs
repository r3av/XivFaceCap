using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Numerics;
using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// Direct UDP provider for VTube Studio iOS ("3rd Party PC Clients" TrueDepth ARKit stream).
/// Sends periodic <c>iOSTrackingDataRequest</c> keepalives to the iPhone and receives all 52 ARKit blendshapes.
/// </summary>
public sealed class VTubeStudioIosProvider : IFaceTrackingSource
{
    public const int DefaultPhonePort = 21412;
    public const int DefaultListenPort = 11125;
    public const int MaxPacketBytes = 65536;
    public const string DefaultSentBy = "XivFaceCap";
    public const float DefaultRequestDurationSeconds = 5.0f;

    private const float DegreesToRadians = MathF.PI / 180f;
    private const float MaxEyeRotationDegrees = 30f;
    private const float FallbackEyePitchDegrees = 20f;
    private const float FallbackEyeYawDegrees = 25f;
    private const float EyeVectorEpsilon = 1e-4f;
    private static readonly TimeSpan KeepaliveInterval = TimeSpan.FromSeconds(1);
    private static readonly long ConnectedTimeoutTicks = 2 * TimeSpan.TicksPerSecond;

    private readonly string _phoneIpAddress;
    private readonly int _listenPort;
    private readonly int _phonePort;
    private readonly string _sentBy;
    private readonly Lock _stateLock = new();

    private UdpClient? _udpClient;
    private CancellationTokenSource? _cts;
    private Task? _receiveTask;
    private Task? _keepaliveTask;
    private bool _isRunning;
    private bool _isFaulted;
    private bool _isDisposed;
    private string _statusMessage = "Stopped.";

    public VTubeStudioIosProvider(
        string phoneIpAddress = "",
        int listenPort = DefaultListenPort,
        int phonePort = DefaultPhonePort,
        string sentBy = DefaultSentBy)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(listenPort, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(listenPort, 65535);
        ArgumentOutOfRangeException.ThrowIfLessThan(phonePort, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(phonePort, 65535);

        _phoneIpAddress = phoneIpAddress?.Trim() ?? string.Empty;
        _listenPort = listenPort;
        _phonePort = phonePort;

        string trimmedSentBy = sentBy?.Trim() ?? string.Empty;
        if (trimmedSentBy.Length == 0)
        {
            _sentBy = DefaultSentBy;
        }
        else
        {
            _sentBy = trimmedSentBy.Length > 32 ? trimmedSentBy[..32] : trimmedSentBy;
        }
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.VTubeStudioIos;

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

        return new TrackingConnectionStatus(TrackingConnectionState.Listening, statusMessage, fps, lastPacket);
    }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        UdpClient client;
        CancellationTokenSource cts;
        IPEndPoint? phoneEndpoint;
        byte[] requestBytes;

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
                client.Client.Bind(new IPEndPoint(IPAddress.Any, _listenPort));
                int boundPort = ((IPEndPoint)client.Client.LocalEndPoint!).Port;

                phoneEndpoint = ResolvePhoneEndpoint();
                requestBytes = Encoding.UTF8.GetBytes(
                    BuildDataRequestPayload(_sentBy, DefaultRequestDurationSeconds, boundPort));

                cts = new CancellationTokenSource();
                _udpClient = client;
                _cts = cts;
                BoundPort = boundPort;
                _isRunning = true;
                _statusMessage = phoneEndpoint is null
                    ? $"Listening on UDP port {boundPort}. Enter your iPhone IP from VTube Studio iOS settings."
                    : $"Listening on UDP port {boundPort} (requesting {phoneEndpoint.Address}:{phoneEndpoint.Port}).";

                _receiveTask = Task.Run(() => ReceiveLoopAsync(client, cts.Token), CancellationToken.None);
                _keepaliveTask = phoneEndpoint is not null
                    ? Task.Run(() => KeepaliveLoopAsync(client, phoneEndpoint, requestBytes, cts.Token), CancellationToken.None)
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
                _statusMessage = $"Failed to bind UDP port {_listenPort}: {ex.Message}";
                return;
            }
        }

        if (phoneEndpoint is not null)
        {
            await TrySendDataRequestAsync(client, phoneEndpoint, requestBytes, cancellationToken).ConfigureAwait(false);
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

    public static string BuildDataRequestPayload(string sentBy, float timeSeconds, int listenPort)
    {
        string safeSentBy = string.IsNullOrWhiteSpace(sentBy) ? DefaultSentBy : sentBy.Trim();
        if (safeSentBy.Length > 32)
        {
            safeSentBy = safeSentBy[..32];
        }

        float safeTime = float.IsFinite(timeSeconds)
            ? Math.Clamp(timeSeconds, 0.5f, 10.0f)
            : DefaultRequestDurationSeconds;

        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("messageType", "iOSTrackingDataRequest");
            writer.WritePropertyName("time");
            writer.WriteRawValue(safeTime.ToString("0.0##", CultureInfo.InvariantCulture));
            writer.WriteString("sentBy", safeSentBy);
            writer.WriteStartArray("ports");
            writer.WriteNumberValue(listenPort);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    public static float WrapSignedDegrees(float degrees)
    {
        if (!float.IsFinite(degrees))
        {
            return 0f;
        }

        float wrapped = (degrees + 180f) % 360f;
        if (wrapped < 0f)
        {
            wrapped += 360f;
        }

        return wrapped - 180f;
    }

    public static bool TryParseTrackingPacket(
        ReadOnlySpan<byte> payload,
        long timestampUtcTicks,
        out FaceTrackingFrame? frame,
        out bool faceFound)
    {
        frame = null;
        faceFound = false;

        if (payload.IsEmpty || payload.Length > MaxPacketBytes)
        {
            return false;
        }

        string json = Encoding.UTF8.GetString(payload);
        return TryParseTrackingPacket(json, timestampUtcTicks, out frame, out faceFound);
    }

    public static bool TryParseTrackingPacket(
        string? json,
        long timestampUtcTicks,
        out FaceTrackingFrame? frame,
        out bool faceFound)
    {
        frame = null;
        faceFound = false;

        if (string.IsNullOrWhiteSpace(json)
            || json.Length > MaxPacketBytes
            || Encoding.UTF8.GetByteCount(json) > MaxPacketBytes)
        {
            return false;
        }

        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return false;
            }

            if (TryGetBooleanProperty(root, "FaceFound", out bool parsedFaceFound))
            {
                faceFound = parsedFaceFound;
            }

            if (!faceFound)
            {
                return false;
            }

            float[] weights = new float[BlendShapeNames.Count];
            if (TryGetPropertyIgnoreCase(root, "BlendShapes", out JsonElement blendShapesElem)
                && blendShapesElem.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement entry in blendShapesElem.EnumerateArray())
                {
                    if (entry.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }

                    if (!TryGetStringProperty(entry, "k", out string? name)
                        || !TryGetFloatProperty(entry, "v", out float rawValue)
                        || !BlendShapeNames.TryParseIgnoreCase(name, out BlendShapeId id))
                    {
                        continue;
                    }

                    weights[(int)id] = Math.Clamp(rawValue, 0f, 1f);
                }
            }

            Quaternion headRotation = Quaternion.Identity;
            if (TryGetPropertyIgnoreCase(root, "Rotation", out JsonElement rotElem)
                && TryReadVector3(rotElem, out float rotX, out float rotY, out float rotZ))
            {
                // Verified against DenchiSoft VTubeStudioReceiveDataExample.cs:
                // VTS Rotation.x = yaw, Rotation.y = pitch, Rotation.z = roll (degrees, may wrap 0..360).
                float pitchRad = WrapSignedDegrees(rotY) * DegreesToRadians;
                float yawRad = -WrapSignedDegrees(rotX) * DegreesToRadians;
                float rollRad = -WrapSignedDegrees(rotZ) * DegreesToRadians;
                headRotation = Quaternion.CreateFromYawPitchRoll(yawRad, pitchRad, rollRad);
            }

            Quaternion leftEyeRotation = ResolveEyeRotation(
                root,
                "EyeLeft",
                weights[(int)BlendShapeId.EyeLookUpLeft],
                weights[(int)BlendShapeId.EyeLookDownLeft],
                weights[(int)BlendShapeId.EyeLookInLeft],
                weights[(int)BlendShapeId.EyeLookOutLeft],
                isLeftEye: true);

            Quaternion rightEyeRotation = ResolveEyeRotation(
                root,
                "EyeRight",
                weights[(int)BlendShapeId.EyeLookUpRight],
                weights[(int)BlendShapeId.EyeLookDownRight],
                weights[(int)BlendShapeId.EyeLookInRight],
                weights[(int)BlendShapeId.EyeLookOutRight],
                isLeftEye: false);

            frame = FaceTrackingFrame.Create(
                weights,
                headRotation,
                leftEyeRotation,
                rightEyeRotation,
                timestampUtcTicks,
                TrackingSourceKind.VTubeStudioIos);
            return true;
        }
        catch (JsonException)
        {
            frame = null;
            faceFound = false;
            return false;
        }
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

                if (TryParseTrackingPacket(result.Buffer, DateTime.UtcNow.Ticks, out FaceTrackingFrame? frame, out bool faceFound)
                    && faceFound
                    && frame is not null)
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

    private static async Task KeepaliveLoopAsync(
        UdpClient client,
        IPEndPoint phoneEndpoint,
        byte[] requestBytes,
        CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(KeepaliveInterval);
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
            {
                await TrySendDataRequestAsync(client, phoneEndpoint, requestBytes, cancellationToken).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // Normal shutdown.
        }
    }

    private static async Task TrySendDataRequestAsync(
        UdpClient client,
        IPEndPoint phoneEndpoint,
        byte[] requestBytes,
        CancellationToken cancellationToken)
    {
        try
        {
            await client.SendAsync(requestBytes.AsMemory(), phoneEndpoint, cancellationToken).ConfigureAwait(false);
        }
        catch (SocketException)
        {
            // Transient LAN errors should not terminate the keepalive loop.
        }
        catch (ObjectDisposedException)
        {
            // Expected on shutdown.
        }
    }

    private IPEndPoint? ResolvePhoneEndpoint()
    {
        if (IPAddress.TryParse(_phoneIpAddress, out IPAddress? ipAddress)
            && ipAddress.AddressFamily == AddressFamily.InterNetwork)
        {
            return new IPEndPoint(ipAddress, _phonePort);
        }

        return null;
    }

    private static Quaternion ResolveEyeRotation(
        JsonElement root,
        string propertyName,
        float lookUp,
        float lookDown,
        float lookIn,
        float lookOut,
        bool isLeftEye)
    {
        if (TryGetPropertyIgnoreCase(root, propertyName, out JsonElement eyeElem)
            && TryReadVector3(eyeElem, out float ex, out float ey, out float ez)
            && (MathF.Abs(ex) > EyeVectorEpsilon || MathF.Abs(ey) > EyeVectorEpsilon || MathF.Abs(ez) > EyeVectorEpsilon))
        {
            float pitchRad = Math.Clamp(WrapSignedDegrees(ey), -MaxEyeRotationDegrees, MaxEyeRotationDegrees) * DegreesToRadians;
            float yawRad = Math.Clamp(-WrapSignedDegrees(ex), -MaxEyeRotationDegrees, MaxEyeRotationDegrees) * DegreesToRadians;
            return Quaternion.CreateFromYawPitchRoll(yawRad, pitchRad, 0f);
        }

        float synthPitchRad = (lookDown - lookUp) * FallbackEyePitchDegrees * DegreesToRadians;
        float synthYawDeg = isLeftEye
            ? (lookOut - lookIn) * FallbackEyeYawDegrees
            : (lookIn - lookOut) * FallbackEyeYawDegrees;
        return Quaternion.CreateFromYawPitchRoll(synthYawDeg * DegreesToRadians, synthPitchRad, 0f);
    }

    private static bool TryReadVector3(JsonElement obj, out float x, out float y, out float z)
    {
        x = 0f;
        y = 0f;
        z = 0f;
        if (obj.ValueKind != JsonValueKind.Object)
        {
            return false;
        }

        bool hasX = TryGetFloatProperty(obj, "x", out x);
        bool hasY = TryGetFloatProperty(obj, "y", out y);
        bool hasZ = TryGetFloatProperty(obj, "z", out z);
        return hasX || hasY || hasZ;
    }

    private static bool TryGetBooleanProperty(JsonElement obj, string name, out bool value)
    {
        value = false;
        if (!TryGetPropertyIgnoreCase(obj, name, out JsonElement prop))
        {
            return false;
        }

        if (prop.ValueKind == JsonValueKind.True)
        {
            value = true;
            return true;
        }

        if (prop.ValueKind == JsonValueKind.False)
        {
            value = false;
            return true;
        }

        return false;
    }

    private static bool TryGetStringProperty(JsonElement obj, string name, out string? value)
    {
        value = null;
        if (!TryGetPropertyIgnoreCase(obj, name, out JsonElement prop) || prop.ValueKind != JsonValueKind.String)
        {
            return false;
        }

        value = prop.GetString();
        return !string.IsNullOrEmpty(value);
    }

    private static bool TryGetFloatProperty(JsonElement obj, string name, out float value)
    {
        value = 0f;
        if (!TryGetPropertyIgnoreCase(obj, name, out JsonElement prop) || prop.ValueKind != JsonValueKind.Number)
        {
            return false;
        }

        if (!prop.TryGetSingle(out float parsed) || !float.IsFinite(parsed))
        {
            return false;
        }

        value = parsed;
        return true;
    }

    private static bool TryGetPropertyIgnoreCase(JsonElement obj, string propertyName, out JsonElement value)
    {
        if (obj.TryGetProperty(propertyName, out value))
        {
            return true;
        }

        foreach (JsonProperty prop in obj.EnumerateObject())
        {
            if (string.Equals(prop.Name, propertyName, StringComparison.OrdinalIgnoreCase))
            {
                value = prop.Value;
                return true;
            }
        }

        value = default;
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
