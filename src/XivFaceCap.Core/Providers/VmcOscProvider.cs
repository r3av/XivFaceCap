using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// UDP provider for Virtual Motion Capture (VMC) OSC packets.
/// </summary>
public sealed class VmcOscProvider : IFaceTrackingSource
{
    public const int DefaultPort = 39539;
    public const int MaxPacketBytes = 65536;

    private const string BlendValueAddress = "/VMC/Ext/Blend/Val";
    private const string BlendApplyAddress = "/VMC/Ext/Blend/Apply";
    private const string BonePositionAddress = "/VMC/Ext/Bone/Pos";
    private static readonly long ConnectedTimeoutTicks = 2 * TimeSpan.TicksPerSecond;
    private static readonly Dictionary<string, BlendShapeId[]> BlendShapeMap = BuildBlendShapeMap();

    private readonly int _configuredPort;
    private readonly Lock _stateLock = new();
    private readonly Lock _stagingLock = new();
    private readonly float[] _stagedWeights = new float[BlendShapeNames.Count];

    private Quaternion _headRotation = Quaternion.Identity;
    private Quaternion _leftEyeRotation = Quaternion.Identity;
    private Quaternion _rightEyeRotation = Quaternion.Identity;

    private UdpClient? _udpClient;
    private CancellationTokenSource? _cts;
    private Task? _receiveTask;
    private bool _isRunning;
    private bool _isFaulted;
    private bool _isDisposed;
    private string _statusMessage = "Stopped.";

    public VmcOscProvider(int port = DefaultPort)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(port, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(port, 65535);

        _configuredPort = port;
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.VmcOsc;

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

    public Task StartAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        lock (_stateLock)
        {
            ObjectDisposedException.ThrowIf(_isDisposed, this);
            if (_isRunning)
            {
                return Task.CompletedTask;
            }

            _isFaulted = false;
            var client = new UdpClient(AddressFamily.InterNetwork);
            try
            {
                client.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                client.Client.Bind(new IPEndPoint(IPAddress.Any, _configuredPort));
                int boundPort = ((IPEndPoint)client.Client.LocalEndPoint!).Port;

                var cts = new CancellationTokenSource();
                _udpClient = client;
                _cts = cts;
                BoundPort = boundPort;
                _isRunning = true;
                _statusMessage = $"Listening on UDP port {boundPort}.";
                _receiveTask = Task.Run(() => ReceiveLoopAsync(client, cts.Token), CancellationToken.None);
            }
            catch (SocketException ex)
            {
                client.Dispose();
                _udpClient = null;
                _cts = null;
                _receiveTask = null;
                BoundPort = 0;
                _isRunning = false;
                _isFaulted = true;
                _statusMessage = $"Failed to bind UDP port {_configuredPort}: {ex.Message}";
            }
        }

        return Task.CompletedTask;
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

    public int ProcessPacket(ReadOnlySpan<byte> payload, long timestampUtcTicks)
    {
        if (payload.IsEmpty || payload.Length > MaxPacketBytes)
        {
            return 0;
        }

        var messages = new List<OscMessage>();
        if (!OscPacketParser.TryParsePacket(payload, messages))
        {
            return 0;
        }

        int publishedCount = 0;
        lock (_stagingLock)
        {
            for (int i = 0; i < messages.Count; i++)
            {
                OscMessage message = messages[i];
                switch (message.Address)
                {
                    case BlendValueAddress:
                        ApplyBlendValue(message.Arguments);
                        break;

                    case BlendApplyAddress:
                        if (message.Arguments.Count == 0)
                        {
                            var frame = FaceTrackingFrame.Create(
                                _stagedWeights,
                                _headRotation,
                                _leftEyeRotation,
                                _rightEyeRotation,
                                timestampUtcTicks,
                                TrackingSourceKind.VmcOsc);
                            Mailbox.Publish(frame);
                            publishedCount++;
                        }

                        break;

                    case BonePositionAddress:
                        ApplyBonePosition(message.Arguments);
                        break;
                }
            }
        }

        return publishedCount;
    }

    private void ApplyBlendValue(IReadOnlyList<OscArgument> arguments)
    {
        if (arguments.Count < 2)
        {
            return;
        }

        OscArgument nameArg = arguments[0];
        OscArgument valueArg = arguments[1];
        if (nameArg.Kind != OscArgumentKind.String ||
            nameArg.StringValue is null ||
            valueArg.Kind != OscArgumentKind.Float32 ||
            !float.IsFinite(valueArg.FloatValue))
        {
            return;
        }

        if (!BlendShapeMap.TryGetValue(nameArg.StringValue, out BlendShapeId[]? targets))
        {
            return;
        }

        float clamped = Math.Clamp(valueArg.FloatValue, 0f, 1f);
        for (int i = 0; i < targets.Length; i++)
        {
            _stagedWeights[(int)targets[i]] = clamped;
        }
    }

    private void ApplyBonePosition(IReadOnlyList<OscArgument> arguments)
    {
        if (arguments.Count < 8)
        {
            return;
        }

        OscArgument boneArg = arguments[0];
        if (boneArg.Kind != OscArgumentKind.String || boneArg.StringValue is null)
        {
            return;
        }

        string boneName = boneArg.StringValue;
        if (boneName is not ("Head" or "LeftEye" or "RightEye"))
        {
            return;
        }

        for (int i = 1; i <= 7; i++)
        {
            if (arguments[i].Kind != OscArgumentKind.Float32)
            {
                return;
            }
        }

        float qx = arguments[4].FloatValue;
        float qy = arguments[5].FloatValue;
        float qz = arguments[6].FloatValue;
        float qw = arguments[7].FloatValue;
        if (!float.IsFinite(qx) || !float.IsFinite(qy) || !float.IsFinite(qz) || !float.IsFinite(qw))
        {
            return;
        }

        var rotation = new Quaternion(qx, qy, qz, qw);
        float lengthSquared = rotation.LengthSquared();
        if (!float.IsFinite(lengthSquared) || lengthSquared < 1e-12f)
        {
            return;
        }

        Quaternion normalized = Quaternion.Normalize(rotation);
        switch (boneName)
        {
            case "Head":
                _headRotation = normalized;
                break;

            case "LeftEye":
                _leftEyeRotation = normalized;
                break;

            case "RightEye":
                _rightEyeRotation = normalized;
                break;
        }
    }

    private async Task StopInternalAsync()
    {
        UdpClient? client;
        CancellationTokenSource? cts;
        Task? receiveTask;

        lock (_stateLock)
        {
            client = _udpClient;
            cts = _cts;
            receiveTask = _receiveTask;

            _udpClient = null;
            _cts = null;
            _receiveTask = null;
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

        if (receiveTask is not null)
        {
            try
            {
                await receiveTask.ConfigureAwait(false);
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

                ProcessPacket(result.Buffer, DateTime.UtcNow.Ticks);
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

    private static Dictionary<string, BlendShapeId[]> BuildBlendShapeMap()
    {
        var map = new Dictionary<string, BlendShapeId[]>(StringComparer.Ordinal);
        IReadOnlyList<string> canonicalNames = BlendShapeNames.CanonicalNames;

        for (int i = 0; i < canonicalNames.Count; i++)
        {
            string camelCase = canonicalNames[i];
            var id = (BlendShapeId)i;
            BlendShapeId[] single = [id];
            map[camelCase] = single;

            string pascalCase = string.Concat(camelCase[..1].ToUpperInvariant(), camelCase[1..]);
            map[pascalCase] = single;
        }

        map["Blink_L"] = [BlendShapeId.EyeBlinkLeft];
        map["Blink_R"] = [BlendShapeId.EyeBlinkRight];
        map["Blink"] = [BlendShapeId.EyeBlinkLeft, BlendShapeId.EyeBlinkRight];
        map["blinkLeft"] = [BlendShapeId.EyeBlinkLeft];
        map["blinkRight"] = [BlendShapeId.EyeBlinkRight];
        map["A"] = [BlendShapeId.JawOpen];
        map["aa"] = [BlendShapeId.JawOpen];
        map["O"] = [BlendShapeId.MouthFunnel];
        map["oh"] = [BlendShapeId.MouthFunnel];
        map["U"] = [BlendShapeId.MouthPucker];
        map["ou"] = [BlendShapeId.MouthPucker];

        return map;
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
}
