using System.Buffers.Binary;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Providers;

/// <summary>
/// Loopback-only HTTP and RFC 6455 WebSocket server for browser-based webcam face tracking.
/// </summary>
public sealed class WebSocketTrackerServer : IFaceTrackingSource
{
    public const int DefaultPort = 39540;
    public const int MaxWebSocketFrameBytes = 65536;
    public const int MaxHttpHeaderBytes = 16384;
    public const int ProtocolVersion = 1;
    public const int BinaryHeaderBytes = 24;
    public const int BinaryFrameBytes = BinaryHeaderBytes + (XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount * 3 * sizeof(float));
    public const int ProtocolVersionV2 = 2;
    public const int BinaryV2HeaderBytes = 28;
    public const ushort BinaryV2FlagHasFace = 0x01;
    public const ushort BinaryV2FlagHasPose = 0x02;
    public const ushort BinaryV2FlagHasLeftHand = 0x04;
    public const ushort BinaryV2FlagHasRightHand = 0x08;
    public const ushort BinaryV2ValidFlagsMask = BinaryV2FlagHasFace | BinaryV2FlagHasPose | BinaryV2FlagHasLeftHand | BinaryV2FlagHasRightHand;
    public const int BinaryV2FaceSectionBytes = XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount * 3 * sizeof(float);
    public const int BinaryV2PoseSectionBytes = BodyPoseFrame.LandmarkCount * 4 * sizeof(float);
    public const int BinaryV2HandSectionBytes = HandLandmarksFrame.LandmarkCount * 3 * sizeof(float);
    public const int BinaryV2MaxFrameBytes = BinaryV2HeaderBytes + BinaryV2FaceSectionBytes + BinaryV2PoseSectionBytes + (BinaryV2HandSectionBytes * 2);
    public const int ProtocolVersionV3 = 3;
    public const int BinaryV3HeaderBytes = 24;
    public const ushort BinaryV3FlagHasFace = 0x01;
    public const ushort BinaryV3FlagHasPose = 0x02;
    public const ushort BinaryV3FlagHasLeftHand = 0x04;
    public const ushort BinaryV3FlagHasRightHand = 0x08;
    public const ushort BinaryV3FlagHasEyes = 0x10;
    public const ushort BinaryV3ValidFlagsMask = BinaryV3FlagHasFace | BinaryV3FlagHasPose | BinaryV3FlagHasLeftHand | BinaryV3FlagHasRightHand | BinaryV3FlagHasEyes;
    public const int BinaryV3FaceSectionBytes = (BlendShapeNames.Count + 4) * sizeof(float);
    public const int BinaryV3EyesSectionBytes = 8 * sizeof(float);
    public const int BinaryV3MaxFrameBytes = BinaryV3HeaderBytes + BinaryV3FaceSectionBytes + BinaryV3EyesSectionBytes + BinaryV2PoseSectionBytes + (BinaryV2HandSectionBytes * 2);

    private const string WebSocketMagicGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    private const string HealthJson = "{\"status\":\"ok\",\"protocolVersion\":1,\"wsPath\":\"/ws\"}";
    private static readonly byte[] BinaryMagic = "XFC1"u8.ToArray();
    private static readonly byte[] BinaryV2Magic = "XFC2"u8.ToArray();
    private static readonly byte[] BinaryV3Magic = "XFC3"u8.ToArray();
    private static readonly float[] ZeroWeights = new float[BlendShapeNames.Count];
    private static readonly byte[] StatusConnectedBytes = "{\"v\":1,\"type\":\"status\",\"connected\":true}"u8.ToArray();
    private static readonly ReadOnlyMemory<byte> HeaderTerminator = "\r\n\r\n"u8.ToArray();
    private static readonly TimeSpan HeaderReadTimeout = TimeSpan.FromSeconds(5);
    private static readonly TimeSpan CloseHandshakeTimeout = TimeSpan.FromMilliseconds(500);
    private static readonly TimeSpan WebSocketKeepAliveInterval = TimeSpan.FromSeconds(15);
    private static readonly long ConnectedTimeoutTicks = 2 * TimeSpan.TicksPerSecond;
    private static readonly long MaxUnixMilliseconds = DateTimeOffset.MaxValue.ToUnixTimeMilliseconds();

    private readonly int _configuredPort;
    private readonly string? _staticAssetsDirectory;
    private readonly Func<string, string?>? _assetResolver;
    private readonly Lock _stateLock = new();
    private readonly HashSet<Task> _connectionTasks = [];

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptTask;
    private ActiveClient? _activeClient;
    private bool _isRunning;
    private bool _isFaulted;
    private bool _isDisposed;
    private string _statusMessage = "Stopped.";

    public WebSocketTrackerServer(
        int port = DefaultPort,
        string? staticAssetsDirectory = null,
        Func<string, string?>? assetResolver = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(port, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(port, 65535);

        _configuredPort = port;
        _staticAssetsDirectory = string.IsNullOrWhiteSpace(staticAssetsDirectory)
            ? null
            : Path.GetFullPath(staticAssetsDirectory);
        _assetResolver = assetResolver;
    }

    public TrackingSourceKind SourceKind => TrackingSourceKind.BrowserWebcam;

    public FrameMailbox Mailbox { get; } = new();

    public int BoundPort { get; private set; }

    public TrackingConnectionStatus GetStatus(long nowUtcTicks)
    {
        bool isFaulted;
        bool isRunning;
        bool hasClient;
        string statusMessage;
        int boundPort;

        lock (_stateLock)
        {
            isFaulted = _isFaulted;
            isRunning = _isRunning;
            hasClient = _activeClient is not null;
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
                $"Connected on 127.0.0.1:{boundPort} ({fps:0.0} fps).");
            return new TrackingConnectionStatus(TrackingConnectionState.Connected, connectedMessage, fps, lastPacket);
        }

        if (hasClient)
        {
            return new TrackingConnectionStatus(
                TrackingConnectionState.Connected,
                $"WebSocket client connected on 127.0.0.1:{boundPort} (waiting for frames).",
                fps,
                lastPacket);
        }

        return new TrackingConnectionStatus(TrackingConnectionState.Listening, $"Listening on http://127.0.0.1:{boundPort}/", fps, lastPacket);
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
            var listener = new TcpListener(IPAddress.Loopback, _configuredPort);
            try
            {
                listener.Start();
                int boundPort = ((IPEndPoint)listener.LocalEndpoint).Port;

                var cts = new CancellationTokenSource();
                _listener = listener;
                _cts = cts;
                BoundPort = boundPort;
                _isRunning = true;
                _statusMessage = $"Listening on http://127.0.0.1:{boundPort}/";
                _acceptTask = Task.Run(() => AcceptLoopAsync(listener, boundPort, cts.Token), CancellationToken.None);
            }
            catch (SocketException ex)
            {
                listener.Stop();
                _listener = null;
                _cts = null;
                _acceptTask = null;
                BoundPort = 0;
                _isRunning = false;
                _isFaulted = true;
                _statusMessage = $"Failed to bind 127.0.0.1:{_configuredPort}: {ex.Message}";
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

    public static bool IsOriginAllowed(string? origin, int boundPort)
    {
        if (string.IsNullOrWhiteSpace(origin) || boundPort is <= 0 or > 65535)
        {
            return false;
        }

        string loopbackIpOrigin = string.Create(CultureInfo.InvariantCulture, $"http://127.0.0.1:{boundPort}");
        string localhostOrigin = string.Create(CultureInfo.InvariantCulture, $"http://localhost:{boundPort}");

        return string.Equals(origin, loopbackIpOrigin, StringComparison.OrdinalIgnoreCase) ||
               string.Equals(origin, localhostOrigin, StringComparison.OrdinalIgnoreCase);
    }

    public static bool TryParseJsonFrame(ReadOnlySpan<byte> utf8Json, long fallbackTimestampUtcTicks, out FaceTrackingFrame? frame)
    {
        frame = null;
        if (utf8Json.IsEmpty || utf8Json.Length > MaxWebSocketFrameBytes)
        {
            return false;
        }

        try
        {
            var reader = new Utf8JsonReader(utf8Json, new JsonReaderOptions
            {
                CommentHandling = JsonCommentHandling.Disallow,
                AllowTrailingCommas = false,
            });

            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                return false;
            }

            bool hasValidVersion = false;
            bool hasExplicitHead = false;
            long timestampUtcTicks = fallbackTimestampUtcTicks;
            float[] weights = new float[BlendShapeNames.Count];
            Quaternion headRotation = Quaternion.Identity;
            Quaternion leftEyeRotation = Quaternion.Identity;
            Quaternion rightEyeRotation = Quaternion.Identity;
            Vector2[]? landmarks2D = null;
            float[]? landmarkSigmas = null;
            float imageWidth = 0f;
            float imageHeight = 0f;

            while (reader.Read())
            {
                if (reader.TokenType == JsonTokenType.EndObject)
                {
                    break;
                }

                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    return false;
                }

                if (reader.ValueTextEquals("v"u8))
                {
                    if (!reader.Read() ||
                        reader.TokenType != JsonTokenType.Number ||
                        !reader.TryGetInt32(out int version) ||
                        version != ProtocolVersion)
                    {
                        return false;
                    }

                    hasValidVersion = true;
                }
                else if (reader.ValueTextEquals("ts"u8))
                {
                    if (!reader.Read())
                    {
                        return false;
                    }

                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt64(out long unixMs))
                    {
                        if (unixMs > 0 && unixMs <= MaxUnixMilliseconds)
                        {
                            timestampUtcTicks = DateTimeOffset.FromUnixTimeMilliseconds(unixMs).UtcTicks;
                        }
                    }
                    else if (reader.TokenType != JsonTokenType.Null)
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("bs"u8))
                {
                    if (!TryReadBlendShapes(ref reader, weights))
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("head"u8))
                {
                    if (!TryReadQuaternionArray(ref reader, out headRotation))
                    {
                        return false;
                    }

                    hasExplicitHead = true;
                }
                else if (reader.ValueTextEquals("eyeL"u8))
                {
                    if (!TryReadQuaternionArray(ref reader, out leftEyeRotation))
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("eyeR"u8))
                {
                    if (!TryReadQuaternionArray(ref reader, out rightEyeRotation))
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("lm"u8))
                {
                    if (!TryReadLandmarks2DArray(ref reader, out landmarks2D))
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("sig"u8))
                {
                    if (!TryReadLandmarkSigmasArray(ref reader, out landmarkSigmas))
                    {
                        return false;
                    }
                }
                else if (reader.ValueTextEquals("img"u8))
                {
                    if (!TryReadImageSizeArray(ref reader, out imageWidth, out imageHeight))
                    {
                        return false;
                    }
                }
                else
                {
                    if (!reader.Read())
                    {
                        return false;
                    }

                    reader.Skip();
                }
            }

            if (reader.TokenType != JsonTokenType.EndObject || reader.Read() || !hasValidVersion)
            {
                return false;
            }

            frame = FaceTrackingFrame.Create(
                weights,
                headRotation,
                leftEyeRotation,
                rightEyeRotation,
                timestampUtcTicks,
                TrackingSourceKind.BrowserWebcam,
                landmarks2D is not null ? landmarks2D.AsMemory() : default,
                landmarkSigmas is not null ? landmarkSigmas.AsMemory() : default,
                imageWidth,
                imageHeight,
                hasExplicitHead);
            return true;
        }
        catch (JsonException)
        {
            frame = null;
            return false;
        }
    }

    public static bool TryParseBinaryFrame(ReadOnlySpan<byte> payload, long fallbackTimestampUtcTicks, out FaceTrackingFrame? frame)
    {
        frame = null;
        if (payload.Length >= 4 && payload[..4].SequenceEqual(BinaryV3Magic))
        {
            return TryParseBinaryFrameV3(payload, fallbackTimestampUtcTicks, out frame);
        }

        if (payload.Length >= 4 && payload[..4].SequenceEqual(BinaryV2Magic))
        {
            return TryParseBinaryFrameV2(payload, fallbackTimestampUtcTicks, out frame);
        }

        if (payload.Length != BinaryFrameBytes || payload.Length > MaxWebSocketFrameBytes)
        {
            return false;
        }

        if (!payload[..4].SequenceEqual(BinaryMagic))
        {
            return false;
        }

        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(4, 2));
        ushort landmarkCount = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(6, 2));
        int expectedCount = XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount;
        if (version != ProtocolVersion || landmarkCount != expectedCount)
        {
            return false;
        }

        long unixMs = BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(8, 8));
        long timestampUtcTicks = unixMs > 0 && unixMs <= MaxUnixMilliseconds
            ? DateTimeOffset.FromUnixTimeMilliseconds(unixMs).UtcTicks
            : fallbackTimestampUtcTicks;

        float imageWidth = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(16, 4));
        float imageHeight = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(20, 4));
        if (!float.IsFinite(imageWidth) || imageWidth < 0f || !float.IsFinite(imageHeight) || imageHeight < 0f)
        {
            return false;
        }

        int coordsOffset = BinaryHeaderBytes;
        int sigmasOffset = coordsOffset + (expectedCount * 2 * sizeof(float));

        var landmarks2D = new Vector2[expectedCount];
        for (int i = 0; i < expectedCount; i++)
        {
            int off = coordsOffset + (i * 8);
            float x = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off, 4));
            float y = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off + 4, 4));
            if (!float.IsFinite(x) || !float.IsFinite(y))
            {
                return false;
            }

            landmarks2D[i] = new Vector2(x, y);
        }

        var sigmas = new float[expectedCount];
        for (int i = 0; i < expectedCount; i++)
        {
            float s = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(sigmasOffset + (i * 4), 4));
            if (!float.IsFinite(s) || s < 0f)
            {
                return false;
            }

            sigmas[i] = s;
        }

        frame = FaceTrackingFrame.Create(
            ZeroWeights,
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            timestampUtcTicks,
            TrackingSourceKind.BrowserWebcam,
            landmarks2D.AsMemory(),
            sigmas.AsMemory(),
            imageWidth,
            imageHeight,
            hasExplicitHeadRotation: false);
        return true;
    }

    private static bool TryParseBinaryFrameV2(ReadOnlySpan<byte> payload, long fallbackTimestampUtcTicks, out FaceTrackingFrame? frame)
    {
        frame = null;
        if (payload.Length < BinaryV2HeaderBytes || payload.Length > MaxWebSocketFrameBytes)
        {
            return false;
        }

        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(4, 2));
        ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(6, 2));
        if (version != ProtocolVersionV2 || flags == 0 || (flags & ~BinaryV2ValidFlagsMask) != 0)
        {
            return false;
        }

        long unixMs = BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(8, 8));
        long timestampUtcTicks = unixMs > 0 && unixMs <= MaxUnixMilliseconds
            ? DateTimeOffset.FromUnixTimeMilliseconds(unixMs).UtcTicks
            : fallbackTimestampUtcTicks;

        float imageWidth = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(16, 4));
        float imageHeight = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(20, 4));
        if (!float.IsFinite(imageWidth) || imageWidth < 0f || !float.IsFinite(imageHeight) || imageHeight < 0f)
        {
            return false;
        }

        bool hasFace = (flags & BinaryV2FlagHasFace) != 0;
        bool hasPose = (flags & BinaryV2FlagHasPose) != 0;
        bool hasLeftHand = (flags & BinaryV2FlagHasLeftHand) != 0;
        bool hasRightHand = (flags & BinaryV2FlagHasRightHand) != 0;

        ushort faceLandmarkCount = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(24, 2));
        int expectedFaceCount = XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount;
        if (hasFace ? faceLandmarkCount != expectedFaceCount : faceLandmarkCount != 0)
        {
            return false;
        }

        int expectedLength = BinaryV2HeaderBytes
            + (hasFace ? BinaryV2FaceSectionBytes : 0)
            + (hasPose ? BinaryV2PoseSectionBytes : 0)
            + (hasLeftHand ? BinaryV2HandSectionBytes : 0)
            + (hasRightHand ? BinaryV2HandSectionBytes : 0);

        if (payload.Length != expectedLength)
        {
            return false;
        }

        int offset = BinaryV2HeaderBytes;
        Vector2[]? landmarks2D = null;
        float[]? sigmas = null;
        if (hasFace)
        {
            int sigmasOffset = offset + (expectedFaceCount * 2 * sizeof(float));
            landmarks2D = new Vector2[expectedFaceCount];
            for (int i = 0; i < expectedFaceCount; i++)
            {
                int off = offset + (i * 8);
                float x = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off, 4));
                float y = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off + 4, 4));
                if (!float.IsFinite(x) || !float.IsFinite(y))
                {
                    return false;
                }

                landmarks2D[i] = new Vector2(x, y);
            }

            sigmas = new float[expectedFaceCount];
            for (int i = 0; i < expectedFaceCount; i++)
            {
                float s = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(sigmasOffset + (i * 4), 4));
                if (!float.IsFinite(s) || s < 0f)
                {
                    return false;
                }

                sigmas[i] = s;
            }

            offset += BinaryV2FaceSectionBytes;
        }

        BodyPoseFrame? bodyPose = null;
        if (hasPose)
        {
            Span<PoseLandmark3D> posePts = stackalloc PoseLandmark3D[BodyPoseFrame.LandmarkCount];
            for (int i = 0; i < BodyPoseFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 16);
                float x = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off, 4));
                float y = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off + 4, 4));
                float z = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off + 8, 4));
                float vis = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(off + 12, 4));
                if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z) || !float.IsFinite(vis))
                {
                    return false;
                }

                posePts[i] = new PoseLandmark3D(new Vector3(x, y, z), Math.Clamp(vis, 0f, 1f));
            }

            if (!BodyPoseFrame.TryCreate(posePts, out bodyPose))
            {
                return false;
            }

            offset += BinaryV2PoseSectionBytes;
        }

        HandLandmarksFrame? leftHand = null;
        if (hasLeftHand)
        {
            if (!TryReadHandSection(payload.Slice(offset, BinaryV2HandSectionBytes), out leftHand))
            {
                return false;
            }

            offset += BinaryV2HandSectionBytes;
        }

        HandLandmarksFrame? rightHand = null;
        if (hasRightHand)
        {
            if (!TryReadHandSection(payload.Slice(offset, BinaryV2HandSectionBytes), out rightHand))
            {
                return false;
            }
        }

        frame = FaceTrackingFrame.Create(
            ZeroWeights,
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            timestampUtcTicks,
            TrackingSourceKind.BrowserWebcam,
            landmarks2D is not null ? landmarks2D.AsMemory() : default,
            sigmas is not null ? sigmas.AsMemory() : default,
            imageWidth,
            imageHeight,
            hasExplicitHeadRotation: false,
            bodyPose: bodyPose,
            leftHand: leftHand,
            rightHand: rightHand);
        return true;
    }

    private static bool TryReadHandSection(ReadOnlySpan<byte> section, out HandLandmarksFrame? hand)
    {
        hand = null;
        Span<Vector3> pts = stackalloc Vector3[HandLandmarksFrame.LandmarkCount];
        for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
        {
            int off = i * 12;
            float x = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off, 4));
            float y = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off + 4, 4));
            float z = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off + 8, 4));
            if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z))
            {
                return false;
            }

            pts[i] = new Vector3(x, y, z);
        }

        return HandLandmarksFrame.TryCreate(pts, out hand);
    }

    private static bool TryParseBinaryFrameV3(ReadOnlySpan<byte> payload, long fallbackTimestampUtcTicks, out FaceTrackingFrame? frame)
    {
        frame = null;
        if (payload.Length < BinaryV3HeaderBytes || payload.Length > MaxWebSocketFrameBytes)
        {
            return false;
        }

        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(4, 2));
        ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(6, 2));
        if (version != ProtocolVersionV3 || flags == 0 || (flags & ~BinaryV3ValidFlagsMask) != 0)
        {
            return false;
        }

        long unixMs = BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(8, 8));
        long timestampUtcTicks = unixMs > 0 && unixMs <= MaxUnixMilliseconds
            ? DateTimeOffset.FromUnixTimeMilliseconds(unixMs).UtcTicks
            : fallbackTimestampUtcTicks;

        float imageWidth = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(16, 4));
        float imageHeight = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(20, 4));
        if (!float.IsFinite(imageWidth) || imageWidth < 0f || !float.IsFinite(imageHeight) || imageHeight < 0f)
        {
            return false;
        }

        bool hasFace = (flags & BinaryV3FlagHasFace) != 0;
        bool hasEyes = (flags & BinaryV3FlagHasEyes) != 0;
        bool hasPose = (flags & BinaryV3FlagHasPose) != 0;
        bool hasLeftHand = (flags & BinaryV3FlagHasLeftHand) != 0;
        bool hasRightHand = (flags & BinaryV3FlagHasRightHand) != 0;

        int expectedLength = BinaryV3HeaderBytes
            + (hasFace ? BinaryV3FaceSectionBytes : 0)
            + (hasEyes ? BinaryV3EyesSectionBytes : 0)
            + (hasPose ? BinaryV2PoseSectionBytes : 0)
            + (hasLeftHand ? BinaryV2HandSectionBytes : 0)
            + (hasRightHand ? BinaryV2HandSectionBytes : 0);

        if (payload.Length != expectedLength)
        {
            return false;
        }

        int offset = BinaryV3HeaderBytes;
        float[] weights = ZeroWeights;
        Quaternion headRotation = Quaternion.Identity;
        if (hasFace)
        {
            weights = new float[BlendShapeNames.Count];
            for (int i = 0; i < BlendShapeNames.Count; i++)
            {
                float w = BinaryPrimitives.ReadSingleLittleEndian(payload.Slice(offset + (i * 4), 4));
                if (!float.IsFinite(w))
                {
                    return false;
                }

                weights[i] = Math.Clamp(w, 0f, 1f);
            }

            if (!TryReadUnitQuaternion(payload.Slice(offset + (BlendShapeNames.Count * 4), 16), out headRotation))
            {
                return false;
            }

            offset += BinaryV3FaceSectionBytes;
        }

        Quaternion leftEyeRotation = Quaternion.Identity;
        Quaternion rightEyeRotation = Quaternion.Identity;
        if (hasEyes)
        {
            if (!TryReadUnitQuaternion(payload.Slice(offset, 16), out leftEyeRotation) ||
                !TryReadUnitQuaternion(payload.Slice(offset + 16, 16), out rightEyeRotation))
            {
                return false;
            }

            offset += BinaryV3EyesSectionBytes;
        }

        BodyPoseFrame? bodyPose = null;
        if (hasPose)
        {
            if (!TryReadPoseSection(payload.Slice(offset, BinaryV2PoseSectionBytes), out bodyPose))
            {
                return false;
            }

            offset += BinaryV2PoseSectionBytes;
        }

        HandLandmarksFrame? leftHand = null;
        if (hasLeftHand)
        {
            if (!TryReadHandSection(payload.Slice(offset, BinaryV2HandSectionBytes), out leftHand))
            {
                return false;
            }

            offset += BinaryV2HandSectionBytes;
        }

        HandLandmarksFrame? rightHand = null;
        if (hasRightHand)
        {
            if (!TryReadHandSection(payload.Slice(offset, BinaryV2HandSectionBytes), out rightHand))
            {
                return false;
            }
        }

        frame = FaceTrackingFrame.Create(
            weights,
            headRotation,
            leftEyeRotation,
            rightEyeRotation,
            timestampUtcTicks,
            TrackingSourceKind.BrowserWebcam,
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            hasExplicitHeadRotation: hasFace,
            bodyPose: bodyPose,
            leftHand: leftHand,
            rightHand: rightHand);
        return true;
    }

    private static bool TryReadUnitQuaternion(ReadOnlySpan<byte> section, out Quaternion quaternion)
    {
        quaternion = Quaternion.Identity;
        float x = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(0, 4));
        float y = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(4, 4));
        float z = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(8, 4));
        float w = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(12, 4));
        if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z) || !float.IsFinite(w))
        {
            return false;
        }

        float lenSq = (x * x) + (y * y) + (z * z) + (w * w);
        if (!float.IsFinite(lenSq) || lenSq < 1e-8f)
        {
            return false;
        }

        float invLen = 1f / MathF.Sqrt(lenSq);
        x *= invLen;
        y *= invLen;
        z *= invLen;
        w *= invLen;
        if (w < 0f)
        {
            x = -x;
            y = -y;
            z = -z;
            w = -w;
        }

        quaternion = new Quaternion(x, y, z, w);
        return true;
    }

    private static bool TryReadPoseSection(ReadOnlySpan<byte> section, out BodyPoseFrame? bodyPose)
    {
        bodyPose = null;
        Span<PoseLandmark3D> posePts = stackalloc PoseLandmark3D[BodyPoseFrame.LandmarkCount];
        for (int i = 0; i < BodyPoseFrame.LandmarkCount; i++)
        {
            int off = i * 16;
            float x = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off, 4));
            float y = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off + 4, 4));
            float z = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off + 8, 4));
            float vis = BinaryPrimitives.ReadSingleLittleEndian(section.Slice(off + 12, 4));
            if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z) || !float.IsFinite(vis))
            {
                return false;
            }

            posePts[i] = new PoseLandmark3D(new Vector3(x, y, z), Math.Clamp(vis, 0f, 1f));
        }

        return BodyPoseFrame.TryCreate(posePts, out bodyPose);
    }

    private static bool TryReadBlendShapes(ref Utf8JsonReader reader, float[] weights)
    {
        if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
        {
            return false;
        }

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
            {
                return true;
            }

            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                return false;
            }

            string? name = reader.GetString();
            if (!reader.Read() || reader.TokenType != JsonTokenType.Number || !reader.TryGetDouble(out double rawDouble))
            {
                return false;
            }

            float rawValue = (float)rawDouble;
            if (BlendShapeNames.TryParse(name, out BlendShapeId id) && float.IsFinite(rawValue))
            {
                weights[(int)id] = Math.Clamp(rawValue, 0f, 1f);
            }
        }

        return false;
    }

    private static bool TryReadQuaternionArray(ref Utf8JsonReader reader, out Quaternion rotation)
    {
        rotation = Quaternion.Identity;
        if (!reader.Read() || reader.TokenType != JsonTokenType.StartArray)
        {
            return false;
        }

        Span<float> components = stackalloc float[4];
        for (int i = 0; i < 4; i++)
        {
            if (!reader.Read() || reader.TokenType != JsonTokenType.Number || !reader.TryGetDouble(out double rawDouble))
            {
                return false;
            }

            float component = (float)rawDouble;
            if (!float.IsFinite(component))
            {
                return false;
            }

            components[i] = component;
        }

        if (!reader.Read() || reader.TokenType != JsonTokenType.EndArray)
        {
            return false;
        }

        var candidate = new Quaternion(components[0], components[1], components[2], components[3]);
        float lengthSquared = candidate.LengthSquared();
        rotation = float.IsFinite(lengthSquared) && lengthSquared >= 1e-12f
            ? Quaternion.Normalize(candidate)
            : Quaternion.Identity;
        return true;
    }

    private static bool TryReadLandmarks2DArray(ref Utf8JsonReader reader, out Vector2[]? landmarks)
    {
        landmarks = null;
        if (!reader.Read())
        {
            return false;
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return true;
        }

        if (reader.TokenType != JsonTokenType.StartArray)
        {
            return false;
        }

        int maxPoints = XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount;
        int maxFloats = maxPoints * 2;
        var coords = new float[maxFloats];
        int floatCount = 0;
        bool valid = true;

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndArray)
            {
                int pointCount = floatCount / 2;
                if (valid && pointCount >= maxPoints && (floatCount % 2) == 0)
                {
                    var result = new Vector2[pointCount];
                    for (int i = 0; i < pointCount; i++)
                    {
                        result[i] = new Vector2(coords[i * 2], coords[(i * 2) + 1]);
                    }

                    landmarks = result;
                }

                return true;
            }

            if (reader.TokenType != JsonTokenType.Number || !reader.TryGetDouble(out double rawDouble))
            {
                return false;
            }

            if (floatCount >= maxFloats)
            {
                valid = false;
                continue;
            }

            float v = (float)rawDouble;
            if (!float.IsFinite(v))
            {
                valid = false;
            }

            coords[floatCount++] = v;
        }

        return false;
    }

    private static bool TryReadLandmarkSigmasArray(ref Utf8JsonReader reader, out float[]? sigmas)
    {
        sigmas = null;
        if (!reader.Read())
        {
            return false;
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return true;
        }

        if (reader.TokenType != JsonTokenType.StartArray)
        {
            return false;
        }

        int expectedCount = XivFaceCap.Core.Processing.CanonicalFaceData.VertexCount;
        var values = new float[expectedCount];
        int count = 0;
        bool valid = true;

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndArray)
            {
                if (valid && count == expectedCount)
                {
                    sigmas = values;
                }

                return true;
            }

            if (reader.TokenType != JsonTokenType.Number || !reader.TryGetDouble(out double rawDouble))
            {
                return false;
            }

            if (count >= expectedCount)
            {
                valid = false;
                continue;
            }

            float sigma = (float)rawDouble;
            if (!float.IsFinite(sigma) || sigma < 0f)
            {
                valid = false;
            }

            values[count++] = sigma;
        }

        return false;
    }

    private static bool TryReadImageSizeArray(ref Utf8JsonReader reader, out float width, out float height)
    {
        width = 0f;
        height = 0f;
        if (!reader.Read())
        {
            return false;
        }

        if (reader.TokenType == JsonTokenType.Null)
        {
            return true;
        }

        if (reader.TokenType != JsonTokenType.StartArray)
        {
            return false;
        }

        Span<float> dims = stackalloc float[2];
        for (int i = 0; i < 2; i++)
        {
            if (!reader.Read() || reader.TokenType != JsonTokenType.Number || !reader.TryGetDouble(out double rawDouble))
            {
                return false;
            }

            float v = (float)rawDouble;
            if (!float.IsFinite(v) || v <= 0f)
            {
                return false;
            }

            dims[i] = v;
        }

        if (!reader.Read() || reader.TokenType != JsonTokenType.EndArray)
        {
            return false;
        }

        width = dims[0];
        height = dims[1];
        return true;
    }

    private async Task StopInternalAsync()
    {
        TcpListener? listener;
        CancellationTokenSource? cts;
        Task? acceptTask;
        ActiveClient? activeClient;
        Task[] pendingConnections;

        lock (_stateLock)
        {
            listener = _listener;
            cts = _cts;
            acceptTask = _acceptTask;
            activeClient = _activeClient;
            pendingConnections = [.. _connectionTasks];

            _listener = null;
            _cts = null;
            _acceptTask = null;
            _activeClient = null;
            _isRunning = false;
            _isFaulted = false;
            BoundPort = 0;
            _statusMessage = "Stopped.";
        }

        if (cts is not null)
        {
            await cts.CancelAsync().ConfigureAwait(false);
        }

        listener?.Stop();

        if (activeClient is not null)
        {
            await activeClient.RequestCloseAsync(WebSocketCloseStatus.NormalClosure, "Server stopping.").ConfigureAwait(false);
        }

        await AwaitTaskSafelyAsync(acceptTask).ConfigureAwait(false);
        if (pendingConnections.Length > 0)
        {
            await AwaitTaskSafelyAsync(Task.WhenAll(pendingConnections)).ConfigureAwait(false);
        }

        cts?.Dispose();
    }

    private async Task AcceptLoopAsync(TcpListener listener, int boundPort, CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                TcpClient client = await listener.AcceptTcpClientAsync(cancellationToken).ConfigureAwait(false);
                client.NoDelay = true;
                Task connectionTask = Task.Run(() => HandleConnectionAsync(client, boundPort, cancellationToken), CancellationToken.None);
                TrackConnectionTask(connectionTask);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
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
                        _statusMessage = $"Listener error: {ex.Message}";
                    }
                }

                break;
            }
        }
    }

    private void TrackConnectionTask(Task task)
    {
        lock (_stateLock)
        {
            _connectionTasks.Add(task);
        }

        _ = task.ContinueWith(
            static (completedTask, state) =>
            {
                var server = (WebSocketTrackerServer)state!;
                lock (server._stateLock)
                {
                    server._connectionTasks.Remove(completedTask);
                }
            },
            this,
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    private async Task HandleConnectionAsync(TcpClient tcpClient, int boundPort, CancellationToken serverToken)
    {
        using (tcpClient)
        {
            NetworkStream stream;
            try
            {
                stream = tcpClient.GetStream();
            }
            catch (Exception ex) when (ex is InvalidOperationException or ObjectDisposedException or SocketException)
            {
                return;
            }

            using var headerCts = CancellationTokenSource.CreateLinkedTokenSource(serverToken);
            headerCts.CancelAfter(HeaderReadTimeout);

            HttpRequest? request;
            bool headerTooLarge;
            try
            {
                (request, headerTooLarge) = await ReadHttpRequestAsync(stream, headerCts.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException or ObjectDisposedException)
            {
                return;
            }

            if (headerTooLarge)
            {
                await SendHttpResponseSafelyAsync(
                    stream,
                    431,
                    "Request Header Fields Too Large",
                    "text/plain; charset=utf-8",
                    "HTTP headers exceed 16384 bytes.",
                    serverToken).ConfigureAwait(false);
                return;
            }

            if (request is null)
            {
                return;
            }

            if (request.IsMalformed)
            {
                await SendHttpResponseSafelyAsync(
                    stream,
                    400,
                    "Bad Request",
                    "text/plain; charset=utf-8",
                    "Malformed HTTP request.",
                    serverToken).ConfigureAwait(false);
                return;
            }

            if (!string.Equals(request.Method, "GET", StringComparison.Ordinal))
            {
                await SendHttpResponseSafelyAsync(
                    stream,
                    405,
                    "Method Not Allowed",
                    "text/plain; charset=utf-8",
                    "Only GET is allowed.",
                    serverToken,
                    "Allow: GET").ConfigureAwait(false);
                return;
            }

            switch (request.Path)
            {
                case "/":
                    await ServeStaticAssetAsync(stream, "index.html", "text/html; charset=utf-8", serverToken).ConfigureAwait(false);
                    return;

                case "/tracker.js":
                    await ServeStaticAssetAsync(stream, "tracker.js", "application/javascript; charset=utf-8", serverToken).ConfigureAwait(false);
                    return;

                case "/health":
                    await SendHttpResponseSafelyAsync(
                        stream,
                        200,
                        "OK",
                        "application/json; charset=utf-8",
                        HealthJson,
                        serverToken).ConfigureAwait(false);
                    return;

                case "/ws":
                    await HandleWebSocketUpgradeAsync(stream, request.Headers, boundPort, serverToken).ConfigureAwait(false);
                    return;

                default:
                    await SendHttpResponseSafelyAsync(
                        stream,
                        404,
                        "Not Found",
                        "text/plain; charset=utf-8",
                        "Not found.",
                        serverToken).ConfigureAwait(false);
                    return;
            }
        }
    }

    private async Task ServeStaticAssetAsync(
        NetworkStream stream,
        string fileName,
        string contentType,
        CancellationToken cancellationToken)
    {
        string? content = await TryLoadAssetAsync(fileName, cancellationToken).ConfigureAwait(false);
        if (content is null)
        {
            await SendHttpResponseSafelyAsync(
                stream,
                404,
                "Not Found",
                "text/plain; charset=utf-8",
                "Asset not found.",
                cancellationToken).ConfigureAwait(false);
            return;
        }

        await SendHttpResponseSafelyAsync(stream, 200, "OK", contentType, content, cancellationToken).ConfigureAwait(false);
    }

    private async Task<string?> TryLoadAssetAsync(string fileName, CancellationToken cancellationToken)
    {
        if (_assetResolver is not null)
        {
            string? resolved = _assetResolver(fileName);
            if (resolved is not null)
            {
                return resolved;
            }
        }

        if (_staticAssetsDirectory is null)
        {
            return null;
        }

        string fullPath = Path.Combine(_staticAssetsDirectory, fileName);
        if (!File.Exists(fullPath))
        {
            return null;
        }

        try
        {
            return await File.ReadAllTextAsync(fullPath, Encoding.UTF8, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private async Task HandleWebSocketUpgradeAsync(
        NetworkStream stream,
        Dictionary<string, string> headers,
        int boundPort,
        CancellationToken serverToken)
    {
        headers.TryGetValue("Origin", out string? origin);
        if (!IsOriginAllowed(origin, boundPort))
        {
            await SendHttpResponseSafelyAsync(
                stream,
                403,
                "Forbidden",
                "text/plain; charset=utf-8",
                "Forbidden origin.",
                serverToken).ConfigureAwait(false);
            return;
        }

        if (!headers.TryGetValue("Upgrade", out string? upgrade) ||
            !string.Equals(upgrade, "websocket", StringComparison.OrdinalIgnoreCase) ||
            !headers.TryGetValue("Connection", out string? connection) ||
            !HeaderContainsToken(connection, "upgrade") ||
            !headers.TryGetValue("Sec-WebSocket-Key", out string? secWebSocketKey) ||
            string.IsNullOrWhiteSpace(secWebSocketKey))
        {
            await SendHttpResponseSafelyAsync(
                stream,
                400,
                "Bad Request",
                "text/plain; charset=utf-8",
                "Invalid WebSocket upgrade headers.",
                serverToken).ConfigureAwait(false);
            return;
        }

        string acceptKey = ComputeWebSocketAcceptKey(secWebSocketKey.Trim());
        string handshakeResponse =
            "HTTP/1.1 101 Switching Protocols\r\n" +
            "Upgrade: websocket\r\n" +
            "Connection: Upgrade\r\n" +
            $"Sec-WebSocket-Accept: {acceptKey}\r\n\r\n";

        try
        {
            byte[] responseBytes = Encoding.ASCII.GetBytes(handshakeResponse);
            await stream.WriteAsync(responseBytes, serverToken).ConfigureAwait(false);
            await stream.FlushAsync(serverToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException or ObjectDisposedException)
        {
            return;
        }

        WebSocket webSocket = WebSocket.CreateFromStream(
            stream,
            isServer: true,
            subProtocol: null,
            keepAliveInterval: WebSocketKeepAliveInterval);

        var activeClient = new ActiveClient(webSocket, serverToken);
        ActiveClient? previousClient;
        lock (_stateLock)
        {
            if (!_isRunning || serverToken.IsCancellationRequested)
            {
                activeClient.Dispose();
                return;
            }

            previousClient = _activeClient;
            _activeClient = activeClient;
        }

        if (previousClient is not null)
        {
            await previousClient.RequestCloseAsync(WebSocketCloseStatus.NormalClosure, "Replaced by newer connection.").ConfigureAwait(false);
        }

        try
        {
            if (!await activeClient.SendTextAsync(StatusConnectedBytes).ConfigureAwait(false))
            {
                return;
            }

            await ReceiveWebSocketMessagesAsync(activeClient).ConfigureAwait(false);
        }
        finally
        {
            lock (_stateLock)
            {
                if (ReferenceEquals(_activeClient, activeClient))
                {
                    _activeClient = null;
                }
            }

            activeClient.Dispose();
        }
    }

    private async Task ReceiveWebSocketMessagesAsync(ActiveClient client)
    {
        byte[] receiveChunk = new byte[16384];
        byte[] messageBuffer = new byte[MaxWebSocketFrameBytes];
        int messageLength = 0;
        WebSocketMessageType? activeMessageType = null;

        while (!client.Token.IsCancellationRequested && client.Socket.State == WebSocketState.Open)
        {
            ValueWebSocketReceiveResult result;
            try
            {
                result = await client.Socket.ReceiveAsync(receiveChunk.AsMemory(), client.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or IOException or ObjectDisposedException)
            {
                break;
            }

            if (result.MessageType == WebSocketMessageType.Close)
            {
                await client.SendCloseOutputAsync(WebSocketCloseStatus.NormalClosure, "Closing.").ConfigureAwait(false);
                break;
            }

            if (result.MessageType is not (WebSocketMessageType.Text or WebSocketMessageType.Binary))
            {
                messageLength = 0;
                activeMessageType = null;
                continue;
            }

            if (activeMessageType is null)
            {
                activeMessageType = result.MessageType;
            }
            else if (activeMessageType != result.MessageType)
            {
                messageLength = 0;
                activeMessageType = null;
                continue;
            }

            if (result.Count > MaxWebSocketFrameBytes - messageLength)
            {
                await client.SendCloseOutputAsync(WebSocketCloseStatus.MessageTooBig, "Frame exceeds 65536 bytes.").ConfigureAwait(false);
                break;
            }

            receiveChunk.AsSpan(0, result.Count).CopyTo(messageBuffer.AsSpan(messageLength));
            messageLength += result.Count;

            if (!result.EndOfMessage)
            {
                continue;
            }

            ReadOnlySpan<byte> payload = messageBuffer.AsSpan(0, messageLength);
            long fallbackTicks = DateTime.UtcNow.Ticks;
            bool parsed = activeMessageType == WebSocketMessageType.Binary
                ? TryParseBinaryFrame(payload, fallbackTicks, out FaceTrackingFrame? frame)
                : TryParseJsonFrame(payload, fallbackTicks, out frame);

            if (parsed && frame is not null)
            {
                Mailbox.Publish(frame);
            }

            messageLength = 0;
            activeMessageType = null;
        }
    }

    private static async Task<(HttpRequest? Request, bool HeaderTooLarge)> ReadHttpRequestAsync(
        NetworkStream stream,
        CancellationToken cancellationToken)
    {
        byte[] buffer = new byte[MaxHttpHeaderBytes];
        int totalRead = 0;
        int headerEnd = -1;

        while (headerEnd < 0)
        {
            if (totalRead >= MaxHttpHeaderBytes)
            {
                return (null, true);
            }

            int bytesRead = await stream.ReadAsync(buffer.AsMemory(totalRead, MaxHttpHeaderBytes - totalRead), cancellationToken).ConfigureAwait(false);
            if (bytesRead == 0)
            {
                return (null, false);
            }

            totalRead += bytesRead;
            headerEnd = buffer.AsSpan(0, totalRead).IndexOf(HeaderTerminator.Span);
        }

        string headerText = Encoding.ASCII.GetString(buffer, 0, headerEnd);
        string[] lines = headerText.Split("\r\n");
        if (lines.Length == 0)
        {
            return (HttpRequest.Malformed, false);
        }

        string[] requestLine = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (requestLine.Length != 3 || !requestLine[2].StartsWith("HTTP/", StringComparison.Ordinal))
        {
            return (HttpRequest.Malformed, false);
        }

        string method = requestLine[0];
        string target = requestLine[1];
        int queryIndex = target.IndexOf('?');
        string path = queryIndex >= 0 ? target[..queryIndex] : target;

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 1; i < lines.Length; i++)
        {
            string line = lines[i];
            int colonIndex = line.IndexOf(':');
            if (colonIndex <= 0)
            {
                continue;
            }

            string key = line[..colonIndex].Trim();
            string value = line[(colonIndex + 1)..].Trim();
            if (headers.TryGetValue(key, out string? existing))
            {
                headers[key] = string.Concat(existing, ", ", value);
            }
            else
            {
                headers[key] = value;
            }
        }

        return (new HttpRequest(method, path, headers, IsMalformed: false), false);
    }

    private static string ComputeWebSocketAcceptKey(string secWebSocketKey)
    {
        byte[] input = Encoding.ASCII.GetBytes(secWebSocketKey + WebSocketMagicGuid);
        Span<byte> hash = stackalloc byte[20];
        SHA1.HashData(input, hash);
        return Convert.ToBase64String(hash);
    }

    private static bool HeaderContainsToken(string headerValue, string token)
    {
        string[] parts = headerValue.Split(',', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length; i++)
        {
            if (string.Equals(parts[i].Trim(), token, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static async Task SendHttpResponseSafelyAsync(
        NetworkStream stream,
        int statusCode,
        string reasonPhrase,
        string contentType,
        string body,
        CancellationToken cancellationToken,
        string? extraHeader = null)
    {
        try
        {
            byte[] bodyBytes = Encoding.UTF8.GetBytes(body);
            var builder = new StringBuilder(256);
            builder.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(reasonPhrase).Append("\r\n");
            builder.Append("Content-Type: ").Append(contentType).Append("\r\n");
            builder.Append("Content-Length: ").Append(bodyBytes.Length).Append("\r\n");
            builder.Append("X-Content-Type-Options: nosniff\r\n");
            if (!string.IsNullOrEmpty(extraHeader))
            {
                builder.Append(extraHeader).Append("\r\n");
            }

            builder.Append("Connection: close\r\n\r\n");
            byte[] headerBytes = Encoding.ASCII.GetBytes(builder.ToString());
            await stream.WriteAsync(headerBytes, cancellationToken).ConfigureAwait(false);
            if (bodyBytes.Length > 0)
            {
                await stream.WriteAsync(bodyBytes, cancellationToken).ConfigureAwait(false);
            }

            await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException or ObjectDisposedException)
        {
            // Ignore write errors while disconnecting clients.
        }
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

    private static async Task AwaitTaskSafelyAsync(Task? task)
    {
        if (task is null)
        {
            return;
        }

        try
        {
            await task.ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException or ObjectDisposedException or WebSocketException)
        {
            // Expected on shutdown.
        }
    }

    private sealed record HttpRequest(
        string Method,
        string Path,
        Dictionary<string, string> Headers,
        bool IsMalformed)
    {
        public static HttpRequest Malformed { get; } = new(
            string.Empty,
            string.Empty,
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            IsMalformed: true);
    }

    private sealed class ActiveClient : IDisposable
    {
        private readonly Lock _lifecycleLock = new();
        private readonly SemaphoreSlim _sendLock = new(1, 1);
        private readonly CancellationTokenSource _cts;
        private int _activeOperations;
        private bool _isDisposed;

        public ActiveClient(WebSocket socket, CancellationToken serverToken)
        {
            Socket = socket;
            _cts = CancellationTokenSource.CreateLinkedTokenSource(serverToken);
            Token = _cts.Token;
        }

        public WebSocket Socket { get; }

        public CancellationToken Token { get; }

        public async Task<bool> SendTextAsync(ReadOnlyMemory<byte> payload)
        {
            if (!TryEnterOperation())
            {
                return false;
            }

            try
            {
                if (!await _sendLock.WaitAsync(CloseHandshakeTimeout, Token).ConfigureAwait(false))
                {
                    return false;
                }

                try
                {
                    if (Socket.State != WebSocketState.Open)
                    {
                        return false;
                    }

                    await Socket.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, Token).ConfigureAwait(false);
                    return true;
                }
                finally
                {
                    _sendLock.Release();
                }
            }
            catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or IOException or ObjectDisposedException or InvalidOperationException)
            {
                return false;
            }
            finally
            {
                ExitOperation();
            }
        }

        public async Task SendCloseOutputAsync(WebSocketCloseStatus status, string description)
        {
            if (!TryEnterOperation())
            {
                return;
            }

            try
            {
                using var closeCts = new CancellationTokenSource(CloseHandshakeTimeout);
                if (!await _sendLock.WaitAsync(CloseHandshakeTimeout, closeCts.Token).ConfigureAwait(false))
                {
                    return;
                }

                try
                {
                    if (Socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
                    {
                        await Socket.CloseOutputAsync(status, description, closeCts.Token).ConfigureAwait(false);
                    }
                }
                finally
                {
                    _sendLock.Release();
                }
            }
            catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or IOException or ObjectDisposedException or InvalidOperationException)
            {
                // Ignore best-effort close handshake errors.
            }
            finally
            {
                ExitOperation();
            }
        }

        public async Task RequestCloseAsync(WebSocketCloseStatus status, string description)
        {
            await SendCloseOutputAsync(status, description).ConfigureAwait(false);
            lock (_lifecycleLock)
            {
                if (!_isDisposed)
                {
                    _cts.Cancel();
                }
            }
        }

        public void Dispose()
        {
            bool shouldDispose;
            lock (_lifecycleLock)
            {
                if (_isDisposed)
                {
                    return;
                }

                _isDisposed = true;
                _cts.Cancel();
                shouldDispose = _activeOperations == 0;
            }

            if (shouldDispose)
            {
                DisposeResources();
            }
        }

        private bool TryEnterOperation()
        {
            lock (_lifecycleLock)
            {
                if (_isDisposed)
                {
                    return false;
                }

                _activeOperations++;
                return true;
            }
        }

        private void ExitOperation()
        {
            bool shouldDispose;
            lock (_lifecycleLock)
            {
                _activeOperations--;
                shouldDispose = _isDisposed && _activeOperations == 0;
            }

            if (shouldDispose)
            {
                DisposeResources();
            }
        }

        private void DisposeResources()
        {
            Socket.Dispose();
            _cts.Dispose();
            _sendLock.Dispose();
        }
    }
}
