using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Numerics;
using System.Text;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Providers;
using Xunit;

namespace XivFaceCap.Core.Tests.Providers;

public sealed class WebSocketTrackerServerTests
{
    private static string? ResolveTestAsset(string fileName)
    {
        return fileName switch
        {
            "index.html" => "<!doctype html><html><body>tracker</body></html>",
            "tracker.js" => "export const ready = true;",
            _ => null,
        };
    }

    [Theory]
    [InlineData("http://127.0.0.1:39540", 39540, true)]
    [InlineData("http://localhost:39540", 39540, true)]
    [InlineData("HTTP://LOCALHOST:39540", 39540, true)]
    [InlineData("http://127.0.0.1:39541", 39540, false)]
    [InlineData("http://localhost:39540/", 39540, false)]
    [InlineData("https://localhost:39540", 39540, false)]
    [InlineData("http://localhost.evil.com:39540", 39540, false)]
    [InlineData("http://127.0.0.1:39540@evil.com", 39540, false)]
    [InlineData("http://evil.com:39540", 39540, false)]
    [InlineData("null", 39540, false)]
    [InlineData("", 39540, false)]
    [InlineData(null, 39540, false)]
    [InlineData("http://127.0.0.1:0", 0, false)]
    [InlineData("http://127.0.0.1:65536", 65536, false)]
    public void IsOriginAllowed_ValidatesExactLoopbackOriginAndPort(string? origin, int port, bool expected)
    {
        Assert.Equal(expected, WebSocketTrackerServer.IsOriginAllowed(origin, port));
    }

    [Fact]
    public void TryParseJsonFrame_ParsesValidFrameAndRejectsInvalidPayloads()
    {
        byte[] validJson = Encoding.UTF8.GetBytes(
            "{\"v\":1,\"ts\":1700000000000,\"bs\":{\"_neutral\":0.9,\"jawOpen\":0.8,\"eyeBlinkLeft\":-0.2,\"mouthSmileRight\":1.4}," +
            "\"head\":[0,0.5,0,0.8660254],\"eyeL\":[0,0,0,1],\"eyeR\":[0,0,0,1]}");

        Assert.True(WebSocketTrackerServer.TryParseJsonFrame(validJson, 55L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.BrowserWebcam, frame.Source);
        Assert.Equal(DateTimeOffset.FromUnixTimeMilliseconds(1700000000000L).UtcTicks, frame.TimestampUtcTicks);
        Assert.Equal(0.8f, frame[BlendShapeId.JawOpen], 4);
        Assert.Equal(0f, frame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(1.0f, frame[BlendShapeId.MouthSmileRight], 4);
        Assert.Equal(1.0f, frame.HeadRotation.Length(), 4);

        string[] invalidPayloads =
        [
            "",
            "{}",
            "{\"v\":2,\"bs\":{\"jawOpen\":0.5}}",
            "{\"v\":1,\"bs\":{\"jawOpen\":\"bad\"}}",
            "{\"v\":1,\"head\":[0,0,1]}",
            "{\"v\":1,\"ts\":\"notALong\"}",
            "{\"v\":1}{}",
            "{broken",
        ];

        for (int i = 0; i < invalidPayloads.Length; i++)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(invalidPayloads[i]);
            Assert.False(WebSocketTrackerServer.TryParseJsonFrame(bytes, 55L, out FaceTrackingFrame? badFrame));
            Assert.Null(badFrame);
        }

        Assert.False(WebSocketTrackerServer.TryParseJsonFrame(new byte[WebSocketTrackerServer.MaxWebSocketFrameBytes + 1], 55L, out _));
    }

    [Fact]
    public async Task HttpEndpoints_ServeAssetsHealthNotFoundAndMethodNotAllowed()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();
        Assert.True(server.BoundPort > 0);
        Assert.Equal(TrackingConnectionState.Listening, server.GetStatus(DateTime.UtcNow.Ticks).State);

        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
        string baseUrl = $"http://127.0.0.1:{server.BoundPort}";

        using HttpResponseMessage indexResponse = await http.GetAsync($"{baseUrl}/?cache=1");
        Assert.Equal(HttpStatusCode.OK, indexResponse.StatusCode);
        Assert.Equal("text/html", indexResponse.Content.Headers.ContentType?.MediaType);
        Assert.Contains("tracker", await indexResponse.Content.ReadAsStringAsync(), StringComparison.Ordinal);

        using HttpResponseMessage jsResponse = await http.GetAsync($"{baseUrl}/tracker.js");
        Assert.Equal(HttpStatusCode.OK, jsResponse.StatusCode);
        Assert.Equal("application/javascript", jsResponse.Content.Headers.ContentType?.MediaType);
        Assert.Contains("export const ready", await jsResponse.Content.ReadAsStringAsync(), StringComparison.Ordinal);

        using HttpResponseMessage healthResponse = await http.GetAsync($"{baseUrl}/health");
        Assert.Equal(HttpStatusCode.OK, healthResponse.StatusCode);
        Assert.Equal("application/json", healthResponse.Content.Headers.ContentType?.MediaType);
        Assert.Equal("{\"status\":\"ok\",\"protocolVersion\":1,\"wsPath\":\"/ws\"}", await healthResponse.Content.ReadAsStringAsync());

        using HttpResponseMessage notFoundResponse = await http.GetAsync($"{baseUrl}/does-not-exist");
        Assert.Equal(HttpStatusCode.NotFound, notFoundResponse.StatusCode);

        using var postContent = new StringContent(string.Empty);
        using HttpResponseMessage methodResponse = await http.PostAsync($"{baseUrl}/health", postContent);
        Assert.Equal(HttpStatusCode.MethodNotAllowed, methodResponse.StatusCode);
    }

    [Fact]
    public async Task WebSocketUpgrade_RejectsMissingOrInvalidOriginWith403()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();

        string missingOriginStatus = await SendRawWebSocketUpgradeAsync(server.BoundPort, originHeader: null);
        Assert.StartsWith("HTTP/1.1 403 Forbidden", missingOriginStatus, StringComparison.Ordinal);

        string evilOriginStatus = await SendRawWebSocketUpgradeAsync(server.BoundPort, originHeader: "https://evil.example");
        Assert.StartsWith("HTTP/1.1 403 Forbidden", evilOriginStatus, StringComparison.Ordinal);
    }

    [Fact]
    public async Task WebSocketClient_ReceivesStatusStreamsFramesAndIgnoresMalformedJson()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));

        using var client = new ClientWebSocket();
        client.Options.SetRequestHeader("Origin", $"http://127.0.0.1:{server.BoundPort}");
        await client.ConnectAsync(new Uri($"ws://127.0.0.1:{server.BoundPort}/ws"), cts.Token);

        string statusJson = await ReceiveTextMessageAsync(client, cts.Token);
        Assert.Equal("{\"v\":1,\"type\":\"status\",\"connected\":true}", statusJson);

        byte[] malformed = Encoding.UTF8.GetBytes("{not-valid-json");
        await client.SendAsync(malformed.AsMemory(), WebSocketMessageType.Text, endOfMessage: true, cts.Token);

        byte[] validFrame = Encoding.UTF8.GetBytes("{\"v\":1,\"bs\":{\"jawOpen\":0.77,\"mouthSmileLeft\":0.33}}");
        await client.SendAsync(validFrame.AsMemory(), WebSocketMessageType.Text, endOfMessage: true, cts.Token);

        FaceTrackingFrame? received = await WaitForFrameAsync(server.Mailbox, TimeSpan.FromSeconds(3));
        Assert.NotNull(received);
        Assert.Equal(0.77f, received[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.33f, received[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(TrackingConnectionState.Connected, server.GetStatus(DateTime.UtcNow.Ticks).State);

        await client.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "done", cts.Token);
    }

    [Fact]
    public async Task WebSocketClient_OversizedFrameTriggersMessageTooBigClose()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));

        using var client = new ClientWebSocket();
        client.Options.SetRequestHeader("Origin", $"http://localhost:{server.BoundPort}");
        await client.ConnectAsync(new Uri($"ws://127.0.0.1:{server.BoundPort}/ws"), cts.Token);

        _ = await ReceiveTextMessageAsync(client, cts.Token);

        byte[] oversized = Encoding.UTF8.GetBytes(new string('a', WebSocketTrackerServer.MaxWebSocketFrameBytes + 1));
        await client.SendAsync(oversized.AsMemory(), WebSocketMessageType.Text, endOfMessage: true, cts.Token);

        byte[] receiveBuffer = new byte[1024];
        WebSocketReceiveResult result = await client.ReceiveAsync(new ArraySegment<byte>(receiveBuffer), cts.Token);
        Assert.Equal(WebSocketMessageType.Close, result.MessageType);
        Assert.Equal(WebSocketCloseStatus.MessageTooBig, result.CloseStatus);
    }

    [Fact]
    public async Task WebSocketClient_SecondClientReplacesFirstCleanly()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));

        using var first = new ClientWebSocket();
        first.Options.SetRequestHeader("Origin", $"http://127.0.0.1:{server.BoundPort}");
        await first.ConnectAsync(new Uri($"ws://127.0.0.1:{server.BoundPort}/ws"), cts.Token);
        _ = await ReceiveTextMessageAsync(first, cts.Token);

        using var second = new ClientWebSocket();
        second.Options.SetRequestHeader("Origin", $"http://127.0.0.1:{server.BoundPort}");
        await second.ConnectAsync(new Uri($"ws://127.0.0.1:{server.BoundPort}/ws"), cts.Token);
        Assert.Equal("{\"v\":1,\"type\":\"status\",\"connected\":true}", await ReceiveTextMessageAsync(second, cts.Token));

        bool firstDisconnected = false;
        try
        {
            byte[] buffer = new byte[256];
            WebSocketReceiveResult closeResult = await first.ReceiveAsync(new ArraySegment<byte>(buffer), cts.Token);
            firstDisconnected = closeResult.MessageType == WebSocketMessageType.Close;
        }
        catch (WebSocketException)
        {
            firstDisconnected = true;
        }

        Assert.True(firstDisconnected);

        byte[] secondFrame = Encoding.UTF8.GetBytes("{\"v\":1,\"bs\":{\"tongueOut\":0.91}}");
        await second.SendAsync(secondFrame.AsMemory(), WebSocketMessageType.Text, endOfMessage: true, cts.Token);

        FaceTrackingFrame? received = await WaitForFrameAsync(server.Mailbox, TimeSpan.FromSeconds(3));
        Assert.NotNull(received);
        Assert.Equal(0.91f, received[BlendShapeId.TongueOut], 4);
    }

    [Fact]
    public async Task FrameMailbox_ConcurrentProducersAndConsumersStayConsistent()
    {
        var mailbox = new FrameMailbox();
        const int producerCount = 4;
        const int framesPerProducer = 2000;
        long baseTicks = DateTime.UtcNow.Ticks;

        using var stopConsumers = new CancellationTokenSource();
        Task[] consumers =
        [
            Task.Run(() => ConsumeMailbox(mailbox, stopConsumers.Token)),
            Task.Run(() => ConsumeMailbox(mailbox, stopConsumers.Token)),
        ];

        Task[] producers = new Task[producerCount];
        for (int p = 0; p < producerCount; p++)
        {
            int producerId = p;
            producers[p] = Task.Run(() =>
            {
                float[] weights = new float[BlendShapeNames.Count];
                for (int i = 0; i < framesPerProducer; i++)
                {
                    weights[(int)BlendShapeId.JawOpen] = (i % 100) / 100f;
                    var frame = FaceTrackingFrame.Create(
                        weights,
                        Quaternion.Identity,
                        Quaternion.Identity,
                        Quaternion.Identity,
                        baseTicks + (producerId * 10L) + i,
                        TrackingSourceKind.BrowserWebcam);
                    mailbox.Publish(frame);
                }
            });
        }

        await Task.WhenAll(producers);
        await stopConsumers.CancelAsync();
        await Task.WhenAll(consumers);

        Assert.Equal(producerCount * framesPerProducer, mailbox.TotalReceivedCount);
        Assert.True(mailbox.TryReadLatest(out FaceTrackingFrame? latest));
        Assert.NotNull(latest);
        Assert.InRange(latest[BlendShapeId.JawOpen], 0f, 1f);
    }

    private static void ConsumeMailbox(FrameMailbox mailbox, CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            FaceTrackingFrame frame = mailbox.ReadLatestOrNeutral();
            float weight = frame[BlendShapeId.JawOpen];
            Assert.InRange(weight, 0f, 1f);
        }
    }

    private static async Task<string> SendRawWebSocketUpgradeAsync(int port, string? originHeader)
    {
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        using var tcp = new TcpClient();
        await tcp.ConnectAsync(IPAddress.Loopback, port, cts.Token);
        using NetworkStream stream = tcp.GetStream();

        var request = new StringBuilder();
        request.Append("GET /ws HTTP/1.1\r\n");
        request.Append("Host: 127.0.0.1:").Append(port).Append("\r\n");
        request.Append("Upgrade: websocket\r\n");
        request.Append("Connection: Upgrade\r\n");
        request.Append("Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n");
        request.Append("Sec-WebSocket-Version: 13\r\n");
        if (originHeader is not null)
        {
            request.Append("Origin: ").Append(originHeader).Append("\r\n");
        }

        request.Append("\r\n");
        await stream.WriteAsync(Encoding.ASCII.GetBytes(request.ToString()), cts.Token);
        await stream.FlushAsync(cts.Token);

        byte[] buffer = new byte[1024];
        int bytesRead = await stream.ReadAsync(buffer, cts.Token);
        return Encoding.ASCII.GetString(buffer, 0, bytesRead);
    }

    private static async Task<string> ReceiveTextMessageAsync(ClientWebSocket socket, CancellationToken cancellationToken)
    {
        byte[] buffer = new byte[4096];
        using var ms = new MemoryStream();
        while (true)
        {
            WebSocketReceiveResult result = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), cancellationToken);
            if (result.MessageType == WebSocketMessageType.Close)
            {
                throw new InvalidOperationException($"Unexpected close: {result.CloseStatus}");
            }

            ms.Write(buffer, 0, result.Count);
            if (result.EndOfMessage)
            {
                return Encoding.UTF8.GetString(ms.ToArray());
            }
        }
    }

    [Fact]
    public void TryParseJsonFrame_WithLandmarksAndSigmas_PopulatesGlrFields()
    {
        var coords = new List<string>(729 * 2);
        var sigmas = new List<string>(729);
        for (int i = 0; i < 729; i++)
        {
            coords.Add((i + 0.5).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture));
            coords.Add((200.0 - (i * 0.1)).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture));
            sigmas.Add((0.005 + (i * 0.00001)).ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture));
        }

        string json = "{\"v\":1,\"ts\":1700000000000,\"img\":[640,480],\"lm\":[" + string.Join(",", coords) + "],\"sig\":[" + string.Join(",", sigmas) + "]}";
        byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(json);
        Assert.True(utf8.Length < WebSocketTrackerServer.MaxWebSocketFrameBytes, $"Expected payload < 64 KB, got {utf8.Length} bytes.");

        Assert.True(WebSocketTrackerServer.TryParseJsonFrame(utf8, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.True(frame!.HasLandmarks);
        Assert.True(frame.HasLandmarkSigmas);
        Assert.False(frame.HasExplicitHeadRotation);
        Assert.Equal(729, frame.Landmarks2D.Length);
        Assert.Equal(729, frame.LandmarkSigmas.Length);
        Assert.Equal(640f, frame.ImageWidth, 3);
        Assert.Equal(480f, frame.ImageHeight, 3);
        Assert.Equal(0.5f, frame.Landmarks2D[0].X, 3);
        Assert.Equal(200.0f, frame.Landmarks2D[0].Y, 3);
        Assert.Equal(728.5f, frame.Landmarks2D[728].X, 3);
        Assert.Equal(0.005f, frame.LandmarkSigmas[0], 4);
    }

    [Fact]
    public void TryParseJsonFrame_WithoutLandmarks_LeavesHasLandmarksFalse()
    {
        byte[] utf8 = "{\"v\":1,\"bs\":{\"eyeBlinkLeft\":0.7},\"head\":[0,0,0,1]}"u8.ToArray();

        Assert.True(WebSocketTrackerServer.TryParseJsonFrame(utf8, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.False(frame!.HasLandmarks);
        Assert.False(frame.HasLandmarkSigmas);
        Assert.True(frame.HasExplicitHeadRotation);
        Assert.Equal(0, frame.Landmarks2D.Length);
        Assert.Equal(0.7f, frame[BlendShapeId.EyeBlinkLeft], 4);
    }

    [Fact]
    public void TryParseBinaryFrame_ParsesValidFrameAndRejectsInvalidPayloads()
    {
        byte[] valid = BuildBinaryFrame(1700000000123L, 640f, 480f);
        Assert.Equal(WebSocketTrackerServer.BinaryFrameBytes, valid.Length);

        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(valid, 99L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.BrowserWebcam, frame!.Source);
        Assert.Equal(DateTimeOffset.FromUnixTimeMilliseconds(1700000000123L).UtcTicks, frame.TimestampUtcTicks);
        Assert.True(frame.HasLandmarks);
        Assert.True(frame.HasLandmarkSigmas);
        Assert.False(frame.HasExplicitHeadRotation);
        Assert.Equal(640f, frame.ImageWidth, 3);
        Assert.Equal(480f, frame.ImageHeight, 3);
        Assert.Equal(0.5f, frame.Landmarks2D[0].X, 4);
        Assert.Equal(200.0f, frame.Landmarks2D[0].Y, 4);
        Assert.Equal(728.5f, frame.Landmarks2D[728].X, 4);
        Assert.Equal(0.005f, frame.LandmarkSigmas[0], 5);

        // Wrong length
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(valid.AsSpan(0, valid.Length - 1), 99L, out _));

        // Bad magic
        byte[] badMagic = (byte[])valid.Clone();
        badMagic[0] = (byte)'Z';
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badMagic, 99L, out _));

        // Bad version
        byte[] badVersion = (byte[])valid.Clone();
        badVersion[4] = 2;
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badVersion, 99L, out _));

        // Bad landmark count
        byte[] badCount = (byte[])valid.Clone();
        badCount[6] = 0;
        badCount[7] = 0;
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badCount, 99L, out _));

        // NaN landmark
        byte[] nanLandmark = (byte[])valid.Clone();
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(nanLandmark.AsSpan(WebSocketTrackerServer.BinaryHeaderBytes, 4), float.NaN);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(nanLandmark, 99L, out _));

        // Negative sigma
        byte[] negSigma = (byte[])valid.Clone();
        int sigOff = WebSocketTrackerServer.BinaryHeaderBytes + (729 * 2 * sizeof(float));
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(negSigma.AsSpan(sigOff, 4), -0.01f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(negSigma, 99L, out _));
    }

    [Fact]
    public async Task WebSocketClient_BinaryLandmarkFramesPublishAndOversizedBinaryCloses()
    {
        await using var server = new WebSocketTrackerServer(port: 0, assetResolver: ResolveTestAsset);
        await server.StartAsync();
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));

        using var client = new ClientWebSocket();
        client.Options.SetRequestHeader("Origin", $"http://127.0.0.1:{server.BoundPort}");
        await client.ConnectAsync(new Uri($"ws://127.0.0.1:{server.BoundPort}/ws"), cts.Token);
        _ = await ReceiveTextMessageAsync(client, cts.Token);

        byte[] binaryFrame = BuildBinaryFrame(1700000000456L, 1280f, 720f);
        await client.SendAsync(binaryFrame.AsMemory(), WebSocketMessageType.Binary, endOfMessage: true, cts.Token);

        FaceTrackingFrame? received = await WaitForFrameAsync(server.Mailbox, TimeSpan.FromSeconds(3));
        Assert.NotNull(received);
        Assert.True(received!.HasLandmarks);
        Assert.True(received.HasLandmarkSigmas);
        Assert.False(received.HasExplicitHeadRotation);
        Assert.Equal(1280f, received.ImageWidth, 3);
        Assert.Equal(720f, received.ImageHeight, 3);
        Assert.Equal(DateTimeOffset.FromUnixTimeMilliseconds(1700000000456L).UtcTicks, received.TimestampUtcTicks);

        byte[] oversized = new byte[WebSocketTrackerServer.MaxWebSocketFrameBytes + 1];
        await client.SendAsync(oversized.AsMemory(), WebSocketMessageType.Binary, endOfMessage: true, cts.Token);

        byte[] receiveBuffer = new byte[1024];
        WebSocketReceiveResult closeResult = await client.ReceiveAsync(new ArraySegment<byte>(receiveBuffer), cts.Token);
        Assert.Equal(WebSocketMessageType.Close, closeResult.MessageType);
        Assert.Equal(WebSocketCloseStatus.MessageTooBig, closeResult.CloseStatus);
    }

    private static byte[] BuildBinaryFrame(long unixMs, float imgW, float imgH)
    {
        byte[] buf = new byte[WebSocketTrackerServer.BinaryFrameBytes];
        buf[0] = (byte)'X';
        buf[1] = (byte)'F';
        buf[2] = (byte)'C';
        buf[3] = (byte)'1';
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(4, 2), WebSocketTrackerServer.ProtocolVersion);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), 729);
        System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(8, 8), unixMs);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(16, 4), imgW);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(20, 4), imgH);

        int sigOff = WebSocketTrackerServer.BinaryHeaderBytes + (729 * 2 * sizeof(float));
        for (int i = 0; i < 729; i++)
        {
            int coordOff = WebSocketTrackerServer.BinaryHeaderBytes + (i * 8);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(coordOff, 4), i + 0.5f);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(coordOff + 4, 4), 200.0f - (i * 0.1f));
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(sigOff + (i * 4), 4), 0.005f + (i * 0.00001f));
        }

        return buf;
    }

    private static async Task<FaceTrackingFrame?> WaitForFrameAsync(FrameMailbox mailbox, TimeSpan timeout)
    {
        using var cts = new CancellationTokenSource(timeout);
        while (!cts.IsCancellationRequested)
        {
            if (mailbox.TryReadLatest(out FaceTrackingFrame? frame) && frame is not null)
            {
                return frame;
            }

            try
            {
                await Task.Delay(10, cts.Token);
            }
            catch (OperationCanceledException)
            {
                break;
            }
        }

        return null;
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc2FullPacket_ParsesFacePoseAndBothHands()
    {
        byte[] packet = BuildBinaryV2Frame(
            unixMs: 1700000001234L,
            flags: WebSocketTrackerServer.BinaryV2FlagHasFace
                | WebSocketTrackerServer.BinaryV2FlagHasPose
                | WebSocketTrackerServer.BinaryV2FlagHasLeftHand
                | WebSocketTrackerServer.BinaryV2FlagHasRightHand,
            imgW: 640f,
            imgH: 480f);

        Assert.Equal(WebSocketTrackerServer.BinaryV2MaxFrameBytes, packet.Length);
        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(packet, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.True(frame!.HasLandmarks);
        Assert.True(frame.HasLandmarkSigmas);
        Assert.True(frame.HasBodyPose);
        Assert.True(frame.HasLeftHand);
        Assert.True(frame.HasRightHand);
        Assert.False(frame.HasExplicitHeadRotation);
        Assert.Equal(640f, frame.ImageWidth, 3);
        Assert.Equal(480f, frame.ImageHeight, 3);
        Assert.Equal(0.25f, frame.BodyPose!.Landmarks[11].Position.X, 4);
        Assert.Equal(0.8f, frame.BodyPose.Landmarks[11].Visibility, 4);
        Assert.Equal(0.05f, frame.LeftHand!.Landmarks[8].X, 4);
        Assert.Equal(-0.07f, frame.RightHand!.Landmarks[4].Z, 4);
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc2PoseAndHandsWithoutFace_Succeeds()
    {
        byte[] packet = BuildBinaryV2Frame(
            unixMs: 1700000002000L,
            flags: WebSocketTrackerServer.BinaryV2FlagHasPose | WebSocketTrackerServer.BinaryV2FlagHasLeftHand,
            imgW: 640f,
            imgH: 480f);

        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(packet, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.False(frame!.HasLandmarks);
        Assert.True(frame.HasBodyPose);
        Assert.True(frame.HasLeftHand);
        Assert.False(frame.HasRightHand);
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc2FaceOnly_Succeeds()
    {
        byte[] packet = BuildBinaryV2Frame(
            unixMs: 1700000003000L,
            flags: WebSocketTrackerServer.BinaryV2FlagHasFace,
            imgW: 1280f,
            imgH: 720f);

        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(packet, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.True(frame!.HasLandmarks);
        Assert.False(frame.HasBodyPose);
        Assert.False(frame.HasLeftHand);
        Assert.False(frame.HasRightHand);
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc2RejectsInvalidFlagsTruncatedAndNonFiniteValues()
    {
        byte[] badFlags = BuildBinaryV2Frame(1L, 0x10, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badFlags, 0L, out _));

        byte[] zeroFlags = BuildBinaryV2Frame(1L, 0x00, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(zeroFlags, 0L, out _));

        byte[] valid = BuildBinaryV2Frame(1L, WebSocketTrackerServer.BinaryV2FlagHasPose, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(valid.AsSpan(0, valid.Length - 4), 0L, out _));

        byte[] nanPose = (byte[])valid.Clone();
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(
            nanPose.AsSpan(WebSocketTrackerServer.BinaryV2HeaderBytes, 4),
            float.NaN);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(nanPose, 0L, out _));

        byte[] badFaceCount = BuildBinaryV2Frame(1L, WebSocketTrackerServer.BinaryV2FlagHasPose, 640f, 480f);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(badFaceCount.AsSpan(24, 2), 729);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badFaceCount, 0L, out _));
    }

    private static byte[] BuildBinaryV2Frame(long unixMs, ushort flags, float imgW, float imgH)
    {
        bool hasFace = (flags & WebSocketTrackerServer.BinaryV2FlagHasFace) != 0;
        bool hasPose = (flags & WebSocketTrackerServer.BinaryV2FlagHasPose) != 0;
        bool hasLeft = (flags & WebSocketTrackerServer.BinaryV2FlagHasLeftHand) != 0;
        bool hasRight = (flags & WebSocketTrackerServer.BinaryV2FlagHasRightHand) != 0;

        int total = WebSocketTrackerServer.BinaryV2HeaderBytes
            + (hasFace ? WebSocketTrackerServer.BinaryV2FaceSectionBytes : 0)
            + (hasPose ? WebSocketTrackerServer.BinaryV2PoseSectionBytes : 0)
            + (hasLeft ? WebSocketTrackerServer.BinaryV2HandSectionBytes : 0)
            + (hasRight ? WebSocketTrackerServer.BinaryV2HandSectionBytes : 0);

        byte[] buf = new byte[total];
        buf[0] = (byte)'X';
        buf[1] = (byte)'F';
        buf[2] = (byte)'C';
        buf[3] = (byte)'2';
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(4, 2), WebSocketTrackerServer.ProtocolVersionV2);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), flags);
        System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(8, 8), unixMs);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(16, 4), imgW);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(20, 4), imgH);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(24, 2), hasFace ? (ushort)729 : (ushort)0);

        int offset = WebSocketTrackerServer.BinaryV2HeaderBytes;
        if (hasFace)
        {
            int sigOff = offset + (729 * 2 * sizeof(float));
            for (int i = 0; i < 729; i++)
            {
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + (i * 8), 4), i + 1f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + (i * 8) + 4, 4), i + 2f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(sigOff + (i * 4), 4), 0.01f);
            }

            offset += WebSocketTrackerServer.BinaryV2FaceSectionBytes;
        }

        if (hasPose)
        {
            for (int i = 0; i < BodyPoseFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 16);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), i == 11 ? 0.25f : 0f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), 0.1f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), -0.05f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 12, 4), 0.8f);
            }

            offset += WebSocketTrackerServer.BinaryV2PoseSectionBytes;
        }

        if (hasLeft)
        {
            for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 12);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), i == 8 ? 0.05f : 0f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), -0.02f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), 0.01f);
            }

            offset += WebSocketTrackerServer.BinaryV2HandSectionBytes;
        }

        if (hasRight)
        {
            for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 12);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), 0.01f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), -0.03f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), i == 4 ? -0.07f : 0f);
            }
        }

        return buf;
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc3FacePoseAndHands_ParsesAllSections()
    {
        long unixMs = 1_760_000_000_000L;
        byte[] packet = BuildBinaryV3Frame(
            unixMs,
            flags: WebSocketTrackerServer.BinaryV3FlagHasFace
                | WebSocketTrackerServer.BinaryV3FlagHasPose
                | WebSocketTrackerServer.BinaryV3FlagHasLeftHand
                | WebSocketTrackerServer.BinaryV3FlagHasRightHand,
            imgW: 640f,
            imgH: 480f);

        Assert.Equal(1280, packet.Length);
        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(packet, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.False(frame!.HasLandmarks);
        Assert.True(frame.HasExplicitHeadRotation);
        Assert.True(frame.HasBodyPose);
        Assert.True(frame.HasLeftHand);
        Assert.True(frame.HasRightHand);
        Assert.Equal(0.65f, frame.Weights[(int)BlendShapeId.JawOpen], 4);
        Assert.Equal(0.45f, frame.Weights[(int)BlendShapeId.MouthSmileLeft], 4);
        Assert.True(frame.HeadRotation.W >= 0f);
        Assert.Equal(0.25f, frame.BodyPose!.Landmarks[11].Position.X, 4);
        Assert.Equal(0.05f, frame.LeftHand!.Landmarks[8].X, 4);
        Assert.Equal(-0.07f, frame.RightHand!.Landmarks[4].Z, 4);
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc3FaceOnly_Is248Bytes()
    {
        byte[] packet = BuildBinaryV3Frame(1_760_000_000_000L, WebSocketTrackerServer.BinaryV3FlagHasFace, 640f, 480f);
        Assert.Equal(248, packet.Length);
        Assert.True(WebSocketTrackerServer.TryParseBinaryFrame(packet, 0L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.True(frame!.HasExplicitHeadRotation);
        Assert.False(frame.HasBodyPose);
        Assert.False(frame.HasLeftHand);
        Assert.False(frame.HasRightHand);
    }

    [Fact]
    public void TryParseBinaryFrame_Xfc3RejectsMalformedPayloads()
    {
        byte[] badFlags = BuildBinaryV3Frame(1L, 0x20, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(badFlags, 0L, out _));

        byte[] zeroFlags = BuildBinaryV3Frame(1L, 0x00, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(zeroFlags, 0L, out _));

        byte[] valid = BuildBinaryV3Frame(1L, WebSocketTrackerServer.BinaryV3FlagHasFace, 640f, 480f);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(valid.AsSpan(0, valid.Length - 4), 0L, out _));

        byte[] nanWeight = (byte[])valid.Clone();
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(
            nanWeight.AsSpan(WebSocketTrackerServer.BinaryV3HeaderBytes, 4),
            float.NaN);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(nanWeight, 0L, out _));

        byte[] zeroQuat = (byte[])valid.Clone();
        int quatOff = WebSocketTrackerServer.BinaryV3HeaderBytes + (BlendShapeNames.Count * 4);
        Array.Clear(zeroQuat, quatOff, 16);
        Assert.False(WebSocketTrackerServer.TryParseBinaryFrame(zeroQuat, 0L, out _));
    }

    private static byte[] BuildBinaryV3Frame(long unixMs, ushort flags, float imgW, float imgH)
    {
        bool hasFace = (flags & WebSocketTrackerServer.BinaryV3FlagHasFace) != 0;
        bool hasEyes = (flags & WebSocketTrackerServer.BinaryV3FlagHasEyes) != 0;
        bool hasPose = (flags & WebSocketTrackerServer.BinaryV3FlagHasPose) != 0;
        bool hasLeft = (flags & WebSocketTrackerServer.BinaryV3FlagHasLeftHand) != 0;
        bool hasRight = (flags & WebSocketTrackerServer.BinaryV3FlagHasRightHand) != 0;

        int total = WebSocketTrackerServer.BinaryV3HeaderBytes
            + (hasFace ? WebSocketTrackerServer.BinaryV3FaceSectionBytes : 0)
            + (hasEyes ? WebSocketTrackerServer.BinaryV3EyesSectionBytes : 0)
            + (hasPose ? WebSocketTrackerServer.BinaryV2PoseSectionBytes : 0)
            + (hasLeft ? WebSocketTrackerServer.BinaryV2HandSectionBytes : 0)
            + (hasRight ? WebSocketTrackerServer.BinaryV2HandSectionBytes : 0);

        byte[] buf = new byte[total];
        buf[0] = (byte)'X';
        buf[1] = (byte)'F';
        buf[2] = (byte)'C';
        buf[3] = (byte)'3';
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(4, 2), WebSocketTrackerServer.ProtocolVersionV3);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), flags);
        System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(8, 8), unixMs);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(16, 4), imgW);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(20, 4), imgH);

        int offset = WebSocketTrackerServer.BinaryV3HeaderBytes;
        if (hasFace)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + ((int)BlendShapeId.JawOpen * 4), 4), 0.65f);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + ((int)BlendShapeId.MouthSmileLeft * 4), 4), 0.45f);
            int quatOff = offset + (BlendShapeNames.Count * 4);
            var q = System.Numerics.Quaternion.CreateFromAxisAngle(System.Numerics.Vector3.UnitY, 0.25f);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(quatOff, 4), q.X);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(quatOff + 4, 4), q.Y);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(quatOff + 8, 4), q.Z);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(quatOff + 12, 4), q.W);
            offset += WebSocketTrackerServer.BinaryV3FaceSectionBytes;
        }

        if (hasEyes)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + 12, 4), 1f);
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(offset + 28, 4), 1f);
            offset += WebSocketTrackerServer.BinaryV3EyesSectionBytes;
        }

        if (hasPose)
        {
            for (int i = 0; i < BodyPoseFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 16);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), i == 11 ? 0.25f : 0f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), 0.1f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), -0.05f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 12, 4), 0.8f);
            }

            offset += WebSocketTrackerServer.BinaryV2PoseSectionBytes;
        }

        if (hasLeft)
        {
            for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 12);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), i == 8 ? 0.05f : 0f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), -0.02f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), 0.01f);
            }

            offset += WebSocketTrackerServer.BinaryV2HandSectionBytes;
        }

        if (hasRight)
        {
            for (int i = 0; i < HandLandmarksFrame.LandmarkCount; i++)
            {
                int off = offset + (i * 12);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off, 4), 0.01f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 4, 4), -0.03f);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(off + 8, 4), i == 4 ? -0.07f : 0f);
            }
        }

        return buf;
    }
}
