using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Providers;
using Xunit;

namespace XivFaceCap.Core.Tests.Providers;

public sealed class VTubeStudioDesktopProviderTests
{
    [Fact]
    public void TryParseInputParameterListResponse_MapsDefaultsAndCustomArkItParameters()
    {
        const string response = """
            {
              "apiName": "VTubeStudioPublicAPI",
              "apiVersion": "1.0",
              "requestID": "xfc_1",
              "messageType": "InputParameterListResponse",
              "data": {
                "modelLoaded": true,
                "defaultParameters": [
                  {"name": "FaceAngleX", "value": -12.0, "min": -30, "max": 30, "defaultValue": 0},
                  {"name": "FaceAngleY", "value": -8.0, "min": -30, "max": 30, "defaultValue": 0},
                  {"name": "FaceAngleZ", "value": -15.0, "min": -30, "max": 30, "defaultValue": 0},
                  {"name": "MouthOpen", "value": 0.7, "min": 0, "max": 1, "defaultValue": 0},
                  {"name": "MouthSmile", "value": 0.9, "min": 0, "max": 1, "defaultValue": 0.5},
                  {"name": "MouthX", "value": -0.5, "min": -1, "max": 1, "defaultValue": 0},
                  {"name": "EyeOpenLeft", "value": 0.2, "min": 0, "max": 1, "defaultValue": 1},
                  {"name": "EyeOpenRight", "value": 1.3, "min": 0, "max": 1, "defaultValue": 1},
                  {"name": "EyeLeftX", "value": -0.5, "min": -1, "max": 1, "defaultValue": 0},
                  {"name": "EyeLeftY", "value": -1.0, "min": -1, "max": 1, "defaultValue": 0},
                  {"name": "BrowLeftY", "value": 0.8, "min": 0, "max": 1, "defaultValue": 0.5},
                  {"name": "BrowRightY", "value": 0.2, "min": 0, "max": 1, "defaultValue": 0.5},
                  {"name": "CheekPuff", "value": 0.4, "min": 0, "max": 1, "defaultValue": 0},
                  {"name": "TongueOut", "value": 0.55, "min": 0, "max": 1, "defaultValue": 0}
                ],
                "customParameters": [
                  {"name": "cheekSquintLeft", "value": 0.65, "min": 0, "max": 1, "defaultValue": 0},
                  {"name": "UnrelatedPluginParam", "value": 1.0, "min": 0, "max": 1, "defaultValue": 0}
                ]
              }
            }
            """;

        bool ok = VTubeStudioDesktopProvider.TryParseInputParameterListResponse(response, 9999L, out FaceTrackingFrame? frame);

        Assert.True(ok);
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.VTubeStudioDesktop, frame!.Source);
        Assert.Equal(0.7f, frame[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.8f, frame[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(0.8f, frame[BlendShapeId.MouthSmileRight], 4);
        Assert.Equal(0.5f, frame[BlendShapeId.MouthLeft], 4);
        Assert.Equal(0.0f, frame[BlendShapeId.MouthRight], 4);
        Assert.Equal(0.8f, frame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.0f, frame[BlendShapeId.EyeBlinkRight], 4);
        Assert.Equal(0.3f, frame[BlendShapeId.EyeWideRight], 4);
        Assert.Equal(0.6f, frame[BlendShapeId.BrowOuterUpLeft], 4);
        Assert.Equal(0.6f, frame[BlendShapeId.BrowDownRight], 4);
        Assert.Equal(0.3f, frame[BlendShapeId.BrowInnerUp], 4);
        Assert.Equal(0.4f, frame[BlendShapeId.CheekPuff], 4);
        Assert.Equal(0.55f, frame[BlendShapeId.TongueOut], 4);
        Assert.Equal(0.65f, frame[BlendShapeId.CheekSquintLeft], 4);

        (float pitch, float yaw, float roll) = TrackingPipeline.ExtractPitchYawRollDegrees(frame.HeadRotation);
        Assert.Equal(8f, pitch, 2);
        Assert.Equal(12f, yaw, 2);
        Assert.Equal(15f, roll, 2);

        (float eyeLPitch, float eyeLYaw, _) = TrackingPipeline.ExtractPitchYawRollDegrees(frame.LeftEyeRotation);
        Assert.Equal(15f, eyeLPitch, 2);
        Assert.Equal(10f, eyeLYaw, 2);
    }

    [Fact]
    public void TryParseInputParameterListResponse_RejectsMalformedOrWrongMessageType()
    {
        Assert.False(VTubeStudioDesktopProvider.TryParseInputParameterListResponse("{}", 1L, out _));
        Assert.False(VTubeStudioDesktopProvider.TryParseInputParameterListResponse("""{"messageType":"AuthenticationResponse","data":{}}""", 1L, out _));
        Assert.False(VTubeStudioDesktopProvider.TryParseInputParameterListResponse("""{"messageType":"InputParameterListResponse","data":{"defaultParameters":[]}}""", 1L, out _));
        Assert.False(VTubeStudioDesktopProvider.TryParseInputParameterListResponse("not-json", 1L, out _));
    }

    [Fact]
    public async Task StartAsync_PerformsTokenAuthPersistsTokenAndPollsParameters()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        string? issuedToken = null;
        var tokenIssuedTcs = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

        Task serverTask = Task.Run(async () =>
        {
            using TcpClient tcp = await listener.AcceptTcpClientAsync(cts.Token);
            using NetworkStream stream = tcp.GetStream();
            await PerformWebSocketHandshakeAsync(stream, cts.Token);

            using WebSocket ws = WebSocket.CreateFromStream(stream, isServer: true, subProtocol: null, TimeSpan.FromSeconds(10));

            string req1 = await ReceiveTextAsync(ws, cts.Token);
            Assert.Contains("AuthenticationTokenRequest", req1, StringComparison.Ordinal);
            await SendTextAsync(ws, """
                {"apiName":"VTubeStudioPublicAPI","apiVersion":"1.0","requestID":"xfc_1","messageType":"AuthenticationTokenResponse","data":{"authenticationToken":"tok-abc-123"}}
                """, cts.Token);

            string req2 = await ReceiveTextAsync(ws, cts.Token);
            Assert.Contains("AuthenticationRequest", req2, StringComparison.Ordinal);
            Assert.Contains("tok-abc-123", req2, StringComparison.Ordinal);
            await SendTextAsync(ws, """
                {"apiName":"VTubeStudioPublicAPI","apiVersion":"1.0","requestID":"xfc_2","messageType":"AuthenticationResponse","data":{"authenticated":true,"reason":"ok"}}
                """, cts.Token);

            string req3 = await ReceiveTextAsync(ws, cts.Token);
            Assert.Contains("InputParameterListRequest", req3, StringComparison.Ordinal);
            await SendTextAsync(ws, """
                {"apiName":"VTubeStudioPublicAPI","apiVersion":"1.0","requestID":"xfc_3","messageType":"InputParameterListResponse","data":{"defaultParameters":[{"name":"MouthOpen","value":0.85,"min":0,"max":1,"defaultValue":0},{"name":"FaceAngleY","value":-10,"min":-30,"max":30,"defaultValue":0}]}}
                """, cts.Token);
        }, cts.Token);

        await using var provider = new VTubeStudioDesktopProvider(
            "127.0.0.1",
            port,
            savedAuthToken: null,
            onAuthTokenIssued: token =>
            {
                issuedToken = token;
                tokenIssuedTcs.TrySetResult(token);
            },
            pollIntervalMs: 33);

        await provider.StartAsync(cts.Token);

        string savedToken = await tokenIssuedTcs.Task.WaitAsync(cts.Token);
        Assert.Equal("tok-abc-123", savedToken);
        Assert.Equal("tok-abc-123", issuedToken);

        FaceTrackingFrame? frame = null;
        while (!cts.IsCancellationRequested)
        {
            if (provider.Mailbox.TryReadLatest(out frame) && frame is not null)
            {
                break;
            }

            await Task.Delay(15, cts.Token);
        }

        Assert.NotNull(frame);
        Assert.Equal(0.85f, frame![BlendShapeId.JawOpen], 4);
        Assert.Equal(TrackingConnectionState.Connected, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        await provider.StopAsync(cts.Token);
        await serverTask.WaitAsync(cts.Token);
    }

    private static async Task PerformWebSocketHandshakeAsync(NetworkStream stream, CancellationToken ct)
    {
        var buffer = new byte[4096];
        int total = 0;
        string headerText = string.Empty;

        while (total < buffer.Length)
        {
            int read = await stream.ReadAsync(buffer.AsMemory(total), ct);
            if (read == 0)
            {
                throw new EndOfStreamException();
            }

            total += read;
            headerText = Encoding.ASCII.GetString(buffer, 0, total);
            if (headerText.Contains("\r\n\r\n", StringComparison.Ordinal))
            {
                break;
            }
        }

        string? key = null;
        foreach (string line in headerText.Split("\r\n", StringSplitOptions.RemoveEmptyEntries))
        {
            if (line.StartsWith("Sec-WebSocket-Key:", StringComparison.OrdinalIgnoreCase))
            {
                key = line["Sec-WebSocket-Key:".Length..].Trim();
                break;
            }
        }

        Assert.False(string.IsNullOrEmpty(key));
        string accept = Convert.ToBase64String(
            SHA1.HashData(Encoding.ASCII.GetBytes(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")));
        byte[] response = Encoding.ASCII.GetBytes(
            "HTTP/1.1 101 Switching Protocols\r\n" +
            "Upgrade: websocket\r\n" +
            "Connection: Upgrade\r\n" +
            $"Sec-WebSocket-Accept: {accept}\r\n\r\n");
        await stream.WriteAsync(response, ct);
        await stream.FlushAsync(ct);
    }

    private static async Task<string> ReceiveTextAsync(WebSocket ws, CancellationToken ct)
    {
        var buf = new byte[8192];
        using var ms = new MemoryStream();
        while (true)
        {
            WebSocketReceiveResult result = await ws.ReceiveAsync(buf, ct);
            ms.Write(buf, 0, result.Count);
            if (result.EndOfMessage)
            {
                return Encoding.UTF8.GetString(ms.ToArray());
            }
        }
    }

    private static Task SendTextAsync(WebSocket ws, string json, CancellationToken ct)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        return ws.SendAsync(bytes, WebSocketMessageType.Text, endOfMessage: true, ct);
    }
}
