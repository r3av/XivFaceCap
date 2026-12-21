using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Providers;
using Xunit;

namespace XivFaceCap.Core.Tests.Providers;

public sealed class VTubeStudioIosProviderTests
{
    [Fact]
    public void BuildDataRequestPayload_MatchesOfficialSchema()
    {
        string json = VTubeStudioIosProvider.BuildDataRequestPayload("XivFaceCap", 5.0f, 11125);
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;

        Assert.Equal("iOSTrackingDataRequest", root.GetProperty("messageType").GetString());
        Assert.Equal(5.0f, root.GetProperty("time").GetSingle(), 3);
        Assert.Equal("XivFaceCap", root.GetProperty("sentBy").GetString());
        Assert.Equal(11125, root.GetProperty("ports")[0].GetInt32());
    }

    [Theory]
    [InlineData(0f, 0f)]
    [InlineData(358.5f, -1.5f)]
    [InlineData(360f, 0f)]
    [InlineData(270f, -90f)]
    [InlineData(-270f, 90f)]
    [InlineData(45f, 45f)]
    [InlineData(-30f, -30f)]
    [InlineData(float.NaN, 0f)]
    [InlineData(float.PositiveInfinity, 0f)]
    public void WrapSignedDegrees_WrapsIntoSignedRange(float input, float expected)
    {
        Assert.Equal(expected, VTubeStudioIosProvider.WrapSignedDegrees(input), 4);
    }

    [Fact]
    public void TryParseTrackingPacket_ParsesBlendShapesWrapAnglesAndAxisConvention()
    {
        // Rotation.x = yaw (350 => -10 => canonical +10° yaw left)
        // Rotation.y = pitch (15 => canonical +15° pitch chin down)
        // Rotation.z = roll (-20 => canonical +20° roll right)
        const string packet = """
            {
              "Timestamp": 1724000000123,
              "Hotkey": -1,
              "FaceFound": true,
              "Rotation": {"x": 350.0, "y": 15.0, "z": -20.0},
              "Position": {"x": 0.01, "y": -0.02, "z": 0.4},
              "EyeLeft": {"x": 0.0, "y": 0.0, "z": 0.0},
              "EyeRight": {"x": 0.0, "y": 0.0, "z": 0.0},
              "BlendShapes": [
                {"k": "EyeBlinkLeft", "v": 0.75},
                {"k": "JawOpen", "v": 1.35},
                {"k": "MouthSmileRight", "v": -0.2},
                {"k": "EyeLookOutLeft", "v": 0.8},
                {"k": "UnknownFutureShape", "v": 0.5}
              ]
            }
            """;

        bool parsed = VTubeStudioIosProvider.TryParseTrackingPacket(packet, 123456L, out FaceTrackingFrame? frame, out bool faceFound);

        Assert.True(parsed);
        Assert.True(faceFound);
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.VTubeStudioIos, frame!.Source);
        Assert.Equal(123456L, frame.TimestampUtcTicks);
        Assert.Equal(0.75f, frame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(1.0f, frame[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.0f, frame[BlendShapeId.MouthSmileRight], 4);

        (float pitch, float yaw, float roll) = TrackingPipeline.ExtractPitchYawRollDegrees(frame.HeadRotation);
        Assert.Equal(15f, pitch, 2);
        Assert.Equal(10f, yaw, 2);
        Assert.Equal(20f, roll, 2);

        // Zero EyeLeft vector falls back to EyeLook* blendshapes (EyeLookOutLeft = 0.8 => +20° yaw).
        (_, float eyeLeftYaw, _) = TrackingPipeline.ExtractPitchYawRollDegrees(frame.LeftEyeRotation);
        Assert.Equal(20f, eyeLeftYaw, 2);
    }

    [Fact]
    public void TryParseTrackingPacket_FaceNotFoundOrMalformed_ReturnsFalse()
    {
        const string noFace = """{"FaceFound": false, "BlendShapes": [{"k": "JawOpen", "v": 0.9}]}""";
        Assert.False(VTubeStudioIosProvider.TryParseTrackingPacket(noFace, 1L, out FaceTrackingFrame? f1, out bool found1));
        Assert.False(found1);
        Assert.Null(f1);

        Assert.False(VTubeStudioIosProvider.TryParseTrackingPacket("{not valid json", 1L, out FaceTrackingFrame? f2, out bool found2));
        Assert.False(found2);
        Assert.Null(f2);

        Assert.False(VTubeStudioIosProvider.TryParseTrackingPacket(string.Empty, 1L, out _, out _));
        Assert.False(VTubeStudioIosProvider.TryParseTrackingPacket("[]", 1L, out _, out _));
    }

    [Fact]
    public async Task StartAsync_SendsKeepaliveAndPublishesIncomingUdpPacket()
    {
        using var mockPhone = new UdpClient(new IPEndPoint(IPAddress.Loopback, 0));
        int mockPhonePort = ((IPEndPoint)mockPhone.Client.LocalEndPoint!).Port;

        await using var provider = new VTubeStudioIosProvider("127.0.0.1", listenPort: 0, phonePort: mockPhonePort);
        await provider.StartAsync();
        Assert.True(provider.BoundPort > 0);

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        UdpReceiveResult requestPacket = await mockPhone.ReceiveAsync(cts.Token);
        string requestJson = Encoding.UTF8.GetString(requestPacket.Buffer);
        using (JsonDocument doc = JsonDocument.Parse(requestJson))
        {
            Assert.Equal("iOSTrackingDataRequest", doc.RootElement.GetProperty("messageType").GetString());
            Assert.Equal(provider.BoundPort, doc.RootElement.GetProperty("ports")[0].GetInt32());
        }

        byte[] trackingBytes = Encoding.UTF8.GetBytes("""
            {"FaceFound":true,"Rotation":{"x":0,"y":10,"z":0},"BlendShapes":[{"k":"JawOpen","v":0.6}]}
            """);
        await mockPhone.SendAsync(trackingBytes, new IPEndPoint(IPAddress.Loopback, provider.BoundPort), cts.Token);

        FaceTrackingFrame? received = null;
        while (!cts.IsCancellationRequested)
        {
            if (provider.Mailbox.TryReadLatest(out received) && received is not null)
            {
                break;
            }

            await Task.Delay(15, cts.Token);
        }

        Assert.NotNull(received);
        Assert.Equal(0.6f, received![BlendShapeId.JawOpen], 4);
        Assert.Equal(TrackingConnectionState.Connected, provider.GetStatus(DateTime.UtcNow.Ticks).State);
    }
}
