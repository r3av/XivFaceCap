using System.Net;
using System.Net.Sockets;
using System.Numerics;
using System.Text;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Providers;
using Xunit;

namespace XivFaceCap.Core.Tests.Providers;

public sealed class IFacialMocapProviderTests
{
    private const float DegreesToRadians = MathF.PI / 180f;

    [Fact]
    public void TryParseV2Packet_ParsesNegativeValuesAliasesAndPoseSegments()
    {
        const string packet =
            "jawOpen&-12.5|mouthSmile_L&45.2|eyeBlink_R&80|browInnerUp&125|" +
            "=head#10,-20,5,0.1,-0.2,0.3|leftEye#1,2,3|rightEye#-4,5,6";
        long timestamp = 1_234_567_890L;

        Assert.True(IFacialMocapProvider.TryParseV2Packet(packet, timestamp, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.IFacialMocap, frame.Source);
        Assert.Equal(timestamp, frame.TimestampUtcTicks);
        Assert.Equal(0f, frame[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.452f, frame[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(0.80f, frame[BlendShapeId.EyeBlinkRight], 4);
        Assert.Equal(1.0f, frame[BlendShapeId.BrowInnerUp], 4);

        AssertQuaternionClose(
            Quaternion.CreateFromYawPitchRoll(-20f * DegreesToRadians, 10f * DegreesToRadians, 5f * DegreesToRadians),
            frame.HeadRotation);
        AssertQuaternionClose(
            Quaternion.CreateFromYawPitchRoll(2f * DegreesToRadians, 1f * DegreesToRadians, 3f * DegreesToRadians),
            frame.LeftEyeRotation);
        AssertQuaternionClose(
            Quaternion.CreateFromYawPitchRoll(5f * DegreesToRadians, -4f * DegreesToRadians, 6f * DegreesToRadians),
            frame.RightEyeRotation);
    }

    [Fact]
    public void TryParseV2Packet_SupportsLowercaseSuffixesHeadWithoutEqualsAndByteOverload()
    {
        byte[] payload = Encoding.UTF8.GetBytes("eyeBlink_l&50|mouthFrown_r&25|head#0,15,0\r\n\0");

        Assert.True(IFacialMocapProvider.TryParseV2Packet(payload, 42L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(0.50f, frame[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.25f, frame[BlendShapeId.MouthFrownRight], 4);
        AssertQuaternionClose(
            Quaternion.CreateFromYawPitchRoll(15f * DegreesToRadians, 0f, 0f),
            frame.HeadRotation);
    }

    [Fact]
    public void TryParseV2Packet_NegativeOnlyBlendShapeProducesClampedFrame()
    {
        Assert.True(IFacialMocapProvider.TryParseV2Packet("jawOpen&-2.5", 99L, out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(0f, frame[BlendShapeId.JawOpen]);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("unknownShape&50")]
    [InlineData("jawOpen&NaN")]
    [InlineData("jawOpen&Infinity")]
    [InlineData("jawOpen-50")]
    [InlineData("=head#1,2")]
    [InlineData("leftEye#1,NaN,3")]
    public void TryParseV2Packet_RejectsInvalidOrUnrecognizedPackets(string? packet)
    {
        Assert.False(IFacialMocapProvider.TryParseV2Packet(packet, 100L, out FaceTrackingFrame? frame));
        Assert.Null(frame);
    }

    [Fact]
    public void TryParseV2Packet_RejectsOversizedPayloads()
    {
        string oversizedString = "jawOpen&50|" + new string('x', IFacialMocapProvider.MaxPacketBytes);
        byte[] oversizedBytes = new byte[IFacialMocapProvider.MaxPacketBytes + 1];

        Assert.False(IFacialMocapProvider.TryParseV2Packet(oversizedString, 100L, out FaceTrackingFrame? stringFrame));
        Assert.Null(stringFrame);
        Assert.False(IFacialMocapProvider.TryParseV2Packet(oversizedBytes, 100L, out FaceTrackingFrame? byteFrame));
        Assert.Null(byteFrame);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(65536)]
    public void Constructor_InvalidPort_Throws(int port)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new IFacialMocapProvider(port: port));
    }

    [Fact]
    public async Task StartAsync_ReceivesLoopbackUdpPacketAndUpdatesStatus()
    {
        await using var provider = new IFacialMocapProvider(port: 0);
        Assert.Equal(TrackingConnectionState.Stopped, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        await provider.StartAsync();
        Assert.True(provider.BoundPort > 0);
        Assert.Equal(TrackingConnectionState.Listening, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        using var sender = new UdpClient();
        byte[] packet = Encoding.UTF8.GetBytes("jawOpen&72.5|mouthSmile_L&40|=head#5,10,-3,0,0,0");
        await sender.SendAsync(packet.AsMemory(), new IPEndPoint(IPAddress.Loopback, provider.BoundPort));

        FaceTrackingFrame? received = await WaitForFrameAsync(provider.Mailbox, TimeSpan.FromSeconds(3));
        Assert.NotNull(received);
        Assert.Equal(TrackingSourceKind.IFacialMocap, received.Source);
        Assert.Equal(0.725f, received[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.40f, received[BlendShapeId.MouthSmileLeft], 4);
        Assert.Equal(TrackingConnectionState.Connected, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        await provider.StopAsync();
        Assert.Equal(0, provider.BoundPort);
        Assert.Equal(TrackingConnectionState.Stopped, provider.GetStatus(DateTime.UtcNow.Ticks).State);
    }

    [Fact]
    public async Task StartAsync_PortAlreadyInUse_ReportsFaultedState()
    {
        using var blocker = new UdpClient(new IPEndPoint(IPAddress.Any, 0));
        int blockedPort = ((IPEndPoint)blocker.Client.LocalEndPoint!).Port;

        await using var provider = new IFacialMocapProvider(port: blockedPort);
        await provider.StartAsync();

        TrackingConnectionStatus status = provider.GetStatus(DateTime.UtcNow.Ticks);
        Assert.Equal(TrackingConnectionState.Faulted, status.State);
        Assert.Equal(0, provider.BoundPort);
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

    private static void AssertQuaternionClose(Quaternion expected, Quaternion actual)
    {
        Quaternion e = Quaternion.Normalize(expected);
        Quaternion a = Quaternion.Normalize(actual);
        Assert.True(MathF.Abs(Quaternion.Dot(e, a)) > 0.9999f, $"Expected {e}, got {a}.");
    }
}
