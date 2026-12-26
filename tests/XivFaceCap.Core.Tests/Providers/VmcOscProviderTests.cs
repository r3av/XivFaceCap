using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Numerics;
using System.Text;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Providers;
using Xunit;

namespace XivFaceCap.Core.Tests.Providers;

public sealed class VmcOscProviderTests
{
    [Fact]
    public void OscPacketParser_ParsesAllSupportedArgumentTypes()
    {
        byte[] packet = BuildMessage(
            "/test/all",
            ",ifsbTFNI",
            buffer =>
            {
                WriteInt32(buffer, -42);
                WriteFloat32(buffer, 3.5f);
                WritePaddedString(buffer, "hello");
                WriteBlob(buffer, [1, 2, 3, 4, 5]);
            });

        var output = new List<OscMessage>();
        Assert.True(OscPacketParser.TryParsePacket(packet, output));
        OscMessage message = Assert.Single(output);
        Assert.Equal("/test/all", message.Address);
        Assert.Equal(8, message.Arguments.Count);
        Assert.Equal(OscArgumentKind.Int32, message.Arguments[0].Kind);
        Assert.Equal(-42, message.Arguments[0].IntValue);
        Assert.Equal(OscArgumentKind.Float32, message.Arguments[1].Kind);
        Assert.Equal(3.5f, message.Arguments[1].FloatValue, 4);
        Assert.Equal(OscArgumentKind.String, message.Arguments[2].Kind);
        Assert.Equal("hello", message.Arguments[2].StringValue);
        Assert.Equal(OscArgumentKind.Blob, message.Arguments[3].Kind);
        byte[] expectedBlob = [1, 2, 3, 4, 5];
        Assert.Equal(expectedBlob, message.Arguments[3].BlobValue);
        Assert.Equal(OscArgumentKind.True, message.Arguments[4].Kind);
        Assert.Equal(OscArgumentKind.False, message.Arguments[5].Kind);
        Assert.Equal(OscArgumentKind.Nil, message.Arguments[6].Kind);
        Assert.Equal(OscArgumentKind.Impulse, message.Arguments[7].Kind);
    }

    [Fact]
    public void OscPacketParser_ParsesNestedBundles()
    {
        byte[] m1 = BuildBlendValueMessage("jawOpen", 0.25f);
        byte[] m2 = BuildBlendValueMessage("Blink_L", 0.50f);
        byte[] m3 = BuildApplyMessage();
        byte[] innerBundle = BuildBundle(m2, m3);
        byte[] outerBundle = BuildBundle(m1, innerBundle);

        var output = new List<OscMessage>();
        Assert.True(OscPacketParser.TryParsePacket(outerBundle, output));
        Assert.Equal(3, output.Count);
        Assert.Equal("/VMC/Ext/Blend/Val", output[0].Address);
        Assert.Equal("jawOpen", output[0].Arguments[0].StringValue);
        Assert.Equal("Blink_L", output[1].Arguments[0].StringValue);
        Assert.Equal("/VMC/Ext/Blend/Apply", output[2].Address);
    }

    [Fact]
    public void OscPacketParser_RejectsMalformedTruncatedOversizedAndDeepBundles()
    {
        var output = new List<OscMessage>();

        Assert.False(OscPacketParser.TryParsePacket([], output));
        Assert.False(OscPacketParser.TryParsePacket([1, 2, 3], output));
        Assert.False(OscPacketParser.TryParsePacket(new byte[OscPacketParser.MaxPacketBytes + 4], output));
        Assert.False(OscPacketParser.TryParsePacket(BuildMessage("noSlash", ","), output));
        Assert.False(OscPacketParser.TryParsePacket(BuildMessage("/badTag", "f", b => WriteFloat32(b, 1f)), output));
        Assert.False(OscPacketParser.TryParsePacket(BuildMessage("/unknown", ",d"), output));

        byte[] valid = BuildBlendValueMessage("jawOpen", 0.5f);
        Assert.False(OscPacketParser.TryParsePacket(valid.AsSpan(0, valid.Length - 4), output));
        Assert.False(OscPacketParser.TryParsePacket([.. valid, 0, 0, 0, 0], output));

        byte[] negativeBlob = BuildMessage(
            "/blob",
            ",b",
            buffer => WriteInt32(buffer, -1));
        Assert.False(OscPacketParser.TryParsePacket(negativeBlob, output));

        byte[] deep = BuildApplyMessage();
        for (int i = 0; i < OscPacketParser.MaxBundleDepth + 1; i++)
        {
            deep = BuildBundle(deep);
        }

        Assert.False(OscPacketParser.TryParsePacket(deep, output));

        // Rollback check: existing items stay intact and partial bundle items are discarded.
        var existing = new OscMessage("/keep", []);
        output.Add(existing);
        byte[] corruptBundle = BuildBundle(valid, [0x2F, 0x61, 0x00, 0x00, 0x2C, 0x69, 0x00, 0x00]);
        Assert.False(OscPacketParser.TryParsePacket(corruptBundle, output));
        Assert.Same(existing, Assert.Single(output));
    }

    [Fact]
    public async Task ProcessPacket_StagesWeightsEnforcesCaseSensitivityAndPublishesOnApply()
    {
        await using var provider = new VmcOscProvider(port: 0);

        Assert.Equal(0, provider.ProcessPacket(BuildBlendValueMessage("jawOpen", 0.65f), 10L));
        Assert.Equal(0, provider.ProcessPacket(BuildBlendValueMessage("MouthSmileLeft", 1.5f), 11L));
        Assert.Equal(0, provider.ProcessPacket(BuildBlendValueMessage("jawopen", 0.99f), 12L));
        Assert.Equal(0, provider.ProcessPacket(BuildBlendValueMessage("JAWOPEN", 0.99f), 13L));
        Assert.Equal(0, provider.ProcessPacket(BuildBlendValueMessage("jawOpen", float.NaN), 14L));
        Assert.False(provider.Mailbox.TryReadLatest(out _));

        Assert.Equal(1, provider.ProcessPacket(BuildApplyMessage(), 15L));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.Equal(TrackingSourceKind.VmcOsc, frame.Source);
        Assert.Equal(15L, frame.TimestampUtcTicks);
        Assert.Equal(0.65f, frame[BlendShapeId.JawOpen], 4);
        Assert.Equal(1.0f, frame[BlendShapeId.MouthSmileLeft], 4);
    }

    [Fact]
    public async Task ProcessPacket_MapsVrmAliasesAndCombinedBlink()
    {
        await using var provider = new VmcOscProvider(port: 0);

        byte[] bundle1 = BuildBundle(
            BuildBlendValueMessage("Blink_L", 0.2f),
            BuildBlendValueMessage("Blink_R", 0.8f),
            BuildBlendValueMessage("A", 0.7f),
            BuildBlendValueMessage("O", 0.4f),
            BuildBlendValueMessage("U", 0.3f),
            BuildApplyMessage());

        Assert.Equal(1, provider.ProcessPacket(bundle1, 20L));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? first));
        Assert.NotNull(first);
        Assert.Equal(0.2f, first[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.8f, first[BlendShapeId.EyeBlinkRight], 4);
        Assert.Equal(0.7f, first[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.4f, first[BlendShapeId.MouthFunnel], 4);
        Assert.Equal(0.3f, first[BlendShapeId.MouthPucker], 4);

        byte[] bundle2 = BuildBundle(
            BuildBlendValueMessage("Blink", 0.55f),
            BuildBlendValueMessage("aa", 0.9f),
            BuildBlendValueMessage("oh", 0.1f),
            BuildBlendValueMessage("ou", 0.6f),
            BuildApplyMessage());

        Assert.Equal(1, provider.ProcessPacket(bundle2, 21L));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? second));
        Assert.NotNull(second);
        Assert.Equal(0.55f, second[BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.55f, second[BlendShapeId.EyeBlinkRight], 4);
        Assert.Equal(0.9f, second[BlendShapeId.JawOpen], 4);
        Assert.Equal(0.1f, second[BlendShapeId.MouthFunnel], 4);
        Assert.Equal(0.6f, second[BlendShapeId.MouthPucker], 4);
    }

    [Fact]
    public async Task ProcessPacket_TracksHeadAndEyesAndIgnoresBodyBones()
    {
        await using var provider = new VmcOscProvider(port: 0);
        Quaternion head = Quaternion.Normalize(new Quaternion(0.1f, 0.2f, 0.05f, 0.97f));
        Quaternion leftEye = Quaternion.Normalize(new Quaternion(0f, 0.15f, 0f, 0.98f));
        Quaternion rightEye = Quaternion.Normalize(new Quaternion(0f, -0.15f, 0f, 0.98f));

        byte[] bundle = BuildBundle(
            BuildBonePosMessage("Head", head),
            BuildBonePosMessage("Head", new Quaternion(0f, 0f, 0f, 0f)),
            BuildBonePosMessage("LeftEye", leftEye),
            BuildBonePosMessage("RightEye", rightEye),
            BuildBonePosMessage("Hips", new Quaternion(0.5f, 0.5f, 0.5f, 0.5f)),
            BuildBonePosMessage("Spine", new Quaternion(0.5f, -0.5f, 0.5f, 0.5f)),
            BuildApplyMessage());

        Assert.Equal(1, provider.ProcessPacket(bundle, 30L));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.True(MathF.Abs(Quaternion.Dot(head, frame.HeadRotation)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(leftEye, frame.LeftEyeRotation)) > 0.9999f);
        Assert.True(MathF.Abs(Quaternion.Dot(rightEye, frame.RightEyeRotation)) > 0.9999f);
        Assert.Null(frame.Hands);
    }

    [Fact]
    public async Task ProcessPacket_ParsesVmcHandFingerAndArmBonesAndExpiresAfterTwoSeconds()
    {
        await using var provider = new VmcOscProvider(port: 0);
        Quaternion upperArm = Quaternion.Normalize(new Quaternion(0.1f, 0.2f, 0.3f, 0.9f));
        Quaternion lowerArm = Quaternion.Normalize(new Quaternion(-0.1f, 0.3f, 0.05f, 0.94f));
        Quaternion hand = Quaternion.Normalize(new Quaternion(0.05f, -0.1f, 0.15f, 0.98f));
        Quaternion indexProx = Quaternion.Normalize(new Quaternion(0f, 0f, -0.35f, 0.93f));
        Quaternion indexMid = Quaternion.Normalize(new Quaternion(0f, 0f, -0.45f, 0.89f));
        Quaternion indexDist = Quaternion.Normalize(new Quaternion(0f, 0f, -0.25f, 0.96f));
        Quaternion thumbProx = Quaternion.Normalize(new Quaternion(0.15f, 0.05f, 0.1f, 0.98f));

        long t0 = TimeSpan.TicksPerSecond * 10;
        byte[] bundle = BuildBundle(
            BuildBonePosMessage("LeftUpperArm", upperArm),
            BuildBonePosMessage("LeftLowerArm", lowerArm),
            BuildBonePosMessage("LeftHand", hand),
            BuildBonePosMessage("LeftIndexProximal", indexProx),
            BuildBonePosMessage("LeftIndexIntermediate", indexMid),
            BuildBonePosMessage("LeftIndexDistal", indexDist),
            BuildBonePosMessage("RightThumbProximal", thumbProx),
            BuildApplyMessage());

        Assert.Equal(1, provider.ProcessPacket(bundle, t0));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? frame));
        Assert.NotNull(frame);
        Assert.NotNull(frame.Hands);
        Assert.NotNull(frame.Hands.VmcLeftHand);
        Assert.NotNull(frame.Hands.VmcRightHand);
        Assert.True(frame.Hands.VmcLeftHand.HasAnyArmBone);
        Assert.True(frame.Hands.VmcLeftHand.HasAnyFingerBone);
        Assert.True(frame.Hands.VmcRightHand.HasAnyFingerBone);

        Quaternion expectedUpper = XivFaceCap.Core.Processing.HandRigSolver.UnityToFfxiv(upperArm);
        Assert.True(MathF.Abs(Quaternion.Dot(expectedUpper, frame.Hands.VmcLeftHand.UpperArm!.Value)) > 0.9999f);

        // After 2.5s without new hand bone messages, Apply publishes a frame with Hands == null.
        long tExpired = t0 + TimeSpan.FromMilliseconds(2500).Ticks;
        Assert.Equal(1, provider.ProcessPacket(BuildApplyMessage(), tExpired));
        Assert.True(provider.Mailbox.TryReadLatest(out FaceTrackingFrame? expiredFrame));
        Assert.NotNull(expiredFrame);
        Assert.Null(expiredFrame.Hands);
    }

    [Fact]
    public async Task ProcessPacket_RejectsOversizedAndMalformedPayloads()
    {
        await using var provider = new VmcOscProvider(port: 0);
        Assert.Equal(0, provider.ProcessPacket([], 1L));
        Assert.Equal(0, provider.ProcessPacket([0x01, 0x02, 0x03, 0x04], 2L));
        Assert.Equal(0, provider.ProcessPacket(new byte[VmcOscProvider.MaxPacketBytes + 4], 3L));
    }

    [Fact]
    public async Task StartAsync_ReceivesLoopbackOscBundleAndUpdatesStatus()
    {
        await using var provider = new VmcOscProvider(port: 0);
        await provider.StartAsync();
        Assert.True(provider.BoundPort > 0);
        Assert.Equal(TrackingConnectionState.Listening, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        byte[] bundle = BuildBundle(
            BuildBlendValueMessage("JawOpen", 0.55f),
            BuildApplyMessage());

        using var sender = new UdpClient();
        await sender.SendAsync(bundle.AsMemory(), new IPEndPoint(IPAddress.Loopback, provider.BoundPort));

        FaceTrackingFrame? received = await WaitForFrameAsync(provider.Mailbox, TimeSpan.FromSeconds(3));
        Assert.NotNull(received);
        Assert.Equal(TrackingSourceKind.VmcOsc, received.Source);
        Assert.Equal(0.55f, received[BlendShapeId.JawOpen], 4);
        Assert.Equal(TrackingConnectionState.Connected, provider.GetStatus(DateTime.UtcNow.Ticks).State);

        await provider.StopAsync();
        Assert.Equal(0, provider.BoundPort);
        Assert.Equal(TrackingConnectionState.Stopped, provider.GetStatus(DateTime.UtcNow.Ticks).State);
    }

    private static byte[] BuildBlendValueMessage(string name, float value)
    {
        return BuildMessage(
            "/VMC/Ext/Blend/Val",
            ",sf",
            buffer =>
            {
                WritePaddedString(buffer, name);
                WriteFloat32(buffer, value);
            });
    }

    private static byte[] BuildApplyMessage()
    {
        return BuildMessage("/VMC/Ext/Blend/Apply", ",");
    }

    private static byte[] BuildBonePosMessage(string boneName, Quaternion q)
    {
        return BuildMessage(
            "/VMC/Ext/Bone/Pos",
            ",sfffffff",
            buffer =>
            {
                WritePaddedString(buffer, boneName);
                WriteFloat32(buffer, 0f);
                WriteFloat32(buffer, 0f);
                WriteFloat32(buffer, 0f);
                WriteFloat32(buffer, q.X);
                WriteFloat32(buffer, q.Y);
                WriteFloat32(buffer, q.Z);
                WriteFloat32(buffer, q.W);
            });
    }

    private static byte[] BuildBundle(params byte[][] elements)
    {
        var buffer = new List<byte>();
        WritePaddedString(buffer, "#bundle");
        // 8-byte OSC timetag (immediate = 1).
        WriteInt32(buffer, 0);
        WriteInt32(buffer, 1);

        for (int i = 0; i < elements.Length; i++)
        {
            WriteInt32(buffer, elements[i].Length);
            buffer.AddRange(elements[i]);
        }

        return [.. buffer];
    }

    private static byte[] BuildMessage(string address, string typeTags, Action<List<byte>>? writeArgs = null)
    {
        var buffer = new List<byte>();
        WritePaddedString(buffer, address);
        WritePaddedString(buffer, typeTags);
        writeArgs?.Invoke(buffer);
        return [.. buffer];
    }

    private static void WritePaddedString(List<byte> buffer, string value)
    {
        buffer.AddRange(Encoding.UTF8.GetBytes(value));
        buffer.Add(0);
        while ((buffer.Count & 3) != 0)
        {
            buffer.Add(0);
        }
    }

    private static void WriteInt32(List<byte> buffer, int value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(bytes, value);
        for (int i = 0; i < bytes.Length; i++)
        {
            buffer.Add(bytes[i]);
        }
    }

    private static void WriteFloat32(List<byte> buffer, float value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteSingleBigEndian(bytes, value);
        for (int i = 0; i < bytes.Length; i++)
        {
            buffer.Add(bytes[i]);
        }
    }

    private static void WriteBlob(List<byte> buffer, ReadOnlySpan<byte> payload)
    {
        WriteInt32(buffer, payload.Length);
        for (int i = 0; i < payload.Length; i++)
        {
            buffer.Add(payload[i]);
        }

        while ((buffer.Count & 3) != 0)
        {
            buffer.Add(0);
        }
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
}
