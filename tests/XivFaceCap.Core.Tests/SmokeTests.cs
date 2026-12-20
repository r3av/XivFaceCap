using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests;

public sealed class SmokeTests
{
    [Fact]
    public void BlendShapeNames_Has52UniqueCanonicalEntriesAndRoundTrips()
    {
        Assert.Equal(52, BlendShapeNames.Count);
        Assert.Equal(52, BlendShapeNames.CanonicalNames.Count);
        Assert.Equal(52, Enum.GetValues<BlendShapeId>().Length);

        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var id in Enum.GetValues<BlendShapeId>())
        {
            var name = BlendShapeNames.ToCanonicalName(id);
            Assert.True(seen.Add(name), $"Duplicate blendshape name: {name}");
            Assert.True(BlendShapeNames.TryParse(name, out var parsed));
            Assert.Equal(id, parsed);
            Assert.True(BlendShapeNames.TryParseIgnoreCase(name.ToUpperInvariant(), out var parsedIgnoreCase));
            Assert.Equal(id, parsedIgnoreCase);
        }

        Assert.False(BlendShapeNames.TryParse("JawOpen", out _));
        Assert.False(BlendShapeNames.TryParse(null, out _));
        Assert.False(BlendShapeNames.TryParse("nonExistent", out _));
    }

    [Fact]
    public void FaceTrackingFrame_ClampsWeightsAndSanitizesQuaternions()
    {
        var weights = new float[BlendShapeNames.Count];
        weights[(int)BlendShapeId.JawOpen] = 1.75f;
        weights[(int)BlendShapeId.EyeBlinkLeft] = -0.25f;
        weights[(int)BlendShapeId.TongueOut] = float.NaN;
        weights[(int)BlendShapeId.MouthSmileLeft] = float.PositiveInfinity;
        weights[(int)BlendShapeId.MouthSmileRight] = 0.42f;

        var frame = FaceTrackingFrame.Create(
            weights,
            new Quaternion(0f, 2f, 0f, 0f),
            new Quaternion(0f, 0f, 0f, 0f),
            new Quaternion(float.NaN, 0f, 0f, 1f),
            123456L,
            TrackingSourceKind.BrowserWebcam);

        // Mutating caller array must not affect the immutable frame.
        weights[(int)BlendShapeId.MouthSmileRight] = 0.99f;

        Assert.Equal(1.0f, frame[BlendShapeId.JawOpen]);
        Assert.Equal(0.0f, frame[BlendShapeId.EyeBlinkLeft]);
        Assert.Equal(0.0f, frame[BlendShapeId.TongueOut]);
        Assert.Equal(0.0f, frame[BlendShapeId.MouthSmileLeft]);
        Assert.Equal(0.42f, frame[BlendShapeId.MouthSmileRight]);
        Assert.Equal(1.0f, frame.HeadRotation.Length(), 4);
        Assert.Equal(Quaternion.Identity, frame.LeftEyeRotation);
        Assert.Equal(Quaternion.Identity, frame.RightEyeRotation);
        Assert.Equal(123456L, frame.TimestampUtcTicks);
        Assert.Equal(TrackingSourceKind.BrowserWebcam, frame.Source);
    }

    [Fact]
    public void FrameMailbox_OverwritesLatestWithoutQueueingAndTracksStats()
    {
        var mailbox = new FrameMailbox();
        Assert.False(mailbox.TryReadLatest(out var empty));
        Assert.Null(empty);
        Assert.Same(FaceTrackingFrame.Neutral, mailbox.ReadLatestOrNeutral());

        var w1 = new float[BlendShapeNames.Count];
        w1[(int)BlendShapeId.JawOpen] = 0.2f;
        var f1 = FaceTrackingFrame.Create(
            w1,
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            TimeSpan.TicksPerSecond,
            TrackingSourceKind.IFacialMocap);

        var w2 = new float[BlendShapeNames.Count];
        w2[(int)BlendShapeId.JawOpen] = 0.8f;
        var f2 = FaceTrackingFrame.Create(
            w2,
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            TimeSpan.TicksPerSecond + (TimeSpan.TicksPerSecond / 60),
            TrackingSourceKind.IFacialMocap);

        mailbox.Publish(f1);
        mailbox.Publish(f2);

        Assert.Equal(2, mailbox.TotalReceivedCount);
        Assert.Equal(1, mailbox.OverwrittenCount);
        Assert.True(mailbox.EstimatedFps > 50.0 && mailbox.EstimatedFps < 70.0);

        Assert.True(mailbox.TryReadLatest(out var read1));
        Assert.Same(f2, read1);

        // Subsequent reads keep returning latest frame without dropping it.
        Assert.True(mailbox.TryReadLatest(out var read2));
        Assert.Same(f2, read2);

        var w3 = new float[BlendShapeNames.Count];
        w3[(int)BlendShapeId.JawOpen] = 0.5f;
        var f3 = FaceTrackingFrame.Create(
            w3,
            Quaternion.Identity,
            Quaternion.Identity,
            Quaternion.Identity,
            f2.TimestampUtcTicks + (TimeSpan.TicksPerSecond / 60),
            TrackingSourceKind.IFacialMocap);

        mailbox.Publish(f3);
        Assert.Equal(3, mailbox.TotalReceivedCount);
        Assert.Equal(1, mailbox.OverwrittenCount);
        Assert.Equal(0.5f, mailbox.ReadLatestOrNeutral()[BlendShapeId.JawOpen]);

        mailbox.Reset();
        Assert.False(mailbox.TryReadLatest(out _));
        Assert.Equal(0, mailbox.TotalReceivedCount);
        Assert.Equal(0, mailbox.OverwrittenCount);
        Assert.Equal(0, mailbox.LastPacketUtcTicks);
        Assert.Equal(0.0, mailbox.EstimatedFps);
    }

    [Fact]
    public void MacroSettings_ClampBoundsAndHandleNonFiniteValues()
    {
        var raw = new MacroSettings(
            MouthOpenThreshold: 99f,
            EyeBlinkOffset: -5f,
            SmileBrowSensitivity: float.NaN,
            Smoothing: -0.2f,
            HeadBodyFollow: float.PositiveInfinity,
            BlinkLinkMode: (BlinkLinkMode)999,
            BlinkLinkYawDegrees: 180f,
            TrackingLostMode: (TrackingLostMode)999,
            TrackingLostTimeoutMs: 1,
            FadeToNeutralSeconds: 0f,
            NeutralDeadzone: 1f);

        var clamped = raw.Clamp();

        Assert.Equal(0.5f, clamped.MouthOpenThreshold);
        Assert.Equal(-0.5f, clamped.EyeBlinkOffset);
        Assert.Equal(MacroSettings.Default.SmileBrowSensitivity, clamped.SmileBrowSensitivity);
        Assert.Equal(0.0f, clamped.Smoothing);
        Assert.Equal(MacroSettings.Default.HeadBodyFollow, clamped.HeadBodyFollow);
        Assert.Equal(MacroSettings.Default.BlinkLinkMode, clamped.BlinkLinkMode);
        Assert.Equal(90.0f, clamped.BlinkLinkYawDegrees);
        Assert.Equal(MacroSettings.Default.TrackingLostMode, clamped.TrackingLostMode);
        Assert.Equal(100, clamped.TrackingLostTimeoutMs);
        Assert.Equal(0.05f, clamped.FadeToNeutralSeconds);
        Assert.Equal(0.25f, clamped.NeutralDeadzone);
    }

    [Fact]
    public void RigPoseProfile_UsesSchemaVersion1()
    {
        var profile = new RigPoseProfile();
        Assert.Equal(1, RigPoseProfile.CurrentSchemaVersion);
        Assert.Equal(1, profile.SchemaVersion);
        Assert.Equal(1.0f, profile.ReferenceHeadScale);
        Assert.NotNull(profile.Entries);
    }
}
