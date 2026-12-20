using System.Numerics;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Processing;
using Xunit;

namespace XivFaceCap.Core.Tests.Processing;

public sealed class EyeBlinkLinkerTests
{
    [Theory]
    [InlineData(0f)]
    [InlineData(30f)]
    [InlineData(-45f)]
    [InlineData(85f)]
    public void ExtractYawDegrees_MatchesYawRotation(float expectedDegrees)
    {
        Quaternion q = Quaternion.CreateFromAxisAngle(Vector3.UnitY, expectedDegrees * (MathF.PI / 180f));
        float actualDegrees = EyeBlinkLinker.ExtractYawDegrees(q);
        Assert.Equal(expectedDegrees, actualDegrees, 3);
    }

    [Fact]
    public void ExtractYawDegrees_HandlesInvalidQuaternionSafely()
    {
        Assert.Equal(0f, EyeBlinkLinker.ExtractYawDegrees(new Quaternion(0f, 0f, 0f, 0f)));
        Assert.Equal(0f, EyeBlinkLinker.ExtractYawDegrees(new Quaternion(float.NaN, 0f, 0f, 1f)));
    }

    [Fact]
    public void Apply_AutoMode_LinksOnlyBeyondYawThreshold()
    {
        float[] within = new float[BlendShapeNames.Count];
        within[(int)BlendShapeId.EyeBlinkLeft] = 0.8f;
        within[(int)BlendShapeId.EyeBlinkRight] = 0.1f;

        Quaternion smallYaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 15f * (MathF.PI / 180f));
        bool linkedSmall = EyeBlinkLinker.Apply(within, smallYaw, BlinkLinkMode.Auto, 20f, out float yawSmall);

        Assert.False(linkedSmall);
        Assert.Equal(15f, yawSmall, 2);
        Assert.Equal(0.8f, within[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.1f, within[(int)BlendShapeId.EyeBlinkRight], 4);

        float[] beyond = new float[BlendShapeNames.Count];
        beyond[(int)BlendShapeId.EyeBlinkLeft] = 0.2f;
        beyond[(int)BlendShapeId.EyeBlinkRight] = 0.9f;

        Quaternion largeYaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, -30f * (MathF.PI / 180f));
        bool linkedLarge = EyeBlinkLinker.Apply(beyond, largeYaw, BlinkLinkMode.Auto, 20f, out float yawLarge);

        Assert.True(linkedLarge);
        Assert.Equal(-30f, yawLarge, 2);
        Assert.Equal(0.9f, beyond[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.9f, beyond[(int)BlendShapeId.EyeBlinkRight], 4);
    }

    [Fact]
    public void Apply_AlwaysAndOffModes_RespectModeRegardlessOfYaw()
    {
        float[] alwaysWeights = new float[BlendShapeNames.Count];
        alwaysWeights[(int)BlendShapeId.EyeBlinkLeft] = 0.75f;
        alwaysWeights[(int)BlendShapeId.EyeBlinkRight] = 0.15f;

        Assert.True(EyeBlinkLinker.Apply(alwaysWeights, Quaternion.Identity, BlinkLinkMode.Always, 20f, out _));
        Assert.Equal(0.75f, alwaysWeights[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.75f, alwaysWeights[(int)BlendShapeId.EyeBlinkRight], 4);

        float[] offWeights = new float[BlendShapeNames.Count];
        offWeights[(int)BlendShapeId.EyeBlinkLeft] = 0.75f;
        offWeights[(int)BlendShapeId.EyeBlinkRight] = 0.15f;

        Quaternion largeYaw = Quaternion.CreateFromAxisAngle(Vector3.UnitY, 60f * (MathF.PI / 180f));
        Assert.False(EyeBlinkLinker.Apply(offWeights, largeYaw, BlinkLinkMode.Off, 20f, out _));
        Assert.Equal(0.75f, offWeights[(int)BlendShapeId.EyeBlinkLeft], 4);
        Assert.Equal(0.15f, offWeights[(int)BlendShapeId.EyeBlinkRight], 4);
    }
}
