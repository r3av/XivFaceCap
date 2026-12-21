using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;
using Xunit;

namespace XivFaceCap.Core.Tests.Model;

public sealed class DawntrailFacialBonesTests
{
    [Theory]
    [InlineData("j_f_ago", true)]
    [InlineData("j_f_dago", true)]
    [InlineData("j_f_mabup_01_l", true)]
    [InlineData("j_f_mabdn_02out_r", true)]
    [InlineData("j_f_ulip_01_l", true)]
    [InlineData("j_f_dmlip_02_r", true)]
    [InlineData("j_f_mayu_l", true)]
    [InlineData("j_f_hoho_r", true)]
    [InlineData("J_F_Bero_01", true)]
    [InlineData("j_f_face", false)]
    [InlineData("j_f_eye_l", false)]
    [InlineData("j_f_eye_r", false)]
    [InlineData("j_f_noanim_ago", false)]
    [InlineData("j_f_noanim_eyesize_l", false)]
    [InlineData("j_f_eyeprm_01_l", false)]
    [InlineData("J_F_eyeprm_02_r", false)]
    [InlineData("j_f_irisprm_l", false)]
    [InlineData("j_f_eyepuru_l", false)]
    [InlineData("j_kao", false)]
    [InlineData("j_kubi", false)]
    [InlineData("j_ago", false)]
    [InlineData("j_mimi_l", false)]
    [InlineData("n_hara", false)]
    [InlineData("", false)]
    [InlineData(null, false)]
    public void IsGenuineExpressionBone_FiltersCorrectly(string? boneName, bool expected)
    {
        Assert.Equal(expected, DawntrailFacialBones.IsGenuineExpressionBone(boneName));
    }

    [Fact]
    public void ProfileHelpers_DetectNonFacialLegacyBonesAndCountGenuineEntries()
    {
        var legacyProfile = new RigPoseProfile
        {
            Id = "legacy",
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] =
                [
                    new BoneDeltaEntry { BoneName = "j_f_ago" },
                    new BoneDeltaEntry { BoneName = "j_kao" },
                    new BoneDeltaEntry { BoneName = "j_kubi" },
                ],
                ["eyeBlinkLeft"] =
                [
                    new BoneDeltaEntry { BoneName = "j_f_mabup_01_l" },
                    new BoneDeltaEntry { BoneName = "j_f_eye_l" },
                ],
            },
        };

        Assert.True(DawntrailFacialBones.ProfileContainsNonFacialBones(legacyProfile));
        Assert.Equal(2, DawntrailFacialBones.CountGenuineExpressionEntries(legacyProfile));

        var cleanProfile = new RigPoseProfile
        {
            Id = "clean",
            Entries = new Dictionary<string, List<BoneDeltaEntry>>(StringComparer.Ordinal)
            {
                ["jawOpen"] = [new BoneDeltaEntry { BoneName = "j_f_ago" }],
                ["mouthSmileLeft"] = [new BoneDeltaEntry { BoneName = "j_f_ulip_01_l" }],
            },
        };

        Assert.False(DawntrailFacialBones.ProfileContainsNonFacialBones(cleanProfile));
        Assert.Equal(2, DawntrailFacialBones.CountGenuineExpressionEntries(cleanProfile));

        Assert.False(DawntrailFacialBones.ProfileContainsNonFacialBones(null));
        Assert.Equal(0, DawntrailFacialBones.CountGenuineExpressionEntries(null));
    }
}
