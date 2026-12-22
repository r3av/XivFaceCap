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

    [Theory]
    // Jaw, chin, tongue, teeth (Brio BoneCategories.json "jaw")
    [InlineData("j_f_ago", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dago", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_bero_01", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_bero_02", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_bero_03", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_hagukidn", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_hagukiup", FacialBoneRegion.JawAndLipsOnly, true)]
    // All 20 lip bones (Brio BoneCategories.json "lips")
    [InlineData("j_f_dmlip_01_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dmlip_02_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_umlip_01_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_umlip_02_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dmlip_01_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dmlip_02_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_umlip_01_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_umlip_02_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dlip_01_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dlip_02_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_ulip_01_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_ulip_02_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dlip_01_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dlip_02_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_ulip_01_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_ulip_02_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_uslip_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_uslip_r", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dslip_l", FacialBoneRegion.JawAndLipsOnly, true)]
    [InlineData("j_f_dslip_r", FacialBoneRegion.JawAndLipsOnly, true)]
    // All 14 eyelid bones (Brio BoneCategories.json "eyes", excluding eye gaze roots/eyepuru)
    [InlineData("j_f_mabdn_01_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabdn_02out_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabdn_03in_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabdn_01_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabdn_02out_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabdn_03in_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_01_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_02out_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_03in_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_01_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_02out_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mabup_03in_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mab_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_mab_r", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_dmemoto_l", FacialBoneRegion.EyelidOnly, true)]
    [InlineData("j_f_dmemoto_r", FacialBoneRegion.EyelidOnly, true)]
    // Brow bones (Brio BoneCategories.json "face")
    [InlineData("j_f_miken_01_l", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_miken_01_r", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_miken_02_l", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_miken_02_r", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_dmiken_l", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_dmiken_r", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_mmayu_l", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_mmayu_r", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_mayu_l", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_mayu_r", FacialBoneRegion.BrowOnly, true)]
    [InlineData("j_f_uhana", FacialBoneRegion.BrowOnly, true)]
    // Plain nostril bones must NOT match BrowOnly (no nostril flaring on brow emotes)
    [InlineData("j_f_hana_l", FacialBoneRegion.BrowOnly, false)]
    [InlineData("j_f_hana_r", FacialBoneRegion.BrowOnly, false)]
    // Cheek bones
    [InlineData("j_f_hoho_l", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_hoho_r", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_shoho_l", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_shoho_r", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_dhoho_l", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_dhoho_r", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_dmemoto_l", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_mabdn_01_r", FacialBoneRegion.CheekOnly, true)]
    [InlineData("j_f_mabup_01_l", FacialBoneRegion.CheekOnly, false)]
    // MouthAndCheekOnly combines JawAndLipsOnly + cheeks + nose
    [InlineData("j_f_ago", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_ulip_01_l", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_hoho_l", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_shoho_r", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_dhoho_l", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_hana_l", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_hana_r", FacialBoneRegion.MouthAndCheekOnly, true)]
    [InlineData("j_f_mayu_l", FacialBoneRegion.MouthAndCheekOnly, false)]
    // NoseAndUpperLipOnly
    [InlineData("j_f_hana_l", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_hana_r", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_uhana", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_ulip_01_l", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_umlip_02_r", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_uslip_l", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_hoho_r", FacialBoneRegion.NoseAndUpperLipOnly, true)]
    [InlineData("j_f_dlip_01_l", FacialBoneRegion.NoseAndUpperLipOnly, false)]
    [InlineData("j_f_ago", FacialBoneRegion.NoseAndUpperLipOnly, false)]
    // Non-facial / excluded bones must always be rejected across all regions
    [InlineData("j_kao", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_kubi", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_f_face", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_f_eye_l", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_f_eye_r", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_f_eyepuru_l", FacialBoneRegion.AllFacial, false)]
    [InlineData("j_f_eye_l", FacialBoneRegion.EyelidOnly, false)]
    [InlineData("j_kao", FacialBoneRegion.JawAndLipsOnly, false)]
    [InlineData("j_f_eyepuru_r", FacialBoneRegion.NoseAndUpperLipOnly, false)]
    // LowerLipOnly (must exclude j_f_ago so MouthLowerDown doesn't double-open the jaw)
    [InlineData("j_f_dlip_01_l", FacialBoneRegion.LowerLipOnly, true)]
    [InlineData("j_f_dmlip_02_r", FacialBoneRegion.LowerLipOnly, true)]
    [InlineData("j_f_dslip_l", FacialBoneRegion.LowerLipOnly, true)]
    [InlineData("j_f_dago", FacialBoneRegion.LowerLipOnly, true)]
    [InlineData("j_f_ago", FacialBoneRegion.LowerLipOnly, false)]
    [InlineData("j_f_ulip_01_l", FacialBoneRegion.LowerLipOnly, false)]
    [InlineData("j_kao", FacialBoneRegion.LowerLipOnly, false)]
    public void MatchesRegion_ClassifiesBrioDawntrailBonesCorrectly(string boneName, FacialBoneRegion region, bool expected)
    {
        Assert.Equal(expected, DawntrailFacialBones.MatchesRegion(boneName, region));
    }
}
