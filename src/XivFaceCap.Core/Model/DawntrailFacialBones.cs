using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Anatomical region filter for Dawntrail facial expression bones (<c>j_f_*</c>).
/// </summary>
public enum FacialBoneRegion
{
    AllFacial = 0,
    EyelidOnly = 1,
    JawAndLipsOnly = 2,
    MouthAndCheekOnly = 3,
    BrowOnly = 4,
    CheekOnly = 5,
    NoseAndUpperLipOnly = 6,
    LowerLipOnly = 7,
}

/// <summary>
/// Allowlist helpers for genuine Dawntrail facial expression bones (<c>j_f_*</c>),
/// excluding head/eye gaze roots and non-animated parameter bones so profiles never drive head or neck movement.
/// </summary>
public static class DawntrailFacialBones
{
    public static bool IsGenuineExpressionBone(string? boneName)
    {
        if (string.IsNullOrWhiteSpace(boneName))
        {
            return false;
        }

        return boneName.StartsWith("j_f_", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_face", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_l", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_r", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_noanim_", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_eyeprm", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_irisprm", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_eyepuru", StringComparison.OrdinalIgnoreCase);
    }

    public static bool MatchesRegion(string? boneName, FacialBoneRegion region)
    {
        if (!IsGenuineExpressionBone(boneName))
        {
            return false;
        }

        string name = boneName!;
        return region switch
        {
            FacialBoneRegion.AllFacial => true,
            FacialBoneRegion.EyelidOnly =>
                name.Contains("mab", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dmemoto", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.JawAndLipsOnly =>
                name.Contains("ago", StringComparison.OrdinalIgnoreCase)
                || name.Contains("lip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("haguki", StringComparison.OrdinalIgnoreCase)
                || name.Contains("bero", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.MouthAndCheekOnly =>
                name.Contains("ago", StringComparison.OrdinalIgnoreCase)
                || name.Contains("lip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("haguki", StringComparison.OrdinalIgnoreCase)
                || name.Contains("bero", StringComparison.OrdinalIgnoreCase)
                || name.Contains("hoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("shoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dhoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("hana", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.BrowOnly =>
                name.Contains("mayu", StringComparison.OrdinalIgnoreCase)
                || name.Contains("miken", StringComparison.OrdinalIgnoreCase)
                || name.Contains("uhana", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.CheekOnly =>
                name.Contains("hoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("shoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dhoho", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dmemoto", StringComparison.OrdinalIgnoreCase)
                || name.Contains("mabdn", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.NoseAndUpperLipOnly =>
                name.Contains("hana", StringComparison.OrdinalIgnoreCase)
                || name.Contains("uhana", StringComparison.OrdinalIgnoreCase)
                || name.Contains("ulip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("umlip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("uslip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("hoho", StringComparison.OrdinalIgnoreCase),
            FacialBoneRegion.LowerLipOnly =>
                name.Contains("dlip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dmlip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dslip", StringComparison.OrdinalIgnoreCase)
                || name.Contains("dago", StringComparison.OrdinalIgnoreCase),
            _ => true,
        };
    }

    public static bool ProfileContainsNonFacialBones(RigPoseProfile? profile)
    {
        if (profile?.Entries is null || profile.Entries.Count == 0)
        {
            return false;
        }

        foreach (List<BoneDeltaEntry>? list in profile.Entries.Values)
        {
            if (list is null)
            {
                continue;
            }

            for (int i = 0; i < list.Count; i++)
            {
                BoneDeltaEntry? entry = list[i];
                if (entry is not null && !IsGenuineExpressionBone(entry.BoneName))
                {
                    return true;
                }
            }
        }

        return false;
    }

    public static int CountGenuineExpressionEntries(RigPoseProfile? profile)
    {
        if (profile?.Entries is null || profile.Entries.Count == 0)
        {
            return 0;
        }

        int count = 0;
        foreach (List<BoneDeltaEntry>? list in profile.Entries.Values)
        {
            if (list is null)
            {
                continue;
            }

            for (int i = 0; i < list.Count; i++)
            {
                BoneDeltaEntry? entry = list[i];
                if (entry is not null && IsGenuineExpressionBone(entry.BoneName))
                {
                    count++;
                }
            }
        }

        return count;
    }
}
